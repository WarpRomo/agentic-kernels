// Top-k / top-p masking, version 0: the simple starting point, not the fast one.
//
// Input: a [rows, vocab] table of float32 logits, one row per token being sampled.
// Output, in place: every logit outside the row's top-k, then outside its top-p
// nucleus, becomes -inf. Ties go to the lowest token id.
//
// How it works. One workgroup handles one row:
//   1. Find the row's largest logit.
//   2. Find the cut. Give each logit a 64-bit sort key (best logit first, then lowest
//      index) and look for the key where the running count reaches k, or the running
//      probability reaches p. Instead of sorting, count the keys by their top 8 bits,
//      see which of the 256 buckets holds the cut, and repeat inside that bucket.
//   3. Write -inf over every key past the cut.
//
// Probabilities are added as 64-bit integers, not floats. Integer addition gives the same
// answer in any order, so a row's result never depends on timing or on batch size.
//
// Known to be slow: it reads each row 3 to 16 times, and a batch of 8 rows uses only 8 of
// an MI300X's 304 compute units. Fixing that is the point of the project.

#include "gpu_compat.h"

#ifndef THREADS
#define THREADS 1024
#endif

typedef unsigned long long u64;

static constexpr int BUCKETS = 256;
static constexpr u64 ALL_KEYS = ~0ull;

// float32 -> uint32 that sorts the same way. Adding 0 turns -0.0 into +0.0, so they tie.
__device__ inline uint32_t ordered(float x) {
  uint32_t bits;
  x += 0.0f;
  memcpy(&bits, &x, 4);
  return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// Smaller key = better logit, then smaller index.
__device__ inline u64 sort_key(float x, int index) {
  return ((u64)(~ordered(x)) << 32) | (uint32_t)index;
}

__device__ inline bool usable(float x) { return x > -INFINITY; }  // false for NaN too

struct Shared {
  u64 mass[BUCKETS];
  uint32_t count[BUCKETS];
  uint32_t best;
  uint32_t finite;
  u64 cut;
  int done;
};

// Returns the key of the last logit to keep, among keys <= limit.
// By count (BY_MASS false): the target-th key. By mass: the first key at which the
// running mass reaches p times the total mass of the keys <= limit.
template <bool BY_MASS>
__device__ u64 find_cut(const float* row, int vocab, u64 limit, uint32_t k, double p,
                        float row_max, float scale, Shared& s) {
  const int tid = threadIdx.x;
  u64 prefix = 0;      // the key bits fixed so far
  u64 before = 0;      // count or mass of the keys ahead of the current bucket
  u64 target = k;
  int shift = 56;
  while (true) {
    if (tid < BUCKETS) {
      s.count[tid] = 0;
      s.mass[tid] = 0;
    }
    __syncthreads();
    for (int i = tid; i < vocab; i += THREADS) {
      const float x = row[i];
      if (!usable(x)) continue;
      const u64 key = sort_key(x, i);
      if (key > limit) continue;
      if (shift < 56 && (key >> (shift + 8)) != prefix) continue;
      const int bucket = (int)((key >> shift) & 0xFF);
      atomicAdd(&s.count[bucket], 1u);
      if (BY_MASS) atomicAdd(&s.mass[bucket], (u64)(expf(x - row_max) * scale));
    }
    __syncthreads();
    if (tid == 0) {
      if (BY_MASS && shift == 56) {
        u64 total = 0;
        for (int b = 0; b < BUCKETS; ++b) total += s.mass[b];
        target = (u64)ceil(p * (double)total);
        if (target > total) target = total;
        if (target < 1) target = 1;  // always keep the best token
      }
      int chosen = -1;
      u64 ahead = before;
      for (int b = 0; b < BUCKETS; ++b) {
        if (s.count[b] == 0) continue;
        if (chosen >= 0) ahead += BY_MASS ? s.mass[chosen] : (u64)s.count[chosen];
        chosen = b;
        if (ahead + (BY_MASS ? s.mass[b] : (u64)s.count[b]) >= target) break;
      }
      before = ahead;
      prefix = (prefix << 8) | (u64)chosen;
      // One key left in the bucket, or the whole bucket is wanted: the cut is its end.
      const bool whole = !BY_MASS && before + s.count[chosen] == target;
      s.done = shift == 0 || s.count[chosen] == 1 || whole;
      s.cut = s.done ? ((prefix << shift) | ((1ull << shift) - 1)) : prefix;
    }
    __syncthreads();
    // The bucket can end past the limit, so without this a top-p cut could let back in
    // a token that top-k had removed.
    if (s.done) return s.cut < limit ? s.cut : limit;
    prefix = s.cut;
    shift -= 8;
    if (shift == 24) {  // vocab < 2^24, so these index bits are always zero
      prefix <<= 8;
      shift = 16;
    }
    __syncthreads();
  }
}

__global__ void __launch_bounds__(THREADS)
topk_topp_v0(float* logits, const int* k_ptr, const float* p_ptr, int vocab,
             int64_t stride, float scale) {
  __shared__ Shared s;
  const int tid = threadIdx.x;
  float* row = logits + blockIdx.x * stride;
  const int k = k_ptr ? k_ptr[blockIdx.x] : vocab;
  const float p = p_ptr ? p_ptr[blockIdx.x] : 1.0f;
  if (k >= vocab && p >= 1.0f) return;

  if (tid == 0) {
    s.best = 0;
    s.finite = 0;
  }
  __syncthreads();
  uint32_t best = 0, finite = 0;
  for (int i = tid; i < vocab; i += THREADS) {
    const float x = row[i];
    if (!usable(x)) continue;
    const uint32_t o = ordered(x);
    best = o > best ? o : best;
    ++finite;
  }
  atomicMax(&s.best, best);
  atomicAdd(&s.finite, finite);
  __syncthreads();
  if (s.finite == 0) return;  // a fully masked row stays as it is
  const uint32_t top = s.best;
  const uint32_t top_bits = (top & 0x80000000u) ? (top & 0x7FFFFFFFu) : ~top;
  float row_max;
  memcpy(&row_max, &top_bits, 4);

  u64 cut = ALL_KEYS;
  const uint32_t wanted = k < 1 ? 1u : (uint32_t)k;
  if (wanted < s.finite)
    cut = find_cut<false>(row, vocab, cut, wanted, 0.0, row_max, scale, s);
  __syncthreads();
  if (p < 1.0f)
    cut = find_cut<true>(row, vocab, cut, 0, (double)p, row_max, scale, s);

  for (int i = tid; i < vocab; i += THREADS) {
    const float x = row[i];
    if (!usable(x) || sort_key(x, i) > cut) row[i] = -INFINITY;
  }
}

// k or p may be null, which turns that filter off.
extern "C" int topk_topp(float* logits, const int* k, const float* p, int rows, int vocab,
                         int64_t stride, hipStream_t stream) {
  if (rows < 1 || vocab < 1 || vocab >= (1 << 24)) return -1;
  // A row's total mass is at most vocab * scale. Keep that within 63 bits.
  int bits = 0;
  while ((1 << bits) < vocab) ++bits;
  const float scale = (float)(1ull << (63 - bits));
  topk_topp_v0<<<rows, THREADS, 0, stream>>>(logits, k, p, vocab, stride, scale);
  return (int)hipGetLastError();
}
