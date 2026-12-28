// Top-k / top-p masking, version 2: v1, but the second pass skips what it can.
//
// Timing v1 with parts switched off showed that counting into buckets is nearly free and
// that reading memory is what costs (see LOG.md). So:
//  - The scan also stores the largest logit of every 512. If that is below the cut, `apply`
//    writes -inf over all 512 without reading them.
//  - That needs the row's total probability up front, so the scan adds it up too.
//  - Planning and the final search no longer use 64-bit floats or one-thread loops.
//
// The rest is as in v1. Two launches per group of rows:
//
// scan:  Read the row once and drop every logit into one of 2048 buckets, 1/32 wide. The
//        last block to finish a row adds the buckets up and finds the few that can hold the
//        top-k and the top-p cut.
// apply: Buckets above the cuts are kept, the ones below become -inf, and the logits in the
//        cut buckets are collected. The last block to finish a row finds the exact cut among
//        those and puts the kept ones back.
//
// The buckets need a starting point before the row's largest logit is known, so it is guessed
// from 1024 samples. They reach 40 above the guess and 24 below it. A row this can't handle
// goes through v0's search instead, which is slow but always exact.

#ifndef THREADS
#define THREADS 256
#endif
#define topk_topp topk_topp_with_v0
#include "v0_radix.hip"
#undef topk_topp

#ifndef TUNE_CHUNK
#define TUNE_CHUNK 15872
#endif
#ifndef TUNE_CACHE
#define TUNE_CACHE 20
#endif
#ifndef TUNE_LOADS
#define TUNE_LOADS 16
#endif

static constexpr int BINS = 2048, PER_THREAD = BINS / THREADS;
static constexpr int CHUNK = TUNE_CHUNK;  // logits per block. Under 16384: 14 bits of count
static constexpr int LOADS = TUNE_LOADS;  // logits a thread asks for before using any
static constexpr int WARPS = THREADS / 32;
static constexpr int TESTS = (CHUNK + LOADS * THREADS - 1) / (LOADS * THREADS) * WARPS;
static constexpr int WINDOW = 16384;      // logits collected per row
static constexpr float PER_UNIT = 32.0f;  // buckets per 1.0 of logit
static constexpr float ABOVE = 40.0f;     // room above the guessed maximum
static constexpr int MAX_BLOCKS = ((1 << 20) + CHUNK - 1) / CHUNK;
static_assert(CHUNK < 16384 && CHUNK % THREADS == 0, "a bucket's count could overflow");

enum Mode { FAST, SLOW };
struct Row {
    uint32_t best;      // the largest logit, as ordered()
    uint32_t done;      // blocks finished
    uint32_t gathered;  // logits in the window
    uint32_t wanted;    // the top-k cut is the wanted-th best logit in the window
    int mode, first, last, k_bin;  // cut buckets: first..last (top-p) and k_bin (top-k)
    float guess, top;              // the guessed maximum, and the upper edge of bucket 0
    u64 sure, middle;  // probability above `first`, and between `last` and `k_bin`
    double total;      // probability of the whole row, where exp(guess) counts as 1
};
struct Picked {
    float x;
    int index;
};

__device__ __forceinline__ float value_of(uint32_t o) {
    return __uint_as_float((o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o);
}
// Bucket * 16 + position in it. Never decreases as x falls, so cuts by bucket are exact.
__device__ __forceinline__ int fine_bin(float x, float top) {
    return (int)fminf(fmaxf((top - x) * (PER_UNIT * 16), 0.0f), BINS * 16 - 1.0f);
}

template <typename T>
__device__ __forceinline__ T warp_sum(T x) {
    for (int step = 16; step > 0; step >>= 1) x += __shfl_xor_sync(~0u, x, step);
    return x;
}
// Sum over all lower-numbered threads. `slots` holds one value per warp.
template <typename T>
__device__ __forceinline__ T sum_before(T x, T* slots, T& total) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    T running = x;
    for (int step = 1; step < 32; step <<= 1) {
        T other = __shfl_up_sync(~0u, running, step);
        if (lane >= step) running += other;
    }
    if (lane == 31) slots[warp] = running;
    __syncthreads();
    T before = running - x;
    total = 0;
    for (int w = 0; w < THREADS / 32; w++) {
        if (w < warp) before += slots[w];
        total += slots[w];
    }
    __syncthreads();
    return before;
}

struct Plan {
    double wide[THREADS / 32];
    float slots[THREADS / 32];
    u64 counts[THREADS / 32];
    float low_before, high_before;
    u64 count_before;
    int k_bin, first, last;
    uint32_t in_window, wanted_shift;
};

// Turn the finished buckets into the cut buckets. Run by one block, once per row.
__device__ void make_plan(Row* row, u64* hist, int vocab, int k, float p, Plan& s) {
    const int tid = threadIdx.x;
    uint32_t count[PER_THREAD];
    float low[PER_THREAD], high[PER_THREAD];  // bounds on each bucket's probability
    u64 counts = 0;
    float lows = 0, highs = 0;
    for (int i = 0; i < PER_THREAD; i++) {
        const int b = tid * PER_THREAD + i;
        const u64 packed = hist[b];
        hist[b] = 0;  // clean for the next call
        count[i] = (uint32_t)(packed >> 32);
        // A logit at position q/16 of the bucket has exp() between 1 - (q+1)/512 and
        // 1 - q/512 + 0.00044, times the value at the bucket's upper edge.
        const float edge = expf(ABOVE - b / PER_UNIT);
        const float positions = (float)(uint32_t)packed / (PER_UNIT * 16);
        high[i] = edge * (count[i] * 1.00044f - positions);
        low[i] = edge * (count[i] * (1.0f - 1.0f / (PER_UNIT * 16)) - positions);
        if (b == BINS - 1) low[i] = 0, high[i] = edge * count[i];  // open below
        counts += count[i];
        lows += low[i];
        highs += high[i];
    }
    u64 finite;
    float low_total, high_total;
    u64 c = sum_before(counts, s.counts, finite);
    float l = sum_before(lows, s.slots, low_total);
    float h = sum_before(highs, s.slots, high_total);

    const u64 wanted = k < 1 ? 1 : k;
    const bool cut_k = wanted < finite, cut_p = p < 1.0f;
    if (tid == 0) {
        s.k_bin = s.first = s.last = BINS;
        s.in_window = s.wanted_shift = 0;
        s.count_before = 0;
    }
    __syncthreads();
    if (cut_k) {
        u64 cc = c;
        float ll = l, hh = h;
        for (int i = 0; i < PER_THREAD; i++) {
            if (cc < wanted && wanted <= cc + count[i]) {
                s.k_bin = tid * PER_THREAD + i;
                s.count_before = cc;
                s.low_before = ll;
                s.high_before = hh;
            }
            cc += count[i], ll += low[i], hh += high[i];
        }
        __syncthreads();
        const float edge = expf(ABOVE - s.k_bin / PER_UNIT) * (wanted - s.count_before);
        low_total = s.low_before + (s.k_bin == BINS - 1 ? 0 : edge * 0.969f);
        high_total = s.high_before + edge;
    } else {
        low_total = high_total = (float)row->total;
    }
    const int k_bin = s.k_bin;
    if (cut_p) {
        // 32-bit floats get coarse far from zero. Widen the margin to match, so that a row
        // with huge logits ends up in the slow path instead of getting a wrong cut.
        const float margin = 1e-5f + 2.4e-7f * (fabsf(row->top) + 64);
        float ll = l, hh = h;
        for (int i = 0; i < PER_THREAD; i++) {
            ll += low[i], hh += high[i];
            if (!count[i]) continue;
            if (hh >= p * low_total * (1 - margin)) atomicMin(&s.first, tid * PER_THREAD + i);
            if (ll >= p * high_total * (1 + margin)) atomicMin(&s.last, tid * PER_THREAD + i);
        }
    } else if (tid == 0) {
        s.first = s.last = k_bin;
    }
    __syncthreads();
    const int first = s.first, last = min(min(s.last, k_bin), cut_p ? BINS - 1 : BINS);
    uint32_t in_window = 0, ahead = 0;
    for (int i = 0; i < PER_THREAD; i++) {
        const int b = tid * PER_THREAD + i;
        if ((b >= first && b <= last) || b == k_bin) in_window += count[i];
        if (b >= first && b <= last && b < k_bin) ahead += count[i];
    }
    atomicAdd(&s.in_window, in_window);
    atomicAdd(&s.wanted_shift, ahead);
    __syncthreads();
    if (tid == 0) {
        row->first = first;
        row->last = last;
        row->k_bin = k_bin;
        row->wanted = cut_k ? (uint32_t)(wanted - s.count_before) + s.wanted_shift : 0;
        const bool above = finite && !(value_of(row->best) <= row->top);
        row->mode = above || (cut_p && first == BINS) || s.in_window > WINDOW ? SLOW : FAST;
    }
}

__global__ void __launch_bounds__(THREADS)
scan(const float* logits, const int* ks, const float* ps, int vocab, int64_t stride, Row* rows,
     u64* hists, double* sums, float* largest) {
    __shared__ union Memory {
        uint32_t hist[BINS];
        Plan plan;
        uint32_t guess;
        double total;
    } s;
    const int tid = threadIdx.x, r = blockIdx.y;
    const float* x = logits + r * stride;
    const int k = ks ? ks[r] : vocab;
    const float p = ps ? ps[r] : 1.0f;
    if (k >= vocab && !(p < 1.0f)) return;
    Row* row = rows + r;

    if (tid == 0) s.guess = 0;
    __syncthreads();
    uint32_t guess = 0;
    float samples[1024 / THREADS];
    for (int i = 0; i < 1024 / THREADS; i++)
        samples[i] = x[(int)((int64_t)(i * THREADS + tid) * vocab / 1024)];
    for (float v : samples)
        if (usable(v)) guess = max(guess, ordered(v));
    atomicMax(&s.guess, guess);
    __syncthreads();
    const float middle = s.guess ? value_of(s.guess) : 0.0f, top = middle + ABOVE;
    __syncthreads();
    for (int b = tid; b < BINS; b += THREADS) s.hist[b] = 0;
    __syncthreads();

    const int begin = blockIdx.x * CHUNK, end = min(begin + CHUNK, vocab);
    float best = -INFINITY, sum = 0;
    float* tests = largest + ((size_t)r * gridDim.x + blockIdx.x) * TESTS + (tid >> 5);
    for (int from = begin; from < end; from += LOADS * THREADS, tests += WARPS) {
        const int i = from + tid;
        float most = -INFINITY;
        float v[LOADS];
        for (int j = 0; j < LOADS; j++)
            v[j] = i + j * THREADS < end ? x[i + j * THREADS] : -INFINITY;
        for (int j = 0; j < LOADS; j++) {
            if (!usable(v[j])) continue;
            most = fmaxf(most, v[j]);
            sum += expf(v[j] - middle);
            const int fine = fine_bin(v[j], top);
            atomicAdd(&s.hist[fine >> 4], (1u << 18) | (fine & 15));
        }
        for (int step = 16; step > 0; step >>= 1)
            most = fmaxf(most, __shfl_xor_sync(~0u, most, step));
        if ((tid & 31) == 0) *tests = most;
        best = fmaxf(best, most);
    }
    __syncthreads();
    for (int b = tid; b < BINS; b += THREADS)
        if (uint32_t packed = s.hist[b])
            atomicAdd(&hists[(size_t)r * BINS + b],
                      ((u64)(packed >> 18) << 32) | (packed & 0x3FFFF));
    if ((tid & 31) == 0 && usable(best)) atomicMax(&row->best, ordered(best));
    // Few enough additions per thread that 32 bits are fine. The rest is added in 64.
    __syncthreads();
    double part;
    sum_before((double)sum, s.plan.wide, part);
    if (tid == 0) sums[(size_t)r * MAX_BLOCKS + blockIdx.x] = part;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        row->guess = middle;
        row->top = top;  // every block of the row computes the same one
        __threadfence();
        s.guess = atomicAdd(&row->done, 1u) + 1;
    }
    __syncthreads();
    const bool last_block = s.guess == gridDim.x;
    __syncthreads();
    if (!last_block) return;
    if (tid == 0) {  // always in the same order, so the batch size can't change the result
        double total = 0;
        for (int b = 0; b < (int)gridDim.x; b++) total += sums[(size_t)r * MAX_BLOCKS + b];
        row->total = total;
    }
    __threadfence();
    __syncthreads();
    make_plan(row, hists + (size_t)r * BINS, vocab, k, p, s.plan);
    if (tid == 0) row->done = 0;
}

struct Small {
    u64 key[THREADS], mass[THREADS];
    u64 cut;
};

// Both cuts at once, when every logit left can have a thread to itself: each thread adds up
// everything that ranks at or above its own logit.
__device__ u64 cut_small(const Picked* window, int n, u64 wanted, bool cut_p, float p, u64 sure,
                         u64 middle, u64 row_total, float row_max, float scale, Small& s) {
    const int tid = threadIdx.x;
    u64 key = ALL_KEYS;
    if (tid < n) {
        const Picked item = window[tid];
        key = s.key[tid] = sort_key(item.x, item.index);
        s.mass[tid] = cut_p ? (u64)(expf(item.x - row_max) * scale) : 0;
    }
    if (tid == 0) s.cut = ALL_KEYS;
    __syncthreads();
    u64 rank = 0, mass = 0;
    if (tid < n)
        for (int i = 0; i < n; i++)
            if (s.key[i] <= key) rank++, mass += s.mass[i];
    if (wanted) {
        if (tid < n && rank == wanted) {
            s.cut = key;
            row_total = sure + middle + mass;
        }
        __syncthreads();
        const u64 mine = row_total;
        const bool owner = tid < n && rank == wanted;
        __syncthreads();
        if (owner) s.mass[0] = mine;
        __syncthreads();
        row_total = s.mass[0];
    }
    const u64 limit = s.cut;
    __syncthreads();
    if (!cut_p) return limit;
    const u64 target = max((u64)1, min(row_total, (u64)ceil((double)p * (double)row_total)));
    if (tid < n && sure + mass >= target) atomicMin(&s.cut, key);
    __syncthreads();
    return s.cut;
}

struct Search {
    u64 mass[BUCKETS];
    uint32_t count[BUCKETS];
    u64 low, high, before, total;
    u64 slots[THREADS / 32];
    int bucket, final;
};

// The last key to keep among the n collected logits, looking only at keys <= limit.
// By count: the target-th key. By mass: the first key where the running mass reaches it.
template <bool BY_MASS>
__device__ u64 find_in_window(const Picked* window, int n, u64 limit, u64 target, float row_max,
                              float scale, Search& s) {
    const int tid = threadIdx.x;
    u64 low = 0, high = limit, before = 0;
    while (true) {
        // The narrowest range that holds the keys left, so each round splits them well.
        if (tid == 0) s.low = ALL_KEYS, s.high = 0;
        __syncthreads();
        u64 mine_low = ALL_KEYS, mine_high = 0;
        for (int i = tid; i < n; i += THREADS) {
            const u64 key = sort_key(window[i].x, window[i].index);
            if (key < low || key > high) continue;
            mine_low = min(mine_low, key);
            mine_high = max(mine_high, key);
        }
        atomicMin(&s.low, mine_low);
        atomicMax(&s.high, mine_high);
        __syncthreads();
        low = s.low, high = s.high;
        __syncthreads();
        if (low >= high) return high;
        const int shift = max(0, 64 - __clzll(high - low) - 8);
        if (tid < BUCKETS) s.count[tid] = 0, s.mass[tid] = 0;
        __syncthreads();
        for (int i = tid; i < n; i += THREADS) {
            const u64 key = sort_key(window[i].x, window[i].index);
            if (key < low || key > high) continue;
            const int b = (int)((key - low) >> shift);
            atomicAdd(&s.count[b], 1u);
            if (BY_MASS) atomicAdd(&s.mass[b], (u64)(expf(window[i].x - row_max) * scale));
        }
        __syncthreads();
        // One thread per bucket. The cut is in the first one that reaches the target, or
        // in the last one that has anything.
        const u64 here = tid >= BUCKETS ? 0 : BY_MASS ? s.mass[tid] : (u64)s.count[tid];
        const bool any = tid < BUCKETS && s.count[tid];
        u64 all;
        const u64 ahead = before + sum_before(here, s.slots, all);
        if (tid == 0) s.bucket = BUCKETS, s.final = 0;
        __syncthreads();
        if (any && ahead + here >= target) atomicMin(&s.bucket, tid);
        if (any) atomicMax(&s.final, tid);
        __syncthreads();
        const int chosen = min(s.bucket, s.final);
        __syncthreads();
        if (tid == chosen) s.before = ahead, s.bucket = chosen;
        __syncthreads();
        before = s.before;
        const u64 start = low + ((u64)s.bucket << shift);
        high = min(high, start + ((1ull << shift) - 1));
        low = start;
        __syncthreads();
    }
}

// v0's method on one row, for the rare row the buckets can't handle.
__device__ __noinline__ void cut_slowly(float* x, int vocab, int k, float p, float row_max,
                                        float scale, uint32_t finite, Shared& s) {
    u64 cut = ALL_KEYS;
    const uint32_t wanted = k < 1 ? 1u : (uint32_t)k;
    if (wanted < finite) cut = find_cut<false>(x, vocab, cut, wanted, 0.0, row_max, scale, s);
    __syncthreads();
    if (p < 1.0f) cut = find_cut<true>(x, vocab, cut, 0, (double)p, row_max, scale, s);
    for (int i = threadIdx.x; i < vocab; i += THREADS)
        if (!usable(x[i]) || sort_key(x[i], i) > cut) x[i] = -INFINITY;
}

__global__ void __launch_bounds__(THREADS)
apply(float* logits, const int* ks, const float* ps, int vocab, int64_t stride, float scale,
      Row* rows, Picked* windows, const float* largest) {
    __shared__ union Memory {
        Search search;
        Small small;
        Shared slow;
        u64 sums[2];
        uint32_t number;
    } s;
    const int tid = threadIdx.x, r = blockIdx.y;
    float* x = logits + r * stride;
    const int k = ks ? ks[r] : vocab;
    const float p = ps ? ps[r] : 1.0f;
    if (k >= vocab && !(p < 1.0f)) return;
    Row* row = rows + r;
    const Row plan = *row;
    if (plan.best == 0) return;  // nothing but -inf: leave the row as it is
    const float row_max = value_of(plan.best);

    if (plan.mode == SLOW) {
        if (blockIdx.x) return;
        if (tid == 0) s.number = 0;
        __syncthreads();
        uint32_t finite = 0;
        for (int i = tid; i < vocab; i += THREADS) finite += usable(x[i]);
        atomicAdd(&s.number, finite);
        __syncthreads();
        finite = s.number;
        __syncthreads();
        cut_slowly(x, vocab, k, p, row_max, scale, finite, s.slow);
        if (tid == 0) row->best = 0;
        return;
    }

    Picked* window = windows + (size_t)r * WINDOW;
    const bool cut_p = p < 1.0f;
    const int begin = blockIdx.x * CHUNK, end = min(begin + CHUNK, vocab);
    u64 sure = 0, middle = 0;
    // Every thread runs the same number of rounds: the ballot below needs whole warps.
    const int lowest = plan.wanted ? plan.k_bin : plan.last;  // nothing below matters
    const float* tests = largest + ((size_t)r * gridDim.x + blockIdx.x) * TESTS + (tid >> 5);
    for (int from = begin; from < end; from += LOADS * THREADS, tests += WARPS) {
        const int i = from + tid;
        const float most = *tests;
        if (!usable(most) || fine_bin(most, plan.top) >> 4 > lowest) {
            for (int j = 0; j < LOADS; j++)
                if (i + j * THREADS < end) x[i + j * THREADS] = -INFINITY;
            continue;
        }
        float v[LOADS];
        for (int j = 0; j < LOADS; j++)
            v[j] = i + j * THREADS < end ? x[i + j * THREADS] : -INFINITY;
        for (int j = 0; j < LOADS; j++) {
            const int at = i + j * THREADS;
            const bool real = usable(v[j]);
            const int b = fine_bin(v[j], plan.top) >> 4;
            const bool keep = real && b < plan.first;
            const bool pick = real && ((b >= plan.first && b <= plan.last) || b == plan.k_bin);
            if (cut_p && real && !pick && b < (plan.wanted ? plan.k_bin : plan.first)) {
                const u64 mass = (u64)(expf(v[j] - row_max) * scale);
                (keep ? sure : middle) += mass;
            }
            if (!keep && at < end) x[at] = -INFINITY;
            if (const uint32_t mask = __ballot_sync(~0u, pick)) {
                const int lane = tid & 31, leader = __ffs(mask) - 1;
                uint32_t slot = 0;
                if (lane == leader) slot = atomicAdd(&row->gathered, (uint32_t)__popc(mask));
                slot = __shfl_sync(~0u, slot, leader) + __popc(mask & ((1u << lane) - 1));
                if (pick) window[slot] = {v[j], at};
            }
        }
    }
    if (cut_p) {
        sure = warp_sum(sure), middle = warp_sum(middle);
        if ((tid & 31) == 0) {
            atomicAdd(&row->sure, sure);
            atomicAdd(&row->middle, middle);
        }
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) s.number = atomicAdd(&row->done, 1u) + 1;
    __syncthreads();
    const bool last_block = s.number == gridDim.x;
    __syncthreads();
    if (!last_block) return;

    const volatile Row* fresh = row;
    const int n = fresh->gathered;
    sure = fresh->sure, middle = fresh->middle;
    // With top-k, the total is what top-k kept. Otherwise it's the scan's.
    const u64 row_total = (u64)(plan.total * exp((double)plan.guess - row_max) * scale);
    u64 cut = ALL_KEYS;
    if (n <= THREADS) {
        cut = cut_small(window, n, plan.wanted, cut_p, p, sure, middle, row_total, row_max, scale,
                        s.small);
    } else {
    if (plan.wanted) cut = find_in_window<false>(window, n, cut, plan.wanted, row_max, scale, s.search);
    __syncthreads();
    if (cut_p) {
        if (tid == 0) s.sums[0] = 0;
        __syncthreads();
        u64 mass = 0;
        for (int i = tid; i < n; i += THREADS)
            if (sort_key(window[i].x, window[i].index) <= cut)
                mass += (u64)(expf(window[i].x - row_max) * scale);
        atomicAdd(&s.sums[0], mass);
        __syncthreads();
        const u64 total = plan.wanted ? sure + middle + s.sums[0] : row_total;
        __syncthreads();
        const u64 target = max((u64)1, min(total, (u64)ceil((double)p * (double)total)));
        cut = find_in_window<true>(window, n, cut, target > sure ? target - sure : 1, row_max,
                                   scale, s.search);
    }
    }
    for (int i = tid; i < n; i += THREADS)
        if (sort_key(window[i].x, window[i].index) <= cut) x[window[i].index] = window[i].x;
    __syncthreads();
    if (tid == 0) {
        row->best = row->done = row->gathered = 0;
        row->sure = row->middle = 0;
    }
}

// Not safe to call from two streams at once: the workspace is shared.
extern "C" int topk_topp(float* logits, const int* k, const float* p, int rows, int vocab,
                         int64_t stride, cudaStream_t stream) {
    if (rows < 1 || vocab < 1 || vocab >= (1 << 20)) return -1;
    static constexpr int MAX_GROUP = 256;
    static Row* state = nullptr;
    static u64* hists = nullptr;
    static Picked* windows = nullptr;
    static double* sums = nullptr;
    static float* largest = nullptr;
    if (!state) {
        cudaMalloc(&state, MAX_GROUP * sizeof(Row));
        cudaMalloc(&sums, (size_t)MAX_GROUP * MAX_BLOCKS * sizeof(double));
        cudaMalloc(&largest, (size_t)MAX_GROUP * MAX_BLOCKS * TESTS * sizeof(float));
        cudaMalloc(&hists, (size_t)MAX_GROUP * BINS * sizeof(u64));
        if (cudaMalloc(&windows, (size_t)MAX_GROUP * WINDOW * sizeof(Picked))) return -2;
        cudaMemsetAsync(state, 0, MAX_GROUP * sizeof(Row), stream);
        cudaMemsetAsync(hists, 0, (size_t)MAX_GROUP * BINS * sizeof(u64), stream);
    }
    int bits = 0;
    while ((1 << bits) < vocab) ++bits;
    const float scale = (float)(1ull << (63 - bits));
    const int group = max(1, min(MAX_GROUP, (int)((TUNE_CACHE << 20) / (vocab * sizeof(float)))));
    for (int r = 0; r < rows; r += group) {
        const dim3 grid((vocab + CHUNK - 1) / CHUNK, min(group, rows - r));
        float* x = logits + r * stride;
        const int* ks = k ? k + r : nullptr;
        const float* ps = p ? p + r : nullptr;
        scan<<<grid, THREADS, 0, stream>>>(x, ks, ps, vocab, stride, state, hists, sums, largest);
        apply<<<grid, THREADS, 0, stream>>>(x, ks, ps, vocab, stride, scale, state, windows, largest);
    }
    return cudaGetLastError();
}
