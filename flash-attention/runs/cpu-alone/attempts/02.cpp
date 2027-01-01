// Attention on a CPU with AVX2 + FMA, as two small matrix products with a softmax in between.
//
//   1. K and V are turned into 32-bit floats once, in the order the inner loop reads them.
//   2. Threads take groups of queries. A group walks over the keys in blocks that fit the caches:
//      scores = Q K^T, weights = exp(scores - best so far), sums += weights * V.
//      When a block has a new best score, the sums so far are scaled down to match it.
//   3. At the end each row is divided by its total weight.
//
// Inputs and outputs are FP16 [heads, length, D]. All sums are 32-bit.
#include <immintrin.h>
#include <sched.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

constexpr int TILE = 6;          // queries per inner loop: 6 x 2 sums + 3 = 15 of the 16 registers
constexpr int WIDE = 16;         // floats per step of the inner loop: two registers, one cache line
constexpr int KEYS = 256;        // keys per block: 16 channels of V for them take 16 KB, half of L1
constexpr int TILES = 16;        // most tiles in a group: more of them means fewer trips to L2 and L3
constexpr int MAX_D = 128;
constexpr size_t PACKED_BYTES = 16 << 20;  // K and V of this many bytes at a time, to stay in L3

// out[r][0..15] (+)= sum over i of a[r][i] * b[i][0..15], for R rows. Both products use this.
template <int R, bool ADD>
void product(const float* a, size_t a_step, const float* b, int depth, float* out, size_t out_step) {
    __m256 x0, y0, x1, y1, x2, y2, x3, y3, x4, y4, x5, y5;
    x0 = y0 = x1 = y1 = x2 = y2 = x3 = y3 = x4 = y4 = x5 = y5 = _mm256_setzero_ps();
#define EACH_ROW(DO) \
    DO(0) if constexpr (R > 1) { DO(1) } if constexpr (R > 2) { DO(2) } \
    if constexpr (R > 3) { DO(3) } if constexpr (R > 4) { DO(4) } if constexpr (R > 5) { DO(5) }
#define LOAD(r) x##r = _mm256_loadu_ps(out + r * out_step); y##r = _mm256_loadu_ps(out + r * out_step + 8);
#define STEP(r) { const __m256 one = _mm256_broadcast_ss(a + r * a_step + i); \
                  x##r = _mm256_fmadd_ps(one, left, x##r); y##r = _mm256_fmadd_ps(one, right, y##r); }
#define STORE(r) _mm256_storeu_ps(out + r * out_step, x##r); _mm256_storeu_ps(out + r * out_step + 8, y##r);
    if constexpr (ADD) { EACH_ROW(LOAD) }
    for (int i = 0; i < depth; i++) {
        const __m256 left = _mm256_load_ps(b + (size_t)i * WIDE), right = _mm256_load_ps(b + (size_t)i * WIDE + 8);
        EACH_ROW(STEP)
    }
    EACH_ROW(STORE)
#undef EACH_ROW
#undef LOAD
#undef STEP
#undef STORE
}

using Product = void (*)(const float*, size_t, const float*, int, float*, size_t);
constexpr Product SCORE[] = {nullptr, product<1, false>, product<2, false>, product<3, false>,
                             product<4, false>, product<5, false>, product<6, false>};
constexpr Product SUM[] = {nullptr, product<1, true>, product<2, true>, product<3, true>,
                           product<4, true>, product<5, true>, product<6, true>};

// e^x for x <= 0, within about 2 units of the last place of a 32-bit float (FP16 rounds 8192x coarser).
// Below -64 it stays at e^-64 = 1.6e-28. The total weight is at least 1, so even with the largest
// FP16 values that moves an output by far less than half the smallest FP16 number. It avoids
// denormal numbers, which are slow.
inline __m256 exp_negative(__m256 x) {
    const __m256 shift = _mm256_set1_ps(12582912.0f);  // 1.5 * 2^23: adding it rounds to an integer
    x = _mm256_max_ps(_mm256_set1_ps(-64.0f), x);      // in this order a NaN stays a NaN
    const __m256 shifted = _mm256_fmadd_ps(x, _mm256_set1_ps(1.44269504f), shift);
    const __m256 n = _mm256_sub_ps(shifted, shift);
    const __m256 r = _mm256_fnmadd_ps(n, _mm256_set1_ps(0.693147181f), x);
    __m256 p = _mm256_set1_ps(0x1.0e4020p-7f);
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.573e2ep-5f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.555e66p-3f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.fffdb6p-2f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(0x1.ffffecp-1f));
    p = _mm256_fmadd_ps(p, r, _mm256_set1_ps(1.0f));
    // Times 2^n, by adding n to the exponent bits.
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p),
                                                _mm256_slli_epi32(_mm256_castps_si256(shifted), 23)));
}

inline float largest(__m256 x) {
    alignas(32) float a[8];
    _mm256_store_ps(a, x);
    return *std::max_element(a, a + 8);
}

inline float add_up(__m256 x) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_movehdup_ps(b)));
}

inline __m256 load_half(const uint16_t* x) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)x));
}

inline int round_up(int x) { return (x + WIDE - 1) / WIDE * WIDE; }

// 8 keys x 8 channels -> 8 channels x 8 keys, written one cache line (16 keys) apart.
inline void transpose(const __m256* x, float* to) {
    __m256 pair[8], four[8];
    for (int i = 0; i < 8; i += 2) {
        pair[i] = _mm256_unpacklo_ps(x[i], x[i + 1]);
        pair[i + 1] = _mm256_unpackhi_ps(x[i], x[i + 1]);
    }
    for (int i = 0; i < 8; i += 4)
        for (int j = 0; j < 2; j++) {
            four[i + 2 * j] = _mm256_shuffle_ps(pair[i + j], pair[i + j + 2], 0x44);
            four[i + 2 * j + 1] = _mm256_shuffle_ps(pair[i + j], pair[i + j + 2], 0xEE);
        }
    for (int i = 0; i < 4; i++) {
        _mm256_store_ps(to + i * WIDE, _mm256_permute2f128_ps(four[i], four[i + 4], 0x20));
        _mm256_store_ps(to + (i + 4) * WIDE, _mm256_permute2f128_ps(four[i], four[i + 4], 0x31));
    }
}

// Packs 16 keys and their values (fewer at the end), starting at key `first`.
// K: [16 keys][channel][key]. V: [block of keys][16 channels][key][channel].
void pack(const uint16_t* k, const uint16_t* v, float* k_to, float* v_to, int first, int kv_length, int d) {
    const int count = std::min(WIDE, kv_length - first);
    k_to += (size_t)first * d;
    for (int c = 0; c < d; c += 8)
        for (int half = 0; half < WIDE; half += 8) {
            __m256 x[8];
            for (int i = 0; i < 8; i++)
                x[i] = half + i < count ? load_half(k + (size_t)(first + half + i) * d + c) : _mm256_setzero_ps();
            transpose(x, k_to + (size_t)c * WIDE + half);
        }

    const int block = first / KEYS * KEYS, width = std::min(KEYS, round_up(kv_length) - block);
    v_to += (size_t)block * d;
    for (int i = 0; i < count; i++)
        for (int c = 0; c < d; c += WIDE) {
            const uint16_t* from = v + (size_t)(first + i) * d + c;
            float* to = v_to + (size_t)c * width + (size_t)(first - block + i) * WIDE;
            _mm256_store_ps(to, load_half(from));
            _mm256_store_ps(to + 8, load_half(from + 8));
        }
}

// Turns one row of scores into weights. Keeps its best score, total and sums in step.
void softmax_row(float* row, int width, float& best, float& total, float* sum, int d) {
    __m256 top0 = _mm256_set1_ps(best), top1 = top0;
    for (int t = 0; t < width; t += WIDE) {
        top0 = _mm256_max_ps(_mm256_load_ps(row + t), top0);
        top1 = _mm256_max_ps(_mm256_load_ps(row + t + 8), top1);
    }
    const float top = largest(_mm256_max_ps(top0, top1));
    if (top > best) {
        if (total != 0) {
            const float factor = std::exp(best - top);
            total *= factor;
            for (int c = 0; c < d; c++) sum[c] *= factor;
        }
        best = top;
    }
    const __m256 minus = _mm256_set1_ps(best);
    __m256 total0 = _mm256_setzero_ps(), total1 = total0;
    for (int t = 0; t < width; t += WIDE) {
        const __m256 a = exp_negative(_mm256_sub_ps(_mm256_load_ps(row + t), minus));
        const __m256 b = exp_negative(_mm256_sub_ps(_mm256_load_ps(row + t + 8), minus));
        _mm256_store_ps(row + t, a);
        _mm256_store_ps(row + t + 8, b);
        total0 = _mm256_add_ps(total0, a);
        total1 = _mm256_add_ps(total1, b);
    }
    total += add_up(_mm256_add_ps(total0, total1));
}

// Queries first .. first + rows - 1 of one head, from start to end.
void attend(const uint16_t* q, const float* k, const float* v, uint16_t* out,
            int first, int rows, int kv_length, int d, bool causal) {
    constexpr int ROWS = TILE * TILES;
    alignas(64) float queries[ROWS * MAX_D], sums[ROWS * MAX_D], scores[ROWS * KEYS];
    float best[ROWS], total[ROWS];
    std::memset(sums, 0, sizeof(float) * rows * d);
    std::fill(best, best + rows, -FLT_MAX);
    std::fill(total, total + rows, 0.0f);

    // The scale goes into the queries, so the scores need no extra step.
    const __m256 scale = _mm256_set1_ps(1.0f / std::sqrt((float)d));
    for (int i = 0; i < rows * d; i += 8)
        _mm256_store_ps(queries + i, _mm256_mul_ps(load_half(q + (size_t)first * d + i), scale));

    const auto visible = [&](int row) { return causal ? std::min(first + row + 1, kv_length) : kv_length; };
    const int end = visible(rows - 1);
    for (int block = 0; block < end; block += KEYS) {
        const int width = std::min(KEYS, round_up(kv_length) - block);  // as packed
        const int used = std::min(KEYS, end - block);
        // How many keys of this block a row sees. Can be 0 or less.
        const auto seen = [&](int row) { return std::min(KEYS, visible(row) - block); };

        // Scores. 16 keys stay in L1 while all tiles use them. Tiles that see none of them are skipped.
        for (int t = 0; t < used; t += WIDE)
            for (int row = 0; row < rows; row += TILE) {
                const int n = std::min(TILE, rows - row);
                if (seen(row + n - 1) > t)
                    SCORE[n](queries + row * d, d, k + (size_t)(block + t) * d, d, scores + row * KEYS + t, KEYS);
            }

        for (int row = 0; row < rows; row++) {
            const int keys = seen(row);
            if (keys <= 0) continue;
            float* one = scores + row * KEYS;
            // Keys past the end, or hidden by the mask, get no weight.
            std::fill(one + keys, one + round_up(keys), -INFINITY);
            softmax_row(one, round_up(keys), best[row], total[row], sums + row * d, d);
        }

        // Weights * V. 16 channels of the block stay in L1 while all tiles use them.
        for (int c = 0; c < d; c += WIDE) {
            const float* values = v + (size_t)block * d + (size_t)c * width;
            for (int row = 0; row < rows; row += TILE) {
                const int n = std::min(TILE, rows - row);
                // The keys that every row of the tile sees, together. Under a mask the last few are
                // done row by row, so a hidden value is never touched, not even times 0.
                const int shared = std::max(0, seen(row));
                if (shared > 0) SUM[n](scores + row * KEYS, KEYS, values, shared, sums + row * d + c, d);
                for (int i = row + 1; causal && i < row + n; i++)
                    if (seen(i) > shared)
                        SUM[1](scores + i * KEYS + shared, KEYS, values + (size_t)shared * WIDE,
                               seen(i) - shared, sums + i * d + c, d);
            }
        }
    }

    for (int row = 0; row < rows; row++) {
        const __m256 share = _mm256_set1_ps(1.0f / total[row]);
        for (int c = 0; c < d; c += 8)
            _mm_storeu_si128((__m128i*)(out + (size_t)(first + row) * d + c),
                             _mm256_cvtps_ph(_mm256_mul_ps(_mm256_load_ps(sums + row * d + c), share),
                                             _MM_FROUND_TO_NEAREST_INT));
    }
}

// Memory for the packed K and V. It is kept between calls, because fresh pages are slow to get.
struct Memory {
    float* data = nullptr;
    size_t size = 0;
    ~Memory() { std::free(data); }
    float* get(size_t bytes) {
        constexpr size_t PAGE = 2 << 20;
        bytes = (bytes + PAGE - 1) / PAGE * PAGE;
        if (bytes > size) {
            std::free(data);
            data = (float*)std::aligned_alloc(PAGE, bytes);
            size = data ? bytes : 0;
            if (data) madvise(data, bytes, MADV_HUGEPAGE);  // fewer address lookups
        }
        return data;
    }
};

// Gets the memory pages of an output in one request. A fresh output has none yet, and getting them
// one by one, from all threads at once, is slow. It changes no data, and may fail without harm.
void get_pages(uint16_t* start, size_t count) {
    constexpr uintptr_t PAGE = 4096;
    constexpr int POPULATE_WRITE = 23;  // MADV_POPULATE_WRITE, missing in older headers
    const uintptr_t from = (uintptr_t)start / PAGE * PAGE;
    madvise((void*)from, (uintptr_t)(start + count) - from, POPULATE_WRITE);
}

}  // namespace

extern "C" int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                         int heads, int q_length, int kv_length, int d, int causal, int threads) {
    if (d <= 0 || d > MAX_D || d % WIDE || kv_length <= 0) return 1;
    if (heads <= 0 || q_length <= 0) return 0;

    const size_t packed = (size_t)round_up(kv_length) * d;  // floats in K of one head, same for V
    const int together = (int)std::min<size_t>(heads, std::max<size_t>(1, PACKED_BYTES / (packed * 2 * sizeof(float))));
    thread_local Memory memory;
    float* const buffer = memory.get(packed * 2 * sizeof(float) * together);
    if (!buffer) return 2;
    const int tiles = (q_length + TILE - 1) / TILE;  // per head

    constexpr int PACK = 4 * WIDE;                      // keys a thread packs at a time
    const int parts = (kv_length + PACK - 1) / PACK;    // per head

    for (int from = 0; from < heads; from += together) {
        const int count = std::min(together, heads - from);
        const int64_t all = (int64_t)count * tiles, all_parts = (int64_t)count * parts;
        std::atomic<int> next_output{0};
        std::atomic<int64_t> next_part{0}, next{0};
        std::vector<std::atomic<int>> ready(count);  // parts packed, per head
        for (auto& one : ready) one.store(0);

        // There is no barrier between packing and attention: threads wake up at different times, and
        // at a barrier all of them would wait for the last one. A head only waits for its own parts.
#pragma omp parallel num_threads(threads)
        {
            for (int h; (h = next_output.fetch_add(1)) < count;)
                get_pages(out + (size_t)(from + h) * q_length * d, (size_t)q_length * d);

            for (int64_t part; (part = next_part.fetch_add(1)) < all_parts;) {
                const int h = (int)(part / parts), begin = (int)(part % parts) * PACK;
                const size_t start = (size_t)(from + h) * kv_length * d;
                float* to = buffer + packed * 2 * h;
                for (int first = begin; first < std::min(begin + PACK, kv_length); first += WIDE)
                    pack(k + start, v + start, to, to + packed, first, kv_length, d);
                ready[h].fetch_add(1, std::memory_order_release);
            }

            // Fast and slow cores share the work: each takes the next tiles when it is free.
            // Groups get smaller near the end, so that all cores finish together.
            for (int64_t at = next.load(); at < all;) {
                const int tile = (int)(at % tiles);
                int take = (int)std::clamp<int64_t>((all - at) / (2 * (int64_t)threads), 1, TILES);
                take = std::min(take, tiles - tile);
                if (!next.compare_exchange_weak(at, at + take)) continue;
                const int h = (int)(at / tiles), first = tile * TILE;
                for (int spins = 0; ready[h].load(std::memory_order_acquire) < parts; spins++)
                    if (spins < 1000) _mm_pause(); else sched_yield();
                const float* packed_k = buffer + packed * 2 * h;
                const size_t start = (size_t)(from + h) * q_length * d;
                attend(q + start, packed_k, packed_k + packed, out + start, first,
                       std::min(take * TILE, q_length - first), kv_length, d, causal != 0);
                at = next.load();
            }
        }
    }
    return 0;
}
