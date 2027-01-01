// Attention on a CPU with AVX2 and FMA, as two register-blocked matrix products per head.
//
// 1. Pack: K and V become 32-bit floats once, in the order in which the inner loops read them.
//      K: [heads, panels of 16 keys, D, 16]       one pair of registers holds one channel of 16 keys
//      V: [heads, D / 16, keys, 16]               one pair of registers holds 16 channels of one key
// 2. Each thread takes some rows of Q and walks over the keys in blocks of BLOCK. For each block:
//      scores = Q K^T    6 rows x 16 keys at a time, so 12 registers hold scores
//      weights = 2^(score - top), where `top` is the largest score of the row so far
//      sums += weights V    6 rows x 16 channels at a time
//    When `top` rises, the sums so far are scaled down. So K and V are walked once, a block of them stays in
//    the cache, and no weight passes 1.
//
// Inputs and outputs are FP16 [heads, length, D]. All sums are 32-bit.
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

constexpr int M = 6;         // rows of Q per register block: 12 sums, 2 loaded values, 1 broadcast
constexpr int W = 16;        // keys or channels per register block
constexpr int BLOCK = 256;   // keys per block: 16 channels of V for them take 16 KB, half of a small L1
constexpr int ROWS = 96;     // most rows of Q that a thread takes at once
constexpr int TILE = M * W;  // scores of one register block, stored together: [M][W]
constexpr int GROUPS = ROWS / M;
constexpr float NOTHING = -1e30f;  // `top` before any score. Finite scores are above -1e13.

// What one thread works on. 128 is the largest D.
struct alignas(64) Scratch {
    float q[ROWS * 128];
    float sums[GROUPS][128 / W][TILE];
    float scores[GROUPS][BLOCK / W][TILE];
    float top[ROWS], total[ROWS];
};

// Memory that stays between calls, because fresh pages cost more time than a short run has.
struct Memory {
    void* data = nullptr;
    size_t size = 0;
    ~Memory() { std::free(data); }
    void* get(size_t bytes) {
        if (bytes > size) {
            std::free(data);
            const size_t huge = (size_t)2 << 20;
            size = (bytes + huge - 1) / huge * huge;
            data = std::aligned_alloc(huge, size);
            if (!data) size = 0;
            else madvise(data, size, MADV_HUGEPAGE);  // fewer TLB misses. Fine if it's refused
        }
        return data;
    }
};

static INLINE __m256 load_half(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
}

// 16 keys on their side: to[c][i] = channel c of key i. Keys past the end are zeros.
static void pack_keys(const uint16_t* k, int keys, int d, float* to) {
    for (int half = 0; half < W; half += 8)
        for (int c = 0; c < d; c += 8) {
            __m256 x[8], y[8];
            UNROLL for (int i = 0; i < 8; i++)
                x[i] = half + i < keys ? load_half(k + (size_t)(half + i) * d + c) : _mm256_setzero_ps();
            UNROLL for (int i = 0; i < 8; i += 2) {
                y[i] = _mm256_unpacklo_ps(x[i], x[i + 1]);
                y[i + 1] = _mm256_unpackhi_ps(x[i], x[i + 1]);
            }
            UNROLL for (int i = 0; i < 8; i += 4) {
                x[i] = _mm256_shuffle_ps(y[i], y[i + 2], 0x44);
                x[i + 1] = _mm256_shuffle_ps(y[i], y[i + 2], 0xEE);
                x[i + 2] = _mm256_shuffle_ps(y[i + 1], y[i + 3], 0x44);
                x[i + 3] = _mm256_shuffle_ps(y[i + 1], y[i + 3], 0xEE);
            }
            UNROLL for (int i = 0; i < 4; i++) {
                _mm256_store_ps(to + (c + i) * W + half, _mm256_permute2f128_ps(x[i], x[i + 4], 0x20));
                _mm256_store_ps(to + (c + i + 4) * W + half, _mm256_permute2f128_ps(x[i], x[i + 4], 0x31));
            }
        }
}

// Scores of R rows of Q with 8 * N keys, times `scale`.
template <int R, int N>
static void score_tile(const float* q, const float* k, int d, float scale, float* to) {
    __m256 s[R][N];
    UNROLL for (int m = 0; m < R; m++)
        UNROLL for (int n = 0; n < N; n++) s[m][n] = _mm256_setzero_ps();
    for (int c = 0; c < d; c++) {
        __m256 key[N];
        UNROLL for (int n = 0; n < N; n++) key[n] = _mm256_load_ps(k + c * W + n * 8);
        UNROLL for (int m = 0; m < R; m++) {
            const __m256 x = _mm256_broadcast_ss(q + (size_t)m * d + c);
            UNROLL for (int n = 0; n < N; n++) s[m][n] = _mm256_fmadd_ps(x, key[n], s[m][n]);
        }
    }
    UNROLL for (int m = 0; m < R; m++)
        UNROLL for (int n = 0; n < N; n++)
            _mm256_store_ps(to + m * W + n * 8, _mm256_mul_ps(s[m][n], _mm256_set1_ps(scale)));
}

// sums[m][0..15] += weight[m][t] * v[t][0..15] for R rows and the keys from..to of a block
template <int R>
static void sum_tile(const float* weights, const float* v, int from, int to, float* sums) {
    __m256 s[R][2];
    UNROLL for (int m = 0; m < R; m++)
        UNROLL for (int n = 0; n < 2; n++) s[m][n] = _mm256_load_ps(sums + m * W + n * 8);
    for (int t = from; t < to;) {
        const float* w = weights + t / W * TILE + t % W;
        const int stop = std::min(to, (t / W + 1) * W);
        for (; t < stop; t++, w++) {
            const __m256 a = _mm256_load_ps(v + (size_t)t * W), b = _mm256_load_ps(v + (size_t)t * W + 8);
            UNROLL for (int m = 0; m < R; m++) {
                const __m256 x = _mm256_broadcast_ss(w + m * W);
                s[m][0] = _mm256_fmadd_ps(x, a, s[m][0]);
                s[m][1] = _mm256_fmadd_ps(x, b, s[m][1]);
            }
        }
    }
    UNROLL for (int m = 0; m < R; m++)
        UNROLL for (int n = 0; n < 2; n++) _mm256_store_ps(sums + m * W + n * 8, s[m][n]);
}

// The same for a number of rows that is only known now: the last group of a head may be short.
static INLINE void score_rows(int rows, bool half, const float* q, const float* k, int d, float scale,
                              float* to) {
    static constexpr decltype(&score_tile<1, 1>) tiles[2][M] = {
        {score_tile<1, 2>, score_tile<2, 2>, score_tile<3, 2>, score_tile<4, 2>, score_tile<5, 2>,
         score_tile<6, 2>},
        {score_tile<1, 1>, score_tile<2, 1>, score_tile<3, 1>, score_tile<4, 1>, score_tile<5, 1>,
         score_tile<6, 1>}};
    tiles[half][rows - 1](q, k, d, scale, to);
}
static INLINE void sum_rows(int rows, const float* weights, const float* v, int from, int to, float* sums) {
    static constexpr decltype(&sum_tile<1>) tiles[M] = {sum_tile<1>, sum_tile<2>, sum_tile<3>,
                                                        sum_tile<4>, sum_tile<5>, sum_tile<6>};
    tiles[rows - 1](weights, v, from, to, sums);
}

// 2^x for x <= 0, within 3e-7 of the result: 2^n from the exponent bits, times a polynomial for the rest.
// Below 2^-115 it stays at 2^-115. That changes an average by less than 2^-90, which FP16 can't show, and
// keeps slow subnormal numbers away. NaN stays NaN: max_ps returns its second argument then.
static INLINE __m256 power_of_two(__m256 x) {
    const __m256 round = _mm256_set1_ps(12582912.0f);  // 1.5 * 2^23: adding it leaves n in the low bits
    x = _mm256_max_ps(_mm256_set1_ps(-115.0f), x);
    const __m256 shifted = _mm256_add_ps(x, round);
    const __m256 f = _mm256_sub_ps(x, _mm256_sub_ps(shifted, round));  // -0.5 to 0.5
    __m256 p = _mm256_set1_ps(1.33952e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.61844e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.55033e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.402265e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.9314718e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0f));
    const __m256i n = _mm256_slli_epi32(_mm256_castps_si256(shifted), 23);
    return _mm256_castsi256_ps(_mm256_add_epi32(_mm256_castps_si256(p), n));
}

static INLINE float largest(__m256 x) {
    __m128 y = _mm_max_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    y = _mm_max_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_max_ss(y, _mm_movehdup_ps(y)));
}
static INLINE float add_up(__m256 x) {
    __m128 y = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    y = _mm_add_ps(y, _mm_movehl_ps(y, y));
    return _mm_cvtss_f32(_mm_add_ss(y, _mm_movehdup_ps(y)));
}

// Turns the first `keys` scores of one row of a block into weights. `sums` is the same row's first sum.
static void weigh(float* scores, int keys, float& top, float& total, float* sums, int d) {
    // Scores that share a register with the last one, but aren't for this row
    for (int t = keys; t % 8; t++) scores[t / W * TILE + t % W] = -INFINITY;
    __m256 high = _mm256_set1_ps(NOTHING);
    // max_ps returns its second argument if one is NaN, so NaN never becomes the top. It gets a weight of NaN.
    for (int t = 0; t < keys; t += 8) high = _mm256_max_ps(_mm256_load_ps(scores + t / W * TILE + t % W), high);
    const float block_top = largest(high);
    if (block_top > top) {
        const __m256 shrink = power_of_two(_mm256_set1_ps(top - block_top));
        for (int c = 0; c < d; c += 8) {
            float* p = sums + c / W * TILE + c % W;
            _mm256_store_ps(p, _mm256_mul_ps(_mm256_load_ps(p), shrink));
        }
        total *= _mm256_cvtss_f32(shrink);
        top = block_top;
    }
    __m256 sum = _mm256_setzero_ps();
    for (int t = 0; t < keys; t += 8) {
        float* p = scores + t / W * TILE + t % W;
        const __m256 weight = power_of_two(_mm256_sub_ps(_mm256_load_ps(p), _mm256_set1_ps(top)));
        _mm256_store_ps(p, weight);
        sum = _mm256_add_ps(sum, weight);
    }
    total += add_up(sum);
}

// Attention for `rows` rows of Q of one head, from row `first` on. k and v are the packed ones.
static void attend(const uint16_t* q, const float* k, const float* v, uint16_t* out, int first, int rows,
                   int kv_length, int v_stride, int d, bool causal, Scratch& s) {
    const float scale = (float)(1.4426950408889634 / std::sqrt((double)d));  // log2(e) / sqrt(D)
    const int groups = (rows + M - 1) / M;
    for (int i = 0; i < rows * d; i += 8) _mm256_store_ps(s.q + i, load_half(q + i));
    std::fill_n(&s.sums[0][0][0], groups * (128 / W) * TILE, 0.0f);
    std::fill_n(s.top, rows, NOTHING);
    std::fill_n(s.total, rows, 0.0f);

    // Keys from `start` on that a row may see in this block
    const auto seen = [&](int row, int start) {
        const int end = causal ? std::min(first + row + 1, kv_length) : kv_length;
        return std::min(std::max(end - start, 0), BLOCK);
    };
    for (int start = 0; seen(rows - 1, start) > 0; start += BLOCK) {
        // One panel of keys stays in the L1 cache while all rows use it.
        for (int t = 0; t < seen(rows - 1, start); t += W)
            for (int g = 0; g < groups; g++) {
                const int in_group = std::min(M, rows - g * M);
                const int left = seen(g * M + in_group - 1, start) - t;
                if (left > 0)
                    score_rows(in_group, left <= 8, s.q + g * M * d, k + (size_t)(start + t) * d, d, scale,
                               s.scores[g][t / W]);
            }
        for (int row = 0; row < rows; row++) {
            const int g = row / M, m = row % M, keys = seen(row, start);
            if (keys > 0)
                weigh(s.scores[g][0] + m * W, keys, s.top[row], s.total[row], s.sums[g][0] + m * W, d);
        }
        // 16 channels of V for this block stay in the L1 cache while all rows use them.
        for (int c = 0; c < d / W; c++)
            for (int g = 0; g < groups; g++) {
                const int in_group = std::min(M, rows - g * M);
                const float* values = v + (size_t)c * v_stride * W + (size_t)start * W;
                const int shared = seen(g * M, start);
                if (shared > 0) sum_rows(in_group, s.scores[g][0], values, 0, shared, s.sums[g][c]);
                // With a causal mask, later rows see a few more keys. Each row adds only its own: a weight
                // of 0 isn't enough, as 0 times an infinity in V is NaN.
                for (int m = 1; m < in_group; m++) {
                    const int keys = seen(g * M + m, start);
                    if (keys > shared)
                        sum_tile<1>(s.scores[g][0] + m * W, values, shared, keys, s.sums[g][c] + m * W);
                }
            }
    }
    for (int row = 0; row < rows; row++) {
        // No score above minus infinity: there is no average.
        const float total = s.top[row] == NOTHING ? std::numeric_limits<float>::quiet_NaN() : s.total[row];
        for (int c = 0; c < d; c += 8) {
            const __m256 x = _mm256_load_ps(s.sums[row / M][c / W] + row % M * W + c % W);
            _mm_storeu_si128((__m128i*)(out + (size_t)row * d + c),
                             _mm256_cvtps_ph(_mm256_div_ps(x, _mm256_set1_ps(total)), _MM_FROUND_TO_NEAREST_INT));
        }
    }
}

extern "C" int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                         int heads, int q_length, int kv_length, int d, int causal, int threads) {
    static thread_local Memory memory;
    threads = std::max(threads, 1);
    const int padded = (kv_length + W - 1) / W * W;
    const size_t per_head = (size_t)padded * d;
    char* data = (char*)memory.get(threads * sizeof(Scratch) + 2 * heads * per_head * sizeof(float));
    if (!data) return 1;
    Scratch* scratch = (Scratch*)data;
    float* packed_k = (float*)(data + threads * sizeof(Scratch));
    float* packed_v = packed_k + heads * per_head;

    const int PART = 64;  // keys packed per step
    const int64_t parts = (padded + PART - 1) / PART, all_rows = (int64_t)heads * q_length;
    std::atomic<int64_t> next_row{0};
#pragma omp parallel num_threads(threads)
    {
#pragma omp for schedule(dynamic, 1)
        for (int64_t part = 0; part < heads * parts; part++) {
            const size_t head = part / parts;
            const int begin = part % parts * PART, end = std::min(begin + PART, kv_length);
            const uint16_t* one_k = k + head * kv_length * d;
            const uint16_t* one_v = v + head * kv_length * d;
            for (int t = begin; t < end; t += W)
                pack_keys(one_k + (size_t)t * d, end - t, d, packed_k + head * per_head + (size_t)t * d);
            for (int c = 0; c < d; c += W) {
                float* to = packed_v + head * per_head + (size_t)c * padded;
                for (int t = begin; t < end; t++) {
                    _mm256_store_ps(to + (size_t)t * W, load_half(one_v + (size_t)t * d + c));
                    _mm256_store_ps(to + (size_t)t * W + 8, load_half(one_v + (size_t)t * d + c + 8));
                }
            }
        }
        // Fast and small cores take rows as they get free: many at first, few near the end, so that all
        // finish together.
        Scratch& mine = scratch[omp_get_thread_num()];
        for (int64_t row = next_row.load();;) {
            if (row >= all_rows) break;
            const int first = row % q_length;
            const int64_t fair = (all_rows - row) / (2 * threads) / M * M;
            const int rows = std::min<int64_t>(std::min<int64_t>(std::max<int64_t>(fair, 2 * M), ROWS),
                                               q_length - first);
            if (!next_row.compare_exchange_weak(row, row + rows)) continue;
            const size_t head = row / q_length;
            attend(q + row * d, packed_k + head * per_head, packed_v + head * per_head, out + row * d, first,
                   rows, kv_length, padded, d, causal, mine);
            row = next_row.load();
        }
    }
    return 0;
}
