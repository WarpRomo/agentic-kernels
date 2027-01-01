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
// Only a few heads are packed at any time, in slots that are used again. So the packed values are still in
// the L3 cache when they are needed, also if there are many heads.
//
// Inputs and outputs are FP16, or BF16 with -DBF16, as [heads, length, D]. All sums are 32-bit, so only
// load_half and store_half know the type. BF16 was added by hand after the agents' run.
#include <immintrin.h>
#include <omp.h>
#include <sys/mman.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <thread>
#include <vector>

#define INLINE inline __attribute__((always_inline))
#define UNROLL _Pragma("GCC unroll 16")

constexpr int M = 6;         // rows of Q per register block: 12 sums, 2 loaded values, 1 broadcast
constexpr int W = 16;        // keys or channels per register block
constexpr int BLOCK = 256;   // keys per block: 16 channels of V for them take 16 KB, half of a small L1
constexpr int ROWS = 96;     // most rows of Q that a thread takes at once
constexpr int TILE = M * W;  // scores of one register block, stored together: [M][W]
constexpr int GROUPS = ROWS / M;
constexpr size_t PACKED = (size_t)12 << 20;  // bytes of packed K and V to aim for, well within the L3 cache
constexpr float NOTHING = -std::numeric_limits<float>::max();  // `top` before any score

// What one thread works on. 128 is the largest D.
struct alignas(64) Scratch {
    float q[ROWS * 128];
    float sums[GROUPS][128 / W][TILE];
    float scores[GROUPS][BLOCK / W][TILE];
    float high[GROUPS][M][8];  // largest scores of each row in this block, one per lane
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

#ifdef BF16
// A BF16 number is the upper half of a 32-bit float.
static INLINE __m256 load_half(const uint16_t* p) {
    const __m256i x = _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p));
    return _mm256_castsi256_ps(_mm256_slli_epi32(x, 16));
}
// Rounds to the nearest, and to the even one if two are equally near. NaN goes its own way, because
// rounding up could turn it into a zero.
static INLINE void store_half(uint16_t* p, __m256 value) {
    const __m256i x = _mm256_castps_si256(value);
    const __m256i odd = _mm256_and_si256(_mm256_srli_epi32(x, 16), _mm256_set1_epi32(1));
    __m256i y = _mm256_add_epi32(x, _mm256_add_epi32(_mm256_set1_epi32(0x7FFF), odd));
    const __m256i nan = _mm256_castps_si256(_mm256_cmp_ps(value, value, _CMP_UNORD_Q));
    y = _mm256_srli_epi32(_mm256_blendv_epi8(y, _mm256_set1_epi32(0x7FC00000), nan), 16);
    _mm_storeu_si128((__m128i*)p, _mm_packus_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1)));
}
#else
static INLINE __m256 load_half(const uint16_t* p) {
    return _mm256_cvtph_ps(_mm_loadu_si128((const __m128i*)p));
}
static INLINE void store_half(uint16_t* p, __m256 value) {
    _mm_storeu_si128((__m128i*)p, _mm256_cvtps_ph(value, _MM_FROUND_TO_NEAREST_INT));
}
#endif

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

// Scores of R rows of Q with 8 * N keys, times `scale`. Also raises `high` to the largest ones.
// max_ps returns its second argument if one is NaN, so NaN is never the largest. It gets a weight of NaN.
template <int R, int N>
static void score_tile(const float* q, const float* k, int d, float scale, float* to, float* high) {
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
    const __m256 factor = _mm256_set1_ps(scale);
    UNROLL for (int m = 0; m < R; m++) {
        __m256 most = _mm256_load_ps(high + m * 8);
        UNROLL for (int n = 0; n < N; n++) {
            const __m256 x = _mm256_mul_ps(s[m][n], factor);
            _mm256_store_ps(to + m * W + n * 8, x);
            most = _mm256_max_ps(x, most);
        }
        _mm256_store_ps(high + m * 8, most);
    }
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
                              float* to, float* high) {
    static constexpr decltype(&score_tile<1, 1>) tiles[2][M] = {
        {score_tile<1, 2>, score_tile<2, 2>, score_tile<3, 2>, score_tile<4, 2>, score_tile<5, 2>,
         score_tile<6, 2>},
        {score_tile<1, 1>, score_tile<2, 1>, score_tile<3, 1>, score_tile<4, 1>, score_tile<5, 1>,
         score_tile<6, 1>}};
    tiles[half][rows - 1](q, k, d, scale, to, high);
}
static INLINE void sum_rows(int rows, const float* weights, const float* v, int from, int to, float* sums) {
    static constexpr decltype(&sum_tile<1>) tiles[M] = {sum_tile<1>, sum_tile<2>, sum_tile<3>,
                                                        sum_tile<4>, sum_tile<5>, sum_tile<6>};
    tiles[rows - 1](weights, v, from, to, sums);
}

// 2^x for x <= 0, within 3e-7 of the result: 2^n from the exponent bits, times a polynomial for the rest.
// Below 2^-115 it stays at 2^-115. That changes an average by less than 2^-90 of the largest value, and
// keeps slow subnormal numbers away. NaN stays NaN: max_ps returns its second argument then.
static INLINE __m256 power_of_two(__m256 x) {
    const __m256 round = _mm256_set1_ps(12582912.0f);  // 1.5 * 2^23: adding it leaves n in the low bits
    x = _mm256_max_ps(_mm256_set1_ps(-115.0f), x);
    const __m256 shifted = _mm256_add_ps(x, round);
    const __m256 f = _mm256_sub_ps(x, _mm256_sub_ps(shifted, round));  // -0.5 to 0.5
    __m256 p = _mm256_set1_ps(1.34003e-3f);
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(9.67589e-3f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(5.550328e-2f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(2.4022109e-1f));
    p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(6.9314721e-1f));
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
// `high` holds the largest of the `scored` scores that were computed.
static void weigh(float* scores, const float* high, int keys, int scored, float& top, float& total, float* sums,
                  int d) {
    __m256 most = _mm256_load_ps(high);
    if (keys < scored) {
        // Some scores aren't for this row: hide them, and look for the largest one again.
        for (int t = keys; t < scored; t++) scores[t / W * TILE + t % W] = -INFINITY;
        most = _mm256_set1_ps(NOTHING);
        for (int t = 0; t < keys; t += 8)
            most = _mm256_max_ps(_mm256_load_ps(scores + t / W * TILE + t % W), most);
    }
    const float block_top = largest(most);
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
    const __m256 highest = _mm256_set1_ps(top);
    for (int t = 0; t < keys; t += W, scores += TILE) {
        const __m256 a = power_of_two(_mm256_sub_ps(_mm256_load_ps(scores), highest));
        const __m256 b = power_of_two(_mm256_sub_ps(_mm256_load_ps(scores + 8), highest));
        _mm256_store_ps(scores, a);
        _mm256_store_ps(scores + 8, b);
        sum = _mm256_add_ps(sum, _mm256_add_ps(a, b));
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
        std::fill_n(&s.high[0][0][0], groups * M * 8, NOTHING);
        // One panel of keys stays in the L1 cache while all rows use it.
        for (int t = 0; t < seen(rows - 1, start); t += W)
            for (int g = 0; g < groups; g++) {
                const int in_group = std::min(M, rows - g * M);
                const int left = seen(g * M + in_group - 1, start) - t;
                if (left > 0)
                    score_rows(in_group, left <= 8, s.q + g * M * d, k + (size_t)(start + t) * d, d, scale,
                               s.scores[g][t / W], s.high[g][0]);
            }
        for (int row = 0; row < rows; row++) {
            const int g = row / M, m = row % M, keys = seen(row, start);
            const int scored = (seen(std::min(g * M + M, rows) - 1, start) + W - 1) / W * W;
            if (keys > 0)
                weigh(s.scores[g][0] + m * W, s.high[g][m], keys, scored, s.top[row], s.total[row], s.sums[g][0] + m * W, d);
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
            store_half(out + (size_t)row * d + c, _mm256_div_ps(x, _mm256_set1_ps(total)));
        }
    }
}

// Packs the keys begin..end of one head.
static void pack(const uint16_t* k, const uint16_t* v, int begin, int end, int padded, int d, float* packed_k,
                 float* packed_v) {
    for (int t = begin; t < end; t += W) pack_keys(k + (size_t)t * d, end - t, d, packed_k + (size_t)t * d);
    for (int c = 0; c < d; c += W) {
        float* to = packed_v + (size_t)c * padded;
        for (int t = begin; t < end; t++) {
            _mm256_store_ps(to + (size_t)t * W, load_half(v + (size_t)t * d + c));
            _mm256_store_ps(to + (size_t)t * W + 8, load_half(v + (size_t)t * d + c + 8));
        }
    }
}

static void wait_for(const std::atomic<int>& done, int goal) {
    for (int i = 0; done.load(std::memory_order_acquire) < goal; i++)
        if (i < 1000) _mm_pause();
        else std::this_thread::yield();
}

struct Step {
    bool is_pack;
    int head, first, count;  // keys to pack, or rows to compute
};

extern "C" int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                         int heads, int q_length, int kv_length, int d, int causal, int threads) {
    static thread_local Memory memory;
    // A parallel region starts when its last thread is ready. On a busy computer that often takes a millisecond,
    // because some other program holds one core. So short runs leave a tenth of the cores free.
    const double products = 2.0 * heads * q_length * kv_length * d / (causal ? 2 : 1);
    if (products < 4e9) threads -= threads / 10;
    threads = std::max(threads, 1);
    const int padded = (kv_length + W - 1) / W * W;
    const size_t packed = (size_t)padded * d;  // floats per head, for K and for V
    const int slots = (int)std::min<size_t>(heads, std::max<size_t>(4, PACKED / (packed * 8 + 1)));
    char* data = (char*)memory.get(threads * sizeof(Scratch) + 2 * slots * packed * sizeof(float));
    if (!data) return 1;
    Scratch* scratch = (Scratch*)data;
    float* packed_all = (float*)(data + threads * sizeof(Scratch));

    // All steps, in the order in which threads take them. A head is packed while threads still work on the
    // heads before it, so they rarely wait. Each step waits only for steps before it in this list: for its
    // head to be packed, or for the last user of its slot.
    std::vector<Step> steps;
    const int ahead = std::max(1, slots / 2);
    const auto add_packing = [&](int head) {
        for (int t = 0; head < heads && t < kv_length; t += 64)
            steps.push_back({true, head, t, std::min(64, kv_length - t)});
    };
    for (int head = 0; head < ahead; head++) add_packing(head);
    int64_t left = (int64_t)heads * q_length;
    for (int head = 0; head < heads; head++) {
        add_packing(head + ahead);
        // Fast and small cores take steps as they get free. The last steps are small, so all finish together.
        for (int first = 0; first < q_length;) {
            const int64_t fair = std::max<int64_t>(left / (2 * threads) / M * M, 2 * M);
            const int rows = (int)std::min<int64_t>({fair, ROWS, q_length - first});
            steps.push_back({false, head, first, rows});
            first += rows;
            left -= rows;
        }
    }
    std::vector<std::atomic<int>> keys_packed(heads), rows_done(heads);
    std::atomic<size_t> next{0};
#pragma omp parallel num_threads(threads)
    for (size_t i; (i = next.fetch_add(1)) < steps.size();) {
        const Step step = steps[i];
        float* packed_k = packed_all + step.head % slots * 2 * packed;
        float* packed_v = packed_k + packed;
        if (step.is_pack) {
            if (step.head >= slots) wait_for(rows_done[step.head - slots], q_length);
            pack(k + (size_t)step.head * kv_length * d, v + (size_t)step.head * kv_length * d, step.first,
                 step.first + step.count, padded, d, packed_k, packed_v);
            keys_packed[step.head].fetch_add(step.count, std::memory_order_release);
        } else {
            wait_for(keys_packed[step.head], kv_length);
            const size_t row = (size_t)step.head * q_length + step.first;
            attend(q + row * d, packed_k, packed_v, out + row * d, step.first, step.count, kv_length, padded, d,
                   causal, scratch[omp_get_thread_num()]);
            rows_done[step.head].fetch_add(step.count, std::memory_order_release);
        }
    }
    return 0;
}
