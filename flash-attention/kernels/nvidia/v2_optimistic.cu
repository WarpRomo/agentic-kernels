// v2: guess the maximum instead of tracking it.
//
// The usual kernel finds each row's maximum in every tile and rescales the running output.
// But the softmax doesn't need the exact maximum. It only needs a reference value close
// enough that exp() doesn't overflow, because the reference cancels out in out / total.
// So: take the maximum of the first 16 columns as the reference and keep it. If a later
// score is so large that the sum passes LIMIT, fix the reference then, and only then.
//
// Without a maximum to wait for, scores can be used 16 columns at a time. That needs far
// fewer registers, so each warp can own more rows and reuse each load of K and V.
#include "common.h"

#ifndef TUNE_MT
#define TUNE_MT (D == 64 ? 2 : 1)
#endif
#ifndef TUNE_WARPS
#define TUNE_WARPS 4
#endif
#ifndef TUNE_N
#define TUNE_N (4096 / D)
#endif

template <typename T, int D, bool CAUSAL>
struct Kernel {
    static constexpr int MT = TUNE_MT, WARPS = TUNE_WARPS, N = TUNE_N;
    static constexpr int THREADS = WARPS * 32, ROWS = WARPS * MT * 16;
    static constexpr int TILE = N * D * 2, SHARED = 4 * TILE;
    static constexpr float LIMIT = 1024;  // far below the largest FP16 value, 65504

    static __device__ void run(const Args& a) {
        extern __shared__ __align__(16) char memory[];
        const uint32_t base = shared_address(memory);
        const int thread = threadIdx.x & 31, g = thread >> 2, j = thread & 3;
        const size_t head = blockIdx.y;
        const int first = blockIdx.x * ROWS + (threadIdx.x >> 5) * MT * 16;
        const char* k = a.k + head * a.kv_length * D * 2;
        const char* v = a.v + head * a.kv_length * D * 2;

        uint32_t q[MT][D / 16][4];
        load_q<D, MT>(q, a.q + head * a.q_length * D * 2, first, a.q_length);
        float o[MT][D / 8][4] = {}, total[MT][2] = {}, top[MT][2];
        for (int m = 0; m < MT; m++) top[m][0] = top[m][1] = -INFINITY;

        int end = a.kv_length;
        if (CAUSAL) end = min(end, (int)(blockIdx.x + 1) * ROWS);
        const int tiles = (end + N - 1) / N;
        copy_tile<D, N>(base, k, 0, a.kv_length);
        copy_tile<D, N>(base + TILE, v, 0, a.kv_length);
        copy_commit();

        for (int t = 0; t < tiles; t++) {
            const uint32_t now = base + (t & 1) * 2 * TILE, next = base + (~t & 1) * 2 * TILE;
            if (t + 1 < tiles) {
                copy_tile<D, N>(next, k, (t + 1) * N, a.kv_length);
                copy_tile<D, N>(next + TILE, v, (t + 1) * N, a.kv_length);
            }
            copy_commit();
            copy_wait<1>();
            __syncthreads();
            const bool all_visible =
                (t + 1) * N <= (CAUSAL ? min(first + 1, a.kv_length) : a.kv_length);

            for (int n = 0; n < N / 16; n++) {
                float s[MT][2][4] = {};
                for (int i = 0; i < D / 16; i++) {
                    uint32_t b[4];
                    ldmatrix(b, tile_address<D>(now, n * 16 + (thread >> 4) * 8 + (thread & 7),
                                                i * 2 + ((thread >> 3) & 1)));
                    for (int m = 0; m < MT; m++) {
                        T::mma(s[m][0], q[m][i], b[0], b[1]);
                        T::mma(s[m][1], q[m][i], b[2], b[3]);
                    }
                }

                auto visible = [&](int m, int h, int c, int side) {
                    const int row = first + m * 16 + g + h * 8;
                    const int limit = CAUSAL ? min(row + 1, a.kv_length) : a.kv_length;
                    return all_visible || t * N + n * 16 + c * 8 + j * 2 + side < limit;
                };
                uint32_t p[MT][4];
                float sum[MT][2];
                auto softmax = [&]() {
                    bool fits = true;
                    for (int m = 0; m < MT; m++)
                        for (int h = 0; h < 2; h++) {
                            sum[m][h] = 0;
                            for (int c = 0; c < 2; c++) {
                                float x = exp2_fast(s[m][c][2 * h] * a.scale - top[m][h]);
                                float y = exp2_fast(s[m][c][2 * h + 1] * a.scale - top[m][h]);
                                if (!visible(m, h, c, 0)) x = 0;
                                if (!visible(m, h, c, 1)) y = 0;
                                // Add up the rounded values: their rounding errors then
                                // cancel in out / total. That matters here because the
                                // largest weight is no longer exactly 1.
                                sum[m][h] += T::sum(p[m][c * 2 + h] = T::pack(x, y));
                            }
                            fits &= !(sum[m][h] > LIMIT);
                        }
                    return fits;
                };
                if (__any_sync(~0u, !softmax())) {  // rare: move the reference up and redo
                    for (int m = 0; m < MT; m++)
                        for (int h = 0; h < 2; h++) {
                            float best = top[m][h];
                            for (int c = 0; c < 4; c++)
                                if (visible(m, h, c >> 1, c & 1))
                                    best = fmaxf(best, s[m][c >> 1][2 * h + (c & 1)] * a.scale);
                            best = quad_max(best);
                            const float shrink = exp2_fast(top[m][h] - best);
                            top[m][h] = best;
                            total[m][h] *= shrink;
                            for (int i = 0; i < D / 8; i++) {
                                o[m][i][2 * h] *= shrink;
                                o[m][i][2 * h + 1] *= shrink;
                            }
                        }
                    softmax();
                }
                for (int m = 0; m < MT; m++)
                    for (int h = 0; h < 2; h++) total[m][h] += sum[m][h];

                for (int i = 0; i < D / 16; i++) {
                    uint32_t b[4];
                    ldmatrix_transposed(
                        b, tile_address<D>(now + TILE,
                                           n * 16 + ((thread >> 3) & 1) * 8 + (thread & 7),
                                           i * 2 + (thread >> 4)));
                    for (int m = 0; m < MT; m++) {
                        T::mma(o[m][2 * i], p[m], b[0], b[1]);
                        T::mma(o[m][2 * i + 1], p[m], b[2], b[3]);
                    }
                }
            }
            __syncthreads();
        }
        for (int m = 0; m < MT; m++)
            for (int h = 0; h < 2; h++) total[m][h] = quad_sum(total[m][h]);
        store<T, D, MT>(a.out + head * a.q_length * D * 2, o, total, first, a.q_length);
    }
};

DEFINE_ATTENTION(Kernel)
