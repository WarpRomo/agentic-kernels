// v3: v2, with less waiting for memory.
//
// Turning parts of v2 off one at a time showed where its time went (see LOG.md): with a head
// size of 128, waiting for K and V cost about 10%. Changes:
//  - The threads meet once per tile instead of twice. That one meeting says both "the next
//    tile has arrived" and "everyone is done with the last one, so overwrite it".
//  - Tiles that need no mask skip the mask checks.
// More stages and wider blocks were tried and didn't help on an RTX 5060.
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
#ifndef TUNE_STAGES
#define TUNE_STAGES 2
#endif

struct Yes { __device__ constexpr operator bool() const { return true; } };
struct No { __device__ constexpr operator bool() const { return false; } };

template <typename T, int D, bool CAUSAL>
struct Kernel {
    static constexpr int MT = TUNE_MT, WARPS = TUNE_WARPS, N = TUNE_N, STAGES = TUNE_STAGES;
    static constexpr int THREADS = WARPS * 32, ROWS = WARPS * MT * 16;
    static constexpr int TILE = N * D * 2, SHARED = 2 * STAGES * TILE;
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
        auto slot = [&](int t) { return base + t % STAGES * 2 * TILE; };
        auto fetch = [&](int t) {
            if (t < tiles) {
                copy_tile<D, N>(slot(t), k, t * N, a.kv_length);
                copy_tile<D, N>(slot(t) + TILE, v, t * N, a.kv_length);
            }
            copy_commit();
        };
        for (int t = 0; t < STAGES - 1; t++) fetch(t);

        for (int t = 0; t < tiles; t++) {
            const uint32_t now = slot(t);
            copy_wait<STAGES - 2>();  // tile t is here
            __syncthreads();          // ... for everyone, and tile t - 1 is no longer in use
            fetch(t + STAGES - 1);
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

                // `everything` is known when compiling, so full tiles skip the mask checks.
                auto visible = [&](int m, int h, int c, int side) {
                    const int row = first + m * 16 + g + h * 8;
                    const int limit = CAUSAL ? min(row + 1, a.kv_length) : a.kv_length;
                    return t * N + n * 16 + c * 8 + j * 2 + side < limit;
                };
                uint32_t p[MT][4];
                float sum[MT][2];
                auto softmax = [&](auto everything) {
                    bool fits = true;
                    for (int m = 0; m < MT; m++)
                        for (int h = 0; h < 2; h++) {
                            sum[m][h] = 0;
                            for (int c = 0; c < 2; c++) {
                                float x = exp2_fast(s[m][c][2 * h] * a.scale - top[m][h]);
                                float y = exp2_fast(s[m][c][2 * h + 1] * a.scale - top[m][h]);
                                if (!everything && !visible(m, h, c, 0)) x = 0;
                                if (!everything && !visible(m, h, c, 1)) y = 0;
                                // Add up the rounded values: their rounding errors then
                                // cancel in out / total. That matters here because the
                                // largest weight is no longer exactly 1.
                                sum[m][h] += T::sum(p[m][c * 2 + h] = T::pack(x, y));
                            }
                            fits &= !(sum[m][h] > LIMIT);
                        }
                    return fits;
                };
                const bool fits = all_visible ? softmax(Yes{}) : softmax(No{});
                if (__any_sync(~0u, !fits)) {  // rare: move the reference up and redo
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
                    softmax(No{});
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
        }
        for (int m = 0; m < MT; m++)
            for (int h = 0; h < 2; h++) total[m][h] = quad_sum(total[m][h]);
        store<T, D, MT>(a.out + head * a.q_length * D * 2, o, total, first, a.q_length);
    }
};

DEFINE_ATTENTION(Kernel)
