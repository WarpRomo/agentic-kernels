// v1: Flash Attention as the papers describe it.
//
// A block of threads owns a few rows of Q. It walks over K and V one tile at a time:
//   scores = Q K^T, then a softmax that is correct so far, then out += softmax * V.
// The softmax needs each row's maximum, which can grow with every tile. When it does,
// everything summed so far is scaled down to match.
#include "common.h"

#ifndef TUNE_MT
#define TUNE_MT 1
#endif
#ifndef TUNE_WARPS
#define TUNE_WARPS 4
#endif
#ifndef TUNE_N
#define TUNE_N (4096 / D)
#endif

template <typename T, int D, bool CAUSAL>
struct Kernel {
    static constexpr int MT = TUNE_MT, WARPS = TUNE_WARPS, N = TUNE_N;  // N = rows of K and V per tile
    static constexpr int THREADS = WARPS * 32, ROWS = WARPS * MT * 16;
    static constexpr int TILE = N * D * 2, SHARED = 4 * TILE;  // K and V, two of each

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

            float s[MT][N / 8][4] = {};
            for (int n = 0; n < N / 16; n++)
                for (int i = 0; i < D / 16; i++) {
                    uint32_t b[4];
                    ldmatrix(b, tile_address<D>(now, n * 16 + (thread >> 4) * 8 + (thread & 7),
                                                i * 2 + ((thread >> 3) & 1)));
                    for (int m = 0; m < MT; m++) {
                        T::mma(s[m][2 * n], q[m][i], b[0], b[1]);
                        T::mma(s[m][2 * n + 1], q[m][i], b[2], b[3]);
                    }
                }

            uint32_t p[MT][N / 16][4];
            for (int m = 0; m < MT; m++)
                for (int h = 0; h < 2; h++) {
                    const int row = first + m * 16 + g + h * 8;
                    const int limit = CAUSAL ? min(row + 1, a.kv_length) : a.kv_length;
                    float best = -INFINITY;
                    for (int n = 0; n < N / 8; n++)
                        for (int c = 0; c < 2; c++) {
                            float& x = s[m][n][2 * h + c];
                            x = t * N + n * 8 + j * 2 + c < limit ? x * a.scale : -INFINITY;
                            best = fmaxf(best, x);
                        }
                    best = fmaxf(top[m][h], quad_max(best));
                    float sum = 0;
                    for (int n = 0; n < N / 8; n++) {
                        float x = exp2_fast(s[m][n][2 * h] - best);
                        float y = exp2_fast(s[m][n][2 * h + 1] - best);
                        sum += x + y;
                        p[m][n / 2][(n & 1) * 2 + h] = T::pack(x, y);
                    }
                    const float shrink = exp2_fast(top[m][h] - best);
                    top[m][h] = best;
                    total[m][h] = total[m][h] * shrink + quad_sum(sum);
                    for (int n = 0; n < D / 8; n++) {
                        o[m][n][2 * h] *= shrink;
                        o[m][n][2 * h + 1] *= shrink;
                    }
                }

            for (int i = 0; i < N / 16; i++)
                for (int n = 0; n < D / 16; n++) {
                    uint32_t b[4];
                    ldmatrix_transposed(
                        b, tile_address<D>(now + TILE,
                                           i * 16 + ((thread >> 3) & 1) * 8 + (thread & 7),
                                           n * 2 + (thread >> 4)));
                    for (int m = 0; m < MT; m++) {
                        T::mma(o[m][2 * n], p[m][i], b[0], b[1]);
                        T::mma(o[m][2 * n + 1], p[m][i], b[2], b[3]);
                    }
                }
            __syncthreads();
        }
        store<T, D, MT>(a.out + head * a.q_length * D * 2, o, total, first, a.q_length);
    }
};

DEFINE_ATTENTION(Kernel)
