// v4: v3, with the next multiply started before the current softmax.
//
// A GPU thread issues instructions in order but doesn't wait for a result until something
// needs it. In v3 each warp computed 16 columns of scores, then sat idle while its softmax
// finished, then multiplied by V. Here each step does, in this order:
//   start the scores for step t + 1    (keeps the matrix units busy ...)
//   softmax of the scores from step t  (... while this runs)
//   out += weights * V for step t
// So step t needs K for t + 1 but V for t. K and V therefore sit in separate rings, and V's
// ring is one tile longer.
#include "common.h"

#ifndef TUNE_MT
#define TUNE_MT (D == 64 ? 2 : 1)
#endif
#ifndef TUNE_WARPS
#define TUNE_WARPS 4
#endif
#ifndef TUNE_AHEAD
#define TUNE_AHEAD 3
#endif

template <typename T, int D, bool CAUSAL>
struct Kernel {
    static constexpr int MT = TUNE_MT, WARPS = TUNE_WARPS, AHEAD = TUNE_AHEAD, N = 16;
    static constexpr int THREADS = WARPS * 32, ROWS = WARPS * MT * 16;
    static constexpr int TILE = N * D * 2, SHARED = (2 * AHEAD + 1) * TILE;
    static constexpr float LIMIT = 1024;  // far below the largest FP16 value, 65504

    static __device__ void run(const Args& a) {
        extern __shared__ __align__(16) char memory[];
        const uint32_t base = shared_address(memory);
        const int thread = threadIdx.x & 31, g = thread >> 2, j = thread & 3;
        const size_t head = blockIdx.y;
        const int first = blockIdx.x * ROWS + (threadIdx.x >> 5) * MT * 16;
        const char* k = a.k + head * a.kv_length * D * 2;
        const char* v = a.v + head * a.kv_length * D * 2;
        int end = a.kv_length;
        if (CAUSAL) end = min(end, (int)(blockIdx.x + 1) * ROWS);
        const int tiles = (end + N - 1) / N;

        auto k_slot = [&](int t) { return base + t % AHEAD * TILE; };
        auto v_slot = [&](int t) { return base + (AHEAD + t % (AHEAD + 1)) * TILE; };
        auto fetch = [&](int t) {
            if (t < tiles) {
                copy_tile<D, N>(k_slot(t), k, t * N, a.kv_length);
                copy_tile<D, N>(v_slot(t), v, t * N, a.kv_length);
            }
            copy_commit();
        };
        for (int t = 0; t < AHEAD; t++) fetch(t);

        uint32_t q[MT][D / 16][4];
        load_q<D, MT>(q, a.q + head * a.q_length * D * 2, first, a.q_length);
        float o[MT][D / 8][4] = {}, total[MT][2] = {}, top[MT][2];
        for (int m = 0; m < MT; m++) top[m][0] = top[m][1] = -INFINITY;

        float next[MT][2][4];
        auto start_scores = [&](int t) {
            for (int m = 0; m < MT; m++)
                for (int c = 0; c < 2; c++)
                    for (int r = 0; r < 4; r++) next[m][c][r] = 0;
            for (int i = 0; i < D / 16; i++) {
                uint32_t b[4];
                ldmatrix(b, tile_address<D>(k_slot(t), (thread >> 4) * 8 + (thread & 7),
                                            i * 2 + ((thread >> 3) & 1)));
                for (int m = 0; m < MT; m++) {
                    T::mma(next[m][0], q[m][i], b[0], b[1]);
                    T::mma(next[m][1], q[m][i], b[2], b[3]);
                }
            }
        };
        copy_wait<AHEAD - 1>();
        __syncthreads();
        start_scores(0);

        for (int t = 0; t < tiles; t++) {
            copy_wait<AHEAD - 2>();  // K for t + 1 and V for t are here
            __syncthreads();         // ... for everyone, and K for t and V for t - 1 are done
            fetch(t + AHEAD);
            float s[MT][2][4];
            for (int m = 0; m < MT; m++)
                for (int c = 0; c < 2; c++)
                    for (int r = 0; r < 4; r++) s[m][c][r] = next[m][c][r];
            if (t + 1 < tiles) start_scores(t + 1);

            const bool all_visible =
                (t + 1) * N <= (CAUSAL ? min(first + 1, a.kv_length) : a.kv_length);
            auto visible = [&](int m, int h, int c, int side) {
                const int row = first + m * 16 + g + h * 8;
                const int limit = CAUSAL ? min(row + 1, a.kv_length) : a.kv_length;
                return all_visible || t * N + c * 8 + j * 2 + side < limit;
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
                    b, tile_address<D>(v_slot(t), ((thread >> 3) & 1) * 8 + (thread & 7),
                                       i * 2 + (thread >> 4)));
                for (int m = 0; m < MT; m++) {
                    T::mma(o[m][2 * i], p[m], b[0], b[1]);
                    T::mma(o[m][2 * i + 1], p[m], b[2], b[3]);
                }
            }
        }
        for (int m = 0; m < MT; m++)
            for (int h = 0; h < 2; h++) total[m][h] = quad_sum(total[m][h]);
        store<T, D, MT>(a.out + head * a.q_length * D * 2, o, total, first, a.q_length);
    }
};

DEFINE_ATTENTION(Kernel)
