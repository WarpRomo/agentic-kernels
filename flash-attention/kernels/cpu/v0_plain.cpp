// v0: attention on a CPU, written the obvious way. One thread takes one row of Q at a time:
//   scores = q K^T, then a softmax over the whole row, then out = weights * V.
// Nothing here is tuned. It is where the agents start.
//
// Inputs and outputs are FP16 [heads, length, D]. All sums are 32-bit.
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

static float to_float(uint16_t x) { return _cvtsh_ss(x); }
static uint16_t to_half(float x) { return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT); }

extern "C" int attention(const uint16_t* q, const uint16_t* k, const uint16_t* v, uint16_t* out,
                         int heads, int q_length, int kv_length, int d, int causal, int threads) {
    const float scale = 1.0f / std::sqrt((float)d);
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for (int head = 0; head < heads; head++)
        for (int row = 0; row < q_length; row++) {
            const uint16_t* one_q = q + ((size_t)head * q_length + row) * d;
            const uint16_t* one_k = k + (size_t)head * kv_length * d;
            const uint16_t* one_v = v + (size_t)head * kv_length * d;
            const int visible = causal ? std::min(row + 1, kv_length) : kv_length;

            std::vector<float> weights(visible), sum(d, 0.0f);
            float best = -INFINITY, total = 0;
            for (int t = 0; t < visible; t++) {
                float score = 0;
                for (int c = 0; c < d; c++) score += to_float(one_q[c]) * to_float(one_k[(size_t)t * d + c]);
                weights[t] = score * scale;
                best = std::max(best, weights[t]);
            }
            for (int t = 0; t < visible; t++) {
                weights[t] = std::exp(weights[t] - best);
                total += weights[t];
            }
            for (int t = 0; t < visible; t++)
                for (int c = 0; c < d; c++) sum[c] += weights[t] * to_float(one_v[(size_t)t * d + c]);
            for (int c = 0; c < d; c++)
                out[((size_t)head * q_length + row) * d + c] = to_half(sum[c] / total);
        }
    return 0;
}
