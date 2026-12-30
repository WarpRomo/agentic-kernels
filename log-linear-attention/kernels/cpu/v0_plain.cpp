// v0: Log-Linear Attention on a CPU, written the obvious way. One thread takes one token at a time
// and walks over the whole past:
//   out[t] += weight[t][level(t, s)] * fade(t, s) * (q[t] . k[s]) * v[s]
// It never builds the tables that make this method cheap. Nothing here is tuned. It is where the
// agents start.
//
// q, k, v and out are FP16 [heads, tokens, 64], decay is [heads, tokens], weight is [heads, tokens,
// levels]. All sums are 32-bit. The workspace isn't used.
#include <immintrin.h>

#include <cmath>
#include <cstddef>
#include <cstdint>

static constexpr int D = 64;

static float to_float(uint16_t x) { return _cvtsh_ss(x); }
static uint16_t to_half(float x) { return _cvtss_sh(x, _MM_FROUND_TO_NEAREST_INT); }
static int level(int t, int s) { return t == s ? 0 : 32 - __builtin_clz(t ^ s); }

extern "C" int log_linear_attention(const uint16_t* q, const uint16_t* k, const uint16_t* v,
                                    const float* decay, const float* weight, uint16_t* out,
                                    void* workspace, int heads, int tokens, int levels, int threads) {
#pragma omp parallel for collapse(2) schedule(static) num_threads(threads)
    for (int head = 0; head < heads; head++)
        for (int t = 0; t < tokens; t++) {
            const size_t start = (size_t)head * tokens;
            const uint16_t* one_q = q + (start + t) * D;
            float sum[D] = {}, fade = 0;
            for (int s = t; s >= 0; s--) {
                float score = 0;
                for (int c = 0; c < D; c++) score += to_float(one_q[c]) * to_float(k[(start + s) * D + c]);
                score *= weight[(start + t) * levels + level(t, s)] * std::exp(fade);
                for (int c = 0; c < D; c++) sum[c] += score * to_float(v[(start + s) * D + c]);
                fade += decay[start + s];
            }
            for (int c = 0; c < D; c++) out[(start + t) * D + c] = to_half(sum[c]);
        }
    return 0;
}
