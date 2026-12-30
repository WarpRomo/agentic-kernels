// v0: Log-Linear Attention in CUDA, written the obvious way. One lane takes one token and walks
// over the whole past:
//   out[t] += weight[t][level(t, s)] * fade(t, s) * (q[t] . k[s]) * v[s]
// It never builds the tables that make this method cheap. Nothing here is tuned. It is where the
// agents start.
//
// q, k, v and out are FP16 [heads, tokens, 64], decay is [heads, tokens], weight is [heads, tokens,
// levels]. All sums are 32-bit. The workspace isn't used.
#include <cuda_fp16.h>
#include <cuda_runtime.h>

static constexpr int D = 64;

__device__ int level(int t, int s) { return t == s ? 0 : 32 - __clz(t ^ s); }

__global__ void plain(const half* q, const half* k, const half* v, const float* decay,
                      const float* weight, half* out, int heads, int tokens, int levels) {
    const size_t id = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= (size_t)heads * tokens) return;
    const int t = id % tokens;
    const size_t start = id - t;
    float mine[D], sum[D] = {}, fade = 0;
    for (int c = 0; c < D; c++) mine[c] = __half2float(q[id * D + c]);
    for (int s = t; s >= 0; s--) {
        float score = 0;
        for (int c = 0; c < D; c++) score += mine[c] * __half2float(k[(start + s) * D + c]);
        score *= weight[id * levels + level(t, s)] * expf(fade);
        for (int c = 0; c < D; c++) sum[c] += score * __half2float(v[(start + s) * D + c]);
        fade += decay[start + s];
    }
    for (int c = 0; c < D; c++) out[id * D + c] = __float2half(sum[c]);
}

extern "C" int log_linear_attention(const void* q, const void* k, const void* v, const void* decay,
                                    const void* weight, void* out, void* workspace, int heads,
                                    int tokens, int levels, void* stream) {
    const size_t blocks = ((size_t)heads * tokens + 255) / 256;
    plain<<<blocks, 256, 0, (cudaStream_t)stream>>>(
        (const half*)q, (const half*)k, (const half*)v, (const float*)decay, (const float*)weight,
        (half*)out, heads, tokens, levels);
    return cudaGetLastError();
}
