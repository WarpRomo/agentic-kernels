// What every version shares: moving tiles around, and the function Python calls.
#pragma once
#include "tensor_core.h"

struct Args {
    const char *q, *k, *v;  // [heads, length, D], 16-bit values, heads = batch * heads
    char* out;
    int q_length, kv_length;
    float scale;  // log2(e) / sqrt(D), because the kernels use exp2 instead of exp
};

// Shared-memory address of 16-byte piece `piece` of row `row`. XOR-ing the piece with the
// row spreads 8 neighbouring rows over different memory banks, so they load at once.
template <int D>
__device__ __forceinline__ uint32_t tile_address(uint32_t base, int row, int piece) {
    return base + row * D * 2 + ((piece ^ (row & 7)) << 4);
}

// Start copying ROWS rows of K or V. Rows past the end become zeros.
template <int D, int ROWS>
__device__ __forceinline__ void copy_tile(uint32_t to, const char* from, int first, int length) {
    constexpr int PIECES = D / 8;
    for (int i = threadIdx.x; i < ROWS * PIECES; i += blockDim.x) {
        int row = i / PIECES, piece = i % PIECES;
        bool inside = first + row < length;
        const char* source = from + (inside ? (size_t)(first + row) * D * 2 + piece * 16 : 0);
        copy_async(tile_address<D>(to, row, piece), source, inside ? 16 : 0);
    }
}

// This warp's share of Q (MT groups of 16 rows), straight from GPU memory into registers.
template <int D, int MT>
__device__ __forceinline__ void load_q(uint32_t (&q)[MT][D / 16][4], const char* from, int first,
                                       int length) {
    const int g = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    for (int m = 0; m < MT; m++)
        for (int k = 0; k < D / 16; k++)
            for (int r = 0; r < 4; r++) {
                int row = first + m * 16 + g + (r & 1) * 8;
                int column = k * 16 + j * 2 + (r >> 1) * 8;
                q[m][k][r] = row < length ? *reinterpret_cast<const uint32_t*>(
                                                from + (size_t)row * D * 2 + column * 2)
                                          : 0;
            }
}

// out = o / total, rounded to 16 bits.
template <typename T, int D, int MT>
__device__ __forceinline__ void store(char* to, float (&o)[MT][D / 8][4], float (&total)[MT][2],
                                      int first, int length) {
    const int g = (threadIdx.x & 31) >> 2, j = threadIdx.x & 3;
    for (int m = 0; m < MT; m++)
        for (int h = 0; h < 2; h++) {
            int row = first + m * 16 + g + h * 8;
            float inverse = 1.0f / total[m][h];
            if (row >= length) continue;
            for (int n = 0; n < D / 8; n++)
                *reinterpret_cast<uint32_t*>(to + (size_t)row * D * 2 + (n * 8 + j * 2) * 2) =
                    T::pack(o[m][n][2 * h] * inverse, o[m][n][2 * h + 1] * inverse);
        }
}

// Each version defines: template <typename T, int D, bool CAUSAL> struct Kernel with
// THREADS, ROWS (of Q per block), SHARED (bytes) and static void run(const Args&).
template <typename K>
__global__ void entry(Args args) {
    K::run(args);
}

template <typename K>
int launch(const Args& args, int heads, cudaStream_t stream) {
    dim3 grid((args.q_length + K::ROWS - 1) / K::ROWS, heads);
    cudaFuncSetAttribute(entry<K>, cudaFuncAttributeMaxDynamicSharedMemorySize, K::SHARED);
    entry<K><<<grid, K::THREADS, K::SHARED, stream>>>(args);
    return cudaGetLastError();
}

#define DEFINE_ATTENTION(Kernel)                                                              \
    extern "C" int attention(const void* q, const void* k, const void* v, void* out,          \
                             int heads, int q_length, int kv_length, int d, int bf16,         \
                             int causal, cudaStream_t stream) {                               \
        Args a{(const char*)q, (const char*)k, (const char*)v, (char*)out,                    \
               q_length,       kv_length,      1.4426950408889634f / sqrtf((float)d)};        \
        switch ((d == 128) * 4 + (bf16 != 0) * 2 + (causal != 0)) {                           \
            case 0: return launch<Kernel<FP16, 64, false>>(a, heads, stream);                 \
            case 1: return launch<Kernel<FP16, 64, true>>(a, heads, stream);                  \
            case 2: return launch<Kernel<BF16, 64, false>>(a, heads, stream);                 \
            case 3: return launch<Kernel<BF16, 64, true>>(a, heads, stream);                  \
            case 4: return launch<Kernel<FP16, 128, false>>(a, heads, stream);                \
            case 5: return launch<Kernel<FP16, 128, true>>(a, heads, stream);                 \
            case 6: return launch<Kernel<BF16, 128, false>>(a, heads, stream);                \
            default: return launch<Kernel<BF16, 128, true>>(a, heads, stream);                \
        }                                                                                     \
    }
