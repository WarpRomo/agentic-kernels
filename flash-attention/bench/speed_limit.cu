// Matrix multiplies on registers only: no memory, no softmax. Nothing can go faster.
#include "../kernels/nvidia/tensor_core.h"

__global__ void run(float* out, int repeats) {
    float c[4][4] = {};
    uint32_t a[4] = {threadIdx.x, 1, 2, 3}, b[2] = {threadIdx.x, 5};
    for (int i = 0; i < repeats * 8; i++)
        for (int t = 0; t < 4; t++) BF16::mma(c[t], a, b[0], b[1]);
    float sum = 0;
    for (int t = 0; t < 16; t++) sum += c[t / 4][t % 4];
    if (sum == 12345.0f) *out = sum;  // keeps the compiler from deleting the loop
}
extern "C" int speed_limit(float* out, int repeats, int blocks, cudaStream_t stream) {
    run<<<blocks, 256, 0, stream>>>(out, repeats);
    return cudaGetLastError();
}
