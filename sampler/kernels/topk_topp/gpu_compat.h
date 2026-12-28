// The kernels here are written in HIP, AMD's GPU language. HIP and CUDA are close enough
// that these few names let nvcc compile the same file, so correctness can be checked on
// an NVIDIA laptop before paying for an MI300X.
#pragma once
#include <cstdint>

#if defined(__CUDACC__) && !defined(__HIP__)
#include <cuda_runtime.h>
#define hipStream_t cudaStream_t
#define hipGetLastError cudaGetLastError
#else
#include <hip/hip_runtime.h>
#endif
