// v0 is written in HIP, AMD's GPU language. HIP and CUDA are close enough that these few
// names let one file run on both AMD and NVIDIA GPUs.
#pragma once
#include <cstdint>

#if defined(__CUDACC__) && !defined(__HIP__)
#include <cuda_runtime.h>
#define hipStream_t cudaStream_t
#define hipGetLastError cudaGetLastError
#else
#include <hip/hip_runtime.h>
#endif
