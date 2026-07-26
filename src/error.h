#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cstdio>
#include <cstdlib>

#define CUDA_CHECK(call)                                                     \
  do {                                                                       \
    cudaError_t _e = (call);                                                 \
    if (_e != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,          \
              cudaGetErrorString(_e));                                       \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#define CUBLAS_CHECK(call)                                                   \
  do {                                                                       \
    cublasStatus_t _s = (call);                                              \
    if (_s != CUBLAS_STATUS_SUCCESS) {                                       \
      fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__,        \
              (int)_s);                                                      \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)

#define CUDA_CHECK_LAST()                                                    \
  do {                                                                       \
    cudaError_t _e = cudaGetLastError();                                     \
    if (_e != cudaSuccess) {                                                 \
      fprintf(stderr, "CUDA kernel error %s:%d: %s\n", __FILE__, __LINE__,   \
              cudaGetErrorString(_e));                                       \
      std::exit(1);                                                          \
    }                                                                        \
  } while (0)
