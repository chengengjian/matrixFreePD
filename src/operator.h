#pragma once
#include <cuda_runtime.h>

// Raw full-DOF matrix-vector product y = A * x over ALL dofs (2*nVerts).
// TFA: writes y (SpMV). FAMF/PAMF: atomicAdd into y (y must be pre-zeroed).
class RawOperator {
public:
  virtual ~RawOperator() = default;
  virtual void MultFull(const float* x_full, float* y_full, cudaStream_t stream) = 0;
  virtual size_t peak_device_bytes() const { return 0; }
};
