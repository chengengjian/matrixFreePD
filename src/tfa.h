#pragma once
#include <cuda_runtime.h>
#include <vector>
#include "operator.h"
#include "pairs.h"
#include "model.h"

// TFA (Traditional Fully Assembly): assemble the full global sparse stiffness
// matrix A (CSR) on host, then SpMV via a custom CSR kernel. Used as the
// correctness reference (Ch4 baseline). Only practical at small N due to the
// host hash-map assembly cost.
class TFA : public RawOperator {
public:
  int nVerts = 0;
  int nDofs = 0;
  int nVpe = 0;
  int nQuad = 0;
  ModelParams mp;

  // CSR on device
  int*   d_rowPtr = nullptr;   // [nDofs+1]
  int*   d_colInd = nullptr;   // [nnz]
  float* d_val = nullptr;      // [nnz]
  int nnz = 0;
  int block = 256;

  // host build
  void assemble(const PairList& pl, const ModelParams& mp_, int nVerts_, int nDofs_);
  void MultFull(const float* x_full, float* y_full, cudaStream_t stream) override;
  size_t peak_device_bytes() const override;
  void free();
};
