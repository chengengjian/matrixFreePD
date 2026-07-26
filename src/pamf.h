#pragma once
#include <cuda_runtime.h>
#include "operator.h"
#include "pairs.h"
#include "model.h"

// PAMF (Partial-Assembly Matrix-Free): store only pair parameters
// (W, M, quad-point coords); recompute A_ele*x_e on the fly via the
// tensor-product form. omega is carried in the ModelParams passed by value.
class PAMF : public RawOperator {
public:
  const PairList* pl = nullptr;
  ModelParams mp;
  int nVerts = 0;
  int nDofs = 0;
  int nCopy = 1;
  int block = 128;

  // multi-copy scatter buffers [nCopy * nDofs]
  float* d_ycopies = nullptr;

  void setup(const PairList& pl_, const ModelParams& mp_, int nVerts_, int nDofs_, int nCopy_, int block_);
  void MultFull(const float* x_full, float* y_full, cudaStream_t stream) override;
  size_t peak_device_bytes() const override;
  void free();
};
