#pragma once
#include <cuda_runtime.h>
#include "operator.h"
#include "pairs.h"
#include "model.h"

// FAMF (Fully-Assembly Matrix-Free): precompute & store every element-pair
// dense stiffness A_ele (Eq 5.7), then per CG iteration do Gather + dense GEMV
// + atomic Scatter. Memory/bandwidth heavy (memory-bound, per thesis NCU).
class FAMF : public RawOperator {
public:
  const PairList* pl = nullptr;
  ModelParams mp;
  int nVerts = 0;
  int nDofs = 0;
  int nCopy = 1;
  int block = 256;
  int blockN = 0;        // 2*nVpe (pairs-per-block dim) -> 4*nVpe full (16 quad, 12 tri)

  float* d_Aele = nullptr;        // [K * blockN4 * blockN4], blockN4 = 4*nVpe
  float* d_ycopies = nullptr;     // [nCopy * nDofs]

  void setup(const PairList& pl_, const ModelParams& mp_, int nVerts_, int nDofs_, int nCopy_, int block_);
  void build();   // GPU kernel computes & stores A_ele
  void MultFull(const float* x_full, float* y_full, cudaStream_t stream) override;
  size_t peak_device_bytes() const override;
  void free();
};
