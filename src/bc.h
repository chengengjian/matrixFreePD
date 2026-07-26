#pragma once
#include <cuda_runtime.h>
#include "operator.h"

// Dirichlet elimination wrapper (matrix-free, backend-agnostic).
//
// Splits the eliminated system  A_ff x_f = -A_fe g  into a LINEAR operator
// and a separate RHS, so CG sees a genuine linear operator:
//
//   LinOp(x_f) = (A * [x_f on free; 0 on ess])[free]            = A_ff x_f
//   rhs(b)     = -(A * [0 on free; g on ess])[free]             = -A_fe g
//
// CG solves LinOp(x_f) = rhs.  Recover: x_full[free]=x_f, x_full[ess]=g.
class BcOperator {
public:
  int nVerts = 0;
  int nDofs = 0;     // 2*nVerts
  int nFree = 0;
  int nEss = 0;

  const int* d_freeDof = nullptr;  // [nFree]
  const int* d_essDOF = nullptr;   // [nEss]
  const float* d_g = nullptr;      // [nEss] prescribed values on ess DOFs

  RawOperator* backend = nullptr;

  float* d_xfull = nullptr;  // [nDofs]
  float* d_yfull = nullptr;  // [nDofs]

  // linear: y_f = A_ff x_f  (ess injected as 0)
  void Mult(const float* x_f, float* y_f, cudaStream_t stream);
  // compute rhs = -A_fe g  (returns device buffer, caller frees)
  float* computeRhs(cudaStream_t stream);
};

void launch_set_free(const float* x_f, const int* freeDof, int nFree,
                     float* xfull, cudaStream_t stream);
void launch_set_ess(const float* g, const int* essDOF, int nEss,
                    float* xfull, cudaStream_t stream);
void launch_restrict(const float* yfull, const int* freeDof, int nFree,
                     float* y_f, cudaStream_t stream);
void launch_zero(float* d, int n, cudaStream_t stream);
