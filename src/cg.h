#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include "bc.h"

struct CGStats {
  int iters = 0;
  float finalRes = 0.0f;
  double ms = 0.0;
};

// CG on the BC-wrapped operator. RHS b is over free DOFs (length nFree).
// The operator injects essential values internally, so with b=0 and x0=0 the
// initial residual r0 = -A_fe g (the desired load).
void cg_solve(BcOperator& A, const float* d_b, float* d_x, int nFree,
              int maxIters, float tol, cublasHandle_t handle, cudaStream_t stream,
              CGStats& out);
