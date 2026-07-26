#include "cg.h"
#include "error.h"
#include "timer.h"
#include <cstdio>

// CG on the LINEAR BC operator (A_ff).  RHS b = -A_fe g (computed externally).
void cg_solve(BcOperator& A, const float* d_b, float* d_x, int nFree,
              int maxIters, float tol, cublasHandle_t handle, cudaStream_t stream,
              CGStats& out) {
  float *d_r, *d_p, *d_Ap;
  CUDA_CHECK(cudaMalloc(&d_r, nFree * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_p, nFree * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&d_Ap, nFree * sizeof(float)));

  const float one = 1.0f, mone = -1.0f;

  // x = 0 ; r = b - A*0 = b ; p = r
  CUDA_CHECK(cudaMemsetAsync(d_x, 0, nFree * sizeof(float), stream));
  CUBLAS_CHECK(cublasScopy(handle, nFree, d_b, 1, d_r, 1));
  CUBLAS_CHECK(cublasScopy(handle, nFree, d_r, 1, d_p, 1));

  float rsold, rsnew;
  CUBLAS_CHECK(cublasSdot(handle, nFree, d_r, 1, d_r, 1, &rsold));
  float bnorm;
  CUBLAS_CHECK(cublasSnrm2(handle, nFree, d_b, 1, &bnorm));
  float bnormSafe = bnorm > 0 ? bnorm : 1.0f;

  StageTimer t; t.begin();
  int it;
  for (it = 0; it < maxIters; ++it) {
    if (std::sqrt(rsold) / bnormSafe < tol) break;

    A.Mult(d_p, d_Ap, stream);                 // Ap = A_ff * p
    float pAp;
    CUBLAS_CHECK(cublasSdot(handle, nFree, d_p, 1, d_Ap, 1, &pAp));
    if (pAp <= 0.0f) { fprintf(stderr, "CG: non-SPD (pAp=%g)\n", pAp); break; }
    float alpha = rsold / pAp;
    CUBLAS_CHECK(cublasSaxpy(handle, nFree, &alpha, d_p, 1, d_x, 1));   // x += alpha p
    float nmalpha = -alpha;
    CUBLAS_CHECK(cublasSaxpy(handle, nFree, &nmalpha, d_Ap, 1, d_r, 1)); // r -= alpha Ap
    CUBLAS_CHECK(cublasSdot(handle, nFree, d_r, 1, d_r, 1, &rsnew));
    float beta = rsnew / rsold;
    CUBLAS_CHECK(cublasSscal(handle, nFree, &beta, d_p, 1));             // p = beta p
    CUBLAS_CHECK(cublasSaxpy(handle, nFree, &one, d_r, 1, d_p, 1));      // p += r
    rsold = rsnew;

    if (it > 0 && (it % 50) == 0) {            // residual recompute vs FP32 drift
      A.Mult(d_x, d_Ap, stream);
      CUBLAS_CHECK(cublasScopy(handle, nFree, d_b, 1, d_r, 1));
      CUBLAS_CHECK(cublasSaxpy(handle, nFree, &mone, d_Ap, 1, d_r, 1));
      CUBLAS_CHECK(cublasScopy(handle, nFree, d_r, 1, d_p, 1));
      CUBLAS_CHECK(cublasSdot(handle, nFree, d_r, 1, d_r, 1, &rsold));
    }
  }
  out.ms = t.end();
  out.iters = it;
  out.finalRes = std::sqrt(rsold);

  cudaFree(d_r); cudaFree(d_p); cudaFree(d_Ap);
}
