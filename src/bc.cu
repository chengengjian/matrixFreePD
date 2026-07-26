#include "bc.h"
#include "error.h"
#include <cublas_v2.h>

__global__ void zero_k(float* d, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) d[i] = 0.0f;
}
void launch_zero(float* d, int n, cudaStream_t stream) {
  if (n <= 0) return;
  zero_k<<<(n + 255) / 256, 256, 0, stream>>>(d, n);
  CUDA_CHECK_LAST();
}

// set-only (no zeroing) -- caller must zero xfull first
__global__ void set_free_k(const float* x_f, const int* freeDof, int nFree, float* xfull) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nFree) xfull[freeDof[i]] = x_f[i];
}
void launch_set_free(const float* x_f, const int* freeDof, int nFree, float* xfull, cudaStream_t stream) {
  if (nFree > 0)
    set_free_k<<<(nFree + 255) / 256, 256, 0, stream>>>(x_f, freeDof, nFree, xfull);
  CUDA_CHECK_LAST();
}
__global__ void set_ess_k(const float* g, const int* essDOF, int nEss, float* xfull) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nEss) xfull[essDOF[i]] = g[i];
}
void launch_set_ess(const float* g, const int* essDOF, int nEss, float* xfull, cudaStream_t stream) {
  if (nEss > 0)
    set_ess_k<<<(nEss + 255) / 256, 256, 0, stream>>>(g, essDOF, nEss, xfull);
  CUDA_CHECK_LAST();
}

__global__ void restrict_k(const float* yfull, const int* freeDof, int nFree, float* y_f) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < nFree) y_f[i] = yfull[freeDof[i]];
}
void launch_restrict(const float* yfull, const int* freeDof, int nFree,
                     float* y_f, cudaStream_t stream) {
  if (nFree <= 0) return;
  restrict_k<<<(nFree + 255) / 256, 256, 0, stream>>>(yfull, freeDof, nFree, y_f);
  CUDA_CHECK_LAST();
}

void BcOperator::Mult(const float* x_f, float* y_f, cudaStream_t stream) {
  // y_full = A * [x_f on free; 0 on ess]
  launch_zero(d_xfull, nDofs, stream);
  launch_set_free(x_f, d_freeDof, nFree, d_xfull, stream);
  launch_zero(d_yfull, nDofs, stream);
  backend->MultFull(d_xfull, d_yfull, stream);
  launch_restrict(d_yfull, d_freeDof, nFree, y_f, stream);
}

float* BcOperator::computeRhs(cudaStream_t stream) {
  // rhs = -(A * [0 on free; g on ess])[free] = -A_fe g
  launch_zero(d_xfull, nDofs, stream);
  launch_set_ess(d_g, d_essDOF, nEss, d_xfull, stream);
  launch_zero(d_yfull, nDofs, stream);
  backend->MultFull(d_xfull, d_yfull, stream);
  float* d_rhs;
  CUDA_CHECK(cudaMalloc(&d_rhs, nFree * sizeof(float)));
  launch_restrict(d_yfull, d_freeDof, nFree, d_rhs, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));
  const float mone = -1.0f;
  cublasHandle_t h; cublasCreate(&h);
  cublasSscal(h, nFree, &mone, d_rhs, 1);
  cublasDestroy(h);
  return d_rhs;
}
