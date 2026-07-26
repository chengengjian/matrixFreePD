#include "famf.h"
#include "error.h"
#include "fe.h"
#include "bc.h"
#include <cstdio>
#include <cstdlib>

// Build kernel: one thread per pair, form dense A_ele (N x N) and store.
// N = 4*NVPE (16 quad, 12 tri). Accumulation in a local array (may spill).
template <int NVPE, int NQ>
__global__ void famf_build_kernel(
    ModelParams mp,
    const int* __restrict__ W, const uint32_t* __restrict__ M,
    const float* __restrict__ px, const float* __restrict__ py,
    const float* __restrict__ pxp, const float* __restrict__ pyp,
    float* __restrict__ Aele, int K)
{
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= K) return;
  constexpr int N = 4 * NVPE;

  float A[N * N];
  #pragma unroll
  for (int k = 0; k < N * N; ++k) A[k] = 0.0f;

  const float omega = mp.omega;
  const float delta = mp.delta;
  const float d2max = delta * delta;

  // d = [S_i (E); -S_j (E')] ; A_ele = sum omega (d (x) q)(d (x) q)^T
  for (int i = 0; i < NQ; ++i) {
    float Si[NVPE];
    if constexpr (NVPE == 4) fe::quad_shape(i, Si); else fe::tri_shape(i, Si);
    float pix = px[id * NQ + i], piy = py[id * NQ + i];
    for (int j = 0; j < NQ; ++j) {
      float Sj[NVPE];
      if constexpr (NVPE == 4) fe::quad_shape(j, Sj); else fe::tri_shape(j, Sj);
      float dx = pix - pxp[id * NQ + j];
      float dy = piy - pyp[id * NQ + j];
      float d2 = dx * dx + dy * dy;
      if (d2 > d2max || d2 < 1e-20f) continue;
      float invd = rsqrtf(d2);
      float qx = dx * invd, qy = dy * invd;

      float v[N];
      #pragma unroll
      for (int a = 0; a < NVPE; ++a) { v[0 * NVPE + a] = Si[a] * qx; }      // E_x
      #pragma unroll
      for (int a = 0; a < NVPE; ++a) { v[1 * NVPE + a] = Si[a] * qy; }      // E_y
      #pragma unroll
      for (int b = 0; b < NVPE; ++b) { v[2 * NVPE + b] = (-Sj[b]) * qx; }   // E'_x
      #pragma unroll
      for (int b = 0; b < NVPE; ++b) { v[3 * NVPE + b] = (-Sj[b]) * qy; }   // E'_y
      float w = omega;
      #pragma unroll
      for (int a = 0; a < N; ++a) {
        float va = v[a] * w;
        #pragma unroll
        for (int b = 0; b < N; ++b) A[a * N + b] += va * v[b];
      }
    }
  }
  // store
  #pragma unroll
  for (int k = 0; k < N * N; ++k) Aele[(size_t)id * N * N + k] = A[k];
}

// Mat-vec kernel: one thread per pair. Gather x_e, dense GEMV, atomic scatter.
template <int NVPE>
__global__ void famf_matvec_kernel(
    const int* __restrict__ W, const float* __restrict__ Aele,
    const float* __restrict__ x, float* __restrict__ y,
    int K, int nVerts, int nCopy, int nDofsPerCopy)
{
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= K) return;
  constexpr int N = 4 * NVPE;
  const int nv = nVerts;

  int wE[NVPE], wEp[NVPE];
  #pragma unroll
  for (int k = 0; k < NVPE; ++k) wE[k]  = W[id * 2 * NVPE + k];
  #pragma unroll
  for (int k = 0; k < NVPE; ++k) wEp[k] = W[id * 2 * NVPE + NVPE + k];

  float xe[N];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[0 * NVPE + i] = x[wE[i]  + 0 * nv];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[1 * NVPE + i] = x[wE[i]  + 1 * nv];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[2 * NVPE + i] = x[wEp[i] + 0 * nv];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[3 * NVPE + i] = x[wEp[i] + 1 * nv];

  const float* A = Aele + (size_t)id * N * N;
  float ye[N];
  #pragma unroll
  for (int a = 0; a < N; ++a) {
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < N; ++b) acc += A[a * N + b] * xe[b];
    ye[a] = acc;
  }

  int copy = blockIdx.x % nCopy;
  float* yc = y + (size_t)copy * nDofsPerCopy;
  #pragma unroll
  for (int a = 0; a < NVPE; ++a) {
    atomicAdd(&yc[wE[a]  + 0 * nv], ye[0 * NVPE + a]);
    atomicAdd(&yc[wE[a]  + 1 * nv], ye[1 * NVPE + a]);
    atomicAdd(&yc[wEp[a] + 0 * nv], ye[2 * NVPE + a]);
    atomicAdd(&yc[wEp[a] + 1 * nv], ye[3 * NVPE + a]);
  }
}

__global__ void famf_reduce_copies_k(const float* copies, float* out, int nDofs, int nCopy) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nDofs) return;
  float acc = 0.0f;
  for (int c = 0; c < nCopy; ++c) acc += copies[(size_t)c * nDofs + i];
  out[i] = acc;
}

void FAMF::setup(const PairList& pl_, const ModelParams& mp_, int nVerts_, int nDofs_, int nCopy_, int block_) {
  pl = &pl_; mp = mp_; nVerts = nVerts_; nDofs = nDofs_; nCopy = nCopy_; block = block_;
  blockN = 4 * pl->nVpe;
  size_t aeleBytes = (size_t)pl->K * blockN * blockN * sizeof(float);
  size_t ycopyBytes = (size_t)nCopy * nDofs * sizeof(float);
  size_t needed = aeleBytes + ycopyBytes;
  size_t freeB = 0, totalB = 0;
  cudaMemGetInfo(&freeB, &totalB);
  if (needed > freeB) {
    fprintf(stderr, "FAMF: needs %.2f GB but only %.2f GB free (K=%d, blockN=%d). "
                    "Use PAMF or a smaller N. (This matches the thesis: FAMF OOMs at 200x200.)\n",
            needed / 1e9, freeB / 1e9, pl->K, blockN);
    std::exit(2);
  }
  CUDA_CHECK(cudaMalloc(&d_Aele, aeleBytes));
  CUDA_CHECK(cudaMalloc(&d_ycopies, ycopyBytes));
}

void FAMF::build() {
  int K = pl->K;
  if (pl->nVpe == 4)
    famf_build_kernel<4, 4><<<(K + block - 1) / block, block>>>(
        mp, pl->dW, pl->dM, pl->dpx, pl->dpy, pl->dpxp, pl->dyp, d_Aele, K);
  else
    famf_build_kernel<3, 1><<<(K + block - 1) / block, block>>>(
        mp, pl->dW, pl->dM, pl->dpx, pl->dpy, pl->dpxp, pl->dyp, d_Aele, K);
  CUDA_CHECK_LAST();
  CUDA_CHECK(cudaDeviceSynchronize());
}

void FAMF::MultFull(const float* x_full, float* y_full, cudaStream_t stream) {
  launch_zero(d_ycopies, nCopy * nDofs, stream);
  int K = pl->K;
  if (pl->nVpe == 4)
    famf_matvec_kernel<4><<<(K + block - 1) / block, block, 0, stream>>>(
        pl->dW, d_Aele, x_full, d_ycopies, K, nVerts, nCopy, nDofs);
  else
    famf_matvec_kernel<3><<<(K + block - 1) / block, block, 0, stream>>>(
        pl->dW, d_Aele, x_full, d_ycopies, K, nVerts, nCopy, nDofs);
  CUDA_CHECK_LAST();
  famf_reduce_copies_k<<<(nDofs + 255) / 256, 256, 0, stream>>>(d_ycopies, y_full, nDofs, nCopy);
  CUDA_CHECK_LAST();
}

size_t FAMF::peak_device_bytes() const {
  return (size_t)pl->K * blockN * blockN * sizeof(float) + (size_t)nCopy * nDofs * sizeof(float);
}

void FAMF::free() { cudaFree(d_Aele); cudaFree(d_ycopies); d_Aele = d_ycopies = nullptr; }
