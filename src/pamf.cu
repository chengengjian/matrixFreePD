#include "pamf.h"
#include "error.h"
#include "fe.h"
#include "bc.h"   // launch_zero

// PAMF fused mat-vec kernel: one thread per element-pair.
// Recomputes A(E,E')*x_e on the fly without forming A_ele.
template <int NVPE, int NQ>
__global__ void pamf_matvec_kernel(
    ModelParams mp,
    const int* __restrict__ W, const uint32_t* __restrict__ M,
    const float* __restrict__ px, const float* __restrict__ py,
    const float* __restrict__ pxp, const float* __restrict__ pyp,
    const float* __restrict__ x, float* __restrict__ y,
    int K, int nVerts, int nCopy, int nDofsPerCopy)
{
  int id = blockIdx.x * blockDim.x + threadIdx.x;
  if (id >= K) return;

  const int nv = nVerts;
  // load global vertex ids
  int wE[NVPE], wEp[NVPE];
  #pragma unroll
  for (int k = 0; k < NVPE; ++k) wE[k]  = W[id * 2 * NVPE + k];
  #pragma unroll
  for (int k = 0; k < NVPE; ++k) wEp[k] = W[id * 2 * NVPE + NVPE + k];

  // gather element-pair vector x_e[blk*2*NVPE + comp*NVPE + i]  (4*NVPE floats)
  // blk0=E, blk1=E' ; comp0=x, comp1=y
  float xe[4 * NVPE];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[0 * NVPE + i] = x[wE[i]  + 0 * nv];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[1 * NVPE + i] = x[wE[i]  + 1 * nv];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[2 * NVPE + i] = x[wEp[i] + 0 * nv];
  #pragma unroll
  for (int i = 0; i < NVPE; ++i) xe[3 * NVPE + i] = x[wEp[i] + 1 * nv];

  float ye[4 * NVPE];
  #pragma unroll
  for (int k = 0; k < 4 * NVPE; ++k) ye[k] = 0.0f;

  const float omega = mp.omega;
  const float delta = mp.delta;
  const float d2max = delta * delta;

  // Difference operator d = [S_i (E block); -S_j (E' block)] over the
  // concatenated pair DOF vector. With duplicate (shared-vertex) scatter,
  // this yields the correct global matrix and is constant-consistent
  // (A * const = 0, since sum(S_i) - sum(S_j) = 1 - 1 = 0).
  #pragma unroll 4
  for (int i = 0; i < NQ; ++i) {
    float Si[NVPE];
    if constexpr (NVPE == 4) fe::quad_shape(i, Si); else fe::tri_shape(i, Si);
    float pix = px[id * NQ + i];
    float piy = py[id * NQ + i];

    #pragma unroll 4
    for (int j = 0; j < NQ; ++j) {
      float Sj[NVPE];
      if constexpr (NVPE == 4) fe::quad_shape(j, Sj); else fe::tri_shape(j, Sj);

      float dx = pix - pxp[id * NQ + j];
      float dy = piy - pyp[id * NQ + j];
      float d2 = dx * dx + dy * dy;
      if (d2 > d2max) continue;
      if (d2 < 1e-20f) continue;

      float invd = rsqrtf(d2);
      float qx = dx * invd;
      float qy = dy * invd;

      // sd[0][i]=S_i[i] (E), sd[1][i]=-S_j[i] (E')
      // s = <sd (x) q, x_e>
      float s = 0.0f;
      #pragma unroll
      for (int a = 0; a < NVPE; ++a) s += Si[a] * (qx * xe[a]           + qy * xe[NVPE + a]);
      #pragma unroll
      for (int b = 0; b < NVPE; ++b) s += (-Sj[b]) * (qx * xe[2 * NVPE + b] + qy * xe[3 * NVPE + b]);

      float w = omega * s;
      #pragma unroll
      for (int a = 0; a < NVPE; ++a) { ye[a]            += w * Si[a] * qx; ye[NVPE + a]        += w * Si[a] * qy; }
      #pragma unroll
      for (int b = 0; b < NVPE; ++b) { ye[2 * NVPE + b] += w * (-Sj[b]) * qx; ye[3 * NVPE + b]    += w * (-Sj[b]) * qy; }
    }
  }

  // scatter to multi-copy buffer
  int copy = blockIdx.x % nCopy;
  float* yc = y + (size_t)copy * nDofsPerCopy;
  #pragma unroll
  for (int a = 0; a < NVPE; ++a) {
    atomicAdd(&yc[wE[a]  + 0 * nv], ye[a]);
    atomicAdd(&yc[wE[a]  + 1 * nv], ye[NVPE + a]);
    atomicAdd(&yc[wEp[a] + 0 * nv], ye[2 * NVPE + a]);
    atomicAdd(&yc[wEp[a] + 1 * nv], ye[3 * NVPE + a]);
  }
}

__global__ void reduce_copies_k(const float* copies, float* out, int nDofs, int nCopy) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= nDofs) return;
  float acc = 0.0f;
  for (int c = 0; c < nCopy; ++c) acc += copies[(size_t)c * nDofs + i];
  out[i] = acc;
}

void PAMF::setup(const PairList& pl_, const ModelParams& mp_, int nVerts_, int nDofs_, int nCopy_, int block_) {
  pl = &pl_; mp = mp_; nVerts = nVerts_; nDofs = nDofs_; nCopy = nCopy_; block = block_;
  CUDA_CHECK(cudaMalloc(&d_ycopies, (size_t)nCopy * nDofs * sizeof(float)));
}

size_t PAMF::peak_device_bytes() const {
  return (size_t)nCopy * nDofs * sizeof(float);
}

void PAMF::MultFull(const float* x_full, float* y_full, cudaStream_t stream) {
  // zero copy buffers
  launch_zero(d_ycopies, nCopy * nDofs, stream);
  int K = pl->K;
  if (pl->nVpe == 4) {
    pamf_matvec_kernel<4, 4><<<(K + block - 1) / block, block, 0, stream>>>(
        mp, pl->dW, pl->dM, pl->dpx, pl->dpy, pl->dpxp, pl->dyp,
        x_full, d_ycopies, K, nVerts, nCopy, nDofs);
  } else {
    pamf_matvec_kernel<3, 1><<<(K + block - 1) / block, block, 0, stream>>>(
        mp, pl->dW, pl->dM, pl->dpx, pl->dpy, pl->dpxp, pl->dyp,
        x_full, d_ycopies, K, nVerts, nCopy, nDofs);
  }
  CUDA_CHECK_LAST();
  reduce_copies_k<<<(nDofs + 255) / 256, 256, 0, stream>>>(d_ycopies, y_full, nDofs, nCopy);
  CUDA_CHECK_LAST();
}

void PAMF::free() { cudaFree(d_ycopies); d_ycopies = nullptr; }
