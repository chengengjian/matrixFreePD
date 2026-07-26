#include "tfa.h"
#include "error.h"
#include "fe.h"
#include <unordered_map>
#include <cmath>
#include <cstdio>

// Host-side shape values (mirror of fe.h)
static void host_shape(bool quad, int q, float* s) {
  if (quad) {
    const float g = 0.5773502691896258;
    float gx[4] = {-g, g, g, -g}, gy[4] = {-g, -g, g, g};
    s[0] = 0.25f * (1 - gx[q]) * (1 - gy[q]);
    s[1] = 0.25f * (1 + gx[q]) * (1 - gy[q]);
    s[2] = 0.25f * (1 + gx[q]) * (1 + gy[q]);
    s[3] = 0.25f * (1 - gx[q]) * (1 + gy[q]);
  } else {
    s[0] = s[1] = s[2] = 1.0f / 3.0f;
  }
}

void TFA::assemble(const PairList& pl, const ModelParams& mp_, int nVerts_, int nDofs_) {
  nVerts = nVerts_; nDofs = nDofs_; nVpe = pl.nVpe; nQuad = pl.nQuad; mp = mp_;
  bool quad = (nVpe == 4);
  int NQ = nQuad;
  float omega = mp.omega, delta = mp.delta;
  float d2max = delta * delta;

  std::unordered_map<long long, double> m;
  m.reserve(1 << 20);

  std::vector<int> gRow(4 * nVpe);  // global row index for each pair DOF

  for (int id = 0; id < pl.K; ++id) {
    const int* W = &pl.hW[id * 2 * nVpe];
    for (int k = 0; k < nVpe; ++k) gRow[0 * nVpe + k] = W[k] + 0 * nVerts;        // E_x
    for (int k = 0; k < nVpe; ++k) gRow[1 * nVpe + k] = W[k] + 1 * nVerts;        // E_y
    for (int k = 0; k < nVpe; ++k) gRow[2 * nVpe + k] = W[nVpe + k] + 0 * nVerts; // E'_x
    for (int k = 0; k < nVpe; ++k) gRow[3 * nVpe + k] = W[nVpe + k] + 1 * nVerts; // E'_y
    // d = [S_i (E); -S_j (E')] ; A_ele = sum omega (d (x) q)(d (x) q)^T
    double A[256];  // max 16*16 (quad); tri uses 12*12
    int N = 4 * nVpe;
    for (int k = 0; k < N * N; ++k) A[k] = 0.0;

    for (int i = 0; i < NQ; ++i) {
      float Si[4]; host_shape(quad, i, Si);
      float pix = pl.hpx[id * NQ + i], piy = pl.hpy[id * NQ + i];
      for (int j = 0; j < NQ; ++j) {
        float Sj[4]; host_shape(quad, j, Sj);
        float dx = pix - pl.hpxp[id * NQ + j];
        float dy = piy - pl.hyp[id * NQ + j];
        double d2 = (double)dx * dx + (double)dy * dy;
        if (d2 > d2max || d2 < 1e-20) continue;
        double invd = 1.0 / std::sqrt(d2);
        double qx = dx * invd, qy = dy * invd;
        double v[16];
        for (int a = 0; a < nVpe; ++a) v[0 * nVpe + a] = Si[a] * qx;
        for (int a = 0; a < nVpe; ++a) v[1 * nVpe + a] = Si[a] * qy;
        for (int b = 0; b < nVpe; ++b) v[2 * nVpe + b] = (-Sj[b]) * qx;
        for (int b = 0; b < nVpe; ++b) v[3 * nVpe + b] = (-Sj[b]) * qy;
        double w = omega;
        for (int a = 0; a < N; ++a) {
          double va = v[a] * w;
          for (int b = 0; b < N; ++b) A[a * N + b] += va * v[b];
        }
      }
    }
    // scatter into global map
    for (int a = 0; a < N; ++a) {
      int ra = gRow[a];
      for (int b = 0; b < N; ++b) {
        double val = A[a * N + b];
        if (val == 0.0) continue;
        int cb = gRow[b];
        long long key = (long long)ra * nDofs + cb;
        m[key] += val;
      }
    }
    if ((id & 0xFFFF) == 0 && id > 0) fprintf(stderr, "  TFA assemble %d/%d\r", id, pl.K);
  }

  // build CSR
  nnz = (int)m.size();
  std::vector<int> rowPtr(nDofs + 1, 0);
  std::vector<int> colInd(nnz);
  std::vector<float> val(nnz);
  // count
  for (auto& kv : m) rowPtr[(int)(kv.first % nDofs) + 1]++;
  // Wait: key = ra*nDofs + cb => row = key / nDofs, col = key % nDofs.
  // Recompute properly:
  std::fill(rowPtr.begin(), rowPtr.end(), 0);
  for (auto& kv : m) {
    int row = (int)(kv.first / nDofs);
    rowPtr[row + 1]++;
  }
  for (int r = 0; r < nDofs; ++r) rowPtr[r + 1] += rowPtr[r];
  std::vector<int> cursor(rowPtr.begin(), rowPtr.end());
  for (auto& kv : m) {
    int row = (int)(kv.first / nDofs);
    int col = (int)(kv.first % nDofs);
    int idx = cursor[row]++;
    colInd[idx] = col;
    val[idx] = (float)kv.second;
  }

  CUDA_CHECK(cudaMalloc(&d_rowPtr, (nDofs + 1) * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_colInd, nnz * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&d_val, nnz * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_rowPtr, rowPtr.data(), (nDofs + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_colInd, colInd.data(), nnz * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(d_val, val.data(), nnz * sizeof(float), cudaMemcpyHostToDevice));
}

__global__ void csr_spmv_kernel(const int* rowPtr, const int* colInd, const float* val,
                                const float* x, float* y, int nDofs) {
  int row = blockIdx.x * blockDim.x + threadIdx.x;
  if (row >= nDofs) return;
  int s = rowPtr[row], e = rowPtr[row + 1];
  float acc = 0.0f;
  for (int i = s; i < e; ++i) acc += val[i] * x[colInd[i]];
  y[row] = acc;
}

void TFA::MultFull(const float* x_full, float* y_full, cudaStream_t stream) {
  csr_spmv_kernel<<<(nDofs + block - 1) / block, block, 0, stream>>>(
      d_rowPtr, d_colInd, d_val, x_full, y_full, nDofs);
  CUDA_CHECK_LAST();
}

size_t TFA::peak_device_bytes() const {
  return (size_t)(nDofs + 1) * sizeof(int) + (size_t)nnz * (sizeof(int) + sizeof(float));
}

void TFA::free() {
  cudaFree(d_rowPtr); cudaFree(d_colInd); cudaFree(d_val);
  d_rowPtr = nullptr; d_colInd = nullptr; d_val = nullptr; nnz = 0;
}
