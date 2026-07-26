#include "pairs.h"
#include "error.h"
#include <cmath>
#include <vector>
#include <algorithm>

// Host-side physical quad-point computation for one element.
// Fills px/py with nQuad points. Mirrors fe.h shape values.
static void elem_quad_points(const Mesh& m, int e,
                             float* px, float* py, int nQuad) {
  const int* conn = &m.he2n[e * m.nVpe];
  if (m.etype == ElemType::Quad) {
    const float g = 0.5773502691896258f;
    float gx[4] = {-g, g, g, -g};
    float gy[4] = {-g, -g, g, g};
    for (int q = 0; q < 4; ++q) {
      float sx[4] = {
        0.25f * (1 - gx[q]) * (1 - gy[q]),
        0.25f * (1 + gx[q]) * (1 - gy[q]),
        0.25f * (1 + gx[q]) * (1 + gy[q]),
        0.25f * (1 - gx[q]) * (1 + gy[q])};
      float X = 0, Y = 0;
      for (int k = 0; k < 4; ++k) {
        X += sx[k] * m.hx[conn[k]];
        Y += sx[k] * m.hy[conn[k]];
      }
      px[q] = X; py[q] = Y;
    }
  } else {
    // tri, 1 centroid point
    float X = (m.hx[conn[0]] + m.hx[conn[1]] + m.hx[conn[2]]) / 3.0f;
    float Y = (m.hy[conn[0]] + m.hy[conn[1]] + m.hy[conn[2]]) / 3.0f;
    px[0] = X; py[0] = Y;
  }
}

void build_pairs(PairList& pl, const Mesh& m, float delta) {
  pl.nVpe = m.nVpe;
  pl.nQuad = (m.etype == ElemType::Quad) ? 4 : 1;
  int N = (int)std::round(m.L / m.h);   // grid resolution
  int span = (int)std::ceil(delta / m.h) + 1;

  // Map element -> grid cell (i,j). Quad: cell = element. Tri: 2 elems per cell.
  auto elem_cell = [&](int e, int& ci, int& cj) {
    if (m.etype == ElemType::Quad) {
      ci = e % N; cj = e / N;
    } else {
      int cell = e / 2; ci = cell % N; cj = cell / N;
    }
  };

  std::vector<int>      W, eId, epId;
  std::vector<uint32_t> Mvec;
  std::vector<float>    px, py, pxp, pyp;

  float d2 = delta * delta;
  float epx[4], epy[4];

  for (int e = 0; e < m.nElem; ++e) {
    int ci, cj; elem_cell(e, ci, cj);
    float ex = m.hcx[e], ey = m.hcy[e];
    elem_quad_points(m, e, epx, epy, pl.nQuad);

    for (int dj = -span; dj <= span; ++dj) {
      int nj = cj + dj; if (nj < 0 || nj >= N) continue;
      for (int di = -span; di <= span; ++di) {
        int ni = ci + di; if (ni < 0 || ni >= N) continue;
        // elements in cell (ni,nj)
        int cellBase, cellCount;
        if (m.etype == ElemType::Quad) {
          cellBase = ni + nj * N; cellCount = 1;
        } else {
          cellBase = (ni + nj * N) * 2; cellCount = 2;
        }
        for (int t = 0; t < cellCount; ++t) {
          int ep = cellBase + t;
          if (ep >= m.nElem) continue;
          float dx = ex - m.hcx[ep];
          float dy = ey - m.hcy[ep];
          if (dx * dx + dy * dy > d2) continue;

          // record ordered pair (e, ep)
          eId.push_back(e); epId.push_back(ep);
          for (int k = 0; k < m.nVpe; ++k) {
            W.push_back(m.he2n[e * m.nVpe + k]);
          }
          for (int k = 0; k < m.nVpe; ++k) {
            W.push_back(m.he2n[ep * m.nVpe + k]);
          }
          // liaison bitmap M[a*nVpe+b]=1 if shared vertex
          uint32_t mb = 0;
          for (int a = 0; a < m.nVpe; ++a)
            for (int b = 0; b < m.nVpe; ++b)
              if (m.he2n[e * m.nVpe + a] == m.he2n[ep * m.nVpe + b])
                mb |= (1u << (a * m.nVpe + b));
          Mvec.push_back(mb);
          // E quad points
          for (int q = 0; q < pl.nQuad; ++q) { px.push_back(epx[q]); py.push_back(epy[q]); }
          // E' quad points
          float fpx[4], fpy[4];
          elem_quad_points(m, ep, fpx, fpy, pl.nQuad);
          for (int q = 0; q < pl.nQuad; ++q) { pxp.push_back(fpx[q]); pyp.push_back(fpy[q]); }
        }
      }
    }
  }

  pl.K = (int)eId.size();
  pl.hW = std::move(W);
  pl.hM = std::move(Mvec);
  pl.hpx = std::move(px);  pl.hpy = std::move(py);
  pl.hpxp = std::move(pxp); pl.hyp = std::move(pyp);
  pl.heId = std::move(eId); pl.hepId = std::move(epId);
}

void pairs_to_device(PairList& pl) {
  size_t Wb = (size_t)pl.K * 2 * pl.nVpe * sizeof(int);
  size_t qb = (size_t)pl.K * pl.nQuad * sizeof(float);
  CUDA_CHECK(cudaMalloc(&pl.dW, Wb));
  CUDA_CHECK(cudaMalloc(&pl.dM, pl.K * sizeof(uint32_t)));
  CUDA_CHECK(cudaMalloc(&pl.dpx, qb)); CUDA_CHECK(cudaMalloc(&pl.dpy, qb));
  CUDA_CHECK(cudaMalloc(&pl.dpxp, qb)); CUDA_CHECK(cudaMalloc(&pl.dyp, qb));

  CUDA_CHECK(cudaMemcpy(pl.dW, pl.hW.data(), Wb, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pl.dM, pl.hM.data(), pl.K * sizeof(uint32_t), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pl.dpx, pl.hpx.data(), qb, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pl.dpy, pl.hpy.data(), qb, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pl.dpxp, pl.hpxp.data(), qb, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(pl.dyp, pl.hyp.data(), qb, cudaMemcpyHostToDevice));
}

void pairs_free(PairList& pl) {
  cudaFree(pl.dW); cudaFree(pl.dM);
  cudaFree(pl.dpx); cudaFree(pl.dpy);
  cudaFree(pl.dpxp); cudaFree(pl.dyp);
  pl.dW = nullptr; pl.dM = nullptr;
  pl.dpx = pl.dpy = pl.dpxp = pl.dyp = nullptr;
}
