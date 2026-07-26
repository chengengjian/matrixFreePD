#include "rhs.h"
#include "error.h"
#include <vector>
#include <algorithm>

void build_free_dof(const Mesh& m, std::vector<int>& hFree, int*& d_freeDof) {
  std::vector<char> isEss(m.nDofs, 0);
  for (int i = 0; i < m.nEss; ++i) isEss[m.hEssDOF[i]] = 1;
  hFree.clear();
  for (int d = 0; d < m.nDofs; ++d)
    if (!isEss[d]) hFree.push_back(d);
  CUDA_CHECK(cudaMalloc(&d_freeDof, hFree.size() * sizeof(int)));
  CUDA_CHECK(cudaMemcpy(d_freeDof, hFree.data(), hFree.size() * sizeof(int),
                        cudaMemcpyHostToDevice));
}

float* build_g(const Mesh& m, float eps, float nu, bool bcThesis) {
  std::vector<float> hg(m.nEss);
  for (int i = 0; i < m.nEss; ++i) {
    int dof = m.hEssDOF[i];
    int comp = dof / m.nVerts;        // 0=x, 1=y
    int v = dof % m.nVerts;
    float x = m.hx[v], y = m.hy[v];
    if (comp == 0) {
      hg[i] = bcThesis ? (nu * eps * (0.5f - x)) : (eps * x);
    } else {
      hg[i] = bcThesis ? (nu * eps * (0.5f - y)) : (-nu * eps * y);
    }
  }
  float* d_g;
  CUDA_CHECK(cudaMalloc(&d_g, m.nEss * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(d_g, hg.data(), m.nEss * sizeof(float), cudaMemcpyHostToDevice));
  return d_g;
}
