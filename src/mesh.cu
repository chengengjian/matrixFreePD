#include "mesh.h"
#include "error.h"
#include <cmath>

void build_plate(Mesh& m, int N, ElemType et, float L, float delta) {
  m.etype = et;
  m.L = L;
  m.h = L / N;

  if (et == ElemType::Quad) {
    m.nVpe = 4;
    m.nElem = N * N;
    m.nVerts = (N + 1) * (N + 1);
  } else {
    m.nVpe = 3;
    m.nElem = 2 * N * N;          // two triangles per quad cell
    m.nVerts = (N + 1) * (N + 1); // shared vertices
  }
  m.nDofs = 2 * m.nVerts;

  m.hx.resize(m.nVerts);
  m.hy.resize(m.nVerts);
  m.he2n.resize(m.nElem * m.nVpe);
  m.hcx.resize(m.nElem);
  m.hcy.resize(m.nElem);
  m.harea.resize(m.nElem);
  m.hattr.assign(m.nElem, 1);

  // vertices
  for (int j = 0; j <= N; ++j)
    for (int i = 0; i <= N; ++i) {
      int v = i + j * (N + 1);
      m.hx[v] = (float)i * m.h;
      m.hy[v] = (float)j * m.h;
    }

  auto vid = [&](int i, int j) { return i + j * (N + 1); };

  if (et == ElemType::Quad) {
    float area = m.h * m.h;
    int e = 0;
    for (int j = 0; j < N; ++j)
      for (int i = 0; i < N; ++i) {
        // CCW: BL, BR, TR, TL
        m.he2n[e * 4 + 0] = vid(i, j);
        m.he2n[e * 4 + 1] = vid(i + 1, j);
        m.he2n[e * 4 + 2] = vid(i + 1, j + 1);
        m.he2n[e * 4 + 3] = vid(i, j + 1);
        m.hcx[e] = (i + 0.5f) * m.h;
        m.hcy[e] = (j + 0.5f) * m.h;
        m.harea[e] = area;
        ++e;
      }
  } else {
    float area = 0.5f * m.h * m.h;
    int e = 0;
    for (int j = 0; j < N; ++j)
      for (int i = 0; i < N; ++i) {
        int v0 = vid(i, j), v1 = vid(i + 1, j), v2 = vid(i + 1, j + 1), v3 = vid(i, j + 1);
        // triangle 1: v0,v1,v2
        m.he2n[e * 3 + 0] = v0; m.he2n[e * 3 + 1] = v1; m.he2n[e * 3 + 2] = v2;
        m.hcx[e] = (m.hx[v0] + m.hx[v1] + m.hx[v2]) / 3.0f;
        m.hcy[e] = (m.hy[v0] + m.hy[v1] + m.hy[v2]) / 3.0f;
        m.harea[e] = area;
        ++e;
        // triangle 2: v0,v2,v3
        m.he2n[e * 3 + 0] = v0; m.he2n[e * 3 + 1] = v2; m.he2n[e * 3 + 2] = v3;
        m.hcx[e] = (m.hx[v0] + m.hx[v2] + m.hx[v3]) / 3.0f;
        m.hcy[e] = (m.hy[v0] + m.hy[v2] + m.hy[v3]) / 3.0f;
        m.harea[e] = area;
        ++e;
      }
  }

  // boundary-layer attribute: centroid within delta of any domain edge
  for (int e = 0; e < m.nElem; ++e) {
    float cx = m.hcx[e], cy = m.hcy[e];
    if (cx < delta || cx > L - delta || cy < delta || cy > L - delta)
      m.hattr[e] = 2;
  }

  // essential DOFs: all vDOFs of vertices belonging to any boundary-layer element
  std::vector<char> isEssV(m.nVerts, 0);
  for (int e = 0; e < m.nElem; ++e)
    if (m.hattr[e] == 2)
      for (int k = 0; k < m.nVpe; ++k)
        isEssV[m.he2n[e * m.nVpe + k]] = 1;
  m.hEssDOF.clear();
  for (int v = 0; v < m.nVerts; ++v)
    if (isEssV[v]) {
      m.hEssDOF.push_back(v);             // x-comp
      m.hEssDOF.push_back(v + m.nVerts);  // y-comp
    }
  m.nEss = (int)m.hEssDOF.size();
}

void mesh_to_device(Mesh& m) {
  CUDA_CHECK(cudaMalloc(&m.d_x, m.nVerts * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&m.d_y, m.nVerts * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&m.d_e2n, m.nElem * m.nVpe * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&m.d_cx, m.nElem * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&m.d_cy, m.nElem * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&m.d_area, m.nElem * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&m.d_attr, m.nElem * sizeof(int)));
  CUDA_CHECK(cudaMalloc(&m.d_essDOF, m.nEss * sizeof(int)));

  CUDA_CHECK(cudaMemcpy(m.d_x, m.hx.data(), m.nVerts * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_y, m.hy.data(), m.nVerts * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_e2n, m.he2n.data(), m.nElem * m.nVpe * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_cx, m.hcx.data(), m.nElem * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_cy, m.hcy.data(), m.nElem * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_area, m.harea.data(), m.nElem * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_attr, m.hattr.data(), m.nElem * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(m.d_essDOF, m.hEssDOF.data(), m.nEss * sizeof(int), cudaMemcpyHostToDevice));
}

void mesh_free(Mesh& m) {
  cudaFree(m.d_x); cudaFree(m.d_y); cudaFree(m.d_e2n);
  cudaFree(m.d_cx); cudaFree(m.d_cy); cudaFree(m.d_area);
  cudaFree(m.d_attr); cudaFree(m.d_essDOF);
  m.d_x = m.d_y = nullptr;
  m.d_e2n = nullptr;
  m.d_cx = m.d_cy = m.d_area = nullptr;
  m.d_attr = m.d_essDOF = nullptr;
}
