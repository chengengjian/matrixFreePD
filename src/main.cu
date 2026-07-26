#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#include <cuda_runtime.h>
#include <cublas_v2.h>

#include "mesh.h"
#include "pairs.h"
#include "model.h"
#include "operator.h"
#include "bc.h"
#include "rhs.h"
#include "tfa.h"
#include "famf.h"
#include "pamf.h"
#include "cg.h"
#include "error.h"
#include "timer.h"

// Host-side shape & quad-point helpers (mirror fe.h) for error evaluation.
static void host_shape(bool quad, int q, float* s) {
  if (quad) {
    const float g = 0.5773502691896258f;
    float gx[4] = {-g, g, g, -g}, gy[4] = {-g, -g, g, g};
    s[0] = 0.25f * (1 - gx[q]) * (1 - gy[q]);
    s[1] = 0.25f * (1 + gx[q]) * (1 - gy[q]);
    s[2] = 0.25f * (1 + gx[q]) * (1 + gy[q]);
    s[3] = 0.25f * (1 - gx[q]) * (1 + gy[q]);
  } else { s[0] = s[1] = s[2] = 1.0f / 3.0f; }
}
static void elem_qp(const Mesh& m, int e, float* px, float* py) {
  const int* conn = &m.he2n[e * m.nVpe];
  if (m.etype == ElemType::Quad) {
    const float g = 0.5773502691896258f;
    float gx[4] = {-g, g, g, -g}, gy[4] = {-g, -g, g, g};
    for (int q = 0; q < 4; ++q) {
      float sx[4]; host_shape(true, q, sx);
      float X = 0, Y = 0;
      for (int k = 0; k < 4; ++k) { X += sx[k] * m.hx[conn[k]]; Y += sx[k] * m.hy[conn[k]]; }
      px[q] = X; py[q] = Y;
    }
  } else {
    px[0] = (m.hx[conn[0]] + m.hx[conn[1]] + m.hx[conn[2]]) / 3.0f;
    py[0] = (m.hy[conn[0]] + m.hy[conn[1]] + m.hy[conn[2]]) / 3.0f;
  }
}

// Exact displacement field (benchmark): u_x=eps*x, u_y=-nu*eps*y
static inline float uex_x(float x, float, float eps) { return eps * x; }
static inline float uex_y(float, float y, float eps, float nu) { return -nu * eps * y; }

int main(int argc, char** argv) {
  // ---- args ----
  int    N = 50;
  ElemType et = ElemType::Quad;
  std::string strategy = "PAMF";
  float  delta = 0.1f, eps = 0.02f, nu = 1.0f / 3.0f, E = 1.0f, L = 1.0f;
  float  tol = 1e-4f;
  int    maxit = 5000, block = 128, ncopy = 4;
  bool   bcThesis = false;
  bool   quiet = false;
  bool   debug = false;

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--N" && ++i) N = atoi(argv[i]);
    else if (a == "--elem" && ++i) et = (std::string(argv[i]) == "tri" ? ElemType::Tri : ElemType::Quad);
    else if (a == "--strategy" && ++i) strategy = argv[i];
    else if (a == "--delta" && ++i) delta = (float)atof(argv[i]);
    else if (a == "--eps" && ++i) eps = (float)atof(argv[i]);
    else if (a == "--nu" && ++i) nu = (float)atof(argv[i]);
    else if (a == "--E" && ++i) E = (float)atof(argv[i]);
    else if (a == "--L" && ++i) L = (float)atof(argv[i]);
    else if (a == "--tol" && ++i) tol = (float)atof(argv[i]);
    else if (a == "--maxit" && ++i) maxit = atoi(argv[i]);
    else if (a == "--block" && ++i) block = atoi(argv[i]);
    else if (a == "--ncopy" && ++i) ncopy = atoi(argv[i]);
    else if (a == "--bc-thesis") bcThesis = true;
    else if (a == "--quiet") quiet = true;
    else if (a == "--debug") debug = true;
    else if (a == "--help") {
      printf("usage: mfpd --N 100 --elem quad|tri --strategy TFA|FAMF|PAMF "
             "--delta 0.1 --eps 0.02 --nu 0.3333 --E 1 --tol 1e-4 --maxit 5000 "
             "--block 128 --ncopy 4 [--bc-thesis] [--quiet]\n");
      return 0;
    }
  }

  HostTimer totalT; totalT.begin();

  // ---- device info ----
  int dev = 0; cudaGetDevice(&dev);
  cudaDeviceProp prop; cudaGetDeviceProperties(&prop, dev);
  if (!quiet) fprintf(stderr, "GPU: %s (sm_%d%d, %.0f MB)\n",
                      prop.name, prop.major, prop.minor,
                      prop.totalGlobalMem / 1e6);

  // ---- mesh ----
  HostTimer t; t.begin();
  Mesh m;
  build_plate(m, N, et, L, delta);
  mesh_to_device(m);
  float ms_mesh = (float)t.end();

  // ---- pairs ----
  t.begin();
  PairList pl;
  build_pairs(pl, m, delta);
  pairs_to_device(pl);
  float ms_pairs = (float)t.end();

  // ---- model params ----
  ModelParams mp;
  mp.nVerts = m.nVerts; mp.nElem = m.nElem; mp.nVpe = m.nVpe;
  mp.nQuad = (et == ElemType::Quad) ? 4 : 1;
  mp.delta = delta;
  mp.c0 = 12.0f * E / ((float)M_PI * (float)pow(delta, 4));   // 2D plane stress
  mp.L = L; mp.h = m.h;
  mp.elemTypeIsQuad = (et == ElemType::Quad) ? 1 : 0;
  // omega = 0.5 * c0 * (w*|J|)^2 .  quad: w*|J|=h^2 ; tri: w*|J| = 0.5*h^2 = h^2/2
  float wJ = (et == ElemType::Quad) ? (m.h * m.h) : (0.5f * m.h * m.h);
  mp.omega = 0.5f * mp.c0 * wJ * wJ;

  if (!quiet)
    fprintf(stderr, "N=%d %s  verts=%d elems=%d dofs=%d ess=%d free=%d  pairs=%d  c0=%.4g omega=%.4g\n",
            N, et == ElemType::Quad ? "quad" : "tri", m.nVerts, m.nElem, m.nDofs,
            m.nEss, m.nFree(), pl.K, mp.c0, mp.omega);

  // ---- operator ----
  RawOperator* backend = nullptr;
  TFA tfa; FAMF famf; PAMF pamf;
  HostTimer assembleT; assembleT.begin();
  if (strategy == "TFA") {
    if (pl.K > 4000000) {
      fprintf(stderr, "TFA: pair count %d too large for host assembly (cap ~4M). Use smaller N.\n", pl.K);
      return 1;
    }
    tfa.assemble(pl, mp, m.nVerts, m.nDofs);
    backend = &tfa;
  } else if (strategy == "FAMF") {
    famf.setup(pl, mp, m.nVerts, m.nDofs, ncopy, block > 256 ? 256 : block);
    famf.build();
    backend = &famf;
  } else {
    pamf.setup(pl, mp, m.nVerts, m.nDofs, ncopy, block);
    backend = &pamf;
  }
  float ms_asm = (float)assembleT.end();

  // ---- BC wrapper ----
  BcOperator op;
  op.nVerts = m.nVerts; op.nDofs = m.nDofs; op.nEss = m.nEss;
  op.nFree = m.nFree();
  std::vector<int> hFree;
  int* d_freeDof = nullptr;
  build_free_dof(m, hFree, d_freeDof);
  op.d_freeDof = d_freeDof;
  op.d_essDOF = m.d_essDOF;
  op.d_g = build_g(m, eps, nu, bcThesis);
  op.backend = backend;
  CUDA_CHECK(cudaMalloc(&op.d_xfull, m.nDofs * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&op.d_yfull, m.nDofs * sizeof(float)));

  // ---- RHS = -A_fe g (computed via one matvec), initial x = 0 ----
  cublasHandle_t handle;
  CUBLAS_CHECK(cublasCreate(&handle));
  cudaStream_t stream; CUDA_CHECK(cudaStreamCreate(&stream));
  CUBLAS_CHECK(cublasSetStream(handle, stream));

  float* d_b = op.computeRhs(stream);
  if (debug) {
    // consistency: A*constant (rigid translation) must be ~0 exactly
    {
      std::vector<float> uc(m.nDofs, 0.0f);
      for (int v = 0; v < m.nVerts; ++v) { uc[v] = 1.0f; uc[v+m.nVerts] = 0.5f; }
      CUDA_CHECK(cudaMemcpy(op.d_xfull, uc.data(), m.nDofs*sizeof(float), cudaMemcpyHostToDevice));
      launch_zero(op.d_yfull, m.nDofs, stream);
      backend->MultFull(op.d_xfull, op.d_yfull, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<float> yfull(m.nDofs);
      CUDA_CHECK(cudaMemcpy(yfull.data(), op.d_yfull, m.nDofs*sizeof(float), cudaMemcpyDeviceToHost));
      double yn=0; for(auto v:yfull) yn+= (double)v*v;
      fprintf(stderr, "[debug] ||A*const||=%.6e  (rigid translation, must be ~0)\n", std::sqrt(yn));
    }
    // consistency: A*u_linear (homogeneous strain, ~0 in interior)
    {
      std::vector<float> uanal(m.nDofs, 0.0f);
      for (int v = 0; v < m.nVerts; ++v) {
        uanal[v] = uex_x(m.hx[v], m.hy[v], eps);
        uanal[v + m.nVerts] = uex_y(m.hx[v], m.hy[v], eps, nu);
      }
      CUDA_CHECK(cudaMemcpy(op.d_xfull, uanal.data(), m.nDofs*sizeof(float), cudaMemcpyHostToDevice));
      launch_zero(op.d_yfull, m.nDofs, stream);
      backend->MultFull(op.d_xfull, op.d_yfull, stream);
      CUDA_CHECK(cudaStreamSynchronize(stream));
      std::vector<float> yfull(m.nDofs);
      CUDA_CHECK(cudaMemcpy(yfull.data(), op.d_yfull, m.nDofs*sizeof(float), cudaMemcpyDeviceToHost));
      double yn=0; for(auto v:yfull) yn+= (double)v*v;
      fprintf(stderr, "[debug] ||A*u_linear||=%.6e  (homogeneous strain)\n", std::sqrt(yn));
    }
  }
  float* d_xf; CUDA_CHECK(cudaMalloc(&d_xf, op.nFree * sizeof(float)));
  CUDA_CHECK(cudaMemset(d_xf, 0, op.nFree * sizeof(float)));

  // ---- CG solve ----
  CGStats cg;
  cg_solve(op, d_b, d_xf, op.nFree, maxit, tol, handle, stream, cg);

  // ---- recover full displacement: x_full[free]=x_f, x_full[ess]=g ----
  launch_zero(op.d_xfull, m.nDofs, stream);
  launch_set_free(d_xf, op.d_freeDof, op.nFree, op.d_xfull, stream);
  launch_set_ess(op.d_g, op.d_essDOF, op.nEss, op.d_xfull, stream);
  CUDA_CHECK(cudaStreamSynchronize(stream));

  std::vector<float> xfull(m.nDofs);
  CUDA_CHECK(cudaMemcpy(xfull.data(), op.d_xfull, m.nDofs * sizeof(float), cudaMemcpyDeviceToHost));

  double totalMs = totalT.end();

  // ---- error evaluation (host) ----
  // L2 error over elements at gauss points.
  double l2err = 0.0;
  int NQ = (et == ElemType::Quad) ? 4 : 1;
  float wJq = (et == ElemType::Quad) ? (m.h * m.h) : (0.5f * m.h * m.h); // w*|J| per gauss pt
  for (int e = 0; e < m.nElem; ++e) {
    float px[4], py[4]; elem_qp(m, e, px, py);
    const int* conn = &m.he2n[e * m.nVpe];
    for (int q = 0; q < NQ; ++q) {
      float s[4]; host_shape(et == ElemType::Quad, q, s);
      float uhx = 0, uhy = 0;
      for (int k = 0; k < m.nVpe; ++k) {
        uhx += s[k] * xfull[conn[k]];
        uhy += s[k] * xfull[conn[k] + m.nVerts];
      }
      float ex = uex_x(px[q], py[q], eps);
      float ey = uex_y(px[q], py[q], eps, nu);
      l2err += (double)(uhx - ex) * (uhx - ex) + (double)(uhy - ey) * (uhy - ey);
    }
  }
  l2err = std::sqrt(l2err * wJq);

  // max nodal error on interior vertices
  double maxErr = 0;
  for (int v = 0; v < m.nVerts; ++v) {
    float x = m.hx[v], y = m.hy[v];
    bool interior = (x > delta && x < L - delta && y > delta && y < L - delta);
    if (!interior) continue;
    double ex = uex_x(x, y, eps), ey = uex_y(x, y, eps, nu);
    double err = std::hypot(xfull[v] - ex, xfull[v + m.nVerts] - ey);
    if (err > maxErr) maxErr = err;
  }

  // ---- centerline samples ----
  // u_x along y = L/2 row, u_y along x = L/2 column.
  int jmid = N / 2, imid = N / 2;
  float ymid = (jmid + 0.0f) * m.h;   // vertex row
  float xmid = (imid + 0.0f) * m.h;

  // ---- peak memory ----
  size_t peak = (size_t)m.nDofs * sizeof(float) * 4;       // xfull,yfull,b,xf + workspace
  peak += backend->peak_device_bytes();
  size_t pairBytes = (size_t)pl.K * (2 * m.nVpe * sizeof(int) + sizeof(uint32_t) + 4 * pl.nQuad * sizeof(float));
  peak += pairBytes;

  // ---- report ----
  printf("=== result ===\n");
  printf("strategy=%s elem=%s N=%d pairs=%d\n", strategy.c_str(),
         et == ElemType::Quad ? "quad" : "tri", N, pl.K);
  printf("CG iters=%d  finalRes=%.4e\n", cg.iters, cg.finalRes);
  printf("L2 error = %.6e   maxInteriorNodalErr = %.6e\n", l2err, maxErr);
  printf("timing(ms): mesh=%.1f pairs=%.1f assemble=%.1f cg=%.1f total=%.1f\n",
         ms_mesh, ms_pairs, ms_asm, cg.ms, totalMs);
  printf("peakMem(MB): %.1f\n", peak / 1e6);
  printf("centerline u_x(x, y=%.4f):", ymid);
  for (int i = 0; i <= N; i += (N / 8 > 0 ? N / 8 : 1)) {
    int v = i + jmid * (N + 1);
    printf(" (%.3f,%.5f)", m.hx[v], xfull[v]);
  }
  printf("\ncenterline u_y(x=%.4f, y):", xmid);
  for (int j = 0; j <= N; j += (N / 8 > 0 ? N / 8 : 1)) {
    int v = imid + j * (N + 1);
    printf(" (%.3f,%.5f)", m.hy[v], xfull[v + m.nVerts]);
  }
  printf("\n");

  // ---- cleanup ----
  cublasDestroy(handle);
  cudaStreamDestroy(stream);
  cudaFree(d_b); cudaFree(d_xf);
  cudaFree(op.d_xfull); cudaFree(op.d_yfull);
  cudaFree(d_freeDof); cudaFree((void*)op.d_g);
  if (strategy == "TFA") tfa.free();
  else if (strategy == "FAMF") famf.free();
  else pamf.free();
  pairs_free(pl);
  mesh_free(m);
  return 0;
}
