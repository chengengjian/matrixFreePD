#pragma once
#include <cuda_runtime.h>
#include <vector>

enum class ElemType { Quad, Tri };

// Mesh in Structure-of-Arrays layout (device + host mirrors).
// Vector DOF layout: component-major, vdof = v + comp*nVerts
//   (all x-DOFs first, then all y-DOFs) -> coalesced access.
struct Mesh {
  ElemType etype;
  int nVerts = 0;     // number of vertices
  int nElem = 0;      // number of elements
  int nVpe = 0;       // vertices per element (4 quad, 3 tri)
  int nDofs = 0;      // 2 * nVerts (vector)
  float L = 1.0f;     // plate side length
  float h = 0.0f;     // element size L/N

  // host SoA
  std::vector<float> hx, hy;     // [nVerts] vertex coords
  std::vector<int>   he2n;       // [nElem*nVpe] connectivity (flat)
  std::vector<float> hcx, hcy;   // [nElem] centroids
  std::vector<float> harea;      // [nElem] |J| (constant)
  std::vector<int>   hattr;      // [nElem] 1=interior, 2=boundary layer
  std::vector<int>   hEssDOF;    // essential (boundary-layer) DOF indices
  int nEss = 0;

  // device SoA
  float *d_x = nullptr, *d_y = nullptr;
  int   *d_e2n = nullptr;
  float *d_cx = nullptr, *d_cy = nullptr, *d_area = nullptr;
  int   *d_attr = nullptr;
  int   *d_essDOF = nullptr;

  int nFree() const { return nDofs - nEss; }
};

// Build a structured square plate mesh on [0,L]^2.
// Boundary layer Omega_gamma^+ = elements whose centroid is within delta of any
// domain edge. Essential DOFs = all vDOFs of boundary-layer vertices.
void build_plate(Mesh& m, int N, ElemType et, float L, float delta);

// Copy mesh SoA to device.
void mesh_to_device(Mesh& m);

void mesh_free(Mesh& m);
