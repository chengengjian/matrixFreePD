#pragma once
#include <cuda_runtime.h>
#include <vector>
#include "mesh.h"

// Element-pair list (the "ElementPairs" task queue of the thesis).
// One entry per ordered element pair (E, E') with centroid distance <= delta
// (E == E' included).  Stored SoA for coalesced device access.
struct PairList {
  int K = 0;
  int nVpe = 0;
  int nQuad = 0;

  // host
  std::vector<int>      hW;     // [K*2*nVpe]  global vertex ids: [E verts | E' verts]
  std::vector<uint32_t> hM;     // [K]         liaison bitmap
  std::vector<float>    hpx, hpy;   // [K*nQuad]  E's physical quad-point coords
  std::vector<float>    hpxp, hyp;  // [K*nQuad]  E' physical quad-point coords
  std::vector<int>      heId, hepId;// [K]        element ids (debug / reorder)

  // device
  int*      dW = nullptr;
  uint32_t* dM = nullptr;
  float*    dpx = nullptr, *dpy = nullptr;
  float*    dpxp = nullptr, *dyp = nullptr;
};

// Build the pair list on host. Pairs ordered by (eId, epId) for scatter locality.
void build_pairs(PairList& pl, const Mesh& m, float delta);

// Copy pair SoA to device.
void pairs_to_device(PairList& pl);

void pairs_free(PairList& pl);
