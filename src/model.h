#pragma once
#include <cuda_runtime.h>
#include "mesh.h"

// Model parameters. Passed by value to CUDA kernels (kernel arguments are
// themselves placed in constant memory by the runtime, so this preserves the
// broadcast benefit without requiring -rdc / cross-TU constant symbols).
struct ModelParams {
  int   nVerts;
  int   nElem;
  int   nVpe;
  int   nQuad;
  float delta;        // horizon
  float c0;           // micromodulus constant
  float omega;        // combined per-quad-pair weight = 0.5*c0*w_i*w_j*|Je|*|Je'|
  float L;
  float h;
  int   elemTypeIsQuad; // 1 quad, 0 tri
};
