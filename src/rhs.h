#pragma once
#include <cuda_runtime.h>
#include "mesh.h"

// Build free-DOF index list (complement of essential DOFs) on device.
void build_free_dof(const Mesh& m, std::vector<int>& hFree, int*& d_freeDof);

// Prescribed displacement g on essential DOFs.
//   benchmark mode (bcThesis=false): u_x = eps*x , u_y = -nu*eps*y
//   thesis mode      (bcThesis=true ): u_x = nu*eps*(0.5-x) , u_y = nu*eps*(0.5-y)
// Returns device pointer (nEss floats).
float* build_g(const Mesh& m, float eps, float nu, bool bcThesis);
