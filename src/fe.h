#pragma once
// =============================================================================
// fe.h - Shape functions & quadrature rules (compile-time constants).
//
// For a structured affine mesh, the basis-function VALUES at the Gauss points
// are identical for every element (only the Jacobian/weight differs, and that
// is constant too). So S(E, p_i) is a compile-time constant per element type.
//
// Two element types:
//   Quad : Q1 bilinear, 2x2 Gauss (4 points), |J| = h^2
//   Tri  : P1 linear,   1-point Gauss (centroid), |J| = h^2 / 2
//
// Reference quad [-1,1]^2, vertices CCW:
//   v0=(-1,-1) v1=( 1,-1) v2=( 1, 1) v3=(-1, 1)
// Shape: phi0=(1-x)(1-y)/4 phi1=(1+x)(1-y)/4 phi2=(1+x)(1+y)/4 phi3=(1-x)(1+y)/4
// =============================================================================
#include <cuda_runtime.h>

namespace fe {

// Gauss abscissa 1/sqrt(3)
__device__ __constant__ float G_INV = 0.5773502691896258f;

// ---- Number of vertices per element & quadrature points ----
static constexpr int nVpeQuad = 4;
static constexpr int nVpeTri  = 3;
static constexpr int nQuadQuad = 4;
static constexpr int nQuadTri  = 1;

// ---- Quad: shape fn values at the 4 Gauss points -----------------------------
// S[q*4 + k] = phi_k at gauss point q.  q in {0..3}, k in {0..3}.
// Gauss pts (x,y): {(-g,-g),(g,-g),(g,g),(-g,g)}
__device__ __forceinline__ void quad_shape(int q, float s[4]) {
  const float g = G_INV;
  float gx, gy;
  switch (q) {
    case 0: gx = -g; gy = -g; break;
    case 1: gx =  g; gy = -g; break;
    case 2: gx =  g; gy =  g; break;
    default: gx = -g; gy =  g; break;
  }
  s[0] = 0.25f * (1.0f - gx) * (1.0f - gy);
  s[1] = 0.25f * (1.0f + gx) * (1.0f - gy);
  s[2] = 0.25f * (1.0f + gx) * (1.0f + gy);
  s[3] = 0.25f * (1.0f - gx) * (1.0f + gy);
}

// Gauss weight per point (always 1 for 2x2 rule on [-1,1]^2)
__device__ __forceinline__ float quad_weight(int /*q*/) { return 1.0f; }

// ---- Tri: shape fn values at the single Gauss point (centroid) ---------------
// Barycentric (1/3,1/3,1/3) -> all shape fns = 1/3.
__device__ __forceinline__ void tri_shape(int /*q*/, float s[3]) {
  s[0] = 1.0f / 3.0f;
  s[1] = 1.0f / 3.0f;
  s[2] = 1.0f / 3.0f;
}
__device__ __forceinline__ float tri_weight(int /*q*/) { return 0.5f; }

// ============================================================================
// Element-pair dense block assembly / fused matvec (shared math).
//
// Pair DOF layout (blk-major, component-major within block):
//   x_e[blk*2*nVpe + comp*nVpe + i]
//     blk  in {0=E, 1=E'}
//     comp in {0=x, 1=y}
//     i    in {0..nVpe-1}  (vertex local index)
//   global DOF = W[blk*nVpe + i] + comp*nVerts
//
// For a quadrature-point pair (i on E, j on E'):
//   S_i[k] = shape k at gauss pt i of E
//   S_j[k] = shape k at gauss pt j of E'
//   M : nVpe x nVpe boolean, M[a][b] = 1 iff W_E[a] == W_E'[b]
//   L[a] = S_i[a] - (M S_j)[a]      (shape diff for E block)
//   R[b] = (M^T S_i)[b] - S_j[b]    (shape diff for E' block)
//   sd[blk][i] = blk==0 ? L[i] : R[i]
//   q = (p_i - p'_j) / ||p_i - p'_j||   (2-vector unit bond)
//   contribution: A += omega * (sd (x) q) (sd (x) q)^T   (rank-1, 16x16 for quad)
//
// Fused matvec (PAMF): y_e[blk,comp,i] += omega * sd[blk][i] * q[comp] * s
//   where s = sum_{blk',i'} sd[blk'][i'] * (q0*x_e[blk',0,i'] + q1*x_e[blk',1,i'])
// ============================================================================

// Decode (M S_j)[i] and (M^T S_i)[j] branchlessly.
// M bit (a*nVpe + b) = 1 iff shared. Each row has <=1 nonzero.
template <int NVPE>
__device__ __forceinline__ void apply_M(const uint32_t M,
                                        const float Sj[NVPE],
                                        float MSj[NVPE]) {
  #pragma unroll
  for (int a = 0; a < NVPE; ++a) {
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < NVPE; ++b) {
      uint32_t bit = (M >> (a * NVPE + b)) & 1u;
      acc += bit * Sj[b];
    }
    MSj[a] = acc;
  }
}
template <int NVPE>
__device__ __forceinline__ void apply_MT(const uint32_t M,
                                         const float Si[NVPE],
                                         float MTSi[NVPE]) {
  #pragma unroll
  for (int b = 0; b < NVPE; ++b) {
    float acc = 0.0f;
    #pragma unroll
    for (int a = 0; a < NVPE; ++a) {
      uint32_t bit = (M >> (a * NVPE + b)) & 1u;
      acc += bit * Si[a];
    }
    MTSi[b] = acc;
  }
}

}  // namespace fe
