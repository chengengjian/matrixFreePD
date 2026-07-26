# matrixFreePD — 近场动力学的无矩阵有限元方法 (CUDA)

Reimplementation of Chapter 5 of the PhD thesis *"近场动力学的无矩阵有限元方法"*
(Matrix-free Finite Element Method for Peridynamics).

Bond-based Peridynamics (BPD) 2D Dirichlet boundary-value model, solved on the GPU
with a matrix-free Conjugate Gradient method. Three assembly strategies are
implemented and compared, matching the thesis §5.5 benchmark (2D square-plate
uniaxial tension):

| Strategy | Description |
|----------|-------------|
| **TFA**  | Traditional Fully Assembly — assemble global sparse CSR, SpMV. Baseline (Ch4). |
| **FAMF** | Fully-Assembly Matrix-Free — precompute & store every element-pair dense `A_ele`, per-iteration Gather+GEMV+Scatter. |
| **PAMF** | Partial-Assembly Matrix-Free — store only pair parameters (DOF indices, liaison bitmap, quad points); recompute `A_ele·x_e` on the fly via the tensor-product form. **Core contribution.** |

Both **quadrilateral (Q1)** and **triangle (P1)** elements are supported.

## Build

Requires CUDA Toolkit (nvcc 12+) and a C++17 host compiler (MSVC on Windows).

**Recommended (Windows):** use the bundled `do_build.bat` (compiles each `.cu`
directly with nvcc, sidestepping a CMake+Ninja+nvcc response-file quoting issue
with MSVC's `-Fd` flag):

```bat
do_build.bat          # produces build_direct\mfpd.exe
```

**CMake (alternative):**

```bash
cmake -S . -B build -DCMAKE_CUDA_ARCHITECTURES=86      # RTX 3090 = 86; Turing=75, Ada=89
cmake --build build --config Release
```
(If the CMake/Ninja build fails with `nvcc fatal: A single input file is required`,
set `CMAKE_MSVC_DEBUG_INFORMATION_FORMAT=Embedded` or use `do_build.bat`.)

## Run

```bash
# single run
./build_direct/mfpd.exe --N 100 --elem quad --strategy PAMF --delta 0.1 --eps 0.02 --tol 1e-4

# full benchmark sweep
bash bench/run_benchmark.sh
```

Options: `--N` (mesh resolution), `--elem quad|tri`, `--strategy TFA|FAMF|PAMF`,
`--delta`, `--eps`, `--nu`, `--E`, `--tol`, `--maxit`, `--block`, `--ncopy`,
`--bc-thesis` (use the thesis' literal BC formula), `--quiet`.

## Method (summary)

Discrete stiffness tensor (Ch5 Eq. weakform5.1) over Gauss-quadrature point pairs:

```
Â = Σ_{E,E'} Σ_{p∈Q(E)} Σ_{p'∈Q(E')} ω·(φ(p)-φ(p')) (q⊗q) (φ(p)-φ(p'))^T
```

Element-pair stiffness in tensor-product / low-rank form (Eq 5.5/5.7):

```
A(E,E') = Σ_{i,j} ω_s · [L,R]^T (q⊗q) [L,R]
  L = S_i - M·S_j ,  R = M^T·S_i - S_j ,  q = (p_i - p'_j)/‖p_i - p'_j‖
```

`M` is the liaison (shared-DOF) bitmap; `W` maps element-local to global DOFs.
PAMF fuses the mat-vec into the quadrature loop — `A_ele` is never materialized.

## Validation

Benchmark: 2D isotropic square plate, uniaxial strain ε=0.02, BPD, δ=0.1, ν=1/3
(BPD constraint). Dirichlet displacement BC on the boundary layer Ω_γ⁺.
Analytical field `u_x = ε·x`, `u_y = -ν·ε·y` (a BPD homogeneous solution).

Achieved results (RTX 3090, single precision):

- **Consistency:** `‖A·const‖ ≈ 2e-7` (rigid translation reproduced — operator is
  constant-consistent, as required for a correct PD stiffness).
- **Convergence (PAMF, quad):** L2 error 4.8e-4 → 1.1e-4 → 2.6e-5 → 5.3e-6 for
  N = 20/40/80/160 — ratio ≈ 4× per refinement ⇒ **O(h²)**, matching the thesis.
- **Cross-strategy agreement (N=40):** TFA/FAMF/PAMF L2 errors identical to 6
  significant figures (1.1077e-4) — the three backends compute the same operator.
- **Memory (N=200, 46M pairs):** PAMF 4.6 GB (fits); FAMF needs 47 GB (**OOM**,
  matching the thesis FAMF-exceeds-memory result at 200×200).
- **Solve timing (N=100, CG only):** PAMF 84 ms, FAMF 3995 ms, TFA 38 ms.
  PAMF (compute-bound) ≫ FAMF (memory-bound) as predicted by the thesis NCU
  roofline analysis. TFA's disadvantage is its **assembly** cost (host hash-map
  CSR build dominates total time), which is exactly what the matrix-free methods
  avoid — motivating PAMF/FAMF.
- Triangle (P1) element also supported and converges.

`--debug` prints the consistency probes; `--bc-thesis` switches to the thesis'
literal BC formula.

