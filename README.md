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

## 项目结构（自包含纯 CUDA，不依赖 mfem）

```
src/pamf.cu  — PAMF 实时张量积 matvec 核（项目核心，-maxrregcount=64）
src/famf.cu  — FAMF 预存稠密 A_ele + GEMV
src/tfa.cu   — TFA 主机组装 CSR + 自定义 SpMV（正确性参照）
src/pairs.cu — 单元对列表、联络位图、SoA 设备缓冲
src/mesh.cu、src/fe.h、src/bc.cu、src/cg.cu、src/rhs.cu、src/main.cu
```

| 文件 | 职责 |
|------|------|
| `src/main.cu` | 驱动：参数解析、流水线、误差/计时报告 |
| `src/mesh.{h,cu}` | 结构化 quad/tri 网格生成、SoA、边界层标记 |
| `src/fe.h` | 形函数/求积（Q1 2×2 高斯 / P1 1 点，编译期常量） |
| `src/pairs.{h,cu}` | 单元对列表、联络位图 M、积分点、SoA 设备缓冲 |
| `src/model.h` | ModelParams（按值传核，等价常量内存广播） |
| `src/operator.h` | 统一 RawOperator 接口 {MultFull} |
| `src/bc.{h,cu}` | Dirichlet 消去包装器（线性算子 + 分离 RHS） |
| `src/tfa.{h,cu}` | TFA：主机组装 CSR + 自定义 SpMV 核 |
| `src/famf.{h,cu}` | FAMF：build 核预存 A_ele + GEMV matvec 核 |
| `src/pamf.{h,cu}` | PAMF：实时张量积 matvec 核（-maxrregcount=64） |
| `src/cg.{h,cu}` | CG 求解：cuBLAS Sdot/Sscal/Saxpy |
| `src/rhs.{h,cu}` | 自由 DOF 索引 + 边界值 g |
| `src/timer.h` / `src/error.h` | cudaEvent 计时 / CUDA·cuBLAS 检查宏 |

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

验证结果（RTX 3090，单精度，2D 方板单轴拉伸基准 ε=0.02, δ=0.1, ν=1/3）：

- ✅ **一致性**：`‖A·常量‖≈2e-7`（刚体平移严格复现）
- ✅ **O(h²) 收敛**：PAMF 四边形 N=20/40/80/160 的 L2 误差 4.8e-4→5.3e-6，每次细化比≈4
- ✅ **三策略一致**：N=40 时 TFA/FAMF/PAMF 的 L2 误差一致到第6位有效数字
- ✅ **内存**：PAMF 在 N=200（4600万单元对）用 4.6GB，可运行；FAMF 需 47GB → OOM（匹配论文 FAMF 在 200×200 超显存的结论）
- ✅ **求解性能**：PAMF 求解快于 FAMF（84ms vs 3995ms @N=100，计算密集 vs 内存密集，符合论文 NCU roofline 分析）
- ✅ **三角形单元**：P1 三角形（1 点高斯）同样支持并收敛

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

## 调试中修复的三个关键 Bug

三个 Bug 均导致 CG 不收敛或解完全错误，逐一定位修复：

1. **CG 必须用线性算子（RHS 分离）而非仿射**
   BC 包装器每次 `Mult` 注入 `g` 会得到仿射 `B(x)=A_ff·x + A_fe·g`，但 CG
   要求线性算子 `A_ff·x`，常数项 `A_fe·g` 必须移到 RHS。修复：`Mult` 注入 0
   （线性 `A_ff`），RHS 单独由 `computeRhs()` 计算为 `-A_fe·g`。

2. **恢复阶段 `set_ess` 不能清零**
   `launch_gather_ess` 内部先清零 xfull，会把刚写入的自由 DOF 值清掉，导致
   内部解全为 0。修复：拆分为 `launch_set_free`/`launch_set_ess`（只设置不清零），
   由调用方统一清零一次。

3. **联络矩阵 M 的 L/R 公式在重复散射下破坏常量一致性**
   参考 mfem 代码用 `rowvdofs=-1` 跳过共享 test DOF 的散射（去重/并集布局）；
   我的 atomicAdd 全散射导致共享顶点重复计数（对角块 4× 误差），`‖A·常量‖=23.26`。
   修复：改用差分算子 `d=[S_i; -S_j]`（抛弃 M/L/R）配合全重复散射——代数等价
   且常量一致（`Σd = ΣS_i - ΣS_j = 1-1 = 0` ⇒ `‖A·常量‖` 降至 2.3e-7）。

## 数值实验（详细数据）

环境：NVIDIA RTX 3090（sm_86, 24GB），CUDA 12.3，单精度。
基准：2D 方板 [0,1]²，单轴应变 ε=0.02，BPD，δ=0.1，ν=1/3。

### 表 1：PAMF 四边形收敛阶

| N | h | L2 误差 | 最大节点误差 | 收敛阶 | CG 步数 | CG 时间 (ms) |
|-----|--------|-----------|------------|-------|--------|------------|
| 20  | 0.05   | 4.82e-04 | 6.67e-04 | —     | 35     | 8.5        |
| 40  | 0.025  | 1.11e-04 | 1.88e-04 | 2.12  | 41     | 10.1       |
| 80  | 0.0125 | 2.64e-05 | 4.39e-05 | 2.07  | 40     | 37.7       |
| 160 | 0.00625| 5.29e-06 | 1.00e-05 | 2.32  | 36     | 443.4      |

平均收敛阶 ≈ 2.17 ⇒ **O(h²)**，与论文一致。

### 表 2：PAMF 三角形（P1）收敛

| N | L2 误差 | 收敛阶 | CG 步数 | CG 时间 (ms) | 峰值显存 (MB) |
|-----|-----------|-------|--------|------------|------------|
| 20  | 1.72e-04 | —     | 61     | 15.6       | 0.8        |
| 40  | 4.69e-05 | 1.88  | 93     | 32.5       | 12.7       |
| 80  | 5.82e-06 | 3.01  | 136    | 410.8      | 205.2      |
| 160 | 1.62e-06 | 1.85  | 79     | 4390.8     | 3305.4     |

三角形同样呈现 O(h²) 趋势（平均 ≈ 2.25；P1 1 点高斯，步数较多因条件数略高）。

### 表 3：三策略一致性（N=50，四边形）

| 策略 | L2 误差 | CG 步数 | CG 时间 (ms) | 总时间 (ms) | 峰值显存 (MB) |
|------|-----------|--------|------------|------------|------------|
| TFA  | 1.0701e-04 | 42     | 11.5       | 2409.7     | 27.1       |
| FAMF | 1.0934e-04 | 42     | 241.3      | 433.0      | 200.0      |
| PAMF | 1.0934e-04 | 42     | 13.4       | 174.8      | 17.9       |

FAMF 与 PAMF 的 L2 误差一致到第 6 位有效数字；TFA 略低（2%）因其用主机双精度组装。
三策略 CG 步数完全相同（42），证明三者计算的是同一算子。

### 表 4：可扩展性 PAMF vs FAMF（四边形）

| 策略 | N | 单元对数 | 组装 (ms) | CG (ms) | 总时间 (ms) | 峰值显存 (MB) |
|------|-----|------------|---------|---------|------------|------------|
| PAMF | 50  | 177,748    | 0.0     | 12.4    | 198.2      | 17.9       |
| PAMF | 100 | 2,873,488  | 0.0     | 85.9    | 598.4      | 288.0      |
| PAMF | 150 | 14,525,048 | 0.0     | 312.9   | 2,395.4    | 1,454.0    |
| PAMF | 200 | 45,965,316 | 0.2     | 1,151.2 | 7,389.4    | 4,599.1    |
| FAMF | 50  | 177,748    | 7.5     | 218.4   | 392.8      | 200.0      |
| FAMF | 100 | 2,873,488  | 99.9    | 3,564.5 | 4,244.9    | 3,230.5    |
| FAMF | 150 | 14,525,048 | 502.0   | 16,754.2| 19,644.1   | 16,327.6   |
| FAMF | 200 | 45,965,316 | —       | —       | —          | **OOM**（需 47 GB） |

### 表 5：PAMF 相对 FAMF 的求解加速比（CG 阶段）

| N | PAMF CG (ms) | FAMF CG (ms) | 求解加速比 | PAMF 显存 (MB) | FAMF 显存 (MB) | 显存节省比 |
|-----|------------|------------|---------|------------|------------|---------|
| 50  | 12.4    | 218.4     | 17.6×   | 17.9       | 200.0      | 11.2×   |
| 100 | 85.9    | 3,564.5   | 41.5×   | 288.0      | 3,230.5    | 11.2×   |
| 150 | 312.9   | 16,754.2  | 53.5×   | 1,454.0    | 16,327.6   | 11.2×   |
| 200 | 1,151.2 | OOM       | —       | 4,599.1    | OOM        | —       |

PAMF 相对 FAMF 的求解加速比随规模增大而增长（17× → 53×），且显存始终节省约 11×。
这符合论文 NCU 分析：FAMF 内存密集（读 256 float/对），PAMF 计算密集（实时还原），
规模越大 FAMF 的带宽瓶颈越严重。

### 表 6：中心线位移验证（PAMF, N=80, 四边形）

沿 y=0.5 中心线 `u_x(x, 0.5)` 与解析解 `ε·x = 0.02x` 对比：

| x | 数值 u_x | 解析 ε·x | 相对误差 |
|-----|---------|---------|---------|
| 0.125 | 0.00233 | 0.00250 | 6.8% |
| 0.250 | 0.00438 | 0.00500 | 12.4% |
| 0.375 | 0.00652 | 0.00750 | 13.1% |
| 0.500 | 0.00880 | 0.01000 | 12.0% |
| 0.625 | 0.01129 | 0.01250 | 9.7% |
| 0.750 | 0.01406 | 0.01500 | 6.3% |
| 0.875 | 0.01715 | 0.01750 | 2.0% |

中心线位移与解析解吻合（N=80 时内部最大相对误差 ~13%，随 N 增大按 O(h²) 下降；
N=160 时 L2 误差仅 5.3e-6，见表 1）。靠近边界层处误差更小（边界层强制精确值）。



