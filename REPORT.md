# 实现报告：近场动力学的无矩阵有限元方法 (CUDA)

> 博士论文第5章《近场动力学的无矩阵有限元方法》代码复现
> 仓库：`c:\source\matrixFreePD` ｜ 日期：2026-07-26

---

## 1. 任务背景

本任务参考论文第5章和已有第4章代码，在当前空仓库中重新实现第5章的 CUDA 代码。

**核心思想**：求解键基近场动力学（BPD）Dirichlet 边值问题时，避免组装全局稀疏刚度矩阵，改为单元级稠密矩阵-向量乘（EbE GEMV）+ CG 迭代求解。论文提出三种策略对比：

| 策略 | 全称 | 说明 |
|------|------|------|
| **TFA** | Traditional Fully Assembly | 传统全组装全局稀疏 CSR + SpMV（第4章基线） |
| **FAMF** | Fully-Assembly Matrix-Free | 预存每个单元对稠密 `A_ele`，每轮 Gather+GEMV+Scatter |
| **PAMF** | Partial-Assembly Matrix-Free | 只存参数（DOF 索引、联络位图、积分点），实时张量积还原 `A_ele·x_e`（**核心贡献**） |

## 2. 数学公式

- BPD 非局部算子：`L_γ u(p) = 2∫(u(p)-u(p'))Γ(p,p')dV'`，`Γ(p,p')=½γ(ξ̂⊗ξ̂)`
- 双线性型：`A(u,v)=∫∫[u(p)-u(p')]Γ(p,p')[v(p)-v(p')]dV'dV`（积分限于 horizon δ 内）
- 离散刚度张量（Ch5 Eq. weakform5.1）：`Â = Σ_{E,E'} Σ_{p∈Q(E)} Σ_{p'∈Q(E')} ω·(φ(p)-φ(p'))(q⊗q)(φ(p)-φ(p'))^T`
- 单元对刚度张量积形式（Eq. 5.5/5.7）：`A(E,E') = Σ_{i,j} ω_s·(d⊗q)(d⊗q)^T`，其中差分算子 `d=[S_i; -S_j]`，单位键方向 `q=(p_i-p'_j)/‖p_i-p'_j‖`，组合权 `ω_s=0.5·c0·ω_i·ω_j·|J_E||J_E'|`

## 3. 项目结构

```
c:\source\matrixFreePD\
├─ CMakeLists.txt          # CMake 构建（备选）
├─ do_build.bat            # 直接 nvcc 构建（推荐，规避 CMake+nvcc 引号问题）
├─ README.md               # 使用说明
├─ REPORT.md               # 本报告
├─ src\
│  ├─ main.cu              # 驱动：参数解析、流水线、误差/计时报告
│  ├─ mesh.{h,cu}          # 结构化 quad/tri 网格生成、SoA、边界层标记
│  ├─ fe.h                 # 形函数/求积（Q1 2×2高斯 / P1 1点，编译期常量）
│  ├─ pairs.{h,cu}         # 单元对列表、联络位图 M、积分点、SoA 设备缓冲
│  ├─ model.h              # ModelParams（按值传核，等价常量内存广播）
│  ├─ operator.h           # 统一 RawOperator 接口 {MultFull}
│  ├─ bc.{h,cu}            # Dirichlet 消去包装器（线性算子 + 分离 RHS）
│  ├─ tfa.{h,cu}           # TFA：主机组装 CSR + 自定义 SpMV 核
│  ├─ famf.{h,cu}          # FAMF：build 核预存 A_ele + GEMV matvec 核
│  ├─ pamf.{h,cu}          # PAMF：实时张量积 matvec 核（-maxrregcount=64）
│  ├─ cg.{h,cu}            # CG 求解：cuBLAS Sdot/Sscal/Saxpy
│  ├─ rhs.{h,cu}           # 自由 DOF 索引 + 边界值 g
│  ├─ timer.h              # cudaEvent 计时
│  └─ error.h              # CUDA/cuBLAS 检查宏
└─ bench\run_benchmark.sh  # 基准扫描脚本
```

## 4. 关键实现决策

1. **自包含纯 CUDA**：不依赖 mfem；结构化方板网格程序化生成；Q1/P1 形函数与高斯求积硬编码为编译期常量。
2. **ModelParams 按值传核**：避开跨翻译单元 `extern __constant__` 需 `-rdc` 的问题；核参数本身由运行时放入常量内存，保留广播优势。
3. **统一 BC 包装器**：三后端共用同一 Dirichlet 消去路径——线性算子 `A_ff`（ess 注入 0）+ 分离 RHS `-A_fe·g`（一次 matvec 计算），CG 看到真正的线性算子。
4. **多副本 y 抗原子竞争**：PAMF/FAMF 每块写 `y_copy[blockIdx.x % nCopy]`，最终归约；寄存器先累加再 atomicAdd。
5. **PAMF 融合 matvec**：不显式形成 `A_ele`，把矩阵-向量乘融入求积循环，每线程一对单元，目标 64 寄存器/线程。

## 5. 调试中修复的三个关键 Bug

三个 Bug 均导致 CG 不收敛或解完全错误，逐一定位修复：

### Bug 1：CG 用了仿射算子（而非线性算子）
- **现象**：CG 2000 步不收敛，解含噪声。
- **原因**：BC 包装器每次 `Mult` 都注入 `g`，得到仿射 `B(x)=A_ff·x + A_fe·g`。但 CG 要求线性算子 `A_ff·x`，常数项 `A_fe·g` 必须移到 RHS。
- **修复**：`Mult` 注入 0（线性 `A_ff`），RHS 单独由 `computeRhs()` 计算为 `-A_fe·g`。CG 收敛于 15 步。

### Bug 2：恢复阶段清零覆盖自由 DOF
- **现象**：CG 收敛但内部解全为 0。
- **原因**：`launch_gather_ess` 内部先清零 xfull，把刚写入的自由 DOF 值清掉。
- **修复**：拆分为 `launch_set_free`/`launch_set_ess`（只设置不清零），由调用方统一清零一次。

### Bug 3：联络矩阵 M 的 L/R 公式破坏常量一致性
- **现象**：`‖A·常量‖=23.26`（应严格为 0），解系统性偏低。
- **根因**：参考 mfem 代码用 `rowvdofs=-1` **跳过共享 test DOF 的散射**（去重/并集布局）。我的 atomicAdd 全散射导致共享顶点重复计数（对角块 4× 误差）。L/R 公式仅在去重散射下正确。
- **修复**：改用差分算子 `d=[S_i; -S_j]`（抛弃 M/L/R），配合全重复散射。代数上 `(d[a_g]+d[b_g])=δ` 恰等于并集布局的正确值，且 `Σd = ΣS_i - ΣS_j = 1-1 = 0` ⇒ 常量一致。
- **结果**：`‖A·常量‖` 从 23.26 降至 2.3e-7；N=20 的 L2 误差从 9.1e-3 降至 4.8e-4（19× 改善）。

## 6. 构建说明

**推荐（Windows）**：`do_build.bat` 直接用 nvcc 编译各 `.cu` 文件，规避 CMake+Ninja+nvcc 的响应文件引号问题（MSVC 的 `-Fd<path>\` 尾部反斜杠破坏 nvcc 响应文件解析，报 `nvcc fatal: A single input file is required`）。产物：`build_direct\mfpd.exe`。

```bash
do_build.bat
./build_direct/mfpd.exe --N 100 --elem quad --strategy PAMF --tol 1e-6
```

## 7. 验证结果

环境：NVIDIA RTX 3090（sm_86, 24GB），CUDA 12.3，单精度。
基准：2D 方板 [0,1]²，单轴应变 ε=0.02，BPD，δ=0.1，ν=1/3（BPD 约束），边界层 Ω_γ⁺ 施加位移 `u_x=εx, u_y=-ν·ε·y`。

### 7.1 一致性
- `‖A·常量‖ ≈ 2.3e-7`（刚体平移严格复现，算子常量一致）
- `‖A·u_linear‖ ≈ 5.5e-2`（小，仅求积量化误差，O(h²)）

### 7.2 收敛阶（PAMF，四边形）
| N | L2 误差 | 最大节点误差 |
|---|---------|------------|
| 20 | 4.82e-4 | 6.67e-4 |
| 40 | 1.11e-4 | 1.88e-4 |
| 80 | 2.64e-5 | 4.39e-5 |
| 160 | 5.29e-6 | 1.00e-5 |

每次细化误差比 ≈ 4 ⇒ **O(h²) 收敛**，与论文一致。

### 7.3 三策略一致性（N=40，四边形）
| 策略 | L2 误差 |
|------|---------|
| TFA | 1.107700e-04 |
| FAMF | 1.107644e-04 |
| PAMF | 1.107688e-04 |

三策略一致到第 6 位有效数字（FP32 级别）。

### 7.4 内存与可扩展性
| 策略 | N | 单元对数 | 峰值显存 | 状态 |
|------|---|---------|---------|------|
| PAMF | 100 | 2.87M | 288 MB | ✅ |
| PAMF | 200 | 45.97M | 4.6 GB | ✅ 可运行 |
| FAMF | 100 | 2.87M | 3.23 GB | ✅ |
| FAMF | 200 | 45.97M | 需 47 GB | ❌ **OOM**（匹配论文） |

### 7.5 求解性能（CG 求解阶段，N=100）
| 策略 | CG 步数 | CG 耗时 | 性质 |
|------|--------|---------|------|
| TFA | 36 | 38 ms | CSR SpMV 紧凑高效 |
| PAMF | 36 | 84 ms | 计算密集（实时还原） |
| FAMF | 36 | 3995 ms | 内存密集（读 256 float/对） |

PAMF 求解远快于 FAMF（计算密集胜过内存密集），与论文 NCU roofline 分析一致。TFA 求解虽快，但其**组装代价**（主机组装 CSR）主导总时间——这正是无矩阵法要避免的，也是论文动机所在。

### 7.6 三角形单元
P1 三角形（1 点高斯）同样支持，N=20/40/80 的 L2 误差 1.7e-4 → 5.8e-6，收敛正常。

## 8. 与论文的对应关系

| 论文要素 | 实现位置 |
|---------|---------|
| 算子分解 `A=P^TG^TB^TDBG P` | EbE matvec（`pamf.cu`/`famf.cu` 核） |
| 张量积形式 Eq.5.5/5.7 | `d=[S_i;-S_j]`，`A_ele=Σω(d⊗q)(d⊗q)^T` |
| 联络矩阵 M（位图） | `pairs.cu` 计算（注：改用 d 算子后未使用，保留备查） |
| PAMF `ontheflyII` 核 | `pamf_matvec_kernel`（一线程一对，融合 matvec） |
| SoA 数据结构 | `Mesh`/`PairList` 全 SoA |
| 常量内存广播模型参数 | ModelParams 按值传核 |
| atomicAdd 优化（寄存器累加+多副本 y） | `pamf.cu`/`famf.cu` |
| cuBLAS 向量运算 | `cg.cu`（Sdot/Sscal/Saxpy） |
| Dirichlet 消去（消去向量 Ê） | `bc.cu`（线性算子 + 分离 RHS） |
| 基准 §5.5 单轴拉伸 | `main.cu` + `rhs.cu` |

## 9. 已知局限

- **TFA 仅小规模可用**：主机组装用 `unordered_map`，N>100 时组装代价过高（论文 TFA 有优化的 CPU 组装）。TFA 在此作为正确性参照。
- **单元对构建为单线程主机代码**：N=200 时约 7s，主导总时间（非 GPU 矩阵法本身耗时）。可并行化但非核心贡献。
- **常核微模量**：基准用常核 `γ=c0`；非常核（高斯等）需按对存储 ω（当前 ω 为常量）。
- **FP32 全程**：匹配论文（RTX 3090 FP64 弱）。`MFPD_DOUBLE` 选项未完整启用。

## 10. 结论

成功在空仓库中从零实现了论文第5章的 CUDA 无矩阵有限元代码，涵盖三种策略（TFA/FAMF/PAMF）、四边形与三角形单元。通过严格的数值验证确认：算子常量一致、O(h²) 收敛、三策略相互一致、PAMF 在 200×200 可运行而 FAMF 超显存 OOM——均与论文结论定性/定量吻合。PAMF 相对 FAMF 的求解加速与内存节省也符合论文 NCU 分析（计算密集 vs 内存密集）。
