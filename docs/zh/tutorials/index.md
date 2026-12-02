# Equitorch 等变神经网络系列教程

本系列教程面向科学计算与原子体系建模开发者，按照严格的无前向悬空依赖顺序，将**群论表示与物理对称性**同 **`equitorch` 原语与网络组合**紧密结合，循序渐进地构建完整的等变深度学习体系。

## 学习路线 {#roadmap}

| 章节 | 核心理论主题 | 配套 `equitorch` 核心模块 | 动手算例与检验 |
|---|---|---|---|
| **[第 1 章：对称性与群等变性基础](01_symmetry_and_equivariance.md)** | 群作用、等变交换图；$SO(2)$ / $SO(3)$ / $O(3)$ 物理分野；真标量 `0e` vs 赝标量 `0o`、极矢量 `1o` vs 轴矢量 `1e` | `Irrep`, `Irreps`, `IrrepsO2`, `FromEuc`, `ToEuc`, `ZRotation`, `RepresentationMatrix`, `RepresentationAction`, `RepresentationMatrixO2`, `RepresentationActionO2` | **Ex 1.1**：$\mathrm{H_2O}$ 旋转交换图数值检验<br>**Ex 1.2**：手性四面体与镜像反演区分 $SO(3)$ 与 $O(3)$ |
| **[第 2 章：图数据、径向展开与消息传递](02_molecular_graphs_and_radials.md)** | 截断半径有向图与可微边几何；Bessel / Gaussian / Chebyshev 径向基；平滑截断包络与力连续性；纯径向 MPNN 及其角向退化盲区 | `load_qm9`, `SpeciesTable`, `prepare_edge_domain`, `edge_geometry`, `RadialBasis`, `PolynomialCutoff`, `XPLORCutoff`, `RadialFeatures`, `ScatterSum`, `ScatterSoftmax` | **Ex 2.1**：QM9 分子建图与平移不变性验证<br>**Ex 2.2**：双原子跨过 $r_{\mathrm{cut}}$ 时的力跳变实验<br>**Ex 2.3**：纯距离 MPNN 与等键长不同键角反例 |
| **[第 3 章：$SO(3)/O(3)$ 表示、单输入算子与不变函数](03_so3_representations_and_operators.md)** | 实球谐列向量（`y/z/x` 顺序）；基础副本 $\mu$ 与独立通道 $C$ 正交分离；Schur 引理与分块对角线性；三类不变量；门控与等变归一化 | `ChanneledIrreps`, `SphericalHarmonics`, `ToSphericalGrid`, `PerIrrepLinear`, `DegreeChannelLinear`, `SplitIrreps`, `TensorDot`, `TensorNorm`, `Gate`, `EquivariantNorm` | **Ex 3.1**：实球谐的 $O(3)$ 旋转/反演等变检验<br>**Ex 3.2**：提取雅可比矩阵验证 Schur 分块结构<br>**Ex 3.3**：`Gate` 与逐分量 `SiLU` 的旋转等变误差对比 |
| **[第 4 章：$SO(3)/O(3)$ 张量积与二阶/自旋张量读出](04_tensor_product_and_readouts.md)** | Clebsch–Gordan 耦合与路径/通道分离（`uuu`/`u1u`/`uu1`）；无权与加权张量积；二阶张量编码与 Young 划分；Pauli 自旋 `0e + 1e` 与耦合 irreps 空间掩码读出 | `TensorProductPlan`, `FullTensorProduct`, `TensorProduct`, `TensorProductMessage`, `IrrepsProduct`, `IrrepsFactorize`, `Rank2TensorReadout`, `OrbitalExpansion`, `OperatorBlockReadout`, `spin_matrix_to_irreps`, `irreps_to_spin_matrix`, `reverse_edge_rows` | **Ex 4.1**：`1o ⊗ 1o` 拆解与方向等变 MPNN 分辨键角<br>**Ex 4.2**：$3\times 3$ 极化率分解与 $p\text{-}d$ 轨道块展开<br>**Ex 4.3**：$2O\times 2O$ 自旋块编解码及 `OrbitalExpansion` / `OperatorBlockReadout` irreps 掩码读出 |
| **[第 5 章：$O(2)/SO(2)$ 表示、边轴对齐与 `mmax` 截断](05_o2_alignment_and_mmax.md)** | $SO(3)$ 张量积复杂度瓶颈；$O(2)/SO(2)$ 实表示与复数线性等价性；边轴对齐、$J$-twist 与 `mmax` 频率截断保等变原理 | `IrrepO2`, `IrrepsO2`, `SO2RealIrreps`, `LinearO2` (`SO2Linear`), `TensorProductO2`, `GateO2`, `EdgeFrame`, `O3ToO2Aligned`, `O2AlignedToO3`, `AlignedSO3Convolution` | **Ex 5.1**：$O(2)$ 表示在平面旋转与反射下的矩阵作用<br>**Ex 5.2**：`SO2Linear` 与复数矩阵乘法逐位等价验证<br>**Ex 5.3**：球谐坍缩、`AlignedSO3Convolution` 与 `mmax=1` 全局 $O(3)$ 等变检验 |
| **[第 6 章：周期性边界条件（PBC）体系](06_periodic_systems.md)** | 3D/2D/1D 晶胞矩阵 $\mathbf{A}$ 与整数位移 $\mathbf{S}_e$；多镜像邻居图与等变算子零修改复用；虚应变与保守力、位力、应力自动微分读出 | `load_mp`, `radius_graph`, `prepare_edge_domain`, `edge_periodic_shifts`, `symmetric_strain`, `apply_graph_strain`, `AtomwiseAffine`, `scalar_gradients`, `ConservativeEdgeReadout` | **Ex 6.1 & 6.2**：MP 晶体多镜像边检视与晶格整数平移不变性<br>**Ex 6.3**：周期边对齐网络同时读出能量、保守力与应力并与有限差分对拍 |

## 阅读与运行环境 {#environment}

教程中所有代码块均基于项目根目录的 `uv` 环境（默认在 `torch.float64` 下验证精确数值等变误差，实际训练中可自由切换至 `torch.float32` 或混合精度）：

```bash
source .venv/bin/activate
```

开始阅读前，建议牢记 `equitorch` 的三项核心约定：

1. **实球谐基顺序**：一阶向量 $l=1$（`m = -1, 0, +1`）固定采用 **`(y, z, x)`** 顺序，与笛卡尔 `(x, y, z)` 之间通过 `FromEuc` 与 `ToEuc` 显式互转。
2. **主动变换语义**：全局坐标系固定，旋转或反演 $g$ 直接作用于原子坐标与张量特征（$\mathbf{r} \mapsto g\mathbf{r},\; x \mapsto \rho(g)x$）。
3. **重数与通道正交分离**：表示字符串中的副本数（multiplicity $\mu$）与 `ChanneledIrreps(..., C)` 中的独立通道轴 $C$ 严格正交解耦。

> 准备好后，请进入 **[第 1 章：对称性与群等变性基础](01_symmetry_and_equivariance.md)**。
