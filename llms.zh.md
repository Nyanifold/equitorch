# Equitorch LLM 使用指南（v0.2.0）

> 本文档面向使用 `equitorch`（`0.2.0`）编写代码、构建等变网络、排查问题或迁移外部模型的大语言模型（LLM）与代码智能体。
>
> - **英文版本**：[`llms.en.md`](https://raw.githubusercontent.com/Nyanifold/equitorch/main/llms.en.md)
> - **GitHub 仓库**：`https://github.com/Nyanifold/equitorch`
> - **在线文档拉取约定**：本文所有在线文档链接默认使用 `https://raw.githubusercontent.com/Nyanifold/equitorch/main/...` 以便 LLM 直接获取纯 Markdown 原文；若需在浏览器中阅读，将前缀替换为 `https://github.com/Nyanifold/equitorch/blob/main/...` 即可。

---

## 0. 全局大纲

1. **[项目定位与软件分层](#1-项目定位与软件分层)**
   - 顶层子包职责与依赖边界
   - 何时选 `core`、何时选 `nn`、何时选 `processing` / `convert`
2. **[LLM 使用本库必须遵守的核心约定与高频避坑](#2-llm-使用本库必须遵守的核心约定与高频避坑)**
   - 2.1 命名、包导入与运行环境约定
   - 2.2 对称群、主动变换、实球谐基序与角度约定（`SO(3)/O(3)` 与 `O(2)/SO(2)`）
   - 2.3 内存布局 `ir_mul`、基础副本 $\mu$ 与独立通道 `ChanneledIrreps`（与 `e3nn` 的核心差异）
   - 2.4 张量积模式（`uuu` / `u1u` / `uu1`）、路径与权重坐标约定
   - 2.5 图数据字典 `AtomicDataDict`、边方向、周期几何与物理导数约定
   - 2.6 设备/精度迁移、执行策略、高阶自动微分与等变性验证约定
3. **[按需求查阅在线文档索引（`docs/zh/`）](#3-按需求查阅在线文档索引)**
   - 3.1 入门教程与全局复用入口
   - 3.2 不可约表示、布局与耦合计划（`irreps/`）
   - 3.3 图数据契约、几何处理与物理常数（`data/`）
   - 3.4 通用等变原语（`primitives/`）
   - 3.5 共享网络组合与读出（`nn/`）
   - 3.6 参考网络架构（`networks/`）
   - 3.7 跨框架转换与等价性验证（`conversion/`）
   - 3.8 全库数学公式对照表（`math/`）
4. **[搭建自定义网络与复用参考实现的指导路径](#4-搭建自定义网络与复用参考实现的指导路径)**
   - 4.1 常见建模任务的模块选型决策表
   - 4.2 最小规范代码模板（张量原语组合 / 周期体系力与应力读出）
5. **[源码位置与实时检视 Docstring 的 Python 指令](#5-源码位置与实时检视-docstring-的-python-指令)**
   - 5.1 通用一键输出模块/类/函数签名与 Docstring 的命令模板
   - 5.2 按软件层查询源码路径与 Docstring 的速查表
   - 5.3 批量导出符号清单与按关键字搜索接口

---

## 1. 项目定位与软件分层

`equitorch` 是面向分子、晶体材料与量子化学建模的统一等变神经网络库。所有等变模块严格满足所声明对称群 $G \in \{SO(3), O(3), SO(2), O(2)\}$ 下的变换律：

$$
f_\theta\big(\rho_{\mathrm{in}}(g)x\big) = \rho_{\mathrm{out}}(g)f_\theta(x), \qquad g \in G.
$$

全库按严格的单向职责划分为以下公开子包：

| 子包 | 职责 | 典型使用边界 |
|---|---|---|
| `equitorch.constants` | 物理单位换算常数与元素周期表 | 单位换算、原子序数与化学符号/质量/半径查询 |
| `equitorch.irreps` | `O(3)/SO(3)` 与 `O(2)/SO(2)` 表示、独立通道、布局转置、张量积/缩并计划 | 声明特征变换律、校验张量尾部形状、规划路径与布局 |
| `equitorch.data` | `AtomicDataDict` 规范键名、`SpeciesTable`、全局/节点条件规范、`GraphPartition`、测试样例 | 物种编号映射、标量条件规范化、批图分段与样例加载 |
| `equitorch.processing` | 邻居图搜索、周期镜像位移、可微边几何、对称应变、轨道矩阵块打包 | 构图（离散）与固定拓扑上的可微几何/应变/矩阵拼装 |
| `equitorch.core` | 直接作用于纯张量的等变与通用原语 | 球谐、Wigner-$D$、分块线性、张量积、对称缩并、$O(2)$ 算子、$O(3)\leftrightarrow O(2)$ 对齐、径向基、网格、Scatter |
| `equitorch.nn` | 面向图与消息传递的可复用高层组件、物理/张量/哈密顿量读出（`readouts/`）与参考整网（`models/`） | 搭建自定义 GNN/Transformer、复用边坐标架/注意力/专家/低秩/读出或直接调用参考模型 |
| `equitorch.convert` | 外部框架（NequIP、Allegro、MACE、EquiformerV2/V3、eSCN、eSEN、UMA、GGNN、DPA-4、QHNet/V2、QHFlow2、DeePTB-E3）迁移与数值/高阶导数验证 | 将外部权重与输入图无损映射至 `equitorch` 并验证等价性 |

**选层原则**：
- 需要直接操控张量（不依赖字典键）时，优先使用 `equitorch.irreps` + `equitorch.core`。
- 需要图消息、边坐标架、球面注意力、条件编码、物理/张量/哈密顿量读出或整网架构时，使用 `equitorch.nn`。
- 涉及邻居表构建、周期位移、应变或轨道块打包时，先调用 `equitorch.data` 与 `equitorch.processing`，切勿在模型 `forward` 内临时硬编码搜边或物种查表。

---

## 2. LLM 使用本库必须遵守的核心约定与高频避坑

### 2.1 命名、包导入与运行环境约定

1. **严格拼写**：包名与正文始终使用 `equitorch` / `Equitorch`，**严禁拼写为 `EquiTorch`**；环境变量、内部缩写与命名空间统一使用 `eqt` / `Eqt` / `EQT`（如 `EQT_WEIGHTED_TP_GROUPING`、`EQT_TEST_DATA_DIR`、`EQT_QHFLOW2_FAIRCHEM_PATH`、`torch.ops.eqt_wigner`）。
2. **环境工具**：仓库默认使用 `uv`（Python >= 3.12），执行脚本与测试推荐 `uv run --no-sync python ...` / `uv run --no-sync pytest ...`；在只读主目录（如容器/沙箱）运行 GPU/Triton 代码时需显式设置 `TRITON_CACHE_DIR=/tmp/triton_cache`。
3. **顶层便捷导入**：常用不可约表示与核心原语可从 `equitorch` 直接导入（如 `from equitorch import Irrep, Irreps, IrrepO2, IrrepsO2, ChanneledIrreps, SphericalHarmonics, PerIrrepLinear, TensorProduct, Gate, EquivariantNorm, RadialBasis, ScatterSum, GradientOutput`），但 `IrrepsProduct` / `IrrepsFactorize`、`configure_execution` / `clear_execution_caches` 及 `representation_from_*` 需从 `equitorch.core` 导入；完整列表见 [第 5.3 节](#53-批量导出符号清单与按关键字搜索接口)。

### 2.2 对称群、主动变换、实球谐基序与角度约定

1. **主动变换语义**：全局坐标系固定，群元素 $g$ 直接作用于坐标与张量：$\mathbf{r} \mapsto g\mathbf{r}$，$x \mapsto \rho(g)x$。
2. **一阶实球谐基顺序是 `(y, z, x)` 而非 `(x, y, z)`（极高频踩坑点）**：
   - 欧氏物理向量（如 `pos`、`edge_vectors`、`forces`）始终使用笛卡尔 **`(x, y, z)`** 顺序。
   - 实球谐与 `Irreps` 内部 $l=1$ 分量（$m = -1, 0, +1$）固定使用 **`(y, z, x)`** 顺序：
     $$\mathbf{Y}^0 = (1), \qquad \mathbf{Y}^1(\hat{\mathbf{r}}) = \sqrt{3}\,(\hat{r}_y, \hat{r}_z, \hat{r}_x).$$
   - 在笛卡尔向量 `(x, y, z)` 与 $l=1$ 表示系数 `(y, z, x)` 之间互转时，**必须显式使用 `FromEuc` / `ToEuc`**（两者只做坐标重排，不施加 $\sqrt{3}$ 缩放）。
3. **`SO(3)` / `O(3)` 表示与宇称编码（`Irrep` / `Irreps`）**：
   - `Irrep(l, p)` 中：`p = +1` 表示偶宇称 `e`（真标量 `0e`、轴矢量 `1e`），`p = -1` 表示奇宇称 `o`（赝标量 `0o`、极矢量 `1o`），`p = None` 表示无宇称 `SO(3)`。
   - `Irreps` 构造时强制规范化：合并相同 `(l, p)`，按 **`l` 升序、同 `l` 时 `e < o`（`+1` 在 `-1` 之前）** 排序；字符串乱序会触发警告并自动排序。
   - **严禁在同一 `Irreps` 或同一算子中混用 `O(3)`（带宇称）与 `SO(3)`（无宇称）**。
   - 偏置仅允许施加在平凡表示（`0e` 或 `SO(3)` 的 `0`）上；门控标量 `Gate` 必须使用不变标量（`0e` 或 `SO(3)` 的 `0`）。
4. **`O(2)` / `SO(2)` 实表示与对齐约定（`IrrepO2` / `IrrepsO2`）**：
   - 主名为 `IrrepO2` / `IrrepsO2`、`LinearO2`、`TensorProductO2`、`FullTensorProductO2`、`GateO2`、`NormO2`、`O3ToO2`、`O2ToO3`、`O3ToO2Aligned`、`O2AlignedToO3`（保留 `SO2Irrep` / `SO2RealIrreps`、`SO2Linear`、`SO2TensorProduct`、`SO2RealGate`、`SO2RealNorm`、`SO3ToSO2*` 等精确别名）。
   - `m = 0` 维数为 1（`O(2)` 区分 `0e` 与 `0o`，`SO(2)` 为 `0`）；`m >= 1` 维数为 2，固定采用 **`cos/sin` 顺序**（`+m` 在前、`-m` 在后，不带 `e/o` 后缀）。
   - 仅含 `m >= 1` 时可用 `"o2:3x1 + 2x2"` / `"so2:3x1 + 2x2"` 前缀显式声明群类型；**严禁混用 `O(2)` 与 `SO(2)`**。
   - **`O(2)` 反射等变硬约束**：`O(2)` 下 `LinearO2` 强制 `mixing="real"`（禁止 `mixing="complex"` 且禁止对 `0o` 加偏置）；`GateO2` 强制 `mode="real"`；`NormO2` 含 `0o` 时禁止 `center=True`；全局 `O(3)` 对齐到局部 `O(2)` 时必须用 `O3ToO2(..., o2=True)` / `O3ToO2Aligned(..., o2=True)` 完成 $s_0 = p(-1)^l$ 奇偶拆分与 $J$-twist 标准基化。
5. **四种群（`SO(3)` / `O(3)` / `SO(2)` / `O(2)`）特殊 `Irreps` 构造速查**：

| 群 / 类型 | 特殊构造写法 | 展开结果与注意 |
|---|---|---|
| `SO(3)` 整数简写 | `Irreps(2)`、`16 * Irreps(2)` | `1x0 + 1x1 + 1x2`（无宇称，每阶 1 副本）；乘法缩放全部副本数 |
| `O(3)` 球谐自然宇称 | `Irreps.spherical(3)` | `1x0e + 1x1o + 1x2e + 1x3o`（$p_l = (-1)^l$）；可用 `32 * Irreps.spherical(3)` 扩副本 |
| `O(3)` 双宇称全覆盖 | `Irreps.both_parities(1)` | `1x0e + 1x0o + 1x1e + 1x1o`（$l=0\dots k$ 均含 `e` 与 `o` 各 1 副本） |
| `SO(3)` / `O(3)` 简写、集合与空表示 | `Irreps("0e + 1o")`、`Irreps([(4, (0, 1)), (3, "1o")])`、`Irreps([])` | 字符串可省略 `1x`（乱序会警告）；元组集合静默排序合并；空表示必须用 `Irreps([])`（`Irreps("")` 抛 `ValueError`） |
| `SO(2)` 整数简写 | `IrrepsO2(2)`（等价 `o2=False`） | `1x0 + 1x1 + 1x2`（无宇称 `SO(2)`） |
| `O(2)` 整数简写 | `IrrepsO2(2, o2=True)` | `1x0e + 1x0o + 1x1 + 1x2`（`O(2)`，裸整数 `k` 展开为 `0e + 0o + 1 + ... + k`） |
| `O(2)` / `SO(2)` 仅正频（无 `m=0`） | `IrrepsO2("o2:3x1 + 2x2")` / `IrrepsO2("3x1 + 2x2", o2=True)`<br>`IrrepsO2("so2:3x1 + 2x2")` / `IrrepsO2("3x1 + 2x2", o2=False)` | 仅含 `m >= 1` 时无前缀默认判为 `SO(2)`，声明 `O(2)` 须带 `"o2:"` 前缀或 `o2=True`；`o2=True` / `"o2:"` 下字符串和集合中禁止出现裸 `0`（须显式写 `0e`/`0o`），正频禁止写 `1e`/`1o` |
| `O(2)` / `SO(2)` 空表示 | `IrrepsO2("o2:")` / `IrrepsO2([], o2=True)`（空 `O(2)`）<br>`IrrepsO2("so2:")` / `IrrepsO2([])`（空 `SO(2)`） | 裸 `IrrepsO2("")` 抛 `ValueError`；同群支持 `+`、整数乘法 `*` 与 `.filter(...)` |
| `ChanneledIrreps` 群联动简写 | `ChanneledIrreps(4, C)`、`ChanneledIrreps(Irreps.spherical(4), C)`<br>`ChanneledIrreps(2, C, "SO2")`、`ChanneledIrreps(2, C, "O2")`<br>`ChanneledIrreps("o2:2x0e + 3x1", C)`、`ChanneledIrreps.from_actual(ir, C)` | 传整数 `k` 默认构造 `SO(3)`（不能配 `group="O3"`）；带 `"o2:"`/`"so2:"` 前缀字符串自动路由到 `IrrepsO2`，无前缀 `O(2)/SO(2)` 字符串须显式传 `group="O2"`/`"SO2"` |

6. **旋转与角度约定**：
   - 四元数顺序为 `(w, x, y, z)`；欧拉角为主动 ZYZ 约定 $R = Z(\alpha)Y(\beta)Z(\gamma)$；球坐标极角 $\theta$ 从物理 $+Z$ 起算，方位角 $\phi$ 在 $xy$ 平面从 $+X$ 朝 $+Y$ 增长。

### 2.3 内存布局 `ir_mul`、基础副本 $\mu$ 与独立通道 `ChanneledIrreps`（与 `e3nn` 的核心差异）

这是从 `e3nn` 迁移或编写新层时**最容易出错的地方**：

1. **块内轴序是 `ir_mul` = `(m, copy)`，与 `e3nn` 的 `mul_ir` = `(copy, m)` 相反**：
   - 例如 `2x1o` 在 `equitorch` 中的存储顺序是 `(y_0, y_1, z_0, z_1, x_0, x_1)`，而在 `e3nn` 中是 `(y_0, z_0, x_0, y_1, z_1, x_1)`。
   - `2x1`（`SO(2)` 正频）的存储顺序是 `(c_0, c_1, s_0, s_1)`（先全部余弦副本，再全部正弦副本）。
   - 若与 `e3nn` 交互，必须通过 `TransposeIrrepsLayout`（块内 `ir_mul` $\leftrightarrow$ `mul_ir`）和 `IrrepsOrderPlan`（来源块序重排）转换，切勿直接拼接或强行 `view`。
2. **基础副本 $\mu$ 与独立通道 $C$ 严格正交解耦，不做自动通道推断**：
   - 普通 `Irreps("4x0e + 2x1o")` 声明无独立通道轴的扁平存储 `(..., D)`（等价于 $C=1$）。
   - 带独立通道的表示**必须显式包装**为 `ChanneledIrreps(Irreps("4x0e + 2x1o"), C)`（或二元组 `(irreps, C)`），对应存储 `(..., D, C)`，概念块视图 `(..., d, mu, C)`。即使 $C=1$，`ChanneledIrreps(ir, 1)` 仍保留末尾长度 1 的通道轴。
   - 已知总实际副本数 $\nu_a = \mu_a C$ 时，使用 `ChanneledIrreps.from_actual(actual_irreps, C)` 显式拆分；库内**不会**自动取 $\gcd(\nu_a)$ 猜测通道数。
3. **核对各原语是消费扁平 `(..., D*C)` 还是 3D `(..., D, C)`**：

| 原语类别 | 普通 `Irreps` 形状 | `ChanneledIrreps(..., C)` 形状 | 关键注意 |
|---|---|---|---|
| `PerIrrepLinear` | `(..., D)` | **`(..., D * C)`（扁平！）** | 即使是 `ChanneledIrreps` 仍采用扁平末轴；与 `(..., D, C)` 衔接请用 `IrrepsReshape` |
| `PerIrrepsBilinear` | `(N, D_in)` + `(N, A)` | 不接受 `ChanneledIrreps` | `irreps_attr` 仅允许 `0e` 或 `SO(3)` `0` |
| `TensorProduct` / `FullTensorProduct`（`SO(3)/O(3)`） | 第一输入仍需 `(N, D1, 1)` | `(N, D1, C)` | 第一输入始终为 3D `(N, D1, C)`；`u1u` 第二输入与 `uu1` 输出随普通/带通道声明决定是否保留末维 `1` |
| `SymmetricContraction` | `(..., D_in, 1)` | `(..., D_in, C)` | 始终显式保留通道末轴 `C` |
| `Gate` / `EquivariantNorm` / `TensorDot` / `TensorNorm` / `RepresentationAction` / `SplitIrreps` / `O3ToO2` | `(..., D)` | `(..., D, C)` | 严格遵循构造时是否使用 `ChanneledIrreps` |
| `LinearO2` / `GateO2` / `NormO2` / `TensorProductO2` / `RepresentationActionO2` | `(..., D)` | `(..., D, C)` | 注意 `LinearO2` 与 `PerIrrepLinear` 不同：`LinearO2` 在 `ChanneledIrreps` 下保持 `(..., D, C)` |
| `IrrepsProduct` / `IrrepsFactorize` | `channeled=False`: `(..., D)` | `channeled=True`: `(..., D, C)` | 由布尔参数 `channeled` 显式声明，不按张量 rank 推断 |

### 2.4 张量积模式（`uuu` / `u1u` / `uu1`）、路径与权重坐标约定

- **`uuu`**：三端通道数均为 `C` 且逐一对应；每条副本路径持有 `(C,)` 权重（对应 `e3nn` `uuu`）。
- **`u1u`**：第二输入为单通道（如边球谐），由全部 `C` 个输出通道共享（对应 `e3nn` 中 $v=1$ 的 `uvu`）。
- **`uu1`**：两输入通道逐一对应并沿通道归约为单通道输出（对应 `e3nn` 中 $w=1$ 的 `uuw`）。
- **块路径 `paths` vs 副本路径 `copy_paths`**：
  - `paths=[(i1, i2, i3), ...]` 指定规范**块号**；`copy_paths=[(I, J, K), ...]` 指定**全局副本号**（O(2)/SO(2) 为四元组 `(..., branch)`）。
  - 权重形状为共享 `(C, P)` 或逐样本 `(N, C, P)`，其中 `P = len(tp.weight_paths)`。**外部权重生成器（如径向 MLP）必须按 `tp.weight_paths`（即 `tp.plan.copy_paths`）的精确列顺序组织输出**，不可自行臆测顺序。

### 2.5 图数据字典 `AtomicDataDict`、边方向、周期几何与物理导数约定

1. **核心规范键名**（定义于 `equitorch.data.keys`）：
   - `pos (N, 3)`、`atomic_numbers (N,)`（原子序数 $Z$）、`atom_types (N,)`（模型 `0..T-1` 行号，由 `SpeciesTable.encode` 生成）、`edge_index (2, E)`、`batch (N,)`、`ptr (B+1,)`、`cell (B, 3, 3)`（行主序晶胞矩阵）、`pbc (B, 3)` bool、`unit_shifts (E, 3)`（整数晶格镜像平移）。
   - `edge_vectors (E, 3)`、`edge_lengths (E, 1)`（注意字典契约为 `(E, 1)`，而纯张量函数 `edge_geometry` 返回 `(E,)`）。
   - 输出键：`total_energy (B,)`、`atomic_energy (N,)`、`forces (N, 3)`、`stress (B, 3, 3)`、`virial (B, 3, 3)`。
2. **有向边方向**：
   - `equitorch.processing` 与 `ScatterSum` 的默认规范为 **`edge_index[0] = src (sender)`、`edge_index[1] = dst (receiver)`**，有向位移：
     $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + \mathbf{n}_e^{\mathsf T} A_{b(s(e))}.$$
   - 部分参考网络（如 NequIP/Allegro、EquiformerV2/V3、DPA-4 SeZM）在特定字段或局部架上沿用了原论文的方向约定，复用参考网络子模块前务必核对 `docs/zh/data/dictionary_contracts.md` 与 `docs/zh/nn/edge_frames.md`。
3. **离散构图与可微几何分离（计算力与应力必读）**：
   - `ase_neighborlist`、`radius_graph`、`molecular_radius_graph` 与 `prepare_edge_domain` 用于在构图期确定离散拓扑 `(edge_index, unit_shifts)`，**不可微**。
   - 计算保守力（$-\partial E/\partial \mathbf{r}$）与应力（通过虚应变 `apply_graph_strain`）时，必须先固定离散拓扑，再在 `requires_grad=True` 的 `pos` 与对称应变张量上调用 `edge_displacements` / `edge_geometry` 进入模型前向，并用 `GradientOutput` 或 `scalar_gradients` 求导。
   - **平滑截断**：构造保守势时必须在 $r_{\mathrm{cut}}$ 处使用至少 $C^1$/$C^2$ 光滑的截断包络（如 `PolynomialCutoff`、`C3Cutoff`、`XPLORCutoff`），避免原子跨过截断半径时力跳变。

### 2.6 设备/精度迁移、执行策略、高阶自动微分与等变性验证约定

1. **禁止硬编码 `dtype` / `device`**：编写自定义层时必须从输入张量推断；运行前将模块通过 `.to(device=..., dtype=...)` 迁移至目标设备与精度。对于继承 `RebuildableExecution` 的模块（如 `TensorProduct`、`FullTensorProduct`、`TensorProductO2`、`SymmetricContraction`），`cuet` 执行后端会在 `.to()` / `_apply()` 期间按模块锚点设备与精度自动重建。
2. **执行策略与缓存**：
   - `equitorch.core.configure_execution(module, policy="auto" | "autograd")` 可在保留权重坐标的前提下切换后端；若在 CUDA 上对自定义融合核做高阶自动微分（如 HVP / 交叉二阶导）受限，可切为 `policy="autograd"`。
   - `EQT_WEIGHTED_TP_GROUPING`（默认 `1`，接受 `1/true/on` 与 `0/false/off`）控制构造期是否启用分组分段多项式执行；权重坐标与数学定义不变。
   - 合并低秩权重或导出专家权重后，调用 `equitorch.core.clear_execution_caches(module)` 清理执行缓存。
3. **等变性验证规范**：
   - 对比等变输出、梯度或 HVP 时，**禁止在表示分量轴上逐分量做 `abs(diff)`**；必须在表示维度上求 **L2 范数（`torch.norm(p=2)`）**（可复用 `equitorch.convert.base.verification.compare_tensor`）。
   - 验证维度必须非平凡：`N >= 2`、`C >= 2`、`l_max >= 1`（及 `M >= 1`），同时覆盖 `torch.float32` 与 `torch.float64`；检验 $O(3)$ 时务必包含 $\det R = -1$ 的反演/反射变换。

---

## 3. 按需求查阅在线文档索引

所有路径均以 `BASE = https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh` 为前缀（可直接 `curl` / `fetch` 读取）。

### 3.1 入门教程与全局复用入口

| 查阅目的 | 在线 Markdown 文档 |
|---|---|
| 库总览与软件分层入口 | [docs/zh/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/index.md) |
| **按任务选型与模块复用总指南（强烈推荐首读）** | [docs/zh/guide.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/guide.md) |
| 系列教程总览 | [docs/zh/tutorials/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/index.md) |
| 教程 1：对称性与群等变性基础（含 `FromEuc`/`ToEuc`、手性反演） | [docs/zh/tutorials/01_symmetry_and_equivariance.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/01_symmetry_and_equivariance.md) |
| 教程 2：分子图数据、径向基与截断连续性 | [docs/zh/tutorials/02_molecular_graphs_and_radials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/02_molecular_graphs_and_radials.md) |
| 教程 3：$SO(3)/O(3)$ 表示与单输入算子 | [docs/zh/tutorials/03_so3_representations_and_operators.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/03_so3_representations_and_operators.md) |
| 教程 4：张量积与二阶张量/哈密顿量/自旋读出 | [docs/zh/tutorials/04_tensor_product_and_readouts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/04_tensor_product_and_readouts.md) |
| 教程 5：$O(2)/SO(2)$ 边对齐与 `mmax` 截断 | [docs/zh/tutorials/05_o2_alignment_and_mmax.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/05_o2_alignment_and_mmax.md) |
| 教程 6：周期性边界条件（PBC）与虚应变应力微分 | [docs/zh/tutorials/06_periodic_systems.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/06_periodic_systems.md) |

### 3.2 不可约表示、布局与耦合计划

| 主题 | 在线 Markdown 文档 |
|---|---|
| `Irrep`、`Irreps`（$SO(3)/O(3)$ 宇称、排序、查询） | [docs/zh/irreps/o3.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/irreps/o3.md) |
| `IrrepO2`、`IrrepsO2`（$O(2)/SO(2)$ 频率、`0e`/`0o`、`cos/sin`） | [docs/zh/irreps/o2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/irreps/o2.md) |
| `ChanneledIrreps`、`channeled_coerce`（基础副本与独立通道分离） | [docs/zh/irreps/channeled.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/irreps/channeled.md) |
| `IrrepsLayout`、`IrrepsOrderPlan`、`TransposeIrrepsLayout`、`IrrepsReshape`、`SphericalLayout` | [docs/zh/irreps/layout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/irreps/layout.md) |
| `TensorProductPlan`、`TensorProductPlanO2`、`cg_couplings`、`o2_couplings`、执行分组 | [docs/zh/irreps/coupling.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/irreps/coupling.md) |

### 3.3 图数据契约、几何处理与物理常数

| 主题 | 在线 Markdown 文档 |
|---|---|
| `AtomicDataDict` 字段、`SpeciesTable`、`ConditionSpec`、`GraphPartition` | [docs/zh/data/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/data/index.md) |
| 物理单位换算常数与元素表（`equitorch.constants`） | [docs/zh/data/constants.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/data/constants.md) |
| 邻居搜索、周期位移、虚应变、统一入口 `prepare_edge_domain`、变长块打包 | [docs/zh/data/processing.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/data/processing.md) |
| **全部字典模块的键消费/写入/副作用逐项契约** | [docs/zh/data/dictionary_contracts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/data/dictionary_contracts.md) |
| 内置离线样例加载（`load_mp` / `load_qm9` / `load_all`） | [docs/zh/data/testing.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/data/testing.md) |

### 3.4 通用等变原语（`equitorch.core`）

| 主题 | 在线 Markdown 文档 |
|---|---|
| 实球谐 `SphericalHarmonics` | [docs/zh/primitives/spherical_harmonics.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/spherical_harmonics.md) |
| `TensorProduct`、`FullTensorProduct`、`TensorDot`、`TensorNorm` | [docs/zh/primitives/tensor_product.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/tensor_product.md) |
| `PerIrrepLinear`、`PerIrrepsBilinear` | [docs/zh/primitives/linears.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/linears.md) |
| `RepresentationMatrix`、`RepresentationAction`、`WignerD`、`RotationBlockPlan`、`ToEuc`/`FromEuc` | [docs/zh/primitives/rotation.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/rotation.md) |
| `Gate`、`ScalarActivation`、`SwiGLU`、`PairProduct` | [docs/zh/primitives/activations.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/activations.md) |
| `EquivariantNorm` 与共享统计内核 `normalization_kernels` | [docs/zh/primitives/normalization.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/normalization.md) |
| `IrrepsProduct`、`IrrepsFactorize`、`SymmetricContraction`、`ContractionPlan` | [docs/zh/primitives/irreps_product.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/irreps_product.md) |
| `LinearO2`、`TensorProductO2`、`FullTensorProductO2`、`GateO2`、`NormO2` | [docs/zh/primitives/o2_ops.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/o2_ops.md) |
| `RepresentationMatrixO2`/`ActionO2`、`O3ToO2`、`O2ToO3`、`O3ToO2Aligned`、`O2AlignedToO3` | [docs/zh/primitives/o2_alignment.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/o2_alignment.md) |
| 对齐球谐卷积 `AlignedSO3Convolution` | [docs/zh/primitives/aligned_convolution.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/aligned_convolution.md) |
| `RadialBasis`、`ExponentialBernsteinRadialBasis`、截断包络与 `radial_functions` | [docs/zh/primitives/radials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/radials.md) |
| `ScatterSum`、`ScatterSoftmax`、`segment` | [docs/zh/primitives/scatter.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/scatter.md) |
| `GridProjection`、`ToSphericalGrid`/`FromSphericalGrid`、`SO3GridProjection`、`FourierBasis`、`ZRotation` | [docs/zh/primitives/grid.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/grid.md) |
| `SplitIrreps`、`Separable` | [docs/zh/primitives/others.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/primitives/others.md) |

### 3.5 共享网络组合与读出（`equitorch.nn`）

| 主题 | 在线 Markdown 文档 |
|---|---|
| 局部消息、球面交互、多项式组合（`TensorProductMessage`、`SphericalInteraction`、`SO2Polynomial`、`SymmetricPolynomial`） | [docs/zh/nn/interactions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/interactions.md) |
| 边注意力与多头聚合（`EnvelopeAttentionWeights`、`MultiHeadAttentionAggregation`、`FocusEdgeAttention`） | [docs/zh/nn/attention.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/attention.md) |
| 边坐标架、平滑四元数与角度约定（`EdgeFrame`、`LocalFrameMap`、`smooth_edge_quaternion`） | [docs/zh/nn/edge_frames.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/edge_frames.md) |
| 球面与特征组线性（`SphericalChannelLinear`、`DegreeChannelLinear`、`FocusSO2Linear`） | [docs/zh/nn/linears.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/linears.md) |
| 标量激活与逐阶门控（`IrrepsGatedActivation`、`IrrepsNormGate`、`SphericalGate`、`SO2GatedMLP`） | [docs/zh/nn/gating.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/gating.md) |
| 球面与标量归一化（`SphericalNorm`、`IrrepsRMSNorm`、`ScalarNorm`） | [docs/zh/nn/normalization.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/normalization.md) |
| 球面网格非线性与多项式网络（`SphericalGridActivation`、`PolynomialGridNetwork`） | [docs/zh/nn/grid.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/grid.md) |
| 标量网络与归一化激活（`NormalizedSiLU`、`VarianceScalarMLP`、`ScalarFeedForward`） | [docs/zh/nn/scalar_networks.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/scalar_networks.md) |
| 标量条件编码与标签路由（`ScalarConditionEmbedding`、`ChargeSpinCondition`） | [docs/zh/nn/scalar_conditions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/scalar_conditions.md) |
| 标量/物种缩放与偏移（`ScalarScaleShift`、`AtomwiseAffine`、`IrrepsScaleShift`） | [docs/zh/nn/scalar_scaling.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/scalar_scaling.md) |
| 物理读出（`ConservativeEdgeReadout`、`DenoisingReadout`、`ScreenedPairEnergy`、`ScalarPropertyFitting`） | [docs/zh/nn/physical_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/physical_readout.md) |
| 二阶张量与轨道算符读出（`Rank2TensorReadout`、`SymmetricTensorReadout`、`PairMatrixReadout`、`OrbitalExpansion`、`OperatorBlockReadout`） | [docs/zh/nn/tensor_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/tensor_readout.md) |
| 保守力/应力梯度包装（`GradientOutput`） | [docs/zh/nn/gradient_output.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/gradient_output.md) |
| 低秩权重参数化与合并（`LowRankWeight`、`parametrize_low_rank`、`merge_low_rank`） | [docs/zh/nn/low_rank.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/low_rank.md) |
| 专家权重与导出（`ExpertLinear`、`ExpertSO2Linear`、`merge_expert_layers`） | [docs/zh/nn/experts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/experts.md) |
| 随机正则、重计算检查点与执行策略（`GraphDropPath`、`EquivariantDropout`、`checkpoint_call`、`configure_execution`） | [docs/zh/nn/regularization.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/regularization.md) |
| 执行引擎、Triton $L=2$ 对齐核与高阶自动微分细节 | [docs/zh/nn/execution.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/execution.md) |

### 3.6 参考网络架构（`docs/zh/networks/`）

| 类别 | 模型 | 在线文档 |
|---|---|---|
| 势能与图网络 | NequIP | [docs/zh/networks/nequip.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/nequip.md) |
| 势能与图网络 | Allegro | [docs/zh/networks/allegro.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/allegro.md) |
| 势能与图网络 | MACE | [docs/zh/networks/mace.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/mace.md) |
| 势能与图网络 | GGNN EquFlash / V2 | [docs/zh/networks/ggnn.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/ggnn.md) |
| 球面 Transformer / $SO(2)$ | EquiformerV2 | [docs/zh/networks/equiformer_v2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/equiformer_v2.md) |
| 球面 Transformer / $SO(2)$ | EquiformerV3 | [docs/zh/networks/equiformer_v3.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/equiformer_v3.md) |
| 球面 Transformer / $SO(2)$ | eSEN | [docs/zh/networks/esen.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/esen.md) |
| 球面 Transformer / $SO(2)$ | Fairchem eSCN | [docs/zh/networks/escn.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/escn.md) |
| 球面 Transformer / $SO(2)$ | Fairchem UMA | [docs/zh/networks/fairchem.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/fairchem.md) |
| 球面 Transformer / $SO(2)$ | DPA-4 SeZM | [docs/zh/networks/dpa4.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/dpa4.md) |
| 量子哈密顿量 | QHNet | [docs/zh/networks/qhnet.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/qhnet.md) |
| 量子哈密顿量 | QHNetV2 | [docs/zh/networks/qhnet_v2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/qhnet_v2.md) |
| 量子哈密顿量 | QHFlow2 | [docs/zh/networks/qhflow2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/qhflow2.md) |
| 量子哈密顿量 | DeepH-2 | [docs/zh/networks/deeph2.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/deeph2.md) |
| 量子哈密顿量 | DeePTB-E3 (SLEM/LEM) | [docs/zh/networks/deeptb_e3.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/networks/deeptb_e3.md) |

### 3.7 跨框架转换与等价性验证（`docs/zh/conversion/`）

| 主题 | 在线文档 |
|---|---|
| 转换总览与状态提交（`ConversionSession`、`ConversionReport`） | [docs/zh/conversion/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/index.md) |
| 输入图与来源字段映射 | [docs/zh/conversion/input_fields.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/input_fields.md) |
| 线性与张量积映射 / 对称缩并 / 网格 / 随机组合 | [tensor_maps.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/tensor_maps.md)、[contractions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/contractions.md)、[grid_fields.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/grid_fields.md)、[stochastic.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/stochastic.md) |
| 各类整网转换（NequIP/Allegro、MACE、EV2/EV3、eSEN/eSCN、UMA、QHNet/QHFlow2/DeePTB-E3、DPA-4） | [local_potentials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/local_potentials.md)、[manybody_potentials.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/manybody_potentials.md)、[spherical_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/spherical_models.md)、[esen_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/esen_models.md)、[uma_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/uma_models.md)、[orbital_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/orbital_models.md)、[conditioned_models.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/conditioned_models.md) |
| 参数快照与数值/高阶导数验证 | [parameter_state.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/parameter_state.md)、[verification.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/conversion/verification.md) |

### 3.8 全库数学公式对照表（`docs/zh/math/`）

需要精确核对数学公式与符号定义时直接查阅：
- 总览与符号约定：[docs/zh/math/index.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/math/index.md)
- 通用原语公式：[docs/zh/math/core.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/math/core.md)
- 共享网络组合公式：[docs/zh/math/shared.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/math/shared.md)
- 参考网络与子模块公式：[docs/zh/math/networks.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/math/networks.md)
- 表示、布局与图数据公式：[docs/zh/math/representations.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/math/representations.md)
- 转换与校验公式：[docs/zh/math/conversion.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/math/conversion.md)

---

## 4. 搭建自定义网络与复用参考实现的指导路径

### 4.1 常见建模任务的模块选型决策表

| 建模目标 | 推荐对称群与表示 | 核心组件组合 | 参考文档与样例模型 |
|---|---|---|---|
| **通用分子/材料保守势（能量 + 力 + 应力）** | `O(3)` 或 `SO(3)` 标量输出 `0e`/`0` | `prepare_edge_domain` → `apply_graph_strain` → `edge_geometry` → `RadialFeatures` + `SphericalHarmonics` → `TensorProductMessage` / `SymmetricContraction` → `ScatterSum` → `AtomwiseAffine` → `GradientOutput` | [guide.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/guide.md)、[tutorials/06_periodic_systems.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/06_periodic_systems.md)、NequIP / MACE |
| **高阶角动量高效卷积（降低 $O(L^6) \to O(L^3)$）** | 全局 `SO(3)`/`O(3)` ↔ 局部 `SO(2)`/`O(2)` | `EdgeFrame` → `O3ToO2Aligned` / `SO3ToSO2Aligned` → `LinearO2` / `GateO2` / `TensorProductO2` → `O2AlignedToO3`（或直接用 `AlignedSO3Convolution`） | [tutorials/05_o2_alignment_and_mmax.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/05_o2_alignment_and_mmax.md)、EquiformerV2/V3、eSEN、eSCN |
| **二阶对称/一般物理张量（极化率、应力、介电张量）** | `O(3)`: `0e + 2e`（对称）或 `0e + 1e + 2e`（一般） | `PerIrrepLinear` / `SphericalChannelLinear` → `Rank2TensorReadout` / `SymmetricTensorReadout`（内部基于 `IrrepsFactorize`） | [nn/tensor_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/tensor_readout.md)、[tutorials/04_tensor_product_and_readouts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/tutorials/04_tensor_product_and_readouts.md) |
| **量子化学哈密顿量 / 轨道算符 / 含自旋矩阵** | 全局 `O(3)` 或 `SO(3)`（含自旋时自动耦合 `0e+1e`/`0+1` Rank-3）+ 可选局部 `O(2)` | `prepare_edge_domain(..., reverse_key="pair_reverse")` → `LocalFrameMap` / `O3ToO2Aligned(..., o2=True)` → `OperatorBlockReadout`（基于 `OrbitalExpansion`，支持动/静权重、irreps 掩码、`factorize=False` 与自定义写入键名）→ `pack_pair_matrix` | [nn/tensor_readout.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/tensor_readout.md)、QHNet / QHNetV2 / QHFlow2 / DeepH-2 |
| **多任务 / 多物种 / 全局条件（电荷、自旋、温度）** | 不变标量条件 + 等变主干 | `ConditionSpec` + `prepare_conditions` → `ScalarConditionEmbedding` / `ExpertLinear` / `ExpertSO2Linear` / `LowRankWeight` | [nn/scalar_conditions.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/scalar_conditions.md)、[nn/experts.md](https://raw.githubusercontent.com/Nyanifold/equitorch/main/docs/zh/nn/experts.md)、UMA / DPA-4 |

### 4.2 最小规范代码模板

#### 模板 A：显式通道 `O(3)` 张量积 + 扁平线性桥接

```python
import torch
from equitorch import (
    ChanneledIrreps, EquivariantNorm, Irreps, IrrepsReshape,
    PerIrrepLinear, SphericalHarmonics, TensorProduct,
)

C = 16
feat_spec = ChanneledIrreps(Irreps("1x0e + 1x1o + 1x2e"), C)
sh = SphericalHarmonics(l_max=2)  # irreps_out = 1x0e + 1x1o + 1x2e (plain, C=1)

tp = TensorProduct(feat_spec, sh.irreps_out, feat_spec, mode="u1u")
norm = EquivariantNorm(feat_spec, kind="layer_rms")
reshape = IrrepsReshape(feat_spec)
linear = PerIrrepLinear(feat_spec, feat_spec)

x = torch.randn(8, feat_spec.irreps.dim, C)       # (E, 9, 16)
edge_vec = torch.randn(8, 3)                       # 笛卡尔 (x, y, z)
y_sh = sh(edge_vec)                                # (E, 9)
h = norm(tp(x, y_sh))                              # (E, 9, 16)
out = reshape.to_channels(linear(reshape.to_flat(h)))  # PerIrrepLinear 消费扁平 (E, 9*16)
```

#### 模板 B：固定周期拓扑上的可微几何、虚应变与力/应力读出

```python
import torch
from equitorch import PolynomialCutoff, RadialBasis, ScatterSum
from equitorch.data import load_mp
from equitorch.processing import apply_graph_strain, edge_geometry, prepare_edge_domain

sample = load_mp(num=1, dtype=torch.float64)[0]
pos = sample["pos"].clone().requires_grad_(True)
cell = sample["cell"].unsqueeze(0).clone()         # (B=1, 3, 3)
pbc = sample["pbc"].unsqueeze(0)                   # (B=1, 3)
batch = torch.zeros(pos.shape[0], dtype=torch.long)

# 1. 离散构图（非可微），保留 pos/cell 的 autograd 连接
graph = prepare_edge_domain(
    {"pos": pos, "atomic_numbers": sample["atomic_numbers"], "batch": batch, "cell": cell, "pbc": pbc},
    cutoff=4.0,
)

# 2. 施加对称虚应变并沿固定拓扑计算可微几何
disp = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
pos_s, cell_s = apply_graph_strain(graph["pos"], disp, graph["batch"], cell=graph["cell"])
vec, dist = edge_geometry(pos_s, graph["edge_index"], unit_shifts=graph["unit_shifts"], cell=cell_s, batch=graph["batch"])

# 3. 光滑径向编码与标量能量 -> 自动微分求保守力与位力/应力
rbf = RadialBasis(16, r_cut=4.0, kind="bessel_sin").double()
cut = PolynomialCutoff(r_max=4.0, p=6)
edge_e = (rbf(dist) * cut(dist).unsqueeze(-1)).sum(dim=-1)
node_e = ScatterSum()(edge_e, graph["edge_index"], num_nodes=pos.shape[0])
total_energy = node_e.sum()

dE_dpos, dE_ddisp = torch.autograd.grad(total_energy, (pos, disp), create_graph=True)
forces = -dE_dpos
volume = torch.linalg.det(cell).abs()
stress = dE_ddisp / volume.view(-1, 1, 1)
```

---

## 5. 源码位置与实时检视 Docstring 的 Python 指令

`equitorch` 所有公开模块、类与函数均编写了包含数学公式、`Args`、`Attributes`、`Shape` 与 `Note` 的 Google 风格 docstring。在本地环境中，**优先用 Python 直接打印精确签名与 docstring**，避免凭记忆猜测参数名或默认值。

> 若在项目仓库内使用 `uv` 虚拟环境，将下述命令中的 `python` 替换为 `uv run --no-sync python` 即可。

### 5.1 通用一键输出模块/类/函数签名与 Docstring 的命令模板

**1. 查看任意单个类或函数的精确签名与完整 docstring**：

```bash
python -c "import inspect; from equitorch.core import TensorProduct as T; print(inspect.signature(T)); print(); print(inspect.getdoc(T))"
```

**2. 查看类的所有公开方法签名与 docstring（如 `forward`、`to_so2_weights` 等）**：

```bash
python -c "import inspect; from equitorch.core import AlignedSO3Convolution as T; print('===', T.__name__, inspect.signature(T), '===\n', inspect.getdoc(T)); [print(f'\n--- .{k}{inspect.signature(v)} ---\n{inspect.getdoc(v)}') for k, v in T.__dict__.items() if not k.startswith('_') and callable(v)]"
```

**3. 查看整个子模块的模块级 docstring 及全部 `__all__` 导出对象摘要**：

```bash
python -c "import importlib, inspect; m = importlib.import_module('equitorch.core.o2'); print(inspect.getdoc(m), '\n'); [print(f'- {n}: {(inspect.getdoc(getattr(m, n)) or \"\").splitlines()[0]}') for n in getattr(m, '__all__', [])]"
```

### 5.2 按软件层查询源码路径与 Docstring 的速查表

| 关注领域 | 源码路径（GitHub 相对路径） | 实时输出 Docstring 指令 |
|---|---|---|
| **$SO(3)/O(3)$ 与 $O(2)/SO(2)$ 表示** | `equitorch/irreps/o3.py`、`o2.py`、`channeled.py`、`blocks.py`、`layout.py`、`spherical.py`、`tensor_product.py`、`o2_tensor_product.py`、`contraction.py` | `python -c "import inspect, equitorch.irreps as m; [print(f'=== {n} ===\n{inspect.getdoc(getattr(m, n))}\n') for n in ('Irrep', 'Irreps', 'IrrepO2', 'IrrepsO2', 'ChanneledIrreps', 'IrrepsLayout')]"` |
| **球谐、旋转与 Wigner-$D$** | `equitorch/core/spherical_harmonics.py`、`rotation.py`、`wigner_d.py` | `python -c "import inspect; from equitorch.core import SphericalHarmonics, RepresentationMatrix, RepresentationAction, RotationBlockPlan; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (SphericalHarmonics, RepresentationMatrix, RepresentationAction, RotationBlockPlan)]"` |
| **线性、张量积、对称缩并与直积分解** | `equitorch/core/linears.py`、`tensor_product.py`、`tensor_dot.py`、`symmetric_contraction.py`、`irreps_product.py`、`aligned_convolution.py` | `python -c "import inspect; from equitorch.core import PerIrrepLinear, PerIrrepsBilinear, TensorProduct, FullTensorProduct, SymmetricContraction, IrrepsProduct; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (PerIrrepLinear, PerIrrepsBilinear, TensorProduct, FullTensorProduct, SymmetricContraction, IrrepsProduct)]"` |
| **$O(2)/SO(2)$ 原语与 $O(3)\leftrightarrow O(2)$ 对齐** | `equitorch/core/o2/{linear,tensor_product,gate,norm,fourier}.py`、`equitorch/core/o2_o3.py` | `python -c "import inspect; from equitorch.core import LinearO2, TensorProductO2, GateO2, NormO2, O3ToO2, O3ToO2Aligned; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (LinearO2, TensorProductO2, GateO2, NormO2, O3ToO2, O3ToO2Aligned)]"` |
| **门控、归一化、径向基、Scatter 与网格** | `equitorch/core/{activations,normalized_activation,normalization,radials,scatter,grid,spherical_grid,so3_grid,others}.py` | `python -c "import inspect; from equitorch.core import Gate, EquivariantNorm, RadialBasis, PolynomialCutoff, ScatterSum, ScatterSoftmax, ToSphericalGrid; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (Gate, EquivariantNorm, RadialBasis, PolynomialCutoff, ScatterSum, ScatterSoftmax, ToSphericalGrid)]"` |
| **执行配置与 Triton Wigner 核** | `equitorch/core/_execution.py`、`equitorch/core/_triton_wigner/` | `python -c "import inspect; from equitorch.core import configure_execution, clear_execution_caches; [print(f'=== {f.__name__}{inspect.signature(f)} ===\n{inspect.getdoc(f)}\n') for f in (configure_execution, clear_execution_caches)]"` |
| **图数据、物种、条件与可微几何** | `equitorch/data/{keys,species,conditions,routing,fixtures}.py`、`equitorch/processing/{graph,topology,strain,packing}.py` | `python -c "import inspect; from equitorch.data import SpeciesTable, ConditionSpec, prepare_conditions; from equitorch.processing import prepare_edge_domain, edge_displacements, edge_geometry, apply_graph_strain; [print(f'=== {x.__name__}{inspect.signature(x)} ===\n{inspect.getdoc(x)}\n') for x in (SpeciesTable, ConditionSpec, prepare_conditions, prepare_edge_domain, edge_displacements, edge_geometry, apply_graph_strain)]"` |
| **高层组合、读出与梯度包装** | `equitorch/nn/{geometry,message_passing,attention,linears,gating,feature_normalization,experts,low_rank,regularization}.py`、`equitorch/nn/readouts/` | `python -c "import inspect; from equitorch.nn import EdgeFrame, TensorProductMessage, Rank2TensorReadout, OrbitalExpansion, OperatorBlockReadout, ConservativeEdgeReadout; from equitorch import GradientOutput; [print(f'=== {c.__name__}{inspect.signature(c)} ===\n{inspect.getdoc(c)}\n') for c in (EdgeFrame, TensorProductMessage, Rank2TensorReadout, OrbitalExpansion, OperatorBlockReadout, ConservativeEdgeReadout, GradientOutput)]"` |
| **参考整网实现** | `equitorch/nn/models/{nequip,allegro,mace,ggnn,equiformer_v2,equiformer_v3,esen,escn.py,fairchem,dpa4.py,qhnet,qhnet_v2,qhflow2,deeph2,deeptb_e3}` | `python -c "import importlib, inspect; m = importlib.import_module('equitorch.nn.models.mace'); print(m.__all__); print(inspect.getdoc(m.MACE))"`（将 `mace` 与 `MACE` 替换为目标模型） |
| **跨框架转换与等价性验证** | `equitorch/convert/{base,modules,models}/` | `python -c "import inspect; from equitorch.convert import verify_module_conversion, ConversionReport, LinearConversionPlan; [print(f'=== {x.__name__}{inspect.signature(x)} ===\n{inspect.getdoc(x)}\n') for x in (verify_module_conversion, ConversionReport, LinearConversionPlan)]"` |

### 5.3 批量导出符号清单与按关键字搜索接口

**列出各顶层子包的完整 `__all__`**：

```bash
python -c "import importlib; [print(f'[{name}]\n ', ', '.join(getattr(importlib.import_module(name), '__all__', []))) for name in ('equitorch', 'equitorch.irreps', 'equitorch.core', 'equitorch.data', 'equitorch.processing', 'equitorch.nn', 'equitorch.convert', 'equitorch.constants')]"
```

**按关键字检索某个类/函数的所在模块与首行说明**（例如搜索 `"Operator"` 或 `"Strain"`）：

```bash
python -c "import importlib, inspect; kw = 'Operator'.lower(); [print(f'{m}.{n}: {(inspect.getdoc(getattr(mod, n)) or \"\").splitlines()[0]}') for m in ('equitorch.irreps', 'equitorch.core', 'equitorch.data', 'equitorch.processing', 'equitorch.nn', 'equitorch.convert') for mod in [importlib.import_module(m)] for n in getattr(mod, '__all__', []) if kw in n.lower()]"
```
