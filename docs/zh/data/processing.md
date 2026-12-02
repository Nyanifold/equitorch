# 图域准备与可微几何

图网络中的离散连接与连续几何具有不同生命周期：构图阶段确定离散边域，固定拓扑后再沿当前坐标计算可微几何；矩阵任务还需声明轨道 pair 域及其反向关系。按周期边界条件的不同，`equitorch.processing` 区分两类图域准备路径：

- **非周期体系（孤立分子、团簇等）**：无需晶胞 `cell` 与周期平移 `unit_shifts`（`pbc = (False, False, False)`）。通过 `molecular_radius_graph` 或半径搜边直接构造 `edge_index`，固定边后沿位置差 $\mathbf{r}_{t(e)} - \mathbf{r}_{s(e)}$ 计算可微边向量与模长，梯度仅回传至原子位置 `pos`。
- **周期体系（三维晶体及二维平板/层状、一维链状体系）**：通过 `pbc`（三维为 `(True, True, True)`，二维/一维仅在周期方向设为 `True`、非周期方向置 `False`）与晶胞矩阵 `cell` 搜索跨晶格镜像边 `(edge_index, unit_shifts)`（可用 `prepare_edge_domain` / `ase_neighborlist`）；固定图与镜像索引后，再经 `edge_displacements`、`edge_geometry` 与 `apply_graph_strain` 计算同时对 `pos`、晶胞 `cell` 及应变可微的几何量。

## 有向位移与周期镜像 {#displacements}

规范边为 `edge_index=[src,dst]`（源节点 $s(e)$、目标节点 $t(e)$）。按体系周期边界条件的不同，有向边向量 $\mathbf{r}_e$ 具有如下形式（其中 $A_b = [\mathbf{a}_{1,b};\, \mathbf{a}_{2,b};\, \mathbf{a}_{3,b}] \in \mathbb{R}^{3\times 3}$ 为图 $b$ 的行主序晶胞矩阵）：

- **非周期体系**（0D 孤立分子/团簇，`pbc = (False, False, False)`）：
  $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)}$$
- **三维周期体系**（3D 晶体，`pbc = (True, True, True)`，$\mathbf{n}_e \in \mathbb{Z}^3$）：
  $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + \mathbf{n}_e^{\mathsf T} A_{b(s(e))} = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + \sum_{k=1}^3 n_{e,k}\,\mathbf{a}_{k,b(s(e))}$$
- **二维 / 一维混合周期体系**（仅在 `pbc[k] = True` 的周期方向取整数镜像，非周期方向恒有 $n_{e,k}=0$）：
  - **二维体系**（如 `pbc = (True, True, False)`）：
    $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + n_{e,1}\,\mathbf{a}_{1,b(s(e))} + n_{e,2}\,\mathbf{a}_{2,b(s(e))}$$
  - **一维体系**（如 `pbc = (True, False, False)`）：
    $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + n_{e,1}\,\mathbf{a}_{1,b(s(e))}$$

`pos` 为 `(N,3)` 欧氏位置，`cell` 的晶格向量按行排列，`unit_shifts` 为 `(E,3)` 晶格坐标。`batch` 给出节点所属图，两个端点属于同一图。反向边同时交换端点并反转平移，以表示同一个镜像对。

`edge_displacements` 接受一种平移声明。提供 `cartesian_shifts` 时直接加上 `(E,3)` 笛卡尔平移；提供 `unit_shifts` 时同时给出晶胞；省略平移时返回位置差。笛卡尔平移与晶格平移及晶胞互斥，晶格坐标与晶胞成对提供。选择非默认矩阵执行或 lattice_dtype 时，同时声明晶格输入。单晶胞可以为 `(3,3)`，批晶胞为 `(B,3,3)`。`batch=None` 声明共享单晶胞，多个晶胞需要显式节点归属。

| 输入 | 存储要求 | 输出匹配 |
|---|---|---|
| `pos` | 浮点 `(N,3)` | 决定节点域与位置差精度 |
| `edge_index` | 与位置同设备的 int64 `(2,E)` | 第 1 行减第 0 行 |
| `cartesian_shifts` | 同设备浮点 `(E,3)` | 每条边一个实际平移 |
| `unit_shifts` | 同设备 `(E,3)`，int32/int64 或支持的浮点精度 | 与每条边的晶胞相乘 |
| `cell` | 同设备浮点 `(3,3)` 或 `(B,3,3)` | 按共享声明或源节点图归属分派 |
| `batch` | 与位置同设备的 int64 `(N,)` | 每个节点的晶胞行号 |

浮点晶格坐标保留自身精度和梯度，整数坐标在晶格乘法中转换为晶胞精度。`lattice_dtype` 将逐边晶胞及晶格坐标转换为指定浮点精度，位置差保持自身精度。`einsum`、`sum`、`matmul` 表达同一晶格作用，einsum 和 matmul 要求晶格乘法操作数精度一致，sum 采用元素乘法的类型提升规则。浮点求和次序按所选运算执行。`baddbmm` 将位置差与晶格乘法融合，要求三个操作数精度一致。

```python
import torch
from equitorch.processing import edge_displacements

pos = torch.tensor([[0.,0.,0.], [.8,.2,.1]], requires_grad=True)
edges = torch.tensor([[0,1],[1,0]])
cell = torch.eye(3, requires_grad=True)
shifts = torch.tensor([[1,0,0],[-1,0,0]])
vectors = edge_displacements(pos, edges, unit_shifts=shifts, cell=cell)
assert vectors.shape == (2,3)
```

`edge_geometry` 在相同位移接口上计算 `torch.linalg.vector_norm`，返回 `(E,3)` 向量和 `(E,)` 模长。它要求显式 `batch`，并在调用位移函数前把 unit_shifts 转为位置的设备与精度。模长零点处的高阶导数按具体算子契约检查。边坐标与球谐入口见[局部坐标架](../nn/edge_frames.md)和[球谐函数](../primitives/spherical_harmonics.md)。

当调用方只需要周期笛卡尔平移时，可使用 `edge_periodic_shifts(edge_index,unit_shifts,cell,batch)`。该函数返回 `(E,3)`，保留浮点晶格平移及晶胞的导数，并与位移函数共享晶格乘法实现。Equiformer V3 用它分别保留周期偏移及当前位置差。应力计算可先用 `apply_graph_strain` 对同一图的位置和晶胞施加对称应变，再沿固定边计算几何。

## 构造邻居图 {#neighbor-search}

`ase_neighborlist` 处理单个结构，使用 ASE 的周期镜像搜索。输入位置为 `(N,3)`，可选 `cell` 为 `(3,3)`、`pbc` 为三个周期标志。返回值位于位置设备，包含 int64 边 `(2,E)` 和整值晶格平移 `(E,3)`。平移张量采用位置精度，数值表达整数晶格系数。空结构返回空边与空平移。

搜索在 CPU 的离散结构上进行。位置和晶胞在搜索边界转为独立 NumPy 数值，返回的索引随后用于原始浮点张量的几何计算。因而邻居变化由离散搜索确定，固定边上的位置和晶胞导数由 `edge_displacements` 保留。

`radius_graph` 按显式图归属对每个结构调用单结构搜索，并恢复全局节点编号。它支持交错节点顺序及显式空图，各图独立使用其晶胞和周期标志。

```python
from equitorch.processing import radius_graph

batch = torch.tensor([0,0])
graph = radius_graph(pos, batch, num_graphs=2, cutoff=1.5)
assert graph["nedges"].shape == (2,)
assert graph["cell"].shape == (2,3,3)
```

| 接口 | 必需输入 | 可选输入 | 返回字典 |
|---|---|---|---|
| `radius_graph` | `pos`、`batch`、显式非负图数 B、`cutoff` | `cell`、`pbc` | `edge_index`、`unit_shifts`、`nedges`、`cell`、`pbc` |

输出 nedges 为位置设备上的 int64 (B,)，cell 为同设备同精度 (B,3,3)，pbc 为同设备 bool (B,3)。空批次 N=B=0 合法。输出边按图排列，同图内节点编号保持输入编号。函数采用半径查询，邻居上限和其它来源搜索顺序由对应网络输入准备声明。缺少晶胞时，返回 `(B,3,3)` 零矩阵，周期标志缺省为 False；周期搜索要求显式晶胞。若读出需要非零体积，按该读出接口提供有效晶胞。

邻居搜索使用 ASE 图依赖，编译前向使用准备好的离散拓扑。按图连续的专家分段还需要满足 [GraphPartition](index.md#routes-and-partitions) 的排序与计数契约。

## 消息边与轨道 pair {#matrix-pairs}

局部消息由截断邻居图控制，矩阵的非对角块则定义在有向 pair 域上。这两个域均通过统一入口 `prepare_edge_domain` 声明与准备：它返回输入浅副本并保留位置及晶胞的自动微分连接，校验并补齐 `atomic_numbers`、`batch`/`ptr`、`edge_index_key`（如 `edge_index` / `pair_index`）、`shifts_key`（如 `unit_shifts` / `pair_shifts`）和可选的 `reverse_key`（如 `pair_reverse`）。

| 字段 | 读取与输出 |
|---|---|
| `pos`、`atomic_numbers` | 必需（可选兼容 `atoms`），分别为 `(N,3)` 浮点与同设备 int64 `(N,)` |
| `batch`、`ptr` | 可选节点归属与连续分子边界，缺省为单图 |
| `edge_index_key`、`shifts_key` | 可消费预计算索引，缺省按 `complete`（`molecular_pairs`）或截断半径（`radius_graph` / `molecular_radius_graph`）准备 |
| `cell`、`pbc` | 可选周期几何，存在 `True` 周期轴或非零平移时必需提供 `cell` |
| `reverse_key` | 写入同设备 int64 反向索引，覆盖已有同名字段 |

`complete=False` 时，周期或未限邻居的构图统一使用 `radius_graph`；`complete=True` 时，为每个非周期分子调用 `molecular_pairs(batch)` 生成完整有向非对角原子对（可选 `self_loops=True`）。周期任务可保留跨晶胞镜像平移，每个三元组 `(src,dst,shift)` 唯一，并且存在 `(dst,src,-shift)`。

## 分子 pair 与独立路由 {#molecular-pairs}

`contiguous_batch` 校验或补齐连续分子段的 `batch/ptr`。`molecular_radius_graph` 在 CPU 上按指定半径、邻居上限和方向调用 torch_cluster，保留后端边序。需要按端点枚举非周期完整 pair 时使用 `molecular_pairs`，输出按发送端再按接收端编号。已有索引可以独立用 `validate_edge_domain` 核对端点、图归属及周期镜像。

`reverse_edge_rows` 在给定边表中查找每行的反向。`match_edge_rows` 将查询边匹配到另一张索引表。无平移时匹配 $(s,t)$，有平移时以 $(s,t,\mathbf n)$ 区分周期镜像。启用反向匹配时查询键变成 $(t,s,-\mathbf n)$，参考表身份须唯一，缺失匹配直接报错。QHFlow2 使用这一操作将矩阵 pair 映射到反向消息边。

## 变长块张量打包与拆解 {#qhnet-matrix-plan}

`block_tensor_indices`、`pack_block_tensor` 与 `unpack_block_tensor` 为通用 `[B, ...]` 同型填充张量提供 `packed` / `padded` 视图的双向映射，支持前缀长度、逐轴遮罩外积及全维度同型遮罩；满宽连续同型下 `layout="packed"` 走零拷贝 `reshape(-1)`。

针对独立对角块 `onsite (N, d, d)` 与无自环边块 `offsite (E, d, d)`，`pair_matrix_indices`、`pack_pair_matrix` 与 `unpack_pair_matrix` 进一步支持按节点有效槽位（或 `node_mask` / `prefix_lengths`）裁剪并拼装为等维批 `stack (G, D, D)`、异构变长整图 `flat`、补零 `padded` 或逐块 `packed` 视图，以及从紧致标签拆回稀疏块与掩码。

对公共块边长 $D$，单个元素的线性源索引为

$$
j=\mathrm{block\_id}\,D^2+\mathrm{row\_slot}\,D+\mathrm{column\_slot}.
$$

pair 的 $s$ 为列节点，$t$ 为行节点；QHNet 场景为轻元素（$Z\le 2$）传入槽位 `[0,1,3,4,5]`、其余元素传入 `0..13`，公共宽度 `block_width=14`。

## 统一图域准备入口 `prepare_edge_domain` {#prepare-edge-domain}

`prepare_edge_domain(data, cutoff=None, ...)` 将上述图元信息标准化、邻接构图、边界校验与反向边索引收口为单一入口：它接收包含 `pos`、`atomic_numbers`（可选 `atoms` 别名）、可选 `batch`/`ptr`、`cell`/`pbc` 及预计算边字段的字典或图对象，返回保留原张量自动微分连接的浅副本 `dict`。若输入尚未提供边索引，函数按 `complete` 自动选择构图路径——`complete=True` 时调用 `molecular_pairs` 生成非周期全连接对（可选 `self_loops=True`），`complete=False` 时按正有限截断半径 `cutoff` 构图（周期体系或未限邻接走 `radius_graph`，非周期有限邻接走 `molecular_radius_graph`）。随后调用 `validate_edge_domain` 核对端点与周期镜像一致性（可选 `contiguous=True` 补齐 `ptr`、`require_complete=True` 校验非对角全覆盖），并按声明写入 `edge_index_key`、`shifts_key`、`reverse_key`（经 `reverse_edge_rows` 计算）及 `nedges_key`，使消息传递边与矩阵 pair 域共享同一规范准备流程。

## API {#api}

::: equitorch.processing.ase_neighborlist

::: equitorch.processing.radius_graph

::: equitorch.processing.edge_displacements

::: equitorch.processing.edge_geometry

::: equitorch.processing.prepare_edge_domain

::: equitorch.processing.edge_periodic_shifts

::: equitorch.processing.symmetric_strain

::: equitorch.processing.apply_graph_strain

::: equitorch.processing.contiguous_batch

::: equitorch.processing.molecular_radius_graph

::: equitorch.processing.molecular_pairs

::: equitorch.processing.validate_edge_domain

::: equitorch.processing.match_edge_rows

::: equitorch.processing.reverse_edge_rows

::: equitorch.processing.block_tensor_indices

::: equitorch.processing.pack_block_tensor

::: equitorch.processing.unpack_block_tensor

::: equitorch.processing.pair_matrix_indices

::: equitorch.processing.pack_pair_matrix

::: equitorch.processing.unpack_pair_matrix

::: equitorch.processing.spin_matrix_to_irreps

::: equitorch.processing.irreps_to_spin_matrix
