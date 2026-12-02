# 输入图、球谐字段与物理常量的来源约定

模型参数的行和列只有在输入物种、图域及系数顺序确定后才有明确含义。共享输入工具先拼接几何和离散标签，来源接口再解释周期字段及输出坐标，球谐和物理对势的检查把这些数据约定连接到实际算子。

## 从结构帧建立几何批次 {#geometry}

atomic_geometries 接收一个 dict 或结构帧序列。每帧包含非空浮点 pos `(N_b,3)` 和一维整数 atomic_numbers，可给 cell、pbc。r_max 与位置使用相同长度单位，neighborlist 按

```python
edge_index, unit_shifts = neighborlist(pos, r_max, cell=cell, pbc=pbc)
```

提供该帧的局部有向边及晶格坐标平移。公共 ase_neighborlist 满足该接口，离散图准备与连续几何的关系见[图处理](../data/processing.md#displacements)。

回调接收准备后的 `pos (N_b,3)`、`cell (3,3)` 及 `pbc (3,)`。位置与晶胞使用同一设备和几何dtype，pbc为该设备上的布尔张量。帧输入中的单个周期标志在调用回调前展开为三个轴标志。

位置设备由第一帧确定，各帧位置须使用同一设备。几何可按 dtype 转换，原子序数移到位置设备并验证为共价半径表范围内的正整数，输出为 int64。pbc 接受单个标志或三个轴标志。周期帧需要 cell，非周期帧在缺少晶胞或给定晶胞行列式为零时使用单位晶胞。

逐帧边编号加上累计节点偏移，拼接位置、原子序数及图归属，几何按

$$
 v_e=r_{edge[1,e]}-r_{edge[0,e]}+s_eA_{batch(edge[0,e])},\qquad d_e=\|v_e\|_2
$$

求值。输出为新字典，包含下列固定键。

| 字段 | 批次形状 |
|---|---|
| pos、atomic_numbers | `(N,3)`、`(N,)` |
| cell、pbc | `(B,3,3)`、`(B,3)` |
| batch、ptr、natoms | `(N,)`、`(B+1,)`、`(B,)` |
| edge_index、unit_shifts | `(2,E)` 整数索引、`(E,3)` 几何 dtype 的浮点晶格平移 |
| edge_cell_shift、edge_vectors | `(E,3)`、`(E,3)` |
| edge_lengths、nedges | `(E,1)`、`(B,)` |

每帧本身必须非空，单帧可以有零条邻居边。Torch 的位置/晶胞转换与拼接保留实际 AD 连接，邻居回调决定离散拓扑。单位晶胞是此准备入口的非周期几何选择，体积相关输出按该值解释。

## 模型物种表与条件字段 {#typed}

atomic_graphs 在上述批次上使用显式 SpeciesTable 编码 atom_types `(N,)`，并生成 node_attrs `(N,T)` one-hot，T 是模型物种数。物种顺序由模型全局声明，位置不变的类型行由同一表解释。

condition_specs 列出额外的节点/图条件。每帧读取 `spec.source_key or spec.name`，图条件按帧堆叠，节点条件按节点拼接，再调用 prepare_conditions 写入固定外层键 conditions，其内部键为模型条件名。连续值采用几何 dtype/device，类别值按其离散范围与偏移规则准备。

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.processing import ase_neighborlist
from equitorch.convert.base.graphs import atomic_graphs

frames = [
    {"pos": torch.tensor([[0.,0.,0.],[.8,0.,0.]]), "atomic_numbers": torch.tensor([8,1])},
    {"pos": torch.tensor([[0.,0.,0.]]), "atomic_numbers": torch.tensor([1])},
]
data = atomic_graphs(
    frames, r_max=2., species=SpeciesTable((8,1)), neighborlist=ase_neighborlist,
)
assert data["ptr"].tolist() == [0,2,3]
assert data["atom_types"].tolist() == [0,1,1]
assert data["edge_vectors"].shape == (2,3)
```

需要直接按原子序数查表的模型使用 atomic_geometries，类型编号模型使用 atomic_graphs。准备入口只生成已声明的几何、物种及条件字段，监督目标由数据集接口组织。条件规则见[物种与条件](../data/index.md)。

## 来源周期字段与当前几何 {#source-schema}

NequIP/Allegro 的 reference_input 在提供 ptr 时以其差分生成来源 num_atoms，并核对 batch 的整数类型、设备、范围和实际图计数。batch 存在时需显式 ptr；两者均缺少时按位置节点数生成单图计数。已有 edge_vectors/edge_lengths 缓存从来源工作字典中移除，来源再根据当前位置求值。存在 cell 时，来源 edge_cell_shift 采用规范 unit_shifts 的晶格坐标。

OCP/Fairchem 的预计算图来源使用 cell_offsets=-unit_shifts，natoms 由 ptr 差分，neighbors 按消息边第一端点的图归属计数。输入准备建立对应 PyG Data 并保留连续位置/晶胞张量。

这些名称在各框架中按其实际语义解释。规范 edge_cell_shift 是笛卡尔偏移，OCP 的位置导数重建还按来源约定以 FP32 计算晶格乘积，再转换到位置精度。公开模型入口分别通过其 convert_atomic_data、reference_input 或 to_reference_data 连接这一格式，详见[转换入口](index.md#inputs)。

## 球谐的表示与输出顺序 {#harmonics}

check_spherical_embedding 接收实际 e3nn SphericalHarmonics 或共享 SphericalHarmonicEmbedding，并返回原始输出到规范存储的 IrrepsOrderPlan。检查包括 degree/multiplicity、归一化、输入单位化、求值方式和实基相位。

共享来源还要求 input_parity 与 cartesian_order 匹配。e3nn 来源采用目标 cartesian_order=(2,0,1) 的基约定，并核对实际 `_ls_list` 与原始输出 term 次序。SO(3) 目标将来源宇称标签投影为无宇称声明，degree、副本和存储次序仍逐项对应。

该函数检查元数据并返回布局计划。输入向量、输出系数和相应空间群作用由[球谐接口](../primitives/spherical_harmonics.md)定义。

## Allegro 的标量权重列 {#tensor-embedding}

map_tensor_embedding_order 在检查 SH 和固定输出 dtype 后，核对实际 edge_weighter 的输出通道数、逐表示加权选项和权重列数。逐表示加权时，来源标量投影按 `(channel,raw_irrep_copy)` 排列，将目标规范 `(channel,canonical_copy)` 对应关系吸收到 env_embed_linear 首层的末尾列轴。

启用逐表示加权且列排列非恒等时，该重排通过 session.replace_identity 登记，同时核对矩阵尺寸与目标无偏置结构。它与图运行时的原始标量字段和张量通道数分别连接，数据字段的声明见[字典接口](../data/dictionary_contracts.md)。

## ZBL 的实际核电荷与单位常量 {#pair-potential}

map_zbl 核对来源实际 ZBL 的 cutoff.p、model_dtype、per_atom_energy_field 和核电荷表长度，然后分别登记 atomic_numbers 与 `_qqr2exesquare`。

$$
 \Delta e_i=\tfrac12\sum_{e:edge[0,e]=i}c(r_e/r_{c,e})V_{screened}(Z_s,Z_t,r_e).
$$

核电荷表和实际库仑系数按来源状态转移，半个有向边对势贡献及能量字段由组合定义。输入原子类型顺序、归一化距离和已有原子能量必须满足该模型图契约，具体算术见[NequIP 对势](../networks/nequip.md#readout)。

## API {#api}

::: equitorch.convert.base.graphs.atomic_geometries
::: equitorch.convert.base.graphs.atomic_graphs
::: equitorch.convert.modules.spherical_harmonics.check_spherical_embedding
::: equitorch.convert.modules.spherical_harmonics.map_tensor_embedding_order
::: equitorch.convert.modules.pair_potential.map_zbl
