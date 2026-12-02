# DeePTB-E3（SLEM / LEM）局部 $SO(2)$ 紧束缚哈密顿量网络

`DeePTBE3` 复现了 DeePTB-E3（`NNENV`，`prediction.method = "e3tb"`，`overlap = False`）的完整紧束缚哈密顿量预测框架，同时提供 **SLEM**（`DeePTBSlemBackbone`，维护节点、边与节点隐藏环境三路特征）与 **LEM**（`DeePTBLemBackbone`，维护节点与边两路特征）两种等变主干，支持 `s, p, d, f, g` 轨道基组（$l_{\mathrm{orb}} \le 4$，耦合角动量最高至 $L_{\max} = 8$）。

来源锚点为 [DeePTB 官方仓库](https://github.com/deepmodeling/DeePTB)（commit `597a0361d1111f4a6dce66996b366fd43442816c`）中的 `dptb.nn.deeptb.NNENV`、`dptb.nn.embedding.slem.Slem`、`dptb.nn.embedding.lem.Lem`、`dptb.nn.tensor_product.SO2_Linear` 与 `dptb.nn.hamiltonian.E3Hamiltonian`。原生实现全部建立在 `equitorch` 统一 `ir_mul` 表示与静态图掩码之上，消除了原版动态 `active_edges` 索引与原地切片写入，天然支持任意阶坐标/参数自动微分及 CUDA `torch.compile(fullgraph=True)`。

> [!IMPORTANT]
> **对称性契约（$SO(3)$ / $SE(3)$ 等变与空间反演）**
> `DeePTBE3` 的外围层（`SeparableLayerNorm`、`DeePTBGate`、`DeePTBE3ElementLinear`、`DeePTBScaleShift`、`DeePTBReadout`）沿用 $O(3)$ `(l, p)` 分块布局以保持与原版 `e3nn` 权重一一对应；但边局部线性层 `DeePTBSO2Linear` 为与原版 `SO2_Linear` 实现完全无损权重迁移与数值等价，在边局部架内采用不分宇称的复混合 $SO(2)$ 映射（$\widetilde{y}^{(m)} = (W_u^{(m)} + i W_v^{(m)}) \widetilde{x}^{(m)}$）。因此，**`DeePTBE3` 整网严格满足 $SO(3)$ 旋转等变、平移不变与节点置换等变，空间反演 $-I$ 仅在 `DeePTBSO2Linear` 内部破缺**（不构成 $O(3)$ 宇称等变网络）。

---

## 轨道基组规格与表示布局 {#representations}

`OrbitalPairSpec`（纯 Python 元数据类，不创建任何 `Tensor`）解析各元素轨道基组（如 `{"H": "2s1p", "C": "2s2p1d"}` 或 `{"La": ["1s", "2p", "3d", "4f", "5g"]}`），构造全局公共轨道基 `full_basis`、上三角轨道对 $(i_{\mathrm{orb}} \le j_{\mathrm{orb}})$ 及耦合球面张量表示 `orbpair_irreps`：

$$
\text{orbpair\_irreps} = \bigoplus_{a \le b} \bigoplus_{L = |l_a - l_b|}^{l_a + l_b} \left(L,\, (-1)^{l_a + l_b}\right).
$$

- **最高角动量**：支持 $l_{\mathrm{orb}} \in \{0,1,2,3,4\}$（`s, p, d, f, g`），对应 $L_{\max} \le 8$。
- **内存布局**：所有内部不可约表示特征统一采用 `equitorch` 规范 `ir_mul` 布局（按 `l` 升序、同 `l` 按 `e < o` 排序）。`irreps_hidden` 必须覆盖目标 `orbpair_irreps` 的全部 `(l, p)` 标签。
- **节点/边特征形状**：节点特征 `(N, D)`，边特征 `(E, D)`，双体标量隐变量 `latents` 形状 `(E, latent_dim)`。

---

## 图域约定、边方向与静态图掩码 {#inputs}

`DeePTBE3` 遵循 `equitorch` 统一的原子图契约（与 `QHNet`、`DeepH-2` 一致）：

| 输入字段 | 形状与说明 |
|---|---|
| `pos` | `(N, 3)` 笛卡尔原子坐标（`(x, y, z)` 顺序） |
| `atomic_numbers` / `atom_types` | `(N,)` 原子序数或按 `orbital_spec` 编码的元素类型索引 |
| `edge_index` | `(2, E)`，按 **`[src, dst]`** 存储（`dst` 为中心原子 `center`，`src` 为邻居原子 `neighbor`）；缺失时由 `prepare()` 自动构图 |
| `cell` / `unit_shifts` / `batch` | 可选周期晶胞 `(B, 3, 3)`、晶格平移 `(E, 3)` 与批次索引 `(N,)` |

`equitorch` 的边位移定义为 $\mathbf{d}_e = \mathbf{r}_{\mathrm{dst}(e)} - \mathbf{r}_{\mathrm{src}(e)} + \mathbf{s}_e\,\mathbf{C}_{b(e)}$；为与原版 DeePTB（`[center, neighbor]`，$\mathbf{r}_{\mathrm{neighbor}} - \mathbf{r}_{\mathrm{center}} + \mathbf{s}^{\mathrm{ref}}_e\,\mathbf{C}$）完全一致，主干内部取中心到邻居向量

$$
\mathbf{v}_e = -\mathbf{d}_e = \mathbf{r}_{\mathrm{src}(e)} - \mathbf{r}_{\mathrm{dst}(e)} - \mathbf{s}_e\,\mathbf{C}_{b(e)}.
$$

因此跨框架转换时只需翻转 `edge_index` 两行并令 `unit_shifts = -edge_cell_shift`，即可使前向几何及对 `pos` / `cell` 的各阶导数逐项一致。

**静态图非活跃边掩码**：当存在距离大于截断半径 $r_{\max}$ 的边（包括逐元素字典 `r_max: dict[str, float]` 组合的 $r_{ij} = \frac{1}{2}(r_{\max,i} + r_{\max,j})$）时，模型不进行动态子集切片，而是通过 `edge_mask = (cutoff > 0)` 在每次更新、聚合及读出边界显式将非活跃边置零，并在 `SeparableLayerNorm` 中使用零范数安全求导。这既与原版 `active_edges` 数值等价，又消除了动态控制流与图断图。

---

## SLEM 与 LEM 主干架构 {#architecture}

### 1. 初始化层（`DeePTBInitLayer`）

对每条边计算光滑截断（多项式 `polynomial` 或分段余弦 `cosine`）与 Bessel 径向基 `BesselRadialBasis`，经中心/邻居原子类型嵌入组合生成初始标量双体特征 `latents` 与逐阶标量径向权重，乘以球谐函数 $Y^l(\hat{\mathbf{v}}_e)$ 后得到初始边特征 $h_e^{(0)}$；节点特征 $x_i^{(0)}$ 由所有入边特征聚合并除以 $\sqrt{\bar{d}}$（`avg_num_neighbors`）后经原子类型线性层混合得到。SLEM 额外维护节点隐藏环境 $u_i^{(0)}$。

### 2. 边局部 $SO(2)$ 线性层（`DeePTBSO2Linear`）

`DeePTBEdgeFrame` 使用 `EdgeFrame(reference="euler", roll_mode="fixed", inverse_rescale=False)`（零相位偏移，$l \le 8$）将特征旋入边局部系（$\hat{\mathbf{v}}_e \mapsto +\hat{\mathbf{z}}$），在局部频率域经 `SO2Linear(mixing="complex")` 混合同频特征并施加径向 MLP 门控（`front=True` 时作用于线性前，`front=False` 时作用于线性后），再由逆 Wigner-$D$ 旋回全局系。

### 3. SLEM 与 LEM 逐层更新

- **SLEM 层（`DeePTBSlemLayer`）**：每层依次执行：
  1. `DeePTBSlemUpdateHidden`：用两体隐变量与 `DeePTBSO2Linear` 将边特征耦合更新为节点隐藏特征 $u_i$（经 `SeparableLayerNorm` 与 `DeePTBGate`）；
  2. `DeePTBUpdateNode`：聚合中心/邻居节点及隐藏环境消息更新节点特征 $x_i$（可选可学习权重残差 `res_update`）；
  3. `DeePTBSlemUpdateEdge`：结合两端节点特征、隐藏环境与两体隐变量更新边特征 $h_e$ 与标量隐变量 `latents`。
- **LEM 层（`DeePTBLemLayer`）**：不维护单独的节点隐藏环境通道，每层顺序执行 `DeePTBUpdateNode` 与 `DeePTBLemUpdateEdge`（将两端归一化节点与边特征共同送入局部 `DeePTBSO2Linear` 并在残差前经 `DeePTBGate` 激活）。

---

## 逐物种缩放平移与轨道块读出 {#readout}

主干输出的节点与边耦合表示经 `DeePTBScaleShift`（逐原子类型 `node_scale_shift` 与逐键类型 `edge_scale_shift`，仅在标量 `0e` 通道加偏置 `shift`、对全部不可约表示副本按类型乘 `scale`）后进入 `DeePTBReadout`：

- **`factorize=False`**：直接输出 `ir_mul` 布局的上三角耦合 RME（reduced matrix elements），形状 `(N, D_RME)` / `(E, D_RME)`。
- **`factorize=True`**（对应原版 `transform=True`）：使用高精 `fp64` 构造的 Clebsch-Gordan 因子分解基将每个上三角轨道对 $(l_1, l_2)$ 的耦合通道展开为 $[(2l_1+1)(2l_2+1)]$ 矩阵元素并扁平拼接，输出形状与原版 `E3Hamiltonian` 逐项一致；调用 `unpack_upper_triangular_blocks(packed, orbital_spec, symmetrize=...)` 可直接恢复 `(M, N_orb, N_orb)` 公共基组方阵（对 onsite 块设 `symmetrize=True` 补全下三角）。

> [!NOTE]
> **与共享读出 `OperatorBlockReadout` 的分工**
> `OperatorBlockReadout`（见 [张量与轨道读出](../nn/tensor_readout.md)）面向全局统一 `(N, O, O)` / `(E, O, O)` 完整方阵与含自旋算符；而 DeePTB-E3 原版 `E3Hamiltonian` 仅参数化上三角轨道对 $(a \le b)$ 并在 `factorize=True/False` 之间保持固定扁平长度 $D_{\mathrm{RME}}$，因此 `DeePTBReadout` 作为与原版一对一对齐的专用读出头，内部仍复用 `equitorch.core.IrrepsFactorize` 的解析 CG 系数约定。

---

## 使用示例 {#usage}

```python
import torch
from equitorch.nn.models.deeptb_e3 import (
    DeePTBE3,
    unpack_upper_triangular_blocks,
)

basis = {"H": "2s1p", "C": "2s2p1d", "O": "2s2p1d"}
model = DeePTBE3(
    basis=basis,
    backbone="slem",  # 可选 "slem" 或 "lem"
    n_layers=2,
    n_radial_basis=8,
    r_max=5.0,
    irreps_hidden="8x0e + 4x1o + 4x1e + 4x2e + 2x2o + 2x3o + 2x4e",
    avg_num_neighbors=4.0,
    tp_radial_emb=True,
    tp_radial_channels=(32,),
    latent_channels=(32,),
    latent_dim=32,
    factorize=True,
)

data = model.prepare(
    {
        "pos": torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.3, -0.2], [-0.4, 1.3, 0.5]]),
        "atomic_numbers": torch.tensor([6, 8, 1]),
    }
)
out = model(data)
onsite_packed = out["node_features"]    # (N, D_RME)
offsite_packed = out["edge_features"]   # (E, D_RME)

onsite_blocks = unpack_upper_triangular_blocks(
    onsite_packed, model.orbital_spec, symmetrize=True
)
assert onsite_blocks.shape == (3, model.orbital_spec.full_basis_norb, model.orbital_spec.full_basis_norb)
```

跨框架权重无损转换、输入方向对齐与前向/反向/二阶导数验证详见 [轨道模型转换](../conversion/orbital_models.md#deeptb-e3)。

---

## API {#api}

::: equitorch.nn.models.deeptb_e3.OrbitalPairSpec
::: equitorch.nn.models.deeptb_e3.DeePTBE3
::: equitorch.nn.models.deeptb_e3.DeePTBSlemBackbone
::: equitorch.nn.models.deeptb_e3.DeePTBLemBackbone
::: equitorch.nn.models.deeptb_e3.DeePTBReadout
::: equitorch.nn.models.deeptb_e3.DeePTBScaleShift
::: equitorch.nn.models.deeptb_e3.DeePTBEdgeFrame
::: equitorch.nn.models.deeptb_e3.DeePTBSO2Linear
::: equitorch.nn.models.deeptb_e3.SeparableLayerNorm
::: equitorch.nn.models.deeptb_e3.DeePTBGate
::: equitorch.nn.models.deeptb_e3.DeePTBInitLayer
::: equitorch.nn.models.deeptb_e3.DeePTBSlemLayer
::: equitorch.nn.models.deeptb_e3.DeePTBLemLayer
::: equitorch.nn.models.deeptb_e3.unpack_upper_triangular_blocks
