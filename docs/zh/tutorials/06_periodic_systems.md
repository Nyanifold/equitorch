# 第 6 章：周期性边界条件（PBC）体系

前五章覆盖了从非周期分子图到 $O(3)/O(2)$ 等变算子的完整积木。在晶体材料、表面催化与低维纳米结构中，原子排布在周期性晶格（Periodic Boundary Conditions, PBC）中无限重复。本章展示 `equitorch` 如何用**晶胞矩阵 $\mathbf{A}$ 与整数位移 $\mathbf{S}_e$** 把周期几何全部收敛到 `(E, 3)` 边向量上，从而实现第 3～5 章所有等变模块**零修改直接复用**，并通过**虚应变自动微分**一次同时读出保守原子力与应力张量。

---

## 6.1 三维与低维（2D/1D）周期体系、晶胞与整数位移 $\mathbf{S}_e$ {#pbc-geometry}

一个周期性原胞由按行排列的三个晶格基矢组成的 $3\times 3$ 晶胞矩阵 $\mathbf{A}$ 与三轴周期标志 `pbc` 共同描述：

$$
\mathbf{A} = \begin{pmatrix} \mathbf{a}_1^\top \\ \mathbf{a}_2^\top \\ \mathbf{a}_3^\top \end{pmatrix} \in \mathbb{R}^{3\times 3}, \qquad
\mathrm{pbc} = (p_1, p_2, p_3) \in \{\mathrm{True}, \mathrm{False}\}^3.
$$

- **3D 体相晶体**：`pbc = (True, True, True)`；
- **2D 表面平板/层状材料**：如 `pbc = (True, True, False)`（第 3 轴为真空层法向）；
- **1D 纳米线/链**：如 `pbc = (True, False, False)`；
- **0D 孤立分子**：`pbc = (False, False, False)`。

在周期晶格中，原子 $i$ 的邻居 $j$ 可能不在主晶胞里，而是在隔壁或更远的周期镜像胞中。因此每条有向边 $e$ 除了记录原胞内的 `(src(e), dst(e))`，还要带上一个**整数晶格偏移向量** $\mathbf{S}_e = (S_{e,1}, S_{e,2}, S_{e,3}) \in \mathbb{Z}^3$（在非周期轴上恒为 0）。于是统一的可微边位移向量就是：

$$
\mathbf{r}_e = \mathbf{r}_{\mathrm{dst}(e)} + \mathbf{S}_e \mathbf{A} - \mathbf{r}_{\mathrm{src}(e)}, \qquad r_e = \|\mathbf{r}_e\|_2.
$$

调用 `equitorch.processing.prepare_edge_domain(data, cutoff=r_cut)` 时，只要输入字典包含 `cell` 和非全 `False` 的 `pbc`，它就会自动建出包含跨晶胞镜像的有向边 `edge_index` `(2, E)` 与 `unit_shifts` `(E, 3)`，随后 `edge_geometry` 照常给出保留 `pos` 与 `cell` 梯度的 $\mathbf{r}_e$ 和 $r_e$。

---

## 6.2 多镜像邻居图与等变算子的零修改复用 {#multi-image-reuse}

当原胞尺寸小于 $2 r_{\mathrm{cut}}$ 时，周期图会出现非周期分子里没有的**多镜像平行边**：
- 同一对原胞原子 `(i, j)` 之间会有多条不同的 $\mathbf{S}_e$ 边；
- 原子 $i$ 甚至会连向相邻镜像胞中的自己（`src == dst` 且 $\mathbf{S}_e \neq \mathbf{0}$ 的**自镜像边**）。

**为什么前面所有等变模块无需改一行代码就能跑晶体？** 因为所有晶胞和跨镜像几何信息已经在 `edge_geometry` 里化成了普通的 `(E, 3)` 边向量和 `(E,)` 边长！后面的 `RadialBasis`、`SphericalHarmonics`、`TensorProduct`、`EdgeFrame`、`O3ToO2Aligned` 与 `ScatterSum` 根本不需要知道边是不是跨晶胞来的。

---

### Example 6.1 & 6.2：MP 晶体多镜像边检视与晶格整数平移不变性

先加载离线 Materials Project 晶体样本，观察它在 $r_{\mathrm{cut}}=5.0\,\text{\AA}$ 下的自镜像边与多镜像平行边：

```python
from collections import Counter
import torch
from equitorch.data import load_mp
from equitorch.processing import prepare_edge_domain, edge_geometry

mp0 = load_mp(num=1, dtype=torch.float64)[0]
print(f"晶体 {mp0['name']}: N={mp0['pos'].shape[0]}, pbc={mp0['pbc'].tolist()}")

r_cut = 5.0
g = prepare_edge_domain(mp0, cutoff=r_cut)
edge_index, shifts = g["edge_index"], g["unit_shifts"]
vec, length = edge_geometry(g["pos"], edge_index, shifts, g["cell"], g["batch"])
print(f"截断半径 {r_cut} Å 下共生成 E={edge_index.shape[1]} 条周期有向边")

self_mask = edge_index[0] == edge_index[1]
print(f"自镜像边数量: {self_mask.sum().item()}, 示例偏移 S_e: {shifts[self_mask][:3].tolist()}")

pair_counts = Counter(zip(edge_index[0].tolist(), edge_index[1].tolist()))
multi_pairs = [(pair, cnt) for pair, cnt in pair_counts.items() if cnt > 1]
print(f"存在 {len(multi_pairs)} 组多镜像原子对，例如 {multi_pairs[0][0]} 共有 {multi_pairs[0][1]} 条平行边")
```

```text
晶体 mp-1187225: N=4, pbc=[True, True, True]
截断半径 5.0 Å 下共生成 E=200 条周期有向边
自镜像边数量: 48, 示例偏移 S_e: [[-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]
存在 16 组多镜像原子对，例如 (0, 2) 共有 16 条平行边
```

再验证**晶格整数平移不变性**：把原胞里第 0 个原子沿晶格矢量 $\mathbf{a}_1$ 平移整整一个晶胞并重新建图，所有边的距离集合保持严格不变：

```python
mp_wrapped = dict(mp0)
mp_wrapped["pos"] = mp0["pos"].clone()
mp_wrapped["pos"][0] = mp_wrapped["pos"][0] + mp0["cell"][0]  # r_0 -> r_0 + a_1

g_w = prepare_edge_domain(mp_wrapped, cutoff=r_cut)
_, len_w = edge_geometry(g_w["pos"], g_w["edge_index"], g_w["unit_shifts"], g_w["cell"], g_w["batch"])

diff_max = (torch.sort(length).values - torch.sort(len_w).values).abs().max().item()
print("晶格整数平移后全图边长集合最大差值:", diff_max)
assert torch.allclose(torch.sort(length).values, torch.sort(len_w).values)
```

```text
晶格整数平移后全图边长集合最大差值: 0.0
```

![3x3 二维周期晶格多镜像边示意图](../assets/tutorials/vis_6_1_pbc_multi_image.png)

*图 6.1：主晶胞 $(0,0)$ 及其周围 8 个镜像晶胞的多镜像邻居关系。中心原子 $i$ 的截断圆同时覆盖了不同镜像胞中的原子 $j$ 以及相邻镜像胞中的自身镜像 $i$（红线自镜像边）。*

---

## 6.3 周期体系的保守力、位力（Virial）与应力张量（Stress）自动微分读出 {#stress-autograd}

在晶体动力学（NPT 系综）和结构弛豫中，除了原子力 $\mathbf{F}_i$，还需要体系对晶胞形变的响应——**应力张量（Cauchy Stress）** $\boldsymbol{\sigma} \in \mathbb{R}^{3\times 3}$。

### 虚应变法（Virtual Strain Method）

引入一个前向值为 $\mathbf{0}$ 的对称 $3\times 3$ 无穷小应变矩阵 $\boldsymbol{\varepsilon} = \boldsymbol{\varepsilon}^\top$（`requires_grad=True`），同时对原子坐标和晶胞施加仿射变形：

$$
\mathbf{r}_i(\boldsymbol{\varepsilon}) = \mathbf{r}_i(\mathbf{I} + \boldsymbol{\varepsilon}), \qquad
\mathbf{A}(\boldsymbol{\varepsilon}) = \mathbf{A}(\mathbf{I} + \boldsymbol{\varepsilon}).
$$

计算图从总能量 $E$ 顺着 $\mathbf{r}_e(\boldsymbol{\varepsilon})$ 反向自动微分一次，就能同步读出两项物理量：
1. **原子力（`1o` 极矢量）**：$\mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i}$；
2. **位力与应力（`0e + 2e` 对称二阶张量）**：$\mathbf{W} = -\frac{\partial E}{\partial \boldsymbol{\varepsilon}}\big|_{\mathbf{0}},\quad \boldsymbol{\sigma} = \frac{1}{\Omega}\frac{\partial E}{\partial \boldsymbol{\varepsilon}}\big|_{\mathbf{0}}$（其中晶胞体积 $\Omega = |\det \mathbf{A}|$）。

在 `equitorch` 中，用 `equitorch.processing.apply_graph_strain(pos, disp, batch, cell=cell)` 施加对称应变，再用 `equitorch.nn.scalar_gradients(E, (pos, disp), ...)` 即可直接求导。

---

### Example 6.3：搭建周期边对齐 $O(2)$ 势能网络并检验力与应力自动微分

首先定义结合第 5 章 `O3ToO2Aligned(..., mmax=1, o2=True)`、`LinearO2` 与 `GateO2` 的 2 层周期势能网络：

```python
import torch
import torch.nn as nn
from equitorch import (
    ChanneledIrreps, RadialBasis, PolynomialCutoff,
    O3ToO2Aligned, O2AlignedToO3, LinearO2, GateO2, SplitIrreps, ScatterSum,
    FromEuc, ToEuc, RepresentationAction,
)
from equitorch.core import representation_from_eulers
from equitorch.core.wigner_d import WignerD
from equitorch.data import load_mp
from equitorch.processing import prepare_edge_domain, edge_geometry, apply_graph_strain
from equitorch.nn import EdgeFrame, RadialFeatures, scalar_gradients

class PeriodicO2Potential(nn.Module):
    def __init__(self, channels=6, mmax=1, r_cut=5.0):
        super().__init__()
        self.o3_spec = ChanneledIrreps("1x0e + 1x1o + 1x2e", channels)
        self.radial = RadialFeatures(
            RadialBasis(8, r_cut=r_cut, kind="bessel_sin"),
            PolynomialCutoff(r_max=r_cut, p=6),
        )
        self.wigner = WignerD(2, irreps=self.o3_spec.irreps)
        self.frame = EdgeFrame(
            self.o3_spec.irreps, mmax=mmax, reference="smooth",
            inverse_rescale=False, compute_dtype=torch.float64,
        )
        self.to_o2 = O3ToO2Aligned(self.o3_spec, mmax=mmax, o2=True)
        self.to_o3 = O2AlignedToO3(self.o3_spec, mmax=mmax, o2=True)
        o2_spec = ChanneledIrreps(self.to_o2.irreps_o2, channels)  # o2: 3x0e + 2x1

        self.edge_env = nn.Linear(8, channels, bias=False)
        self.lin1 = LinearO2(o2_spec, o2_spec)
        o2_hid = ChanneledIrreps("o2: 5x0e + 2x1", channels)
        self.lin2 = LinearO2(o2_spec, o2_hid)
        self.split = SplitIrreps(o2_hid, [1, 1])
        self.gate_o2 = GateO2(torch.sigmoid, ChanneledIrreps("o2: 2x1", channels), mode="real")
        self.scatter = ScatterSum()
        self.head = nn.Linear(channels, 1, bias=False)

    def forward(self, pos, cell, batch, edge_index, unit_shifts):
        N = pos.shape[0]
        vec, length = edge_geometry(pos, edge_index, unit_shifts, cell, batch)
        env = torch.nn.functional.silu(self.edge_env(self.radial(length)))
        D_fwd, D_inv = self.frame(vec, self.wigner)

        # 第 1 层：把边局部轴向 (m=0) 径向特征提升到全局 0e+1o+2e 节点特征
        seed_o2 = pos.new_zeros(vec.shape[0], self.to_o2.irreps_o2.dim, env.shape[-1])
        seed_o2[:, :3, :] = env.unsqueeze(1)
        h1 = self.scatter(self.to_o3(self.lin1(seed_o2), D_inv), edge_index, num_nodes=N)

        # 第 2 层：旋入边局部架 -> mmax=1 截断 -> LinearO2 + GateO2 -> 旋回全局聚合
        m2 = self.lin2(self.to_o2(h1[edge_index[0]], D_fwd))
        s_all, higher = self.split(m2)
        s_out = torch.nn.functional.silu(s_all[:, :3, :])
        h_out = self.gate_o2(higher, s_all[:, 3:, :])
        m2_o2 = torch.cat([s_out, h_out], dim=-2) * env.unsqueeze(1)
        h2 = h1 + self.scatter(self.to_o3(m2_o2, D_inv), edge_index, num_nodes=N)

        return self.head(h2[:, 0, :]).sum()
```

接着在 `MP[0]` 晶体上施加零初值虚应变 `disp`，调用 `scalar_gradients` 一次求得力与应力，并与双边有限差分对拍：

```python
torch.manual_seed(0)
mp0 = load_mp(num=1, dtype=torch.float64)[0]
g0 = prepare_edge_domain(mp0, cutoff=5.0)
model = PeriodicO2Potential(channels=6).double()

pos0 = g0["pos"].detach().clone().requires_grad_(True)
cell0 = g0["cell"].unsqueeze(0).detach().clone()
disp = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)

pos_def, cell_def = apply_graph_strain(pos0, disp, g0["batch"], cell=cell0)
E = model(pos_def, cell_def, g0["batch"], g0["edge_index"], g0["unit_shifts"])
g_pos, g_disp = scalar_gradients(E, (pos0, disp), create_graph=False)
forces = -g_pos
vol = torch.abs(torch.linalg.det(cell0[0]))
stress = g_disp[0] / vol

eps = 1e-6
fd_stress = torch.zeros(3, 3, dtype=torch.float64)
for i in range(3):
    for j in range(3):
        dp = torch.zeros(1, 3, 3, dtype=torch.float64); dp[0, i, j] = eps
        dm = torch.zeros(1, 3, 3, dtype=torch.float64); dm[0, i, j] = -eps
        pp, cp = apply_graph_strain(pos0.detach(), dp, g0["batch"], cell=cell0)
        pm, cm = apply_graph_strain(pos0.detach(), dm, g0["batch"], cell=cell0)
        Ep = model(pp, cp, g0["batch"], g0["edge_index"], g0["unit_shifts"])
        Em = model(pm, cm, g0["batch"], g0["edge_index"], g0["unit_shifts"])
        fd_stress[i, j] = (Ep - Em) / (2.0 * eps * vol)

print("应力对称性误差 ||σ - σ^T||:", (stress - stress.T).abs().max().item())
print("AD 应力 vs 有限差分最大误差: ", (stress - fd_stress).abs().max().item())
assert torch.allclose(stress, stress.T)
assert torch.allclose(stress, fd_stress, atol=1e-9)
```

```text
应力对称性误差 ||σ - σ^T||: 0.0
AD 应力 vs 有限差分最大误差:  4.6385853491592854e-11
```

最后验证整个周期模型（包含 `mmax=1` 边对齐网络以及自动微分求出的力和应力）在含镜像反射的 $O(3)$ 变换（$\det Q = -1$）下满足各自物理变换律：能量不变、力按 $\mathbf{F}Q^\top$ 变换、应力按 $Q\boldsymbol{\sigma}Q^\top$ 变换：

```python
a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_1o = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_1o)).T
Q = -R_so3  # 乘以空间反演 -I，det(Q) = -1

pos_r = (pos0.detach() @ Q.T).requires_grad_(True)
cell_r = cell0 @ Q.T
disp_r = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
pos_dr, cell_dr = apply_graph_strain(pos_r, disp_r, g0["batch"], cell=cell_r)
E_r = model(pos_dr, cell_dr, g0["batch"], g0["edge_index"], g0["unit_shifts"])
gp_r, gd_r = scalar_gradients(E_r, (pos_r, disp_r), create_graph=False)
forces_r = -gp_r
stress_r = gd_r[0] / torch.abs(torch.linalg.det(cell_r[0]))

print("O(3) 能量不变误差:  ", (E - E_r).abs().item())
print("O(3) 力等变误差:    ", torch.linalg.vector_norm(forces_r - forces @ Q.T, dim=-1).max().item())
print("O(3) 应力等变误差:  ", torch.linalg.matrix_norm(stress_r - Q @ stress @ Q.T).item())
assert torch.allclose(E, E_r)
assert torch.allclose(forces_r, forces @ Q.T)
assert torch.allclose(stress_r, Q @ stress @ Q.T)
```

```text
O(3) 能量不变误差:   3.885780586188048e-16
O(3) 力等变误差:     9.44261740627199e-15
O(3) 应力等变误差:   1.1424162772750837e-15
```

![晶胞虚应变变形与能量应变切线验证](../assets/tutorials/vis_6_3_virtual_strain_stress.png)

*图 6.3：单轴虚应变 $\varepsilon_{xx}$ 下的晶胞与原子仿射形变示意图（左），以及网络势能曲线 $E(\varepsilon_{xx})$ 在 $\varepsilon_{xx}=0$ 处的切线斜率与自动微分应力乘积 $\Omega\sigma_{xx}$ 严格吻合的实测对比（右）。*

---

## 本章小结与延伸阅读

- **周期几何统一**：`prepare_edge_domain` 与 `edge_geometry` 将 3D/2D/1D 周期晶胞与整数位移 $\mathbf{S}_e$ 统一收敛为 `(E, 3)` 边向量，使第 3～5 章的全部等变模块无需修改即可直接用于晶体体系。
- **虚应变自动微分**：`apply_graph_strain` 配合 `scalar_gradients` 一次反向传播同时读出保守原子力（`1o`）与对称应力张量（`0e + 2e`）。
- **延伸阅读**：[图处理与可微几何](../data/processing.md) · [物理读出](../nn/physical_readout.md) · [梯度输出](../nn/gradient_output.md)
