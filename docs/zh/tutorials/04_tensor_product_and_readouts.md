# 第 4 章：$SO(3)/O(3)$ 张量积与二阶/自旋张量不可约表示编码与读出

第 3 章的等变线性层严格限制在同一个 $(l, p)$ 块内部，无法把 `1o` 方向信息耦合出 `2e` 四极矩，也无法把两个向量乘在一起。想要让不同角动量之间产生相互作用、或者把网络隐藏特征还原成物理二阶张量（极化率、应力）和量子力学轨道/自旋哈密顿量，就需要本章的核心工具——**双线性张量积（Tensor Product）与直积正交分解**。

同样地，我们只从几何与矩阵直觉讲起，不假设读者预先学过表示论，用到哪一条规则就当场解释清楚。

---

## 4.1 $SO(3)$ 与 $O(3)$ 张量积：无权全路径与加权可选路径 {#tensor-product}

### 为什么把两个向量做外积就能生出新角动量？

拿两个三维极矢量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^3$（各带 `1o` 表示）做外积，会得到一个 $3\times 3$ 矩阵 $T_{ij} = u_i v_j$（共 9 个数）。在线性代数里，任何 $3\times 3$ 矩阵都可以正交拆分成三部分：
1. **迹（1 维）**：$\frac{1}{3}\operatorname{Tr}(T) = \frac{1}{3}(\mathbf{u}\cdot\mathbf{v})$ —— 旋转和反演下不变，就是 **`0e` 标量**；
2. **反对称部分（3 维）**：$\frac{1}{2}(T - T^\top)$，等价于叉乘 $\mathbf{u}\times\mathbf{v}$ —— 旋转按 1 阶转，反演时两个极矢量负号抵消，就是 **`1e` 轴矢量**；
3. **无迹对称部分（5 维）**：$\frac{1}{2}(T + T^\top) - \frac{1}{3}\operatorname{Tr}(T)I_3$ —— 这 5 个独立分量在旋转下只内部混合，正是 **`2e` 四极矩**！

你看：$1 + 3 + 5 = 9$，正好把 $3\times 3$ 外积空间**无损拆完**！把这种“两个表示块相乘后拆成哪些标准目标块”的固定正交投影表，就叫 **Clebsch–Gordan（CG）系数** $C^{l_3, m_3}_{l_1, m_1; l_2, m_2}$：

$$
\big(u^{(l_1, p_1)} \otimes_{l_3} v^{(l_2, p_2)}\big)_{m_3}
= \sum_{m_1=-l_1}^{l_1} \sum_{m_2=-l_2}^{l_2} C^{l_3, m_3}_{l_1, m_1; l_2, m_2}\, u^{(l_1, p_1)}_{m_1}\, v^{(l_2, p_2)}_{m_2}.
$$

不是任意两个块都能耦合出任意目标块，它只需遵守两条极其简单的**选择定则**（类比两个角动量箭头相加减）：
1. **角动量三角定则**：输出阶数 $l_3$ 必须落在 $|l_1 - l_2| \le l_3 \le l_1 + l_2$ 之间（例如 $1 \otimes 1$ 只能生出 $0, 1, 2$）；
2. **$O(3)$ 宇称乘法定则**：输出宇称等于两输入宇称相乘 $p_3 = p_1 p_2$（偶 $\times$ 偶 $=$ 偶，奇 $\times$ 奇 $=$ 偶，偶 $\times$ 奇 $=$ 奇；纯 $SO(3)$ 无此限制）。

### `equitorch` 张量积的核心约定：副本路径与通道模式 `mode` 正交分离

在 `equitorch` 中，把“哪些副本互相乘”与“通道 $C$ 怎么对应”彻底分开：

1. **副本连接（`paths` / `copy_paths`）**：
   - `paths=[(i1, i2, i3), ...]` 按块编号筛选允许耦合的块三元组；
   - `copy_paths=[(I, J, K), ...]` 进一步按全局基础副本编号精确指定连接（默认枚举全部合法组合，总路径数记为 $P$）。
2. **三种独立通道模式 `mode`**（第一输入始终携带显式通道轴 `(N, D1, C)`，两输入共享行数 $N$）：

| `equitorch` 通道模式 | 第一输入 Shape | 第二输入 Shape | 输出 Shape | 直观用途 |
|---|---|---|---|---|
| `"uuu"` | `(N, D1, C)` | `(N, D2, C)` | `(N, D3, C)` | 两个多通道特征按通道一对一相乘（如 Allegro） |
| `"u1u"` | `(N, D1, C)` | `(N, D2)` 或 `(N, D2, 1)` | `(N, D3, C)` | 第二输入是单通道（如边方向球谐），向 $C$ 通道广播 |
| `"uu1"` | `(N, D1, C)` | `(N, D2, C)` | `(N, D3)` 或 `(N, D3, 1)` | 两输入逐通道相乘后沿 $C$ 求和归约为单通道 |

### 无权全路径、加权路径与方向消息层

- **`equitorch.FullTensorProduct`**：无学习参数，把每对合法输入副本的乘积全部分裂为独立输出副本（适合完整保留乘积后再用 `PerIrrepLinear` 混合）。
- **`equitorch.TensorProduct`**：显式声明 `irreps_out`，为每条允许路径分配可学权重（权重总数为 `C * P`；设 `internal_weights=False` 时，前向接收 `(C, P)` 共享权重或由径向 MLP 生成的逐边权重 `(N, C, P)`）。
- **`equitorch.nn.TensorProductMessage`**：把“读取发送端特征 $\to$ 与单通道边球谐做 `u1u` 带权张量积 $\to$ 按接收端 `ScatterSum` 聚合”打包成一行可用的图消息层（注意它的节点输入/输出使用展平布局 `(N, D * C)`，边权重形状为 `(E, P * C)`）。

---

### Example 4.1：`1o ⊗ 1o` 拆解与方向等变 MPNN 分辨键角

首先，用无参数的 `FullTensorProduct` 把两个 3D 向量 $\mathbf{u}, \mathbf{v}$ 相乘，亲眼验证输出 `1x0e + 1x1e + 1x2e` 的前两段确实精确对应点积 $\mathbf{u}\cdot\mathbf{v}$ 和叉乘 $\mathbf{u}\times\mathbf{v}$：

```python
import math
import torch
import torch.nn as nn
from equitorch import ChanneledIrreps, FullTensorProduct, SphericalHarmonics, TensorNorm
from equitorch.core import RadialBasis, PolynomialCutoff
from equitorch.data import SpeciesTable
from equitorch.processing import edge_displacements
from equitorch.nn import RadialFeatures, TensorProductMessage
from equitorch.nn.mlp import ScalarMLPFunction

s1 = ChanneledIrreps("1x1o", 1)
ftp = FullTensorProduct(s1, s1, mode="uuu").double()
print("1o ⊗ 1o 输出不可约表示:", ftp.irreps_out)

u_euc = torch.tensor([[1.0, 2.0, -1.0]], dtype=torch.float64)
v_euc = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float64)
u_1o = u_euc[:, [1, 2, 0]].unsqueeze(-1)  # 转为 equitorch (y, z, x) 并加 C=1 轴
v_1o = v_euc[:, [1, 2, 0]].unsqueeze(-1)

out_uv = ftp(u_1o, v_1o).squeeze(-1)  # (1, 9): [0e(1), 1e(3), 2e(5)]
dot_ref = (u_euc * v_euc).sum(dim=-1, keepdim=True)
cross_ref = torch.linalg.cross(u_euc, v_euc)
cross_1e_xyz = out_uv[:, 1:4][:, [2, 0, 1]]  # (y, z, x) -> (x, y, z)

print("0e 分量 / (u·v) 比例:", round((out_uv[:, :1] / dot_ref).item(), 6))
print("1e 分量 / (u×v) 比例:", [round(x, 6) for x in (cross_1e_xyz / cross_ref)[0].tolist()])
```

```text
1o ⊗ 1o 输出不可约表示: 1x0e + 1x1e + 1x2e
0e 分量 / (u·v) 比例: 0.57735
1e 分量 / (u×v) 比例: [0.707107, 0.707107, 0.707107]
```

这里的 `0.57735` 正是 $1/\sqrt{3}$，`0.707107` 正是 $1/\sqrt{2}$——这正是规范正交 CG 系数的归一化常数！

现在用 `RadialFeatures` + `ScalarMLPFunction` + `TensorProductMessage` + `TensorNorm` 升级第 2 章的模型，看看它能否分辨“等键长但键角不同”的平面正方形与正四面体：

```python
class EquivariantMPNN(nn.Module):
    def __init__(self, num_types=2, channels=8, num_basis=8, r_cut=2.5):
        super().__init__()
        self.node_spec = ChanneledIrreps("1x0e + 1x1o + 1x2e", channels)
        self.sh = SphericalHarmonics(2, normalization="component", normalize_input=True)
        self.embed = nn.Embedding(num_types, channels)
        self.radial = RadialFeatures(
            RadialBasis(num_basis, r_cut=r_cut, kind="bessel_sin"),
            PolynomialCutoff(r_max=r_cut, p=6),
        )
        self.msg = TensorProductMessage(self.node_spec, self.sh.o3_irreps, self.node_spec)
        self.rad_mlp = ScalarMLPFunction(num_basis, self.msg.weight_numel, 1, 16, "silu")
        self.tnorm = TensorNorm(self.node_spec)
        self.head = nn.Linear(3 * channels, 1)

    def forward(self, pos, atom_types, edge_index):
        N, D, C = pos.shape[0], self.node_spec.irreps.dim, self.node_spec.num_channels
        h = pos.new_zeros(N, D, C)
        h[:, 0, :] = self.embed(atom_types)
        h_flat = h.flatten(-2)  # TensorProductMessage 接收 (N, D * C)
        vec = edge_displacements(pos, edge_index)
        dist = torch.linalg.vector_norm(vec, dim=-1)
        w = self.rad_mlp(self.radial(dist))
        sh_edge = self.sh(vec)
        # 第一层写入方向信息，第二层使邻居方向特征相互耦合生成可区分角度的 0e 不变量
        h_flat = h_flat + self.msg(h_flat, sh_edge, w, edge_src=edge_index[0], edge_dst=edge_index[1], num_nodes=N)
        h_flat = h_flat + self.msg(h_flat, sh_edge, w, edge_src=edge_index[0], edge_dst=edge_index[1], num_nodes=N)
        inv = self.tnorm(h_flat.unflatten(-1, (D, C))).flatten(-2)  # (N, 3 * C)
        return self.head(inv).sum()

torch.manual_seed(0)
eq_model = EquivariantMPNN().double()
d = 1.5
s = d / math.sqrt(3.0)
pos_sq  = torch.tensor([[0,0,0], [d,0,0], [-d,0,0], [0,d,0], [0,-d,0]], dtype=torch.float64)
pos_tet = torch.tensor([[0,0,0], [s,s,s], [s,-s,-s], [-s,s,-s], [-s,-s,s]], dtype=torch.float64)
types = SpeciesTable((1, 6)).encode(torch.tensor([6, 1, 1, 1, 1]))
edge_c = torch.tensor([[1, 2, 3, 4], [0, 0, 0, 0]], dtype=torch.long)

e_sq = eq_model(pos_sq, types, edge_c)
e_tet = eq_model(pos_tet, types, edge_c)
print(f"等变 MPNN 平面正方形能量: {e_sq.item():.6f}")
print(f"等变 MPNN 正四面体能量:   {e_tet.item():.6f}")
assert abs((e_sq - e_tet).item()) > 1e-3
```

```text
等变 MPNN 平面正方形能量: -2.272039
等变 MPNN 正四面体能量:   -2.259015
```

与第 2 章完全退化的纯径向模型不同，方向等变 MPNN 清晰区分出了平面正方形与正四面体！

![TensorProductPlan 副本路径与三种通道模式](../assets/tutorials/vis_4_1_tp_plans_and_modes.png)

*图 4.1：`TensorProductPlan` 中块级 `paths` 展开为全局副本级 `copy_paths` 的连接示意图（左），以及 `uuu`、`u1u`、`uu1` 三种正交独立通道模式的张量形状契约（右）。*

---

## 4.2 二阶张量的不可约表示编码、对称约束与逆分解读出 {#rank2-readout}

现实中的很多物理输出不是标量或向量，而是**二维矩阵/二阶张量** $T \in V_A \otimes V_B$：
- 分子的极化率张量 $\boldsymbol{\alpha} \in \mathbb{R}^{3\times 3}$（对称矩阵 $T_{ij} = T_{ji}$）或 Born 有效电荷（一般非对称 $3\times 3$ 矩阵）；
- 量子化学里原子 $i$ 的 $p$ 轨道（$l=1$，3 维）与原子 $j$ 的 $d$ 轨道（$l=2$，5 维）之间的哈密顿量子块 $H_{pd} \in \mathbb{R}^{3\times 5}$。

当分子发生变换 $g \in O(3)$ 时，矩阵的行和列必须**同时旋转**，变换律为双边矩阵乘法：

$$
T \longmapsto D_A(g)\, T\, D_B(g)^\top.
$$

如何在神经网络里预测出严格满足这种双边变换律的矩阵？秘密就在于前面提到的**正交同构**：

- **`equitorch.core.IrrepsProduct(*factors, symmetry=None)`（矩阵 $\to$ 不可约直和）**：把展平的矩阵按 CG 正交基拆解成一维拼接的不可约分量（例如 $3\times 3$ 矩阵 $\to$ `0e + 1e + 2e`）；
- **`equitorch.core.IrrepsFactorize(*factors, symmetry=None)`（不可约直和 $\to$ 矩阵）**：作为 `IrrepsProduct` 的严格逆变换，把网络预测出的 `0e + 1e + 2e` 系数无损还原为 $3\times 3$ 矩阵！

### 矩阵对称性筛选（`symmetry` 参数）

如果物理张量本身具有对称性（例如极化率必须对称 $\boldsymbol{\alpha} = \boldsymbol{\alpha}^\top$），只需在构造 `IrrepsProduct` / `IrrepsFactorize` 时传入 `symmetry`：
- `symmetry="sym"`：只保留对称分量 $T_{ij} = T_{ji}$。对 `1o ⊗ 1o`，自动丢掉反对称的 `1e`，只保留 **`0e + 2e`**（1 维迹 + 5 维无迹对称四极矩 = 6 个独立数）；
- `symmetry="alt"`：只保留反对称分量 $T_{ij} = -T_{ji}$，对 `1o ⊗ 1o` 只保留 **`1e`**（3 个独立数）；
- 三阶张量时还支持 `symmetry=[2, 1]` 筛选混合置换对称分量（例如压电/高阶非线性极化率）。

### 开箱即用的高层张量读出（`equitorch.nn`）

- **`equitorch.nn.Rank2TensorReadout` & `equitorch.nn.PairMatrixReadout`**：专注纯二阶物理张量（极化率、应力、Born 有效电荷、原子对 $3\times 3$ Hessian 等），串联 `PerIrrepLinear` + `IrrepsFactorize` + 轴重排（如 `"cartesian"`）+ 对称化与可选稠密组装；
- **`equitorch.nn.SymmetricTensorReadout`**：专门从 `(..., 9)`（`l=0, 1, 2`）特征直接恢复 $3\times 3$ 对称张量；
- **`equitorch.nn.OrbitalExpansion`**：统一的纯代数单块轨道算子展开基座（不经 `Rank2TensorReadout`，因为无自旋为 Rank-2 而有自旋本质上是 Rank-3），正交支持 $SO(3)/O(3)$、静态/动态权重（`internal_weights`）、无自旋/有自旋（`spinful`）以及**耦合 irreps 空间掩码（`irrep_mask` / `project`）**；
- **`equitorch.nn.OperatorBlockReadout`**：在双路 `OrbitalExpansion` 之上封装图级物理契约，处理多元素轨道表公共填充、irreps 空间元素掩码、节点对角块 `onsite` 与原子对非对角块 `offsite` 编排以及跨边厄米对称化 $H_e \leftarrow s(H_e + H_{\mathrm{rev}(e)}^\dagger)$。

---

### Example 4.2：$3\times 3$ 极化率分解与 $p\text{-}d$ 轨道块双向验证

首先演示 $3\times 3$ 矩阵如何通过 `IrrepsProduct` 与 `IrrepsFactorize` 精确拆分出对称部（`0e + 2e`）和反对称部（`1e`），并用 `Rank2TensorReadout` 从隐藏特征直接读出对称极化率：

```python
import torch
from equitorch import Irrep, Irreps, RepresentationAction, FromEuc, ToEuc
from equitorch.core import IrrepsProduct, IrrepsFactorize, representation_from_eulers, representation_from_matrix
from equitorch.nn import Rank2TensorReadout

vec = Irrep(1, -1)  # 1o
prod_full = IrrepsProduct(vec, vec, dtype=torch.float64)
fact_full = IrrepsFactorize(vec, vec, dtype=torch.float64)
print("1o ⊗ 1o 不可约直和:", prod_full.irreps_out)

torch.manual_seed(42)
M_cart = torch.randn(2, 3, 3, dtype=torch.float64)
perm_to_yzw = torch.tensor([1, 2, 0])
perm_to_xyz = torch.tensor([2, 0, 1])

# 将 (x, y, z) 重排为 equitorch (y, z, x) 后正交分解为 [0e(1), 1e(3), 2e(5)]
M_yzw = M_cart[:, perm_to_yzw][:, :, perm_to_yzw]
c = prod_full(M_yzw.reshape(2, 9))

# 仅保留 0e + 2e 还原对称部；仅保留 1e 还原反对称部
c_sym = c.clone(); c_sym[:, 1:4] = 0.0
c_alt = c.clone(); c_alt[:, 0] = 0.0; c_alt[:, 4:] = 0.0
M_sym_rec = fact_full(c_sym).reshape(2, 3, 3)[:, perm_to_xyz][:, :, perm_to_xyz]
M_alt_rec = fact_full(c_alt).reshape(2, 3, 3)[:, perm_to_xyz][:, :, perm_to_xyz]

print("对称部还原最大误差:  ", (M_sym_rec - 0.5 * (M_cart + M_cart.transpose(-1, -2))).abs().max().item())
print("反对称部还原最大误差:", (M_alt_rec - 0.5 * (M_cart - M_cart.transpose(-1, -2))).abs().max().item())

readout = Rank2TensorReadout("2x0e + 2x1e + 2x2e", "1o", "1o", symmetry="sym", axis_order="cartesian", dtype=torch.float64)
alpha_tensor = readout(torch.randn(2, readout.linear.input_layout.flat_dim, dtype=torch.float64))
print("Rank2TensorReadout 输出形状:", alpha_tensor.shape, "对称误差:", (alpha_tensor - alpha_tensor.transpose(-1, -2)).abs().max().item())
```

```text
1o ⊗ 1o 不可约直和: 1x0e + 1x1e + 1x2e
对称部还原最大误差:   4.440892098500626e-16
反对称部还原最大误差: 3.3306690738754696e-16
Rank2TensorReadout 输出形状: torch.Size([2, 3, 3]) 对称误差: 0.0
```

接着再看一般不同轨道阶的 $p\text{-}d$ 跳跃矩阵 $H_{pd} \in \mathbb{R}^{3\times 5}$（即 `1o ⊗ 2e`）。`IrrepsFactorize("1o", "2e")` 自动算出需要预测 `1o + 2o + 3o`（共 $3+5+7=15$ 维），并在 $O(3)$ 反射变换（$\det Q = -1$）下严格服从双边变换律 $D^{(1o)}(Q) H_{pd} D^{(2e)}(Q)^\top$：

```python
fact_pd = IrrepsFactorize(Irreps("1o"), Irreps("2e"), dtype=torch.float64)
print("p-d 耦合不可约表示:", fact_pd.irreps_out)

coeff_pd = torch.randn(3, 15, dtype=torch.float64)
H_pd = fact_pd(coeff_pd).reshape(3, 3, 5)

a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_rot = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_rot)).T
Q = -R_so3  # 乘以空间反演 -I，det(Q) = -1

D_1o = representation_from_matrix(Irreps("1o"), Q).reshape(1, 3, 3)
D_2e = representation_from_matrix(Irreps("2e"), Q).reshape(1, 5, 5)
D_out = representation_from_matrix(fact_pd.irreps_out, Q)
coeff_pd_rot = RepresentationAction(fact_pd.irreps_out)(coeff_pd, D_out)

H_pd_lhs = fact_pd(coeff_pd_rot).reshape(3, 3, 5)
H_pd_rhs = D_1o @ H_pd @ D_2e.transpose(-1, -2)
err_pd = (H_pd_lhs - H_pd_rhs).abs().max()
print(f"p-d 轨道块 O(3) 双边等变误差: {err_pd.item():.3e}")
assert err_pd < 1e-13
```

```text
p-d 耦合不可约表示: 1x1o + 1x2o + 1x3o
p-d 轨道块 O(3) 双边等变误差: 1.110e-15
```

![二阶张量正交分解拼图与 H2O 哈密顿量分块填充](../assets/tutorials/vis_4_2_rank2_and_hamiltonian.png)

*图 4.2：左图展示 $3\times 3$ 笛卡尔矩阵正交拆解为 `0e` 迹、`1e` 反对称部分与 `2e` 无迹对称部分；右图展示水分子 $\mathrm{H_2O}$ 各原子的在位与异位轨道子块如何填入整分子哈密顿矩阵槽位。*

---

## 4.3 带自旋表示（$2O \times 2O$ Pauli 自旋-轨道）的张量读出 {#spin-readout}

当材料存在**自旋-轨道耦合（SOC）**或外加磁场时，每个空间原子轨道（共 $O$ 个）都要劈裂成自旋向上 $\uparrow$ 和自旋向下 $\downarrow$ 两个态，因此哈密顿量变为 **$2O \times 2O$ 的复矩阵**（按轨道 `[↑, ↓]` 交错排列，可看作 $O\times O$ 个 $2\times 2$ 自旋小块 $H_{\alpha\beta} = \begin{pmatrix} H^{\uparrow\uparrow}_{\alpha\beta} & H^{\uparrow\downarrow}_{\alpha\beta} \\ H^{\downarrow\uparrow}_{\alpha\beta} & H^{\downarrow\downarrow}_{\alpha\beta} \end{pmatrix}$）。

神经网络怎么预测这种带有半整数自旋的复矩阵？答案非常巧妙——**用 Pauli 矩阵做正交基展开，把自旋直接变成整数表示 `0e + 1e`**：

$$
H_{\alpha\beta} = \sum_{q=0}^{3} T_{\alpha\beta, q}\, \sigma_q, \qquad
\{\sigma_0, \sigma_1, \sigma_2, \sigma_3\} = \{I,\ \sigma_y,\ \sigma_z,\ \sigma_x\}.
$$

其中刻意按 `(y, z, x)` 排列的三个 Pauli 矩阵 $(\sigma_y, \sigma_z, \sigma_x)$ 对应自旋角动量算符——在第 1 章里我们学过角动量是**轴矢量 `1e`**，而单位阵 $I$ 是**真标量 `0e`**！于是：
- **原本**：无自旋轨道块只有自然宇称（如 `1o ⊗ 1o = 0e + 1e + 2e` 或 `0e ⊗ 1o = 1o`）；
- **加自旋后**：再和 `0e + 1e` 相乘，与 `1e` 耦合就会产生原本没有的**非自然宇称块**（例如 `1o ⊗ 1o ⊗ 1e` 会生出 `1e` 和 `3e`；`0e ⊗ 1o ⊗ 1e` 会生出 `0o + 1o + 2o`）。因此含自旋读出在物理上需要完整的 **$O(3)$**（保留全部正负宇称）——而且在结构上属于 **3 因子（Rank-3）** 耦合，不应走纯二阶的 `Rank2TensorReadout`。

### `equitorch.processing` 的双向转换与两种物理情形

`equitorch.processing` 提供严格互逆的编解码函数：
- `spin_matrix_to_irreps(matrix)`：把 `(..., 2O, 2O)` 复矩阵分解为 `(real, imag)` 两套 `(..., O, O, 4)` 实系数（分别对应 $\{I, \sigma_y, \sigma_z, \sigma_x\}$ 与 $\{iI, i\sigma_y, i\sigma_z, i\sigma_x\}$）；
- `irreps_to_spin_matrix(real, imag)`：严格逆还原为 `(..., 2O, 2O)` 复矩阵。

注意：**切忌把 `real` 和 `imag` 跨基直接加在一起**！按物理体系是否有磁性（时间反演对称性 TRS $\mathcal{T} = i\sigma_y K$），分两种情况编码：
1. **非磁性 SOC 体系（满足 TRS：$\sigma_y H_{\alpha\beta}^* \sigma_y = H_{\alpha\beta}$）$\to$ 只需 4 个实数 `0e + 1e`**：
   因为时间反演约束使得 $H_{\alpha\beta}$ 只能落在四元数实基 $\{I,\ i\sigma_y,\ i\sigma_z,\ i\sigma_x\}$ 上，所以 `real[..., 1:4]` 与 `imag[..., 0]` 恒为零！直接取 `real[..., :1]` 与 `imag[..., 1:4]` 拼成单个 `0e + 1e` 张量即可。
2. **含磁/外磁场体系（无 TRS，一般复厄米矩阵）$\to$ 需要完整 8 个实数 `2x0e + 2x1e`**：
   分别预测 `real`（`0e+1e`）与 `imag`（`0e+1e`），读出后用 `equitorch.processing.reverse_edge_rows` 对有向边对做实部对称化、虚部反对称化，严格保证 $H_{ji} = H_{ij}^\dagger$。

---

### Example 4.3：$2O \times 2O$ SOC 块在 TRS（4 实数）与含磁非 TRS（8 实数）下的编解码

先看满足 TRS 的非磁性 SOC $p$-轨道（$O=3, 2O=6$）块：验证它在 `spin_matrix_to_irreps` 后只有 4 个实数槽位非零，用单个 `0e + 1e` 编码并无损还原：

```python
import torch
from equitorch import Irreps
from equitorch.core import IrrepsProduct, IrrepsFactorize
from equitorch.processing import spin_matrix_to_irreps, irreps_to_spin_matrix, reverse_edge_rows

torch.manual_seed(7)
c0, cy, cz, cx = [torch.randn(3, 3, dtype=torch.float64) for _ in range(4)]
real_trs = torch.zeros(3, 3, 4, dtype=torch.float64)
imag_trs = torch.zeros(3, 3, 4, dtype=torch.float64)
real_trs[..., 0] = c0
imag_trs[..., 1], imag_trs[..., 2], imag_trs[..., 3] = cy, cz, cx
H_trs = irreps_to_spin_matrix(real_trs, imag_trs)  # (6, 6) complex128

# 验证时间反演对称性 (I_3 ⊗ σ_y) H^* (I_3 ⊗ σ_y) == H
sigma_y = torch.tensor([[0, -1j], [1j, 0]], dtype=torch.complex128)
Sy = torch.kron(torch.eye(3, dtype=torch.complex128), sigma_y)
assert torch.allclose(Sy @ H_trs.conj() @ Sy, H_trs)

r_out, i_out = spin_matrix_to_irreps(H_trs)
print("TRS 矩阵中 real[..., 1:4] 最大值:", r_out[..., 1:4].abs().max().item())
print("TRS 矩阵中 imag[..., 0]   最大值:", i_out[..., 0].abs().max().item())

# 编码为单一 4 实数 (0e + 1e) 与轨道直积 1o ⊗ 1o 耦合
spin_4 = torch.cat([r_out[..., :1], i_out[..., 1:4]], dim=-1)  # (3, 3, 4)
prod = IrrepsProduct(Irreps("1o"), Irreps("1o"), Irreps("0e + 1e"), dtype=torch.float64)
fact = IrrepsFactorize(Irreps("1o"), Irreps("1o"), Irreps("0e + 1e"), dtype=torch.float64)
print("SOC p-p 耦合产生的 O(3) 表示:", prod.irreps_out)

coeffs = prod(spin_4.reshape(1, -1))
spin_4_rec = fact(coeffs).reshape(3, 3, 4)
H_trs_rec = irreps_to_spin_matrix(
    torch.cat([spin_4_rec[..., :1], torch.zeros(3, 3, 3, dtype=torch.float64)], dim=-1),
    torch.cat([torch.zeros(3, 3, 1, dtype=torch.float64), spin_4_rec[..., 1:4]], dim=-1),
)
print(f"TRS 4-实数编解码重构误差: {(H_trs - H_trs_rec).abs().max().item():.3e}")
assert torch.allclose(H_trs, H_trs_rec)
```

```text
TRS 矩阵中 real[..., 1:4] 最大值: 0.0
TRS 矩阵中 imag[..., 0]   最大值: 0.0
SOC p-p 耦合产生的 O(3) 表示: 2x0e + 4x1e + 3x2e + 1x3e
TRS 4-实数编解码重构误差: 2.001e-15
```

再看破坏 TRS 的一般含磁复厄米有向边对 $\{H_{01}, H_{10}\}$：必须用 `2x0e + 2x1e`（8 实数）分别编解码 `real` 与 `imag`，最后通过 `reverse_edge_rows` 完成跨边厄米化：

```python
edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long)
rev = reverse_edge_rows(edge_index)

H_01 = torch.randn(6, 6, dtype=torch.complex128)
H_pair = torch.stack([H_01, H_01.mH], dim=0)  # (2, 6, 6)，满足 H_10 == H_01^dagger
r_pair, i_pair = spin_matrix_to_irreps(H_pair)

prod8 = IrrepsProduct(Irreps("1o"), Irreps("1o"), Irreps("2x0e + 2x1e"), dtype=torch.float64)
fact8 = IrrepsFactorize(Irreps("1o"), Irreps("1o"), Irreps("2x0e + 2x1e"), dtype=torch.float64)
# 2x0e + 2x1e 的 8 维分量排列为 [0e_real, 0e_imag, 1e_real(3), 1e_imag(3)]
spin_8 = torch.cat([r_pair[..., :1], i_pair[..., :1], r_pair[..., 1:4], i_pair[..., 1:4]], dim=-1)
spin_8_rec = fact8(prod8(spin_8.reshape(2, -1))).reshape(2, 3, 3, 8)
r_rec = torch.cat([spin_8_rec[..., 0:1], spin_8_rec[..., 2:5]], dim=-1)
i_rec = torch.cat([spin_8_rec[..., 1:2], spin_8_rec[..., 5:8]], dim=-1)

# 跨边厄米对称化：real 对称化、imag 反对称化
r_herm = 0.5 * (r_rec + r_rec[rev].transpose(-3, -2))
i_herm = 0.5 * (i_rec - i_rec[rev].transpose(-3, -2))
H_pair_rec = irreps_to_spin_matrix(r_herm, i_herm)
print(f"含磁非 TRS 8-实数编解码重构误差: {(H_pair - H_pair_rec).abs().max().item():.3e}")
assert torch.allclose(H_pair, H_pair_rec)
```

```text
含磁非 TRS 8-实数编解码重构误差: 9.930e-16
```

### 使用高层统一读出：`OrbitalExpansion`（irreps 掩码）与 `OperatorBlockReadout`

实际搭建网络时无需手写上述 `IrrepsFactorize` 与 Pauli 拼接。直接用统一的 `OrbitalExpansion(..., spinful=True)`（在 $O(3)$ 下自动附加 `1x0e + 1x1e` 自旋轴，并支持在**耦合 irreps 空间**直接对无效轨道壳层置零）以及图级外壳 `OperatorBlockReadout` 即可一步完成：

```python
from equitorch.nn import OrbitalExpansion, OperatorBlockReadout

torch.manual_seed(11)
in_ir = Irreps([(2, (l, p)) for l in range(4) for p in (1, -1)])
# O(3) 下自旋轴自动匹配 1x0e + 1x1e（轴矢量），偏置仅限真标量 0e
exp = OrbitalExpansion(
    in_ir, "2x0e + 1x1o", "2x0e + 1x1o",
    spinful=True, internal_weights=True, dtype=torch.float64,
)
print("O(3) 自旋耦合表示:", exp.coupled_irreps)

# 在耦合 irreps 空间直接做壳层掩码（如 H 仅保留第 0 个 s 壳层，O 保留全部 3 个壳层）
x = torch.randn(2, exp.input_layout.flat_dim, dtype=torch.float64)
shell_mask = torch.tensor([[True, False, False], [True, True, True]])
re_ir, im_ir = exp.project(x, mask_left=shell_mask, mask_right=shell_mask)
H_irrep_masked = exp.expand(re_ir, im_ir)

# 验证与矩阵级后置掩码严格恒等
H_raw = exp(x)
slot_mask = torch.tensor([[True] + [False] * 4, [True] * 5]).repeat_interleave(2, dim=-1)
H_mat_masked = H_raw * (slot_mask[:, :, None] & slot_mask[:, None, :])
print(f"irreps 掩码 vs 矩阵掩码最大误差: {(H_irrep_masked - H_mat_masked).abs().max().item():.3e}")

# 图级统一外壳：多元素 O(3) 轨道表 + irreps 掩码 + 跨边厄米化
readout = OperatorBlockReadout(
    in_ir, in_ir, {1: "1x0e", 8: "2x0e + 1x1o"},
    spinful=True, internal_weights=True, dtype=torch.float64,
)
data = {
    "atomic_numbers": torch.tensor([1, 8]),
    "pair_index": torch.tensor([[0, 1], [1, 0]]),
    "pair_reverse": torch.tensor([1, 0]),
    "pair_shifts": torch.zeros(2, 3),
}
out = readout(x, torch.randn(2, in_ir.dim, dtype=torch.float64), data)
print("onsite / offsite 形状:", out["onsite_blocks"].shape, out["offsite_blocks"].shape)
print("跨边厄米误差:", (out["offsite_blocks"] - out["offsite_blocks"][data["pair_reverse"]].mH).abs().max().item())
```

```text
O(3) 自旋耦合表示: 6x0e + 4x0o + 8x1e + 8x1o + 3x2e + 4x2o + 1x3e
irreps 掩码 vs 矩阵掩码最大误差: 0.000e+00
onsite / offsite 形状: torch.Size([2, 10, 10]) torch.Size([2, 10, 10])
跨边厄米误差: 0.0
```

![自旋 Pauli 四通道与 O(3) 奇偶耦合流程](../assets/tutorials/vis_4_3_spin_pauli_tree.png)

*图 4.3：$2O\times 2O$ 自旋块通过 `spin_matrix_to_irreps` 拆解为 Pauli 四通道（实基与虚基），随后与空间轨道直积耦合生成蓝色的自然宇称块与橙色的非自然宇称块，最后经 `irreps_to_spin_matrix` 与 `reverse_edge_rows` 无损还原厄米复矩阵。*

---

## 本章小结与延伸阅读

- **张量积**：`FullTensorProduct`、`TensorProduct` 与 `TensorProductMessage` 把“副本连接 (`paths`/`copy_paths`)”和“独立通道模式 (`uuu`/`u1u`/`uu1`)”正交解耦，让高阶方向特征实现跨角动量耦合。
- **二阶与轨道/自旋读出**：`Rank2TensorReadout` / `PairMatrixReadout` 负责纯二阶物理张量；`OrbitalExpansion` 与 `OperatorBlockReadout` 在 $SO(3)/O(3)$ 下统一支持动/静权重、无自旋 Rank-2 / 有自旋 Rank-3（Pauli `0e + 1e`）以及耦合 irreps 空间掩码，严格区分 TRS（4 实数）与含磁非 TRS（8 实数）。
- **延伸阅读**：[耦合与执行计划](../irreps/coupling.md) · [张量积](../primitives/tensor_product.md) · [直积分解与对称缩并](../primitives/irreps_product.md) · [张量与轨道读出](../nn/tensor_readout.md)
