# 第 2 章：图数据、径向展开与消息传递（非周期体系）

在第 1 章中，我们学会了用 `Irreps` 和旋转矩阵检验旋转/反演对称性。对于孤立分子等**非周期原子体系**，物理规律还必须满足另外两个自然对称性：
1. **全局平移不变性**：把整个分子一起平移到房间另一个角落，分子能量和原子受力大小不应改变；
2. **原子置换等变性**：把两个氢原子的输入编号对调，它们各自预测出的受力也应该对调。

把原子表示为**图（Graph）的节点**、把原子间的相对位置向量表示为**有向边（Directed Edge）**，天然就能同时满足平移不变性与编号置换等变性。本章带你走通非周期图构建、径向基展开、平滑截断包络与标量消息传递的完整流程。

---

## 2.1 非周期分子图表示与可微边几何 {#molecular-graph}

### 图字段约定与“拓扑/几何分离”设计

给定一个包含 $N$ 个原子的分子，每个原子有原子序数 $Z_i$ 和三维坐标 $\mathbf{r}_i \in \mathbb{R}^3$。设定相互作用截断半径 $r_{\mathrm{cut}} > 0$ 后，所有距离不超过 $r_{\mathrm{cut}}$ 的原子对构成有向边集合：

$$
E = \{(i, j) \mid i \neq j,\ \|\mathbf{r}_j - \mathbf{r}_i\|_2 \le r_{\mathrm{cut}}\}.
$$

在 `equitorch` 的图字典契约中，有向边索引 `edge_index` 形状为 `(2, E)`：**第 0 行是发送端 `src = edge_index[0]`，第 1 行是接收端 `dst = edge_index[1]`**。每条边上的相对位移向量与距离为：

$$
\mathbf{r}_e = \mathbf{r}_{\mathrm{dst}(e)} - \mathbf{r}_{\mathrm{src}(e)}, \qquad r_e = \|\mathbf{r}_e\|_2.
$$

> **为什么要把“找邻居”和“算边向量”分成两步？**
> 邻居搜边（`prepare_edge_domain`）输出的是离散整数索引 `edge_index`，没法直接求导；而算边长与位移向量（`edge_geometry` / `edge_displacements`）在 PyTorch 计算图内执行。只要 `pos` 开启 `requires_grad=True`，梯度就能从能量顺着 $r_e, \mathbf{r}_e$ 精确回传至坐标，从而求得保守原子力 $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$。

---

### Example 2.1：QM9 分子建图、截断半径统计与平移不变性验证

首先用 `equitorch.data.load_qm9()` 读取真实分子样本，并用 `SpeciesTable` 把离散的原子序数（`1, 6, 7, 8, 9`）映射为从 `0` 开始的连续类别索引（供后续 `nn.Embedding` 查表）：

```python
import torch
from equitorch.data import load_qm9, SpeciesTable
from equitorch.processing import prepare_edge_domain, edge_geometry

mol = load_qm9(num=1, dtype=torch.float64)[0]
table = SpeciesTable(atomic_numbers=(1, 6, 7, 8, 9))
mol["atom_types"] = table.encode(mol["atomic_numbers"])

print("分子名称:", mol["name"])
print("原子数 N:", mol["pos"].shape[0])
print("原始原子序数:", mol["atomic_numbers"].tolist())
print("编码后类型:  ", mol["atom_types"].tolist())
```

```text
分子名称: gdb_368
原子数 N: 15
原始原子序数: [6, 8, 6, 6, 7, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1]
编码后类型:   [1, 3, 1, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

接着调用 `prepare_edge_domain` 在不同截断半径 `r_cut` 下生成邻居图，再调用 `edge_geometry` 计算每条边的相对位移向量和边长：

```python
for r_cut in (2.0, 3.5, 5.0):
    g = prepare_edge_domain(mol, cutoff=r_cut)
    vec, length = edge_geometry(
        g["pos"], g["edge_index"], g["unit_shifts"], g["cell"], g["batch"]
    )
    N = g["pos"].shape[0]
    E = g["edge_index"].shape[1]
    print(f"r_cut={r_cut:.1f} Å -> 边数 E={E:3d}, 平均度数={E / N:.2f}, "
          f"距离范围=[{length.min():.3f}, {length.max():.3f}] Å")
```

```text
r_cut=2.0 Å -> 边数 E= 46, 平均度数=3.07, 距离范围=[1.090, 1.797] Å
r_cut=3.5 Å -> 边数 E=122, 平均度数=8.13, 距离范围=[1.090, 3.351] Å
r_cut=5.0 Å -> 边数 E=196, 平均度数=13.07, 距离范围=[1.090, 4.806] Å
```

最后验证**全局平移不变性**：给所有原子同时加上一个大平移向量 $\mathbf{t} = (12.3, -4.5, 7.8)$，因为 $\mathbf{r}_e$ 只依赖坐标差 $\mathbf{r}_{\mathrm{dst}} - \mathbf{r}_{\mathrm{src}}$，边向量和边长在数值上完全不变：

```python
g_base = prepare_edge_domain(mol, cutoff=3.5)
vec_base, len_base = edge_geometry(
    g_base["pos"], g_base["edge_index"], g_base["unit_shifts"], g_base["cell"], g_base["batch"]
)

shift = torch.tensor([[12.3, -4.5, 7.8]], dtype=torch.float64)
vec_shifted, len_shifted = edge_geometry(
    g_base["pos"] + shift, g_base["edge_index"], g_base["unit_shifts"], g_base["cell"], g_base["batch"]
)
print("平移后边向量最大误差:", (vec_base - vec_shifted).abs().max().item())
print("平移后边长最大误差:  ", (len_base - len_shifted).abs().max().item())
assert torch.allclose(vec_base, vec_shifted)
assert torch.allclose(len_base, len_shifted)
```

```text
平移后边向量最大误差: 8.881784197001252e-16
平移后边长最大误差:   8.881784197001252e-16
```

![QM9 分子截断球与有向边拓扑图](../assets/tutorials/vis_2_1_molecular_graph.png)

*图 2.1：QM9 第 0 号分子在 $r_{\mathrm{cut}}=2.8\,\text{\AA}$ 下的局部截断球、指向中心原子的有向边及对应的邻接距离稀疏矩阵。*

---

## 2.2 径向包络/截断与径向基展开 {#radial-basis}

边长 $r_e = \|\mathbf{r}_e\|_2$ 在平移和旋转下都严格不变（是第 1 章所说的 `0e` 真标量）。但单个数字送进线性层太单薄，因此我们通常用一组**径向基函数（Radial Basis）**把标量距离 $r_e \in (0, r_{\mathrm{cut}}]$ 展开成一个特征向量：

- **Bessel 基（`kind="bessel_sin"`）**：$B_n(r) = \sqrt{\frac{2}{r_{\mathrm{cut}}}}\frac{\sin(\omega_n r)}{r}$（正交性和高频分辨率好，最常用）；
- **Gaussian 基（`kind="gaussian"`）**：在 $[0, r_{\mathrm{cut}}]$ 上均匀铺设若干高斯钟形波；
- **Chebyshev 基（`kind="chebyshev"`）**与**指数 Bernstein 基（`ExponentialBernsteinRadialBasis`）**：正交多项式展开。

### 为什么必须乘上平滑截断包络 $f_{\mathrm{cut}}(r_e)$？

试想分子振动时，一对原子的距离从 $r_{\mathrm{cut}} - 0.001$ 稍微拉开到 $r_{\mathrm{cut}} + 0.001$。一旦跨过 $r_{\mathrm{cut}}$，这条边就会**突然从图里消失**！如果基函数或它的导数在 $r = r_{\mathrm{cut}}$ 处不为零，总能量 $E$ 或原子力 $-\nabla E$ 就会瞬间发生跳变，导致分子动力学模拟能量不守恒。

因此必须乘上一个平滑包络函数 $f_{\mathrm{cut}}(r)$（例如 DimeNet 风格 `PolynomialCutoff(r_max, p=6)` 在截断处一阶和二阶导数连续归零，`C3Cutoff` 连续至三阶导数）。在 `equitorch` 中，使用 `equitorch.nn.RadialFeatures(basis, cutoff)` 即可一步组合 $R_n(r) = B_n(r) f_{\mathrm{cut}}(r)$。

---

### Example 2.2：双原子跨过 $r_{\mathrm{cut}}$ 时的力与刚度连续性实验

先组合出带包络的径向展开模块并查看输出形状：

```python
import torch
from equitorch.core import RadialBasis, PolynomialCutoff
from equitorch.nn import RadialFeatures

r_cut = 5.0
basis = RadialBasis(8, r_cut=r_cut, kind="bessel_sin").double()
cutoff = PolynomialCutoff(r_max=r_cut, p=6).double()
radial_feat = RadialFeatures(basis, cutoff)

sample_r = torch.tensor([1.2, 3.0, 5.0, 5.5], dtype=torch.float64)
print("未经截断的 Bessel 基形状:", basis(sample_r).shape)
print("乘包络后在 r=5.0, 5.5 处的值:", radial_feat(sample_r)[2:].abs().max().item())
```

```text
未经截断的 Bessel 基形状: torch.Size([4, 8])
乘包络后在 r=5.0, 5.5 处的值: 0.0
```

下面把一对原子在 $r_{\mathrm{cut}}=5.0\,\text{\AA}$ 两侧紧邻点 `4.999` 与 `5.001` 上求一阶导（径向力）和二阶导（刚度）：

```python
w = torch.linspace(1.0, -0.5, 8, dtype=torch.float64)
r_near = torch.tensor([4.999, 5.001], dtype=torch.float64, requires_grad=True)

# 1) 未加包络：超出 r_cut 时边消失导致能量硬截断为 0
e_raw = torch.where(r_near <= r_cut, (basis(r_near) * w).sum(dim=-1), torch.zeros_like(r_near))
# 2) 加 PolynomialCutoff(p=6)
e_smooth = (radial_feat(r_near) * w).sum(dim=-1)

f_raw = -torch.autograd.grad(e_raw.sum(), r_near, retain_graph=True)[0]
f_smooth = -torch.autograd.grad(e_smooth.sum(), r_near, create_graph=True)[0]
k_smooth = torch.autograd.grad(f_smooth.sum(), r_near)[0]

print("无包络力 (4.999 vs 5.001):  ", [round(x, 6) for x in f_raw.detach().tolist()])
print("有包络力 (4.999 vs 5.001):  ", f_smooth.detach().tolist())
print("有包络刚度 (4.999 vs 5.001):", k_smooth.detach().tolist())
assert abs(f_raw[0].item() - f_raw[1].item()) > 1e-1
assert torch.allclose(f_smooth, torch.zeros_like(f_smooth), atol=1e-7)
assert torch.allclose(k_smooth, torch.zeros_like(k_smooth), atol=1e-5)
```

```text
无包络力 (4.999 vs 5.001):   [0.227164, -0.0]
有包络力 (4.999 vs 5.001):   [4.065380883928887e-10, -0.0]
有包络刚度 (4.999 vs 5.001): [-1.2194306054140645e-06, 0.0]
```

可以看到，未加包络时力在 `5.0` 处直接从 `0.227` 断崖跌到 `0`；加了 `PolynomialCutoff(p=6)` 后，力和刚度都平滑趋近于 `0`！

![径向基波形与截断包络三联图](../assets/tutorials/vis_2_2_radials_and_cutoffs.png)

*图 2.2：左图展示 `RadialBasis` 的 Bessel 与 Gaussian 基波形；中图展示 `PolynomialCutoff(p=6)` 及其一、二阶导数在 $r_{\mathrm{cut}}$ 处平滑归零；右图显示跨过 $r_{\mathrm{cut}}$ 时力脉冲跳变与平滑过渡的对比。*

---

## 2.3 非周期图上的标量消息传递与纯距离模型的盲区 {#scalar-mpnn}

有了边索引 `edge_index` 与平滑径向特征 $\mathbf{R}(r_e)$，一个标准的标量图消息传递层包含三步：
1. **Gather（边消息生成）**：用边特征调制发送端节点特征 $m_e = h_{\mathrm{src}(e)} \odot \mathrm{MLP}(\mathbf{R}(r_e))$；
2. **Aggregate（接收端归约）**：用 `equitorch.ScatterSum` 把指向同一个接收原子 $i$ 的入边消息全部加起来：$M_i = \sum_{e:\mathrm{dst}(e)=i} m_e$（如果需要注意力竞争权重，可配合 `equitorch.ScatterSoftmax`）；
3. **Update（逐节点更新）**：残差更新并用 `ScalarMLPFunction` 读出每个原子的能量贡献，最后求和。

---

### Example 2.3：纯距离 MPNN 与等键长不同键角的退化反例

先组装一个极简的 30 行纯径向（SchNet 风格）模型：

```python
import math
import torch
import torch.nn as nn
from equitorch.data import SpeciesTable
from equitorch.processing import edge_displacements
from equitorch.core import RadialBasis, PolynomialCutoff, ScatterSum
from equitorch.nn import RadialFeatures
from equitorch.nn.mlp import ScalarMLPFunction

class PureRadialMPNN(nn.Module):
    def __init__(self, num_types=2, hidden_dim=16, num_basis=8, r_cut=2.5):
        super().__init__()
        self.embed = nn.Embedding(num_types, hidden_dim)
        self.radial = RadialFeatures(
            RadialBasis(num_basis, r_cut=r_cut, kind="bessel_sin"),
            PolynomialCutoff(r_max=r_cut, p=6),
        )
        self.edge_mlp = ScalarMLPFunction(num_basis, hidden_dim, hidden_layers_depth=1, hidden_layers_width=32, nonlinearity="silu")
        self.node_mlp = ScalarMLPFunction(hidden_dim, 1, hidden_layers_depth=1, hidden_layers_width=16, nonlinearity="silu")
        self.scatter = ScatterSum()

    def forward(self, pos, atom_types, edge_index):
        h = self.embed(atom_types)                               # (N, C)
        vec = edge_displacements(pos, edge_index)                # (E, 3)
        dist = torch.linalg.vector_norm(vec, dim=-1)             # (E,)
        filt = self.edge_mlp(self.radial(dist))                  # (E, C)
        msg = h[edge_index[0]] * filt                            # (E, C)
        agg = self.scatter(msg, edge_index, num_nodes=pos.shape[0])
        h = h + agg
        return self.node_mlp(h).sum()
```

现在构造两个几何形状完全不同、但中心原子到 4 个配体的距离**全部都是 $1.5\,\text{\AA}$** 的构型：
- **构型 A**：平面正方形（键角 $90^\circ / 180^\circ$）；
- **构型 B**：正四面体（键角 $109.5^\circ$）。

```python
torch.manual_seed(0)
model = PureRadialMPNN().double()
d = 1.5
s = d / math.sqrt(3.0)
pos_square = torch.tensor([[0,0,0], [d,0,0], [-d,0,0], [0,d,0], [0,-d,0]], dtype=torch.float64)
pos_tetra  = torch.tensor([[0,0,0], [s,s,s], [s,-s,-s], [-s,s,-s], [-s,-s,s]], dtype=torch.float64)
types = SpeciesTable((1, 6)).encode(torch.tensor([6, 1, 1, 1, 1]))
edge_center = torch.tensor([[1, 2, 3, 4], [0, 0, 0, 0]], dtype=torch.long)

e_sq = model(pos_square, types, edge_center)
e_tet = model(pos_tetra, types, edge_center)
print(f"平面正方形单层输出: {e_sq.item():.10f}")
print(f"正四面体单层输出:   {e_tet.item():.10f}")
assert torch.allclose(e_sq, e_tet)
```

```text
平面正方形单层输出: 2.5636024370
正四面体单层输出:   2.5636024370
```

两者输出**一模一样**！只看边长标量的单层消息传递完全区分不了平面正方形和正四面体。

![等键长不同键角的退化反例图](../assets/tutorials/vis_2_3_degenerate_angles.png)

*图 2.3：平面正方形与正四面体拥有完全相同的键长集合 $\{1.5, 1.5, 1.5, 1.5\}\,\text{\AA}$，单层纯径向网络对它们完全“失明”；而一旦引入方向球谐分量（$l \ge 2$），两者立刻清晰可分。*

> **为什么需要第 3 章？** 要在单层内感知键角与空间三维排布，节点和边就必须传递**带方向的高阶特征**，而不仅仅是距离标量。下一章我们就把第 1 章的旋转等变律全面升级到任意高阶三维角动量表示！

---

## 本章小结与延伸阅读

- **建图与几何**：`prepare_edge_domain` 生成离散 `edge_index`，`edge_geometry`/`edge_displacements` 保留坐标梯度。
- **径向特征**：`RadialFeatures(RadialBasis(...), PolynomialCutoff(...))` 确保跨越截断半径时力与刚度光滑连续。
- **局限引出**：纯标量消息传递对键角退化构型失明，需要引入高阶方向等变特征。
- **延伸阅读**：[图处理与可微几何](../data/processing.md) · [径向基与截断](../primitives/radials.md) · [分组求和与归一化指数](../primitives/scatter.md)
