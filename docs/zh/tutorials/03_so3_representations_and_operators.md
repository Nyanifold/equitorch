# 第 3 章：$SO(3)/O(3)$ 表示空间、单输入等变算子与不变函数

第 2 章最后的反例告诉我们：只传递标量距离无法分辨立体几何构型。要让网络真正“看见”三维方向与夹角，必须让每个原子携带随分子同步旋转的高阶方向特征。本章结合几何直觉，一步步讲清楚：
1. 如何用**实球谐函数**把三维方向展开为互不混叠的角动量块；
2. `equitorch` 如何把**基础副本数 $\mu$** 与**独立通道轴 $C$** 正交拆开；
3. 为什么旋转对称性迫使等变线性层呈**分块对角结构**（Schur 引理的直观含义）；
4. 如何在不破坏等变性的前提下提取不变量、做门控非线性和特征归一化。

---

## 3.1 $SO(3)/O(3)$ 不可约表示、实球谐函数与 `equitorch` 张量布局 {#so3-irreps}

### 从“声波频率分解”理解不可约表示与角动量 $l$

就像一段复杂声波可以分解成基频和各次谐波一样，球面上任意一个三维方向分布也可以按角动量阶数 $l = 0, 1, 2, \dots, L$ 分解成一组正交基函数——**实球谐函数（Real Spherical Harmonics）** $\mathbf{Y}^{(l)}(\hat{\mathbf{r}})$：

- **$l = 0$（1 维，$m=0$）**：球对称的标量（$Y^0_0 = 1$），旋转下完全不变；
- **$l = 1$（3 维，$m=-1, 0, +1$）**：三个互相垂直的偶极瓣，在 `equitorch` 默认的 `component` 归一化下正比于 **$(\hat{y}, \hat{z}, \hat{x})$**：
  $$\mathbf{Y}^1(\hat{\mathbf{r}}) = \sqrt{3}\begin{pmatrix} \hat{y} \\ \hat{z} \\ \hat{x} \end{pmatrix};$$
- **$l = 2$（5 维，$m=-2,\dots,+2$）**：类似化学里 $d$ 轨道的四极瓣；
- **一般 $l$ 阶**：总共有 $2l+1$ 个分量（由磁量子数 $m=-l,\dots,+l$ 索引）。

为什么每个 $l$ 阶块被称为一个**不可约表示（Irrep）**？因为**三维旋转永远只在同一个 $l$ 块内部的 $2l+1$ 个分量之间线性重排（乘以 $(2l+1)\times(2l+1)$ 旋转矩阵 $D^{(l)}(R)$），绝不会把 $l=1$ 转成 $l=2$，也无法再把这 $2l+1$ 个方向拆成更小的旋转封闭子空间**。把多个块拼在一起（称为**直和**，用 `+` 号连接，如 `"1x0e + 1x1o + 1x2e"`），就是把它们的分量首尾拼接。

在空间反演 $\hat{\mathbf{r}} \mapsto -\hat{\mathbf{r}}$ 下，球谐函数满足 $\mathbf{Y}^{(l)}(-\hat{\mathbf{r}}) = (-1)^l \mathbf{Y}^{(l)}(\hat{\mathbf{r}})$，即自动带有自然宇称 `0e, 1o, 2e, 3o, ...`（可用 `Irreps.spherical(L)` 直接生成）。

### `equitorch` 张量布局的核心设计：副本数 $\mu$ 与独立通道 $C$ 正交分离

在普通框架里，64 个通道的 `"0e + 1o + 2e"` 往往只能写成 `"64x0e + 64x1o + 64x2e"`。而在 `equitorch` 中，为了避免耦合路径随着通道数平方爆炸，专门区分了两个维度：

1. **基础副本数 $\mu$（`equitorch.Irreps`）**：例如 `Irreps("4x0e + 3x1o + 2x2e")` 表示每个块有基础副本数 $\mu = 4, 3, 2$，总基础维数 `dim_irreps` $= 4\times 1 + 3\times 3 + 2\times 5 = 23$，对应普通张量形状 `(N, 23)`。块内排列固定为 **`ir_mul`（先磁量子数 `m`，再副本 `copy`）**。
2. **独立通道轴 $C$（`equitorch.ChanneledIrreps`）**：`ChanneledIrreps("1x0e + 1x1o + 1x2e", 64)` 把 64 个平行特征通道放在**最后一个独立维度**上，张量形状为 **`(N, 9, 64)`**。这样“哪些角动量互相耦合”与“有多少个通道并行”彻底解耦。

---

### Example 3.1：检验实球谐函数的 $O(3)$ 旋转与镜面反演等变性

我们先实例化 `SphericalHarmonics(l_max=3)`，看看它输出的表示和张量形状：

```python
import torch
from equitorch import Irreps, SphericalHarmonics, RepresentationAction, FromEuc, ToEuc
from equitorch.core import representation_from_eulers, representation_from_matrix

sh = SphericalHarmonics(l_max=3, normalization="component", normalize_input=True).double()
print("O(3) 球谐输出表示:", sh.o3_irreps)
print("输出总维数 (L+1)^2:", sh.o3_irreps.dim)
```

```text
O(3) 球谐输出表示: 1x0e + 1x1o + 1x2e + 1x3o
输出总维数 (L+1)^2: 16
```

接着构造一个包含镜面反射的随机正交矩阵 $Q \in O(3)$（$\det Q = -1$），检查“先反射坐标再算球谐”与“先算球谐再作用 $O(3)$ 表示矩阵”是否严格一致：

```python
torch.manual_seed(0)
r = torch.randn(5, 3, dtype=torch.float64)
a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_1o = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_1o)).T
Q = -R_so3  # 乘以空间反演 -I，构造 det(Q) = -1 的 O(3) 变换矩阵

D_Q = representation_from_matrix(sh.o3_irreps, Q)
action = RepresentationAction(sh.o3_irreps)

lhs = sh(r @ Q.T)
rhs = action(sh(r), D_Q)
err = torch.linalg.vector_norm(lhs - rhs, dim=-1).max()
print(f"det=-1 时 SphericalHarmonics O(3) 等变最大误差: {err.item():.3e}")
assert err < 1e-13
```

```text
det=-1 时 SphericalHarmonics O(3) 等变最大误差: 1.723e-15
```

![ToSphericalGrid 球谐 3D 极坐标瓣图与 ChanneledIrreps 内存布局](../assets/tutorials/vis_3_1_sh_and_layout.png)

*图 3.1：利用 `ToSphericalGrid` 绘制的实球谐 3D 极坐标瓣图（$l=1$ 三个瓣分别朝向 $y, z, x$ 轴）以及 `ChanneledIrreps` `(N, D, C)` 三维内存分块示意图。*

---

## 3.2 为什么等变线性层是分块对角的？（Schur 引理直觉） {#schur-linear}

假设输入特征包含 `"1x0e + 1x1o"`（1 个标量 + 1 个三维向量，共 4 维），我们想学一个线性层 $y = W x + b$。为什么不能用普通的 `nn.Linear(4, 4)`？

用两个最简单的反例就能想明白：
1. **不能跨块混接**：如果把 `0e` 标量线性加到 `1o` 向量的 $z$ 分量上，相当于在空间里凭空指定了一个固定朝向的箭头——分子一旋转，这个箭头却没跟着转，等变性立刻破坏！不同 $(l, p)$ 块之间的权重必须**全为 0**。
2. **同一块内必须各方向均等**：对于单个 `1o` 向量 $(y, z, x)^\top$，假设线性层对 $y$ 乘以 $2$、对 $z$ 乘以 $5$（即对角矩阵 $\operatorname{diag}(2, 5, 1)$）。把分子绕 $x$ 轴旋转 $90^\circ$ 会交换 $y$ 和 $z$，此时“先放缩再旋转”得到 $(5z, 2y, x)$，而“先旋转再放缩”得到 $(2z, 5y, x)$——两者不相等！因此，在**同一块内各个 $m$ 分量上必须共享同一个标量权重** $w \cdot I_{2l+1}$。

这就是著名的 **Schur 引理** 在三维实表示上的直接推论！推广到有 $\mu_{\mathrm{in}}$ 个基础副本和 $C_{\mathrm{in}}$ 个独立通道的 $(l, p)$ 块，权重只能混合副本和通道（尺寸为 $(\mu_{\mathrm{out}}C_{\mathrm{out}}) \times (\mu_{\mathrm{in}}C_{\mathrm{in}})$），而在 $2l+1$ 个磁量子数分量上完全共享：

$$
Y^{(l,p)}_{m, c} = \sum_{c'=1}^{K_{\mathrm{in}}} W^{(l,p)}_{c, c'} X^{(l,p)}_{m, c'} + \delta_{l, 0}\,\delta_{p, +1}\, b_c.
$$

同时记住：**偏置项 $b_c$ 只能加在偶标量 `0e`（或 $SO(3)$ 的 `0`）上**；加在任何 `0o` 或 $l > 0$ 分量上都会破坏等变性。

在 `equitorch` 中，`equitorch.PerIrrepLinear(irreps_in, irreps_out, bias=True)` 自动实现上述分块对角线性映射（其输入/输出末轴采用展平形式 `(..., D*C)`）；针对每阶单副本的球面张量 `(..., (L+1)^2, C)`，还可使用高频特化版 `equitorch.nn.SphericalChannelLinear` 与 `DegreeChannelLinear`。

---

### Example 3.2：用自动微分提取雅可比矩阵，眼见为实看清分块结构

先实例化 `PerIrrepLinear("2x0e + 2x1o + 1x2e")`（总维度 $2 + 2\times 3 + 5 = 13$），并用 PyTorch 自动微分算出它的完整 $13\times 13$ 雅可比矩阵：

```python
import torch
from equitorch import Irreps, PerIrrepLinear

torch.manual_seed(0)
irreps = Irreps("2x0e + 2x1o + 1x2e")  # dim = 2 + 6 + 5 = 13
lin = PerIrrepLinear(irreps, irreps, bias=True).double()

x = torch.randn(13, dtype=torch.float64, requires_grad=True)
jac = torch.autograd.functional.jacobian(lambda t: lin(t.unsqueeze(0)).squeeze(0), x)
print("雅可比矩阵形状:", jac.shape)
print("0e (2x2) 子块非零最大幅值:", round(jac[:2, :2].abs().max().item(), 6))
print("跨块 (0e <-> 1o/2e) 最大幅值:", jac[:2, 2:].abs().max().item())
```

```text
雅可比矩阵形状: torch.Size([13, 13])
0e (2x2) 子块非零最大幅值: 1.00802
跨块 (0e <-> 1o/2e) 最大幅值: 0.0
```

再检验 `1o` 块（下标 `2:8`，按 `(m, copy)` 排列为 `3 x 2`）内三个方向 $m=-1, 0, +1$ 是否共用同一个 $2\times 2$ 矩阵，以及 `2e` 块（下标 `8:13`）是否为标量倍单位阵 $w I_5$：

```python
j_1o = jac[2:8, 2:8].reshape(3, 2, 3, 2)  # (m_out, copy_out, m_in, copy_in)
for m1 in range(3):
    for m2 in range(3):
        if m1 == m2:
            assert torch.allclose(j_1o[m1, :, m2, :], j_1o[0, :, 0, :])
        else:
            assert torch.allclose(j_1o[m1, :, m2, :], torch.zeros(2, 2, dtype=torch.float64))

j_2e = jac[8:, 8:]
print("2e 块对角元素:", [round(v, 4) for v in j_2e.diag().tolist()])
assert torch.allclose(j_2e, j_2e[0, 0] * torch.eye(5, dtype=torch.float64))
print("Schur 分块对角与块内 I_{2l+1} 重复结构全部验证通过！")
```

```text
2e 块对角元素: [-0.1537, -0.1537, -0.1537, -0.1537, -0.1537]
Schur 分块对角与块内 I_{2l+1} 重复结构全部验证通过！
```

![Schur 分块对角权重雅可比热力图对比](../assets/tutorials/vis_3_2_schur_jacobian.png)

*图 3.2：普通 `nn.Linear(13, 13)`（左）与 `PerIrrepLinear("2x0e + 2x1o + 1x2e")`（右）的 $13\times 13$ 雅可比热力图对比。*

---

## 3.3 不变函数、门控操作（Gating）与等变归一化 {#invariants-and-gating}

第 1 章已经证明直接对向量施加 `x ** 2` 或 `SiLU(x)` 会破坏旋转等变性。那么神经网络的非线性从哪里来？秘诀是：**先把特征变成旋转不变的标量，做完非线性激活后，再作为一个整体“倍率系数”去缩放高阶向量（保持方向不变、只缩放长度）**。

### 三类提取 $O(3)$ 不变量的原语

1. **切分直通标量**：直接用 `equitorch.SplitIrreps` 从直和表示中切出 `0e` 标量块；
2. **同型表示内积（`equitorch.TensorDot`）**：两个同阶向量的点积 $\mathbf{u}\cdot\mathbf{v} = \sum_{m=-l}^l u_m v_m$ 在旋转和反演下严格不变（旋转保持向量长度和夹角不变）；
3. **归一化平方缩并（`equitorch.TensorNorm`）**：计算每个副本、每个通道的平方和除以 $\sqrt{2l+1}$，即 $n_{a,c}(x) = \frac{1}{\sqrt{2l_a+1}} \sum_m x_{a,m,c}^2 \in V^{(0e)}$。

### 门控原语 `equitorch.Gate` 与等变归一化 `equitorch.EquivariantNorm`

- **`equitorch.Gate(act_gates, irreps_gated)`** 只负责纯粹的门控乘法 `forward(gated, gates)`：给每个被门控副本 $a$ 配一个不变门标量 $g_{q(a), c}$，先过激活函数 $\phi$（如 `Sigmoid` / `SiLU`），再统一缩放该副本的所有 $2l_a+1$ 个分量：
  $$y_{a, m, c} = x_{a, m, c}\, \phi(g_{q(a), c}).$$
  （若想把“拆标量 + 激活 + 门控”一步写完，高层组合提供 `equitorch.nn.IrrepsGatedActivation` 与 `SphericalGate`。）
- **`equitorch.EquivariantNorm`**：按块统计均方根范数来缩放高阶向量长度，同样只对 `0e` 允许减均值（`center=True`），绝不偏移 $l > 0$ 的方向中心。

---

### Example 3.3：对比 `Gate` 与逐分量 `SiLU` 的旋转等变误差

先看 `TensorNorm`、`TensorDot` 和 `EquivariantNorm` 在带通道表示上的输入输出形状：

```python
import torch
import torch.nn.functional as F
from equitorch import (
    ChanneledIrreps, IrrepsLayout, Gate,
    TensorDot, TensorNorm, EquivariantNorm, RepresentationAction,
)
from equitorch.core import representation_from_eulers

spec = ChanneledIrreps("2x1o + 1x2e", 8)
layout = IrrepsLayout(spec)  # 基础副本数 num_copies = 3 (2个1o + 1个2e), dim = 11

x_gated = torch.randn(4, layout.dim, 8, dtype=torch.float64)
gates = torch.randn(4, layout.num_copies, 8, dtype=torch.float64)  # 每个副本配 1 个 0e 门标量

print("TensorNorm 输出形状:", TensorNorm(spec).double()(x_gated).shape)
print("TensorDot  输出形状:", TensorDot(spec).double()(x_gated, x_gated).shape)
print("EquivNorm  输出形状:", EquivariantNorm(spec).double()(x_gated).shape)
```

```text
TensorNorm 输出形状: torch.Size([4, 3, 8])
TensorDot  输出形状: torch.Size([4, 3, 8])
EquivNorm  输出形状: torch.Size([4, 11, 8])
```

再把 `Gate(torch.sigmoid, spec)` 与直接逐分量 `F.silu(x_gated)` 放到同一个随机三维旋转下对比交换图误差：

```python
gate = Gate(torch.sigmoid, spec).double()
alpha = torch.tensor(0.9, dtype=torch.float64)
beta = torch.tensor(0.5, dtype=torch.float64)
gamma = torch.tensor(-1.2, dtype=torch.float64)
D = representation_from_eulers(spec.irreps, alpha, beta, gamma)
act = RepresentationAction(spec)

# Gate 路径（gates 为 0e 不变量，旋转下保持不变）
y_gate_lhs = gate(act(x_gated, D), gates)
y_gate_rhs = act(gate(x_gated, gates), D)
err_gate = torch.linalg.vector_norm(y_gate_lhs - y_gate_rhs, dim=-2).max()

# 逐分量 SiLU 路径（破坏等变性）
y_silu_lhs = F.silu(act(x_gated, D))
y_silu_rhs = act(F.silu(x_gated), D)
err_silu = torch.linalg.vector_norm(y_silu_lhs - y_silu_rhs, dim=-2).max()

print(f"Gate 旋转等变最大误差:        {err_gate.item():.3e}")
print(f"逐分量 SiLU 旋转等变最大误差: {err_silu.item():.3e}")
assert err_gate < 1e-14
assert err_silu > 1e-1
```

```text
Gate 旋转等变最大误差:        6.014e-16
逐分量 SiLU 旋转等变最大误差: 1.658e+00
```

![Gate 数据流架构与球面非线性畸变对比](../assets/tutorials/vis_3_3_gate_flow.png)

*图 3.3：左图为 `SplitIrreps` + `ScalarActivation` + `Gate` 的标准拆分门控数据流；中图可见直接对高阶特征施加逐分量 `SiLU` 后球面函数极坐标截线随旋转发生畸变；右图可见经过 `Gate` 后两路径球面截线严格重合。*

---

## 本章小结与延伸阅读

- **核心直觉**：球谐把方向分解到互不混叠的 $l$ 阶块；等变线性只能同阶内部混合（Schur 分块对角）；非线性依靠 `0e` 不变门控缩放高阶块来维持方向。
- **过渡到第 4 章**：既然单输入线性层**绝对不能**改变角动量阶数（无法从 `1o` 产生 `2e`，也无法把两条边的信息交叉乘积），下一章我们就引入能跨阶耦合的**双线性张量积（Tensor Product）**！
- **延伸阅读**：[独立通道表示](../irreps/channeled.md) · [实球谐函数](../primitives/spherical_harmonics.md) · [逐表示线性](../primitives/linears.md) · [激活与门控](../primitives/activations.md)
