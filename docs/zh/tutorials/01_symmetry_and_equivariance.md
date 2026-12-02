# 第 1 章：对称性与群等变性基础

在原子体系（分子、团簇、晶体）的物理建模中，有一个最基本的事实：**物理规律不随我们如何摆放或旋转整个体系而改变**。把这种几何先验直接写进神经网络的骨架里，就是**等变神经网络（Equivariant Neural Networks）**的核心思想。

本章**不要求读者预先学过抽象群论或表示论**——我们只用到什么就现学什么，结合直觉与可运行的 `equitorch` 代码，弄清两件事：
1. 什么叫“群作用”“表示”和“等变性”；
2. 物理建模中最常用的三种三维/二维对称性——$SO(2)$、$SO(3)$ 与 $O(3)$——到底有什么区别。

---

## 1.1 对称变换、表示矩阵与等变交换图 {#equivariance-diagram}

### 用一句话理解“群”与“表示”

- **对称群（Group）**：在几何上，不需要记抽象公理，只需要把它理解为一整套**“不会破坏物体形状的刚体操作集合”**（例如所有三维旋转）。集合里任意做完一次操作 $g_2$ 再做一次操作 $g_1$，合起来仍然是集合里的某个操作 $g_1 g_2$，而且每一步操作都能倒回去。
- **线性表示（Representation）**：神经网络里处理的是数字张量（标量、向量、高阶特征）。当我们把空间里的分子旋转 $g$ 时，特征张量 $x$ 也必须跟着一起变。如果这种变化可以写成**矩阵乘法** $x \mapsto \rho(g)\, x$，并且满足“先转 $g_2$ 再转 $g_1$”等于“一次转 $g_1 g_2$”（即 $\rho(g_1 g_2) = \rho(g_1)\rho(g_2)$），那么这个把几何操作 $g$ 翻译成矩阵 $\rho(g)$ 的规则，就叫做特征空间上的一个**表示**。

举三个最直观的例子：
1. **标量**（如分子总能量 $E$、原子电荷）：旋转分子后能量不变，所以它的“变换矩阵”就是 $1\times 1$ 的恒等数 $\rho(g) = [1]$；
2. **三维向量**（如原子坐标 $\mathbf{r}_i$、原子受力 $\mathbf{F}_i$）：分子旋转矩阵为 $R \in \mathbb{R}^{3\times 3}$，向量就乘以对应的 $3\times 3$ 旋转矩阵；
3. **更高阶的几何特征**（如四极矩或轨道形状，后续第 3 章引入）：同样对应更大尺寸的方阵，只是维度变成了 $5\times 5$、$7\times 7$ 等。

### 什么叫“等变（Equivariant）”与“不变（Invariant）”？

`equitorch` 统一采用**主动变换（Active Transformation）**视角：相机和坐标轴不动，我们直接旋转或翻转空间中的分子及其特征。设网络层或函数 $f$ 把输入特征 $x$ 映射为输出 $f(x)$。所谓 **$f$ 是等变的**，意思是下面两条路径必须得到**完全相同的结果**（即**交换图闭合**）：

- **路径 A**：先把输出算好 $f(x)$，再把结果跟着分子一起旋转 $\rho_{\mathrm{out}}(g)f(x)$；
- **路径 B**：先把输入跟着分子旋转 $\rho_{\mathrm{in}}(g)x$，再送进函数计算 $f(\rho_{\mathrm{in}}(g)x)$。

$$
f\big(\rho_{\mathrm{in}}(g) x\big) = \rho_{\mathrm{out}}(g) f(x).
$$

```text
          x  ───────  f  ───────▶  f(x)
          │                         │
   ρ_in(g)│                         │ ρ_out(g)
          ▼                         ▼
     ρ_in(g)x ──────  f  ───────▶ f(ρ_in(g)x) == ρ_out(g)f(x)
```

当输出是标量（$\rho_{\mathrm{out}}(g) \equiv I$）时，上式退化为 $f(\rho_{\mathrm{in}}(g)x) = f(x)$，这就是大家常说的**不变性（Invariance）**（例如能量预测）；当输出是受力或偶极矩向量时，两条路径的箭头必须同步转动。

---

### Example 1.1：用 `equitorch` 分步检验水分子上的等变交换图

下面我们在水分子 $\mathrm{H_2O}$ 上亲手验证这个交换图。先导入需要的工具并构造水分子坐标。

```python
import torch
from equitorch import Irreps, FromEuc, ToEuc, RepresentationAction
from equitorch.core import representation_from_eulers

# 构造水分子 3 个原子的笛卡尔坐标 (N=3, 3)，轴顺序为常见的 (x, y, z)
r_euc = torch.tensor(
    [
        [0.0000,  0.0000,  0.1173],   # O
        [0.0000,  0.7572, -0.4692],   # H1
        [0.0000, -0.7572, -0.4692],   # H2
    ],
    dtype=torch.float64,
)
print("原始欧氏坐标 (x, y, z):\n", r_euc)
```

```text
原始欧氏坐标 (x, y, z):
 tensor([[ 0.0000,  0.0000,  0.1173],
        [ 0.0000,  0.7572, -0.4692],
        [ 0.0000, -0.7572, -0.4692]], dtype=torch.float64)
```

在 `equitorch` 中，一阶向量表示记为 `"1x1o"`（这里的 `1` 表示副本数，`1o` 表示“1 阶极矢量”，具体含义见下节）。需要特别注意一条核心约定：`equitorch` 的一阶内部实球谐基采用 **`(y, z, x)`** 顺序，而不是 `(x, y, z)`！因此我们用 `FromEuc` 把 `(x, y, z)` 重排为 `(y, z, x)`，需要恢复时用 `ToEuc` 换回：

```python
irreps_1o = Irreps("1x1o")
from_euc = FromEuc(irreps_1o)
to_euc = ToEuc(irreps_1o)

r_1o = from_euc(r_euc)  # 重排为 (y, z, x) 顺序
print("equitorch 内部 1o 表示 (y, z, x):\n", r_1o)
assert torch.allclose(to_euc(r_1o), r_euc)
```

```text
equitorch 内部 1o 表示 (y, z, x):
 tensor([[ 0.0000,  0.1173,  0.0000],
        [ 0.7572, -0.4692,  0.0000],
        [-0.7572, -0.4692,  0.0000]], dtype=torch.float64)
```

接下来我们在 `r_1o` 上定义两个函数做对比：
1. `f_equiv`：先求每个原子相对于质心的位移向量，再乘上它到质心的距离 $\|\mathbf{r}_i - \bar{\mathbf{r}}\|_2$（方向随分子转、距离标量不变 $\implies$ 等变）；
2. `f_non_equiv`：直接把坐标每个分量平方 $x^2$（相当于把 `ReLU` 等普通逐元素非线性硬套在向量上 $\implies$ 破坏等变性）。

我们调用 `representation_from_eulers` 生成一个三维旋转对应的表示矩阵 `rep`，再通过 `RepresentationAction` 执行矩阵作用，在 `float64` 下直接对比两条路径的误差：

```python
def f_equiv(x_1o: torch.Tensor) -> torch.Tensor:
    rel = x_1o - x_1o.mean(dim=0, keepdim=True)
    dist = torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
    return rel * dist

def f_non_equiv(x_1o: torch.Tensor) -> torch.Tensor:
    return x_1o ** 2

# 用 Z-Y-Z 欧拉角生成任意三维旋转对应的表示矩阵
alpha = torch.tensor(0.7, dtype=torch.float64)
beta = torch.tensor(1.1, dtype=torch.float64)
gamma = torch.tensor(-0.4, dtype=torch.float64)
rep = representation_from_eulers(irreps_1o, alpha, beta, gamma)
action = RepresentationAction(irreps_1o)

# 检验交换图闭合残差（沿向量轴 dim=-1 求 2-范数）
lhs_eq = f_equiv(action(r_1o, rep))
rhs_eq = action(f_equiv(r_1o), rep)
err_eq = torch.linalg.vector_norm(lhs_eq - rhs_eq, dim=-1).mean()

lhs_neq = f_non_equiv(action(r_1o, rep))
rhs_neq = action(f_non_equiv(r_1o), rep)
err_neq = torch.linalg.vector_norm(lhs_neq - rhs_neq, dim=-1).mean()

print(f"等变函数交换图误差:   {err_eq.item():.3e}")
print(f"非等变函数交换图误差: {err_neq.item():.3e}")
assert err_eq < 1e-14
assert err_neq > 1e-1
```

```text
等变函数交换图误差:   4.292e-17
非等变函数交换图误差: 3.510e-01
```

等变函数的误差达到双精度机器极限 `4.292e-17`，而逐分量平方误差高达 `0.351`。

![旋转交换图四宫格向量场对比](../assets/tutorials/vis_1_1_commuting_diagram.png)

*图 1.1：水分子上的旋转交换图对比。等变映射 $f_{\mathrm{eq}}$ 的两路径结果（路径②与路径④绿色箭头）严格重合；非等变逐分量平方 $x^2$ 的箭头在旋转后发生明显偏折。*

> **测试约定提示**：校验向量/高阶张量的等变误差时，不能在各个坐标分量上分别取 `abs`，因为不同坐标系旋转后单个分量的尺度会重分配；规范做法是沿着等变维度求欧氏 $\ell_2$ 范数 `torch.linalg.vector_norm(..., dim=...)`。

---

## 1.2 $SO(2)$、$SO(3)$ 与 $O(3)$ 等变性的物理分野 {#group-differences}

在实际物理建模中，我们还会碰到三种不同的“旋转/正交对称性”。把它们的差异搞清楚，就能决定模型应该声明哪一类 `Irreps`：

### 1. $SO(2)$：绕固定轴的二维平面旋转

如果一根轴（例如两个原子之间的键轴 $\hat{\mathbf{z}}$）已经固定，只能围绕这根轴在垂直平面内旋转角度 $\phi \in [0, 2\pi)$，这些旋转构成二维旋转群 $SO(2)$：

$$
R_z(\phi) = \begin{pmatrix} \cos\phi & -\sin\phi & 0 \\ \sin\phi & \cos\phi & 0 \\ 0 & 0 & 1 \end{pmatrix}.
$$

在 `equitorch` 中，`equitorch.ZRotation` 生成绕轴旋转矩阵，结合 `equitorch.IrrepsO2` 用于第 5 章的“边对齐局部坐标系”加速。

### 2. $SO(3)$：三维空间纯旋转（能区分左右手性）

三维空间中的所有刚体旋转矩阵（满足 $R^\top R = I$ 且行列式 $\det R = +1$）构成群 $SO(3)$。注意：**真实世界里你无法通过纯旋转把自己的左手变成右手**——同理，$SO(3)$ **不包含镜面反射或空间反演**。

在 `equitorch` 中，不带宇称后缀的字符串（如 `Irreps("1x0 + 1x1 + 1x2")`）就代表 $SO(3)$ 表示。这种表示允许把坐标位置 $\mathbf{r}$ 和叉乘 $\mathbf{a} \times \mathbf{b}$ 直接相加，因此只保证旋转等变，但**能够区分互为镜像的左旋和右旋手性分子**。

### 3. $O(3)$：三维旋转 + 空间反演/镜面反射（区分宇称 `e` 与 `o`）

如果把空间反演 $P = -I$（把所有点 $(x, y, z)$ 映为 $(-x, -y, -z)$，等价于中心对称翻折，行列式 $\det = -1$）以及镜面反射也放进来，就得到完整的三维正交群 $O(3)$（包含 $\det Q = \pm 1$）。

为什么在 $O(3)$ 下必须引入**宇称标签（Parity）** `e`（偶，$+1$）和 `o`（奇，$-1$）？因为有些物理量在照镜子/空间反演时会变号，而另一些不会！记住下面这四个最常用的角色即可：

| `equitorch` 标签 | 物理名称 | 空间反演 $P=-I$ 下是否变号 | 直观物理例子 |
|---|---|---|---|
| `0e` | 真标量 (Scalar) | **不变** ($+1$) | 能量 $E$、原子电荷、键长 $r_{ij}$ |
| `0o` | 赝标量 (Pseudoscalar) | **变号** ($-1$) | 手性体积 $(\mathbf{v}_1 \times \mathbf{v}_2)\cdot \mathbf{v}_3$ |
| `1o` | 极矢量 (Polar Vector) | **变号** ($-1$) | 位置 $\mathbf{r}$、原子力 $\mathbf{F}$、电偶极矩 |
| `1e` | 轴矢量/赝矢量 (Axial Vector) | **不变** ($+1$) | 叉乘 $\mathbf{v}_1 \times \mathbf{v}_2$、角动量 $\mathbf{L}$、磁场 $\mathbf{B}$、自旋 |

为什么两个极矢量叉乘 $\mathbf{v}_1 \times \mathbf{v}_2$ 在反演 $P=-I$ 下不变号？因为 $\mathbf{v}_1 \mapsto -\mathbf{v}_1$ 且 $\mathbf{v}_2 \mapsto -\mathbf{v}_2$，于是 $(-\mathbf{v}_1)\times(-\mathbf{v}_2) = +\mathbf{v}_1\times\mathbf{v}_2$，两个负号正好抵消！而在镜面反射中，轴矢量因为右手定则方向翻折，表现得恰好与极矢量相反（见下文图 1.3 右图）。

---

### Example 1.2：等距离 4 类型手性四面体——为什么需要 $O(3)$ 区分 `0e` 与 `0o`

考虑一个典型的化学手性中心（类似 $\mathrm{CHFClBr}$）：中心碳原子位于原点，周围 4 个不同类型的原子（`H`、`F`、`Cl`、`Br`）处于**完全相同的键长** $d = 1.5\,\text{\AA}$ 的正四面体顶点 $\mathbf{r}_0, \mathbf{r}_1, \mathbf{r}_2, \mathbf{r}_3$ 上。

把原分子照一下镜子（例如把 $y$ 坐标反号：$M = \operatorname{diag}(1, -1, 1)$），两个分子成为互为镜像的对映异构体（图 1.2）。在三维空间里，**无论你怎么旋转镜像分子，都不可能让它和原分子完全重合**。

![等距离 4 类型手性四面体镜像对比](../assets/tutorials/vis_1_2_chiral_tetrahedra.png)

*图 1.2：等键长 4 类型正四面体（顶点为 $(\pm s, \pm s, \pm s)$）经镜面反射后的立体结构对比：镜像翻转后，任意三维旋转均无法与原分子重合。*

第一步，我们先在代码中构造出这个分子的 4 个等距顶点坐标 `pos`，并为这 4 个不同类型的原子各赋予一个随机三维类别嵌入向量 `species_emb`（形状 `(4, 3)`），同时确认所有键长都是 `1.5 Å`：

```python
import math
import torch
from equitorch import Irreps, FromEuc, ToEuc, RepresentationAction
from equitorch.core import representation_from_eulers, representation_from_matrix

d = 1.5
s = d / math.sqrt(3.0)
pos = torch.tensor([
    [ s,  s,  s],   # 原子 0: H
    [ s, -s, -s],   # 原子 1: F
    [-s,  s, -s],   # 原子 2: Cl
    [-s, -s,  s],   # 原子 3: Br
], dtype=torch.float64)

torch.manual_seed(0)
species_emb = torch.randn(4, 3, dtype=torch.float64)  # 4 个原子各自的 3 维随机类别嵌入向量

print("4 个顶点到原心距离:", [round(x, 6) for x in torch.linalg.vector_norm(pos, dim=-1).tolist()])
print("类别嵌入形状:", tuple(species_emb.shape))
```

```text
4 个顶点到原心距离: [1.5, 1.5, 1.5, 1.5]
类别嵌入形状: (4, 3)
```

既然原分子和镜像分子的键长全都是 $1.5\,\text{\AA}$、键角也全都是 $109.5^\circ$，单纯的偶标量（`0e`）根本分不出左旋和右旋构型；为此我们引入下面这个**对 4 个原子编号置换不变**的手性表达式来区分它们：

$$
\mathbf{A}_t = \sum_{a=0}^{3} c_{a, t}\, \mathbf{r}_a \quad (t = 0, 1, 2), \qquad
\chi = (\mathbf{A}_0 \times \mathbf{A}_1) \cdot \mathbf{A}_2.
$$

其中：

- $\mathbf{r}_a \in \mathbb{R}^3$ 是第 $a$ 个周围原子的三维坐标向量（对应 `pos[a]`，$a \in \{0, 1, 2, 3\}$）；
- $c_{a, t} \in \mathbb{R}$ 是第 $a$ 个原子的 3 维类别嵌入向量的第 $t$ 个通道分量（对应上面矩阵的 `species_emb[a, t]`，$t \in \{0, 1, 2\}$）；
- 每个通道向量 $\mathbf{A}_t$ 都是全部 4 个原子坐标按对应嵌入通道加权求和得到的矢量，再对 3 个通道向量 $\mathbf{A}_0, \mathbf{A}_1, \mathbf{A}_2$ 求标量三重积即可得到 $\chi$；因为每个 $\mathbf{A}_t$ 都对原子编号 $a=0,1,2,3$ 求和，无论输入原子按什么顺序排列，$\chi$ 都保持置换不变。

第二步，用代码计算上面定义的手性描述子 $\chi$，并与镜面反射（$y \mapsto -y$）后的结果对比：

```python
def chiral_descriptor(pos_in: torch.Tensor, emb_in: torch.Tensor):
    A = pos_in.T @ emb_in                             # (3, 3)，3 列依次为 A_0, A_1, A_2
    cross_01 = torch.linalg.cross(A[:, 0], A[:, 1])   # A_0 × A_1，1e 轴矢量
    chi = torch.dot(cross_01, A[:, 2])                # (A_0 × A_1) · A_2，0o 赝标量
    return chi, cross_01, A[:, 2]

chi_orig, cross_orig, a2_orig = chiral_descriptor(pos, species_emb)

M_mirror = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
pos_mirror = pos @ M_mirror.T
chi_mirror, cross_mirror, a2_mirror = chiral_descriptor(pos_mirror, species_emb)

print(f"原分子 chi = {chi_orig.item():+.4f}，镜像分子 chi = {chi_mirror.item():+.4f}")
```

```text
原分子 chi = +2.3968，镜像分子 chi = -2.3968
```

第三步，把镜像分子随便做一次三维刚体旋转，验证 $\chi$ 依然保持 `-2.3968`——这说明无论怎么旋转镜像分子，它都**永远不可能和原分子重合**，而我们的 `0o` 表达式一眼就能区分它们：

```python
alpha, beta, gamma = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_rot = representation_from_eulers("1x1o", alpha, beta, gamma)
pos_mir_rot = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(pos_mirror), D_rot))

chi_mir_rot, _, _ = chiral_descriptor(pos_mir_rot, species_emb)
print(f"镜像分子旋转后 chi = {chi_mir_rot.item():+.4f} (仍与原分子反号)")
assert torch.allclose(chi_mir_rot, chi_mirror)
```

```text
镜像分子旋转后 chi = -2.3968 (仍与原分子反号)
```

![手性描述子 chi 与 O(3) 空间反演符号对比](../assets/tutorials/vis_1_3_chi_parity.png)

*图 1.3：左图对比偶标量键长 $d$ (`0e`) 与手性描述子 $\chi$ (`0o`) 在原分子、镜面反射及镜像旋转后的取值差异；右图展示 `equitorch` 中 `0e/0o/1e/1o` 在空间反演 $P=-I$ 下的特征符号。*

最后，我们在 `equitorch` 中把 `[键长(0e), chi(0o), cross_01(1e), A_2(1o)]` 打包成 `Irreps("1x0e + 1x0o + 1x1e + 1x1o")`，验证 `representation_from_matrix(..., M_mirror)` 能够自动根据 $\det = -1$ 给出完全一致的符号变换：

```python
irreps_o3 = Irreps("1x0e + 1x0o + 1x1e + 1x1o")
D_mirror = representation_from_matrix(irreps_o3, M_mirror)
act_o3 = RepresentationAction(irreps_o3)

feat = torch.cat([
    torch.tensor([d], dtype=torch.float64),
    chi_orig.unsqueeze(0),
    FromEuc("1x1e")(cross_orig.unsqueeze(0))[0],
    FromEuc("1x1o")(a2_orig.unsqueeze(0))[0],
]).unsqueeze(0)

feat_by_eqt = act_o3(feat, D_mirror)
print("镜面反射前后 [0e(键长), 0o(chi)]:",
      [round(feat[0, 0].item(), 4), round(feat[0, 1].item(), 4)], "->",
      [round(feat_by_eqt[0, 0].item(), 4), round(feat_by_eqt[0, 1].item(), 4)])
assert torch.allclose(feat_by_eqt[0, 0], torch.tensor(d, dtype=torch.float64))
assert torch.allclose(feat_by_eqt[0, 1], chi_mirror)
assert torch.allclose(feat_by_eqt[0, 2:5], FromEuc("1x1e")(cross_mirror.unsqueeze(0))[0])
assert torch.allclose(feat_by_eqt[0, 5:8], FromEuc("1x1o")(a2_mirror.unsqueeze(0))[0])
```

```text
镜面反射前后 [0e(键长), 0o(chi)]: [1.5, 2.3968] -> [1.5, -2.3968]
```

---

## 本章小结与延伸阅读

- **核心直觉**：表示 $\rho(g)$ 把旋转/反射翻译成矩阵；等变性就是“先变换再计算”与“先计算再变换”结果完全一致。
- **关键 API**：`Irreps` 声明表示，`FromEuc`/`ToEuc` 在 `(x,y,z)` 与 `(y,z,x)` 间转换，`representation_from_eulers`/`representation_from_matrix` 与 `RepresentationAction` 执行群作用。
- **延伸阅读**：[SO(3)/O(3) 不可约表示](../irreps/o3.md) · [旋转与 Wigner-D 矩阵](../primitives/rotation.md)
