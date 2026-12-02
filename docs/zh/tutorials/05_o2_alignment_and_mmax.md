# 第 5 章：$O(2)/SO(2)$ 表示空间、边轴对齐、`mmax` 截断与降维构造 $SO(3)/O(3)$ 等变函数

第 4 章中，我们已经能用三维 CG 张量积处理任意角动量耦合了。但当最高角动量 $L$ 增大到 $4, 5, 6$（如 EquiformerV2/V3、eSCN、eSEN 等高精度大模型）时，全局三维 CG 张量积的耦合路径数量与算力开销以 $O(L^6)$（球谐卷积达 $O(L^5)$）暴涨，迅速成为显存和速度瓶颈。

现代高阶等变网络用一个极为优雅的几何思想绕开了这个瓶颈：**既然一条边已经把主方向 $\hat{\mathbf{r}}_e$ 挑出来了，何不把特征旋转到“以这条边为 $z$ 轴”的局部坐标系里去算？** 一旦固定了 $z$ 轴，三维旋转对称性立刻降维成二维平面绕轴旋转对称性（$SO(2)/O(2)$），计算量从 $O(L^6)$ 骤降至 $O(L^2 M)$！本章用最直观的二维矩阵与圆周波形带你完全打通这一核心机制。

---

## 5.1 从 $SO(3)$ 张量积瓶颈到 $O(2)/SO(2)$ 实表示空间 {#o2-irreps}

### 几何降维：固定边轴后只剩二维对称性

想象一根连接原子 $i$ 和原子 $j$ 的键。如果我们先把整个局部分子坐标系旋转一下，让边方向恰好指向局部 $+z$ 轴（$(0, 0, 1)^\top$），那么只要不改变这根 $+z$ 轴，剩下的空间对称变换只能是**垂直于这根轴的二维 $(x, y)$ 平面里的旋转与镜面翻转**！

这就是二维正交群 $O(2)$ 与二维旋转群 $SO(2)$ 登场的原因。在平面圆周上，所有周期函数都可以用傅里叶级数按频率 $m = 0, 1, 2, \dots, M$ 展开，因此 $SO(2)/O(2)$ 的不可约表示比三维简单得多：

- **零频 $m = 0$（1 维标量）**：绕 $z$ 轴旋转完全不变。
  - 在 $SO(2)$ 下只有一种 `0`；
  - 在包含平面镜面反射（如 $y \mapsto -y$，等价于方位角 $\phi \mapsto -\phi$）的 $O(2)$ 下，分裂成**真标量 `0e`**（反射乘 $+1$）和**赝标量 `0o`**（反射乘 $-1$，对应平面内的顺/逆时针环流）。
- **正频 $m > 0$（2 维余弦/正弦对）**：每个频率 $m \ge 1$ 固定由一对实数 $(x_{m,c}, x_{m,s})^\top$ 组成（对应 $\cos m\phi$ 与 $\sin m\phi$，在 `equitorch` 中**余弦在前、正弦在后**）。绕 $z$ 轴旋转 $\phi$ 时乘以标准的 $2\times 2$ 旋转矩阵：
  $$\rho_m(\phi) = \begin{pmatrix} \cos(m\phi) & -\sin(m\phi) \\ \sin(m\phi) & \cos(m\phi) \end{pmatrix},$$
  而在镜面反射 $\phi \mapsto -\phi$ 下，$\cos(m\phi)$ 不变、$\sin(m\phi)$ 变号，所以反射矩阵就是简单的 $M_m = \operatorname{diag}(1, -1)$！

在 `equitorch` 中，用 `equitorch.IrrepsO2`（别名 `SO2RealIrreps`）声明二维表示。当表示里只包含 $m \ge 1$ 而又想开启 $O(2)$ 反射对称性时，加上前缀 `"o2: 3x1 + 2x2"` 即可。

---

### Example 5.1：$O(2)$ 表示在二维旋转与镜面反射下的矩阵作用

```python
import math
import torch
from equitorch import IrrepsO2, RepresentationMatrixO2, RepresentationActionO2

irreps_o2 = IrrepsO2("1x0e + 1x0o + 1x1 + 1x2")  # 总维数 = 1 + 1 + 2 + 2 = 6
mat_gen = RepresentationMatrixO2(irreps_o2)
act_o2 = RepresentationActionO2(irreps_o2)

phi = math.pi / 4.0
c, s = math.cos(phi), math.sin(phi)
R_rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)         # det = +1 纯旋转
R_ref = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64) # det = -1 镜面反射

D_rot = mat_gen(R_rot)
D_ref = mat_gen(R_ref)
print("O(2) 镜面反射 6x6 表示矩阵对角线:", D_ref.diag().tolist())

x = torch.randn(3, irreps_o2.dim, dtype=torch.float64)
assert torch.allclose(act_o2(x, R_rot), x @ D_rot.T)
assert torch.allclose(act_o2(x, R_ref), x @ D_ref.T)
print("旋转与反射矩阵作用校验全部通过！")
```

```text
O(2) 镜面反射 6x6 表示矩阵对角线: [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
旋转与反射矩阵作用校验全部通过！
```

![圆周傅里叶谐波与 0e/0o 镜面反射](../assets/tutorials/vis_5_1_o2_circle_harmonics.png)

*图 5.1：零频 `0e` 与 `0o` 在镜面反射 $\phi \mapsto -\phi$ 下的符号反转行为（左），以及正频余弦分量（偶，中）与正弦分量（奇，右）的波形对称性。*

---

## 5.2 $SO(2)$ 实表示与复数乘法等价性（及 $O(2)$ 反射约束） {#so2-complex-linear}

### 为什么 $SO(2)$ 的线性层有交叉项，而三维 `PerIrrepLinear` 没有？

第 3 章里我们看到，三维 `PerIrrepLinear` 在同一个 $l$ 块内只能用实数倍单位阵 $w I_{2l+1}$。可是在二维平面里，**旋转本身就可以和另一类线性矩阵交换**！

具体来说，任何形如 $\begin{pmatrix} u & -v \\ v & u \end{pmatrix}$ 的 $2\times 2$ 矩阵（几何意义是“缩放 $\sqrt{u^2+v^2}$ 倍再旋转一个固定相位角 $\arctan(v/u)$”），与任意二维旋转矩阵 $\rho_m(\phi)$ **乘序可交换**（平面内的两次旋转总是可交换的！）。因此，对多通道正频特征 $(x_c, x_s)^\top \in \mathbb{R}^{2\times C_{\mathrm{in}}}$，最一般的 **$SO(2)$ 等变线性层**包含一对实权重矩阵 $(W_u, W_v)$：

$$
\begin{pmatrix} y_c \\ y_s \end{pmatrix}
= \begin{pmatrix} W_u & -W_v \\ W_v & W_u \end{pmatrix}
  \begin{pmatrix} x_c \\ x_s \end{pmatrix}
= \begin{pmatrix} W_u x_c - W_v x_s \\ W_v x_c + W_u x_s \end{pmatrix}.
$$

把实对 $(x_c, x_s)$ 看成复数 $z = x_c + i x_s$、把 $(W_u, W_v)$ 看成复权重 $W_{\mathbb{C}} = W_u + i W_v$，上式和**复数矩阵乘法 $y_c + i y_s = W_{\mathbb{C}} z$ 逐位完全一样**！

### 加入 $O(2)$ 镜面反射后会怎样？

如果在局部平面内还要求对镜面反射 $M_m = \operatorname{diag}(1, -1)$ 等变：
- 反对称交叉项 $W_v$ 在镜像下会变号（$M_m \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix} M_m^{-1} = -\begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix}$），所以 **$O(2)$ 反射强制要求 $W_v \equiv 0$**，只保留实权重 $W_u$（参数量直接减半！）；
- 同时，`0e` 与 `0o` 各自独立线性映射，且 **`0o` 禁止加偏置**。

在 `equitorch` 中，`equitorch.LinearO2`（别名 `SO2Linear`）会自动识别传入的是 `SO2RealIrreps`（开启完整复线性 $(W_u, W_v)$）还是带宇称的 `IrrepsO2`（自动切换为 $W_v=0$ 并隔离 `0e`/`0o`）；同理，`equitorch.TensorProductO2`、`equitorch.GateO2` 与 `equitorch.NormO2` 也都会自动遵守各自群的约束。

---

### Example 5.2：验证 `SO2Linear` 与复数乘法的逐位等价性及 `LinearO2` 反射等变性

先看 $SO(2)$ 模式下 `SO2Linear` 的内部权重与复数矩阵乘法是否逐位相等：

```python
import torch
from equitorch import ChanneledIrreps, IrrepsO2, SO2RealIrreps, LinearO2, SO2Linear, RepresentationActionO2

so2_spec = ChanneledIrreps(SO2RealIrreps("1x1"), 4)
so2_lin = SO2Linear(so2_spec, so2_spec, bias=False).double()

# 提取权重 (2*C_out, C_in) -> 前 4 行为实部 W_u，后 4 行为虚部 W_v
W = so2_lin.weights.reshape(8, 4)
W_u, W_v = W[:4], W[4:]
W_C = torch.complex(W_u, W_v)

x = torch.randn(6, 2, 4, dtype=torch.float64)
y_real = so2_lin(x)

z = torch.complex(x[:, 0], x[:, 1])  # x_c + i * x_s
y_C = z @ W_C.T
y_from_complex = torch.stack((y_C.real, y_C.imag), dim=1)
print("SO2Linear vs 复数矩阵乘法最大误差:", (y_real - y_from_complex).abs().max().item())
assert torch.allclose(y_real, y_from_complex)
```

```text
SO2Linear vs 复数矩阵乘法最大误差: 2.220446049250313e-16
```

再验证 $O(2)$ 模式下的 `LinearO2("1x0e + 1x0o + 1x1")` 在任意二维镜面反射（$\det = -1$）下严格等变：

```python
o2_spec = ChanneledIrreps(IrrepsO2("1x0e + 1x0o + 1x1"), 4)
lin_o2 = LinearO2(o2_spec, o2_spec).double()  # 自动设为 mixing="real" 且 0o 无偏置
act_o2 = RepresentationActionO2(o2_spec)

R_ref = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)  # det = -1 镜面反射
x_o2 = torch.randn(5, o2_spec.irreps.dim, 4, dtype=torch.float64)
lhs = lin_o2(act_o2(x_o2, R_ref))
rhs = act_o2(lin_o2(x_o2), R_ref)
print("LinearO2 O(2) 反射等变最大误差:", (lhs - rhs).abs().max().item())
assert torch.allclose(lhs, rhs)
```

```text
LinearO2 O(2) 反射等变最大误差: 4.440892098500626e-16
```

![复平面旋转缩放与 2x2 实分块矩阵对照](../assets/tutorials/vis_5_2_so2_complex_vs_real.png)

*图 5.2：复平面上乘以复权重 $w = u+iv$ 等价于 $SO(2)$ 正频实表示中带反对称交叉项 $(W_u, -W_v; W_v, W_u)$ 的线性变换；在 $O(2)$ 镜面反射约束下交叉项 $W_v$ 必须为零。*

---

## 5.3 边轴局部对齐、`mmax` 频率截断与降维构造全局 $SO(3)/O(3)$ 等变函数 {#edge-alignment-mmax}

现在把前面两节拼起来，看看如何用**极低计算代价的局部 $O(2)/SO(2)$ 算子**，构造成**严格全局 $O(3)/SO(3)$ 等变的三维网络层**：

1. **旋转到边局部坐标系（`equitorch.nn.EdgeFrame`）**：
   对每条边方向 $\hat{\mathbf{r}}_e$，构造右手旋转矩阵 $R_e \in SO(3)$ 把 $\hat{\mathbf{r}}_e$ 旋到局部 $+z$ 轴。即使整个分子经历了全局三维旋转或反演 $g \in O(3)$，新旧局部架之间也**只差一个绕局部 $+z$ 轴的二维平面旋转或反射 $h_e(g) \in O(2)$**！
   在这个坐标系下，边自己的球谐特征 $Y^l_m(\hat{\mathbf{z}})$ 会**全部坍缩到 $m=0$ 中轴上**（其余 $m \neq 0$ 全为 0），所以原本昂贵的球谐张量积直接退化成了对每个 $m$ 独立执行的线性层（这正是 `equitorch.AlignedSO3Convolution` 与 `TensorProduct(..., mode="u1u")` 数学等价的原因）。
2. **重排为标准 $O(2)$ 块与 $J$-twist（`equitorch.O3ToO2Aligned(..., o2=True)`）**：
   旋入局部架后，全局 $(l, p)$ 块按 $|m|$ 拆进 $O(2)$ 通道池。这里只需留意一个符号细节 $s_0 = p(-1)^l$：
   - 像 `0e, 1o, 2e` 这类自然宇称块（$s_0 = +1$），沿着边轴的 $m=0$ 分量是 `0e`，正频 $(+m, -m)$ 直接配成 `cos/sin`；
   - 像 `0o, 1e, 2o` 这类非自然宇称块（$s_0 = -1$），沿着边轴的 $m=0$ 分量会在局部镜像下反号（属于 **`0o`**），而它的 $(+m, -m)$ 在镜像下也会多出一个负号，因此 `O3ToO2Aligned(..., o2=True)` 会自动给它乘上一次 $90^\circ$ 旋转 $J = \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix}$（称为 **$J$-twist**），让所有来源的 $m$ 块遵循同一套标准 $O(2)$ 变换律。
3. **`mmax`（$M \le L$）频率截断为什么仍能严格保等变、还能大幅加速？**
   - 当特征最高角动量为 $L$ 时，指定一个更小的截止频率 `mmax = M`（如 $L=4, M=1$），`O3ToO2Aligned` 只保留局部 $|m| \le M$ 的分量，直接丢弃 $|m| > M$ 的高频横向分量；算完之后，`O2AlignedToO3` 再把 $|m| > M$ 补零旋回全局。
   - **为什么等变性丝毫不打折？** 因为绕边轴的局部 $O(2)$ 变换**永远只在相同的 $|m|$ 内部混合**，绝不会把 $|m| \le M$ 和 $|m| > M$ 混到一起！所以“截掉 $|m| > M$、之后补零”与全局旋转/反演完全可交换。
   - **速度提升**：全局 CG 张量积 $O(L^6)$ $\to$ 无截断对齐 $O(L^3)$ $\to$ **`mmax` 截断后仅需 $O(L^2 M)$**！

---

### Example 5.3：球谐坍缩、`AlignedSO3Convolution` 等价性与 `mmax=1` 全局 $O(3)$ 等变检验

第一段：验证边对齐后高阶球谐（$L=4$）所有 $m \neq 0$ 分量全部精确坍缩为 `0`：

```python
import torch
from equitorch import (
    Irreps, ChanneledIrreps, SphericalHarmonics, TensorProduct,
    AlignedSO3Convolution, O3ToO2Aligned, O2AlignedToO3,
    LinearO2, GateO2, SplitIrreps, RepresentationAction, FromEuc, ToEuc,
)
from equitorch.core import representation_from_eulers, representation_from_matrix
from equitorch.core.wigner_d import WignerD
from equitorch.nn import EdgeFrame

L = 4
sh = SphericalHarmonics(L, normalization="component", normalize_input=True).double()
ev = torch.tensor([[1.2, -0.7, 0.9]], dtype=torch.float64)
y_glob = sh(ev)

frame_full = EdgeFrame(sh.so3_irreps, mmax=L, reference="smooth", inverse_rescale=False, compute_dtype=torch.float64).double()
D_fwd, _ = frame_full(ev, WignerD(L, irreps=sh.so3_irreps).double())
y_loc = torch.bmm(D_fwd, y_glob.unsqueeze(-1)).squeeze(-1)

m_nonzero_max = 0.0
idx = 0
for l in range(L + 1):
    for m in range(-l, l + 1):
        val = abs(y_loc[0, idx].item())
        if m == 0:
            assert abs(val - (2 * l + 1) ** 0.5) < 1e-13
        else:
            m_nonzero_max = max(m_nonzero_max, val)
        idx += 1
print(f"对齐后所有 m != 0 球谐分量最大值: {m_nonzero_max:.3e}")
```

```text
对齐后所有 m != 0 球谐分量最大值: 5.107e-15
```

第二段：验证 `AlignedSO3Convolution` 与全局 `TensorProduct(..., mode="u1u")` 经权重转换 `to_so2_weights` 后输出逐位一致：

```python
torch.manual_seed(0)
spec_so3 = ChanneledIrreps("1x0 + 1x1 + 1x2", 4)
edge_irr = Irreps("1x0 + 1x1 + 1x2")
tp = TensorProduct(spec_so3, edge_irr, spec_so3, mode="u1u", internal_weights=False).double()
conv = AlignedSO3Convolution(spec_so3, edge_irr, spec_so3).double()

x_c = torch.randn(3, spec_so3.irreps.dim, 4, dtype=torch.float64)
ev_c = torch.randn(3, 3, dtype=torch.float64)
w_c = torch.randn(3, 4, len(tp.plan.copy_paths), dtype=torch.float64)

y_tp = tp(x_c, SphericalHarmonics(2).double()(ev_c), w_c)
y_conv = conv(x_c, ev_c, conv.to_so2_weights(w_c))
print("TensorProduct vs AlignedSO3Convolution 最大差:", (y_tp - y_conv).abs().max().item())
assert torch.allclose(y_tp, y_conv)
```

```text
TensorProduct vs AlignedSO3Convolution 最大差: 2.6645352591003757e-15
```

第三段：验证在包含非自然宇称 `1e` 且截断掉 $|m|=2, 3, 4$（只保留 `mmax=1`）的情况下，整条 `O3ToO2Aligned -> LinearO2 -> GateO2 -> O2AlignedToO3` 闭环对全局反射变换（$\det Q = -1$）依然保持 $10^{-14}$ 精度的严格 $O(3)$ 等变性：

```python
o3_spec = ChanneledIrreps("1x0e + 1x1e + 1x1o + 1x2e + 1x3o + 1x4e", 8)
calc = WignerD(4, irreps=o3_spec.irreps).double()
frame_m1 = EdgeFrame(o3_spec.irreps, mmax=1, reference="smooth", inverse_rescale=False, compute_dtype=torch.float64).double()
to_o2 = O3ToO2Aligned(o3_spec, mmax=1, o2=True).double()
to_o3 = O2AlignedToO3(o3_spec, mmax=1, o2=True).double()
print("O3ToO2Aligned(mmax=1, o2=True) 局部 O(2) 表示:", to_o2.irreps_o2)

o2_in = ChanneledIrreps(to_o2.irreps_o2, 8)
o2_hid = ChanneledIrreps("o2: 10x0e + 1x0o + 5x1", 8)
lin_o2 = LinearO2(o2_in, o2_hid).double()
split_o2 = SplitIrreps(o2_hid, [1, 2])
gate_o2 = GateO2(torch.sigmoid, ChanneledIrreps("o2: 1x0o + 5x1", 8), mode="real").double()
lin_back = LinearO2(ChanneledIrreps("o2: 4x0e + 1x0o + 5x1", 8), o2_in).double()

def local_o2_block(x_feat, edge_vec):
    df, di = frame_m1(edge_vec, calc)
    z = lin_o2(to_o2(x_feat, df))
    s_all, gated = split_o2(z)
    s_act = torch.nn.functional.silu(s_all[:, :4, :])
    g_out = gate_o2(gated, s_all[:, 4:, :])
    return to_o3(lin_back(torch.cat([s_act, g_out], dim=-2)), di)

x_in = torch.randn(5, o3_spec.irreps.dim, 8, dtype=torch.float64)
ev_in = torch.randn(5, 3, dtype=torch.float64)
a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_1o = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_1o)).T
Q = -R_so3  # det(Q) = -1

act_o3 = RepresentationAction(o3_spec)
D_Q = representation_from_matrix(o3_spec.irreps, Q)
lhs = local_o2_block(act_o3(x_in, D_Q), ev_in @ Q.T)
rhs = act_o3(local_o2_block(x_in, ev_in), D_Q)
err_o3 = torch.linalg.vector_norm(lhs - rhs, dim=-2).max()
print(f"mmax=1 截断 + O(2) 门控闭环的全局 O(3) (det=-1) 等变误差: {err_o3.item():.3e}")
assert err_o3 < 1e-13
```

```text
O3ToO2Aligned(mmax=1, o2=True) 局部 O(2) 表示: 5x0e + 1x0o + 5x1
mmax=1 截断 + O(2) 门控闭环的全局 O(3) (det=-1) 等变误差: 1.576e-14
```

![局部架球谐坍缩、mmax 截断掩码与耗时对比](../assets/tutorials/vis_5_3_alignment_mmax_perf.png)

*图 5.3：左图显示对齐到边局部架后球谐特征全部坍缩到 $m=0$ 中轴；中图展示 $(l,m)$ 金字塔中 `mmax=1` 保留区（红框）与置零高频翼区；右图给出实测单层前向+反向计算耗时随 $L$ 的变化曲线，边对齐截断将 $O(L^6)$ 瓶颈压低为近乎平缓的线性增长。*

---

## 本章小结与延伸阅读

- **直观本质**：边对齐把“绕任意方向的三维耦合”变成“绕 $z$ 轴的二维同频线性”，参数与算力开销骤降。
- **$O(2)$ vs $SO(2)$**：$SO(2)$ 允许复数交叉项 $(W_u, W_v)$，$O(2)$ 反射强制 $W_v = 0$ 并分离 `0e`/`0o`；`O3ToO2Aligned(..., o2=True)` 通过 $J$-twist 自动衔接全局 $O(3)$ 宇称。
- **延伸阅读**：[O(2)/SO(2) 不可约表示](../irreps/o2.md) · [O(2) 线性、张量积与门控](../primitives/o2_ops.md) · [O(2) 群作用与 O(3)↔O(2) 对齐](../primitives/o2_alignment.md) · [对齐球谐卷积](../primitives/aligned_convolution.md)
