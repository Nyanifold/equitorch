# 径向基、包络与标量开关

径向运算以距离这一旋转不变量生成标量系数。基函数负责展开距离，包络规定相互作用的支持域，距离映射负责近场平滑。三者可按所需的函数与导数边界组合，生成消息权重或物理成对项。

## 输入形状与表示 {#shapes}

本页模块直接消费浮点张量，返回张量。径向特征是偶标量或 SO(3) 标量，通道轴表示基函数编号。输入的前导轴可以表示边、节点或任意采样域，各元素独立求值。

| 模块 | 输入 | 输出 |
|---|---|---|
| `RadialBasis` | `(...)` | `(...,K)` |
| `ExponentialBernsteinRadialBasis` | `(...)` | `(...,K)` |
| `RadialFeatures` | `(...)` | `(...,K)` |
| 截断、`InnerClamp`、`BridgingSwitch` | `(...)` | `(...)` |

其中 $K$ 为基函数数。输入 `(E,1)` 保留单轴并生成 `(E,1,K)`。`GaussianSmearing` 的接口会将输入展平，输出为 `(r.numel(),K)`。几何计算得到的边长度及周期位移契约见[图处理](../data/processing.md)。

## 参数化径向基 {#basis}

`RadialBasis` 首先计算 $u=ar+b$，随后生成 $K$ 个函数值。它直接求值所声明的函数，截断由外部包络实现。

### Bessel 展开

两种 Bessel 配置使用相同的函数族（其中 $u=ar+b$ 为求值坐标，$r$ 为物理距离）：

$$
 B_n(u)=A\frac{\sin(\omega_n u)}{u},
 \qquad \omega_n^{\mathrm{init}}=\frac{n\pi}{r_c},\quad n=1,\ldots,K.
$$

`bessel_sin` 默认 $A=\sqrt{\frac{2}{r_c}}$，`bessel_sinc` 默认 $A=\frac{r_c}{\pi}$。两者默认 $a=1,b=0$。`trainable=True` 将角波数注册为参数，固定角波数为持久缓冲区。显式输入缩放时，物理距离上的波数还需乘以 $a$。

`zero_policy="limit"` 以 $A\omega_n\operatorname{sinc}(\omega_nu)$ 求值（$B_n(0)=A\omega_n$），其中 $\operatorname{sinc}(x)=\frac{\sin(x)}{x}$。内核在 $|x|<0.1$ 使用至 $x^8$ 的 Taylor 多项式，局部输入导数和频率混合导数通过该多项式求得。`undefined` 直接执行除法，在 $u=0$ 处未定义并可产生 NaN。

`torch_sinc` 使用 $A\omega_n\,\mathrm{torch.sinc}(\frac{1}{\pi_*}\omega_nu)$，适合需要保持该计算表达式的转换。`bessel_pi` 可将实际构造的正标量张量 $\pi_*$ 保存为持久状态。该选项的高阶自动微分行为遵循 `torch.sinc`。

### 高斯展开

高斯配置使用

$$
 G_n(r)=\exp\!\left[-\frac{(u-\mu_n)^2}{2\sigma_n^2}\right].
$$

中心初始均匀分布在 $[0,r_c]$，默认 $\sigma_n=\frac{r_c}{K}$。`gaussian_width` 接受共享正标准差或 $K$ 个正标准差。`trainable` 控制中心，`trainable_width` 独立控制宽度，默认跟随 `trainable`。学习宽度以 `log_sigma` 参数化。

固定高斯也可通过 `gaussian_coefficient` 保存 $c_n<0$，直接计算 $\exp[c_n(u-\mu_n)^2]$。该设置与显式标准差和可学习宽度互斥。固定中心、逐基固定系数和显式系数张量为持久缓冲区。共享固定标准差对应的系数保存为 Python 数值。

### Chebyshev 展开

Chebyshev 配置输出连续阶数

$$
 C_n(r)=T_{n+n_0}(u),\qquad
 T_0(u)=1,\quad T_1(u)=u,\quad
 T_{k+1}(u)=2uT_k(u)-T_{k-1}(u).
$$

默认 $a=\frac{2}{r_c},b=-1,n_0=0$，将 $[0,r_c]$ 映射到 $[-1,1]$。`order_start` 指定 $n_0$，`trainable=True` 学习缩放 $a$。递推运算保留输入梯度。

## 带包络的指数 Bernstein 基 {#bernstein}

`ExponentialBernsteinRadialBasis` 将距离映射为指数变量，并在同一模块中乘紧支撑包络。令 $q=K-1$，则

$$
 B_n(r)=\binom qn e^{-\alpha(q-n)r}
             (1-e^{-\alpha r})^n f_c(r),\quad n=0,\ldots,q,
$$

$$
 f_c(r)=
 \begin{cases}
  \exp[-\frac{r^2}{r_c^2-r^2}],&r<r_c,\\
  0,&r\ge r_c.
 \end{cases}
$$

调用域为严格正距离或空张量。实现使用 $\log(1-e^{-\alpha r})$，零距离处可能出现 $0\cdot(-\infty)$。`fixed_alpha=True` 使用 $\alpha=1$，仍保留 `_alpha` 参数坐标。设为 `False` 时使用 $\alpha=\operatorname{softplus}(\_\alpha)$，初值由 `initial_alpha` 指定。包络在正截断半径处具有任意阶连续导数。构造的常量缓冲区和初始参数使用 FP32。

该网络族用于轨道 Hamiltonian 网络的距离编码。其与图、轨道矩阵及时间条件的组合由相应网络声明。

![四类径向基函数曲线](../assets/radials_basis.png)

*示意参数（$r_c=5.0$）：`bessel_sin`（$K=4, u=r$）、`gaussian`（$K=5, \sigma=1.0$）、`chebyshev`（$K=5, u=\frac{2r}{r_c}-1\in[-1,1]$）以及内置截断包络的 `ExponentialBernsteinRadialBasis`（$K=5$）。*

## 截断与近场平滑 {#envelopes}

`PolynomialCutoff` 使用 DimeNet 多项式。令 $u=\frac{r}{r_c}$，有

$$
 P_p(u)=1-\frac{1}{2}\left((p+1)(p+2)\right)u^p+p(p+2)u^{p+1}
              -\frac{1}{2}\left(p(p+1)\right)u^{p+2}.
$$

默认 `truncate=True` 在 $r\ge r_c$ 返回零，在截断处具有连续二阶导数。`truncate=False` 在整个输入域计算多项式。负距离直接参与多项式求值。

`C3Cutoff` 对 $u=\operatorname{clip}(\frac{r}{r_c},0,1)$ 计算

$$
 f(r)=\mathbf1_{u<1}[1+a u^p+b u^{p+1}+c u^{p+2}+d u^{p+3}],
$$

$$
 \begin{aligned}
 a&=-\frac{1}{6}\left((p+1)(p+2)(p+3)\right),& b&=\frac{1}{2}\left(p(p+2)(p+3)\right),\\
 c&=-\frac{1}{2}\left(p(p+1)(p+3)\right),& d&=\frac{1}{6}\left(p(p+1)(p+2)\right).
 \end{aligned}
$$

它在 $r_c$ 处具有连续三阶导数，负距离返回一。`dtype=None` 使用 Python 半径和系数，指定浮点 `dtype` 时将半径与系数保存为持久张量。

`CosineCutoff` 使用 $\frac{1}{2}[1+\cos(\pi\min(\frac{r}{r_c},1))]$，在非负距离域于 $r_c$ 处连续至一阶导数。

`XPLORCutoff` 在 $r<r_{\rm on}$ 返回一，在两个半径之间计算

$$
 X(r)=\frac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3}.
$$

默认在 $r\ge r_c$ 返回零。该分段函数在两个接点具有连续一阶导数。`truncate=False` 保留 $r\ge r_c$ 处的多项式延拓，内侧仍保持常数一。

近场操作共享归一化变量

$$
 t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right).
$$

`InnerClamp` 将距离映射为

$$
 \widetilde r=
 \begin{cases}
 r_{\rm in}+(r_{\rm out}-r_{\rm in})(20t^4-45t^5+36t^6-10t^7),&r<r_{\rm out},\\
 r,&r\ge r_{\rm out}.
 \end{cases}
$$

它在内侧冻结距离，在外侧接回恒等映射，两处均连续至三阶导数。`BridgingSwitch` 计算 $35t^4-84t^5+70t^6-20t^7$，在内侧为零，在外侧为一。两者逐元素作用，图级乘积或归约由上层组合处理。

![截断函数与近场开关曲线](../assets/radials_cutoffs.png)

*左图：统一横轴 $u=r/r_c$（$r_c=5.0$）下的 `PolynomialCutoff(p=6)`、`C3Cutoff(p=6)`、`CosineCutoff` 与 `XPLORCutoff(r_on=3.0)`；右图：`InnerClamp(0.6, 1.4)` 与 `BridgingSwitch(0.6, 1.4)` 在近场区间的平滑过渡。*

## 组合与共享标量内核 {#composition}

`RadialFeatures(basis, cutoff)` 对相同距离输入计算

$$
 R_n(r)=B_n(r)f_c(r).
$$

基函数需追加长度为 $K$ 的末轴，包络需返回与输入同形状的张量。两者按同一位置逐元素匹配。

```python
import torch
from equitorch import RadialBasis, PolynomialCutoff
from equitorch.nn import RadialFeatures

features = RadialFeatures(
    RadialBasis(16, r_cut=5.0, kind="bessel_sin"),
    PolynomialCutoff(r_max=5.0, p=6),
)
r = torch.tensor([1.0, 2.0, 4.0])
values = features(r)  # (3,16)
```

固定均匀中心的 `GaussianSmearing` 使用中心间距与 `basis_width_scalar` 决定宽度，至少需要两个中心。它保存中心缓冲区和 Python 指数系数，可用于采用该参数化的网络组合。

`equitorch.core.radial_functions` 提供直接作用于可广播标量的函数。`gaussian` 可选择指数系数或标准差，并以 `normalization*widths` 除输出实现所需归一化。`bessel` 和 `sinc` 提供上述原点求值。`cosine_spline` 计算

$$
 w(x)=\frac{1}{4}[1-\cos(\omega(\operatorname{clip}(x,a,b)-a))]^2.
$$

取 $\omega=\frac{2\pi}{b-a}$ 时两端及区间外为零。其他频率下，右侧延拓为 $\frac{1}{4}[1-\cos(\omega(b-a))]^2$。`polynomial_cutoff` 求值未屏蔽的多项式，`xplor_cutoff` 接受截断开关。

成对物理能量可复用 `screened_coulomb`，其定义为

$$
 a_{ij}=\frac{a_0}{Z_i^\gamma+Z_j^\gamma},\qquad
 V_{ij}(r)=k\frac{1}{r}\left(Z_iZ_j\right)\sum_s c_s e^{-\frac{1}{a_{ij}}d_sr}.
$$

距离与两端核电荷按广播匹配，输入距离须为正。屏蔽参数由调用方给定。能量包络、成对计数系数和节点或图归约属于[物理读出](../nn/physical_readout.md)的组合契约。

## API {#api}

::: equitorch.RadialBasis
    options:
      heading_level: 3

::: equitorch.ExponentialBernsteinRadialBasis
    options:
      heading_level: 3

::: equitorch.PolynomialCutoff
    options:
      heading_level: 3

::: equitorch.C3Cutoff
    options:
      heading_level: 3

::: equitorch.CosineCutoff
    options:
      heading_level: 3

::: equitorch.XPLORCutoff
    options:
      heading_level: 3

::: equitorch.InnerClamp
    options:
      heading_level: 3

::: equitorch.BridgingSwitch
    options:
      heading_level: 3

::: equitorch.nn.RadialFeatures
    options:
      heading_level: 3

::: equitorch.nn.GaussianSmearing
    options:
      heading_level: 3

::: equitorch.core.radial_functions
    options:
      heading_level: 3
