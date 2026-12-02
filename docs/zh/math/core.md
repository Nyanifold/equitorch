# 通用原语

<details open markdown="1">
<summary>页内索引</summary>

[TOC]

</details>

符号与公共约定见[数学定义总览](index.md)。每个条目说明公式的作用及其中的局部符号，并链接到相应 API。前导样本轴在公式中通常省略。

## equitorch.core._execution

### configure_execution

$$
\begin{gathered}
f_{\rm execution}(x;\theta)=f_{\rm declared}(x;\theta)
\end{gathered}
$$

为同一数学算子选择执行后端。$x$ 为输入，$\theta$ 为可学习参数，分号隔开两者。$f_{\rm declared}$ 是构造计划声明的映射，$f_{\rm execution}$ 是选定后端实现的映射。等式表示数学作用相同，浮点舍入可随执行策略变化。

[configure_execution API](../nn/regularization.md#equitorch.core.configure_execution)

## equitorch.core.activations

### Gate

$$
\begin{gathered}
y_{a m c}=x_{a m c}\,\phi(g_{q(a),c})
\end{gathered}
$$

用不变标量门逐副本缩放。$x,y$ 为输入和输出，$a$ 为全局表示副本号，标签 $(l_a,p_a)$ 由它确定。$m=-l_a,\ldots,l_a$ 仅枚举该副本的分量，$c$ 为通道。$q(a)$ 表示副本读取的门组，$g_{q(a),c}$ 为门值，$\phi$ 是可选门激活。各 $m$ 共享门，SO(3) 使用平凡标量，O(3) 使用偶标量。

[Gate API](../primitives/activations.md#equitorch.Gate)

### PairProduct

$$
\begin{gathered}
y=x_A\odot x_B
\end{gathered}
$$

把输入沿末轴均分为同形的 $x_A,x_B$，再计算输出 $y$。$\odot$ 表示逐元素乘法，前导轴保持原样。

[PairProduct API](../primitives/activations.md#equitorch.PairProduct)

### ScalarActivation

$$
\begin{gathered}
y=s\,\phi(x)
\end{gathered}
$$

对标量 $x$ 逐元素应用激活 $\phi$，再乘固定尺度 $s$ 得到同形输出 $y$。

[ScalarActivation API](../primitives/activations.md#equitorch.ScalarActivation)

### SwiGLU

$$
\begin{gathered}
y=s\,\operatorname{SiLU}(x_A)\odot x_B,\qquad\operatorname{SiLU}(u)=u\sigma(u)
\end{gathered}
$$

把输入沿末轴均分为同形的 $x_A,x_B$，由前半生成激活值，与后半逐元素相乘得到 $y$。$s$ 为固定尺度，$u$ 是 SiLU 的标量自变量，$\sigma(u)=\frac{1}{1+e^{-u}}$ 为 sigmoid。

[SwiGLU API](../primitives/activations.md#equitorch.SwiGLU)

## equitorch.core.aligned_convolution

### AlignedSO3Convolution

$$
\begin{gathered}
y=D_{\mathrm{out}}(R)^{-1}\,\mathcal K_{\mathrm{SO}(2)}\!\left(D_{\mathrm{in}}(R)x;w\right),\quad R\widehat{\mathbf r}=\widehat{\mathbf z}
\end{gathered}
$$

先把输入系数 $x$ 旋到边坐标架，应用局部线性核，再把输出 $y$ 旋回全局。$\widehat{\mathbf r}$ 是边的单位方向，$\widehat{\mathbf z}$ 是局部正 Z 轴，$R$ 为相应旋转。$D_{\rm in}$、$D_{\rm out}$ 是输入和输出的表示矩阵，$\mathcal K_{\mathrm{SO}(2)}$ 是由权重 $w$ 和 SO(3) u1u 路径确定的同频核。局部轴上的球谐只取零磁量子数项。

[AlignedSO3Convolution API](../primitives/aligned_convolution.md#equitorch.AlignedSO3Convolution)

## equitorch.core.grid

### GridProjection

$$
\begin{gathered}
f_{g c}=\sum_j A_{gj}x_{jc},\qquad x_{jc}^{\prime}=\sum_g B_{jg}f_{gc}
\end{gathered}
$$

用固定矩阵连接系数和采样值。$x_{jc}$ 是第 $j$ 个系数、第 $c$ 个通道，$f_{gc}$ 是第 $g$ 个网格存储槽的值。$A_{gj}$ 为合成矩阵元素，沿 $j$ 求和。$B_{jg}$ 为分析矩阵元素，沿 $g$ 求和得到重建系数 $x'_{jc}$。网格槽可合并采样点与函数副本。

[GridProjection API](../primitives/grid.md#equitorch.GridProjection)

## equitorch.core.irreps_product

输入直积的各因子维数为 $D_i$，完整乘积维数为 $D_\times=\prod_iD_i$。$C$ 将乘积正交基变换为完整耦合正交基，满足 $C^{\mathsf T}C=CC^{\mathsf T}=I$。选择置换对称子空间时，令 $Q$ 为其正交列基，$Q^{\mathsf T}Q=I$，对应正交投影为 $P=QQ^{\mathsf T}$。完整空间取 $P=I$。输入坐标、实际子空间和构造方法见[直积分解](../primitives/irreps_product.md#product)。

### IrrepsProduct

$$
 M=CP,\qquad y=Mx.
$$

把输入乘积坐标 $x$ 先投影到声明的置换对称子空间，再转成完整耦合坐标 $y$。$P$ 为投影，$C$ 为正交耦合基变换，保存矩阵 $M=CP$ 一次作用于分量轴。

[IrrepsProduct API](../primitives/irreps_product.md#equitorch.core.irreps_product.IrrepsProduct)

### IrrepsFactorize

$$
 x'=M^{\mathsf T}y.
$$

用 $M=CP$ 的转置将耦合坐标 $y$ 映射为乘积坐标 $x'$。

由 $C$ 的正交性以及 $P^{\mathsf T}=P^2=P$，两个方向的往返作用为

$$
 M^{\mathsf T}M=P,\qquad MM^{\mathsf T}=CPC^{\mathsf T}.
$$

用同一个矩阵的转置把耦合坐标 $y$ 提升回乘积坐标 $x'$。$M^{\mathsf T}M$ 描述从乘积坐标出发的往返，$MM^{\mathsf T}$ 描述从耦合坐标出发的往返。右侧的 $P$ 和 $CPC^{\mathsf T}$ 分别是在两个坐标系中的投影，完整空间下两者都是单位矩阵。

[IrrepsFactorize API](../primitives/irreps_product.md#equitorch.core.irreps_product.IrrepsFactorize)

## equitorch.core.linears

### PerIrrepLinear

$$
\begin{gathered}
y^{l,p}_{a m c}=s_{l,p}\sum_{b,c^\prime}W^{l,p}_{ac,bc^\prime}x^{l,p}_{bmc^\prime}+\mathbf1_{l=0,\ p\ne-1}\,b_{ac}
\end{gathered}
$$

逐 $(l,p)$ 块混合输入副本和通道。$l,p$ 为角阶和宇称，$m$ 为保持不变的表示分量，$(b,c')$ 与 $(a,c)$ 分别为输入和输出的副本、通道，$W$ 为这两对轴之间的矩阵。$s_{l,p}$ 为前向归一化尺度，关闭时为一。$b_{ac}$ 是偏置，指标函数 $\mathbf1_{l=0,\ p\ne-1}$ 只允许 SO(3) 标量或 O(3) 偶标量使用该偏置。

[PerIrrepLinear API](../primitives/linears.md#equitorch.PerIrrepLinear)

### PerIrrepsBilinear

$$
\begin{gathered}
y^{(l,p)}_{mo}=s_{l,p}\sum_{i,j}W^{(l,p)}_{oij}x^{(l,p)}_{mi}u_j+\mathbf1_{l=0,\ p\ne-1}b_o
\end{gathered}
$$

以不变属性 $u_j$ 调制同标签特征的线性映射。$m$ 是共享矩阵的表示分量，$i,o$ 分别为输入和输出的实际副本，$j$ 枚举 $A$ 个属性，$W_{oij}^{(l,p)}$ 是三轴权重。$s_{l,p}$ 在启用通道归一化时为 $\frac{1}{\sqrt{\mathrm{mul}_{\rm in}A}}$，其余情况为一。仅平凡输出加入偏置 $b_o$。

[PerIrrepsBilinear API](../primitives/linears.md#equitorch.PerIrrepsBilinear)

## equitorch.core.normalization

### EquivariantNorm

$$
\begin{gathered}
\widetilde x^{b}_{amc}=x^b_{amc}-\mu^b_{mc},\qquad
u_b=\operatorname{reduce}_b\!\big[(\widetilde x^b)^2\big],\\
y^b_{amc}=\gamma^b_{ac}\frac{\widetilde x^b_{amc}}{\sqrt{v_b+\epsilon}}
+\mathbf1_{b\ {\rm trivial}}\beta^b_{ac}
\end{gathered}
$$

$b$ 编号规范块，$(l_b,p_b)$ 是其表示标签。$a$ 为块内副本，$m=-l_b,\ldots,l_b$，$c$ 为通道。$\mu^b_{mc}$ 为可选中心化均值，RMS 模式取零。$u_b$ 是该块的二阶矩，实际用于第 $b$ 块的 $v_b$ 按 `aggregation` 使用本块、各块等权平均或按块宽加权平均。公式省略可保留的前导轴与统计通道轴。$\gamma,\beta$ 按块或按副本共享于全部 $m$，偏置只写平凡块，$\epsilon$ 为稳定常数。跨样本中心化时同一均值池共享群作用。

[EquivariantNorm API](../primitives/normalization.md#equitorch.EquivariantNorm)

## equitorch.core.normalized_activation

### NormalizedActivation

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}f(x),\qquad c=\sqrt{m_2}\ \text{或}\ \sqrt{\max(m_2-m_1^2,10^{-12})},\quad Z\sim\mathcal N(0,1)
\end{gathered}
$$

把基础标量激活 $f$ 除以固定尺度 $c$ 得到 $\varphi$，$x$ 是实际输入，$Z$ 是构造期统计所用的标准正态变量。$m_1,m_2$ 分别是 $f(Z)$ 的一阶矩和二阶矩，采样模式使用相应样本估计。方差模式只缩放，不减激活均值。也可直接指定固定 $c$。

[NormalizedActivation API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedActivation)

### NormalizedGeLU

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}x\Phi(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

用标准正态累积分布 $\Phi$ 调制输入 $x$，再除以固定尺度 $c$ 得到 $\varphi(x)$。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedGeLU API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedGeLU)

### NormalizedMish

$$
\begin{gathered}
\varphi(x)=\frac{x}{c}\tanh(\log(1+e^x)),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

先以 $\log(1+e^x)$ 计算 softplus，再取双曲正切并乘输入 $x$。以固定尺度 $c$ 相除得到 $\varphi(x)$，$e$ 是自然指数的底。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedMish API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedMish)

### NormalizedShiftedSoftplus

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\bigl(\log(1+e^x)-\log2\bigr),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

把 softplus 的零点值 $\log 2$ 从 $\log(1+e^x)$ 中减去，再除以固定尺度 $c$ 得到 $\varphi(x)$。$x$ 为输入，$e$ 是自然指数的底。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedShiftedSoftplus API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedShiftedSoftplus)

### NormalizedSiLU

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}x\sigma(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

将输入 $x$ 乘以其 sigmoid 值 $\sigma(x)=\frac{1}{1+e^{-x}}$，再用固定尺度 $c$ 缩放，得到 $\varphi(x)$。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedSiLU API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedSiLU)

### NormalizedSigmoid

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\sigma(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

计算输入 $x$ 的 sigmoid $\sigma(x)=\frac{1}{1+e^{-x}}$，再除以固定尺度 $c$ 得到 $\varphi(x)$。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedSigmoid API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedSigmoid)

### NormalizedSoftplus

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\log(1+e^x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

以 $\log(1+e^x)$ 对标量 $x$ 求 softplus，再除以固定尺度 $c$ 得到 $\varphi(x)$。$e$ 是自然指数的底。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedSoftplus API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedSoftplus)

### NormalizedTanh

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\tanh(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

将输入 $x$ 的双曲正切 $\tanh(x)$ 除以固定尺度 $c$ 得到 $\varphi(x)$。 $c$ 根据所选的二阶矩或方差模式，由标准正态变量 $Z$ 对应的预计算理论常数给出。

[NormalizedTanh API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedTanh)

## equitorch.core.others

### Separable

$$
\begin{gathered}
y=\operatorname{concat}\bigl(f_1(x_{I_1}),\ldots,f_K(x_{I_K})\bigr)
\end{gathered}
$$

把输入 $x$ 的各组交给对应子模块独立求值。$I_k$ 为第 $k$ 个分量区间，$x_{I_k}$ 为该区间的切片，$f_k$ 为相应子模块，$K$ 为组数。启用拼接时沿表示分量轴得到 $y$，关闭时返回各组的结果列表。

[Separable API](../primitives/others.md#equitorch.Separable)

### SplitIrreps

$$
\begin{gathered}
\operatorname{Split}(x)=(x_{I_1},\ldots,x_{I_K}),\qquad I_1\mathbin{\dot\cup}\cdots\mathbin{\dot\cup}I_K=\{1,\ldots,D\}
\end{gathered}
$$

按完整表示块切分系数 $x$。$D$ 是输入分量轴宽度，$K$ 是分组数，$I_k$ 是第 $k$ 组的分量索引。$\dot\cup$ 表示各组互不重叠且合起来覆盖整个轴，独立通道轴随切片保留。

[SplitIrreps API](../primitives/others.md#equitorch.SplitIrreps)

## equitorch.core.radials

### BridgingSwitch

$$
\begin{gathered}
s(r)=35t^4-84t^5+70t^6-20t^7,\qquad t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right)
\end{gathered}
$$

用平滑多项式把距离 $r$ 映射成由零到一的桥接系数 $s(r)$。$r_{\rm in}$、$r_{\rm out}$ 是内外半径，$t$ 是按半径区间归一化并限制在 $[0,1]$ 的坐标。

[BridgingSwitch API](../primitives/radials.md#equitorch.BridgingSwitch)

### C3Cutoff

$$
\begin{gathered}
f(r)=\mathbf1_{u<1}[1+a u^p+b u^{p+1}+c u^{p+2}+d u^{p+3}],\\
u=\operatorname{clip}(\frac{r}{r_c},0,1),\\a=-\frac{1}{6}(p+1)(p+2)(p+3),\qquad b=\frac{1}{2}p(p+2)(p+3),\\
c=-\frac{1}{2}p(p+1)(p+3),\qquad d=\frac{1}{6}p(p+1)(p+2)
\end{gathered}
$$

为距离 $r$ 生成在截止处平滑归零的系数 $f(r)$。$r_c$ 是截止半径，$u$ 是限制在 $[0,1]$ 的相对距离，$p$ 是构造指数。$a,b,c,d$ 是由 $p$ 决定的多项式系数，指标函数在 $u\ge1$ 时返回零。函数值及前三阶导数在外边界接到零。

[C3Cutoff API](../primitives/radials.md#equitorch.C3Cutoff)

### CosineCutoff

$$
\begin{gathered}
f(r)=\frac{1}{2}\left[1+\cos\!\left(\pi\min(\frac{r}{r_c},1)\right)\right]
\end{gathered}
$$

用半个余弦周期把非负距离 $r$ 映射为衰减系数 $f(r)$。$r_c$ 是截止距离，$\min(\frac{r}{r_c},1)$ 保证区间外保持零，$\pi$ 是圆周率。

[CosineCutoff API](../primitives/radials.md#equitorch.CosineCutoff)

### ExponentialBernsteinRadialBasis

$$
\begin{gathered}
B_n(r)=f_{\mathrm{cut}}(r){K\choose n}e^{-\alpha(K-n)r}(1-e^{-\alpha r})^n,\\ f_{\mathrm{cut}}(r)=\begin{cases}e^{-\frac{r^2}{r_c^2-r^2}},&r<r_c,\\0,&r\ge r_c.\end{cases}
\end{gathered}
$$

以 $1-e^{-\alpha r}$ 作为 Bernstein 坐标，并乘平滑截断 $f_{\rm cut}(r)$。$r$ 为距离，$r_c$ 为截断半径，$K=\text{num\_basis}-1$ 为多项式阶，$n=0,\ldots,K$ 枚举基函数输出 $B_n$，$\binom K n$ 为组合数。$\alpha$ 控制径向衰减，按配置固定为一或由 softplus 参数化。

[ExponentialBernsteinRadialBasis API](../primitives/radials.md#equitorch.ExponentialBernsteinRadialBasis)

### InnerClamp

$$
\begin{gathered}
\widetilde r=\begin{cases}r_{\rm in}+(r_{\rm out}-r_{\rm in})(20t^4-45t^5+36t^6-10t^7),&r<r_{\rm out},\\r,&r\ge r_{\rm out},\end{cases},\\
t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right)
\end{gathered}
$$

在短距离区间平滑修正输入 $r$，得到 $\widetilde r$。$r_{\rm in}$ 为下限，$r_{\rm out}$ 为恢复原距离的外边界，$t$ 是区间内的归一化坐标，超出区间时限制到零或一。

[InnerClamp API](../primitives/radials.md#equitorch.InnerClamp)

### PolynomialCutoff

$$
\begin{gathered}
f(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\qquad u=\frac{r}{r_c}
\end{gathered}
$$

在无量纲相对距离 $u=\frac{r}{r_c}$ 上求包络 $f$。$r$ 是实际距离，$r_c$ 是截断半径，$p$ 决定多项式最低非恒定幂次。启用 `truncate` 时 $r\ge r_c$ 直接置零，关闭时在实际 $u$ 上计算多项式。

[PolynomialCutoff API](../primitives/radials.md#equitorch.PolynomialCutoff)

### RadialBasis

$$
\begin{gathered}
\begin{aligned}u&=a r+b,& B_n^{\mathrm{Bessel}}&=A\frac{\sin(\omega_n u)}{u},\\ B_n^{\mathrm{Gaussian}}&=\exp[-\frac{(u-\mu_n)^2}{2\sigma_n^2}],&B_n^{\mathrm{Chebyshev}}&=T_{n+n_0}(u)\end{aligned}
\end{gathered}
$$

把距离 $r$ 仿射映射到坐标 $u=ar+b$，再按构造时的 `kind` 选择一族基函数。$n$ 是输出基函数序号，$A,\omega_n$ 是 Bessel 幅值和频率，$\mu_n,\sigma_n$ 是高斯中心与宽度，$T_j$ 是第 $j$ 阶 Chebyshev 多项式，$n_0$ 是起始阶。Bessel 的 $u=0$ 按 `zero_policy` 处理，高斯也可用固定指数系数取代 $-\frac{1}{2\sigma_n^2}$。

[RadialBasis API](../primitives/radials.md#equitorch.RadialBasis)

### XPLORCutoff

$$
\begin{gathered}
f(r)=\begin{cases}1,&r\le r_{\rm on},\\ \dfrac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3},&r_{\rm on}<r<r_c,\\0,&r\ge r_c.\end{cases}
\end{gathered}
$$

用分段函数让包络 $f$ 在距离 $r$ 上由一过渡到零。$r_{\rm on}$ 是过渡起点，$r_c$ 是截止半径。式中分段对应启用 `truncate` 的情形，关闭时直接求中段多项式。

[XPLORCutoff API](../primitives/radials.md#equitorch.XPLORCutoff)

## equitorch.core.rotation

### RepresentationAction

$$
\begin{gathered}
y^{(l,p)}_{a m c}=\sum_nD^l_{mn}(R)x^{(l,p)}_{a n c}
\end{gathered}
$$

把既定表示矩阵应用于特征。$x,y$ 是输入和输出，$(l,p)$ 标记角阶和宇称，$a,c$ 是副本与通道，$n,m$ 分别是输入和输出表示分量。$D^l_{mn}(R)$ 表示旋转 $R$ 对应的矩阵元素，求和只沿 $n$，副本、通道共享矩阵。O(3) 的非正旋转使用生成方已经纳入宇称的矩阵。

[RepresentationAction API](../primitives/rotation.md#equitorch.RepresentationAction)

### RepresentationMatrix

$$
\begin{gathered}
Y^l_m(R\widehat{\mathbf r})=\sum_{m^\prime}D^l_{mm^\prime}(R)Y^l_{m^\prime}(\widehat{\mathbf r}),\qquad D^l(R_1R_2)=D^l(R_1)D^l(R_2)
\end{gathered}
$$

由笛卡尔旋转生成各阶实表示矩阵。$\widehat{\mathbf r}$ 是方向，$Y^l_m$ 是第 $l$ 阶实球谐的第 $m$ 个分量，$m'$ 枚举旋转前分量。$D^l(R)$ 将它们线性组合成旋转后分量，$R_1,R_2$ 为相继作用的正旋转。O(3) 的非正旋转另按宇称处理。

[RepresentationMatrix API](../primitives/rotation.md#equitorch.RepresentationMatrix)

### RotationBlockPlan

$$
\begin{gathered}
D=\bigoplus_{(l,p)}D^l(R),\qquad F=P_MD,\qquad G=D^{\mathsf T}P_M^{\mathsf T}S_M
\end{gathered}
$$

从每个 $(l,p)$ 共享的完整矩阵 $D$ 取出保留频率行，得到正向矩阵 $F$；转置完整块并保留相应列得到逆向提升 $G$。$P_M$ 表示保留 $|m|\le M$ 的行选择，$S_M$ 为可选逆向尺度。$\bigoplus$ 表示按表示块拼成块对角矩阵。每个表示块只计一次，副本和通道由应用方广播。

[RotationBlockPlan API](../nn/edge_frames.md#equitorch.core.RotationBlockPlan)

## equitorch.core.scatter

### ScatterSoftmax

$$
 q_e=D_ew_e\exp(\widetilde z_e-m_{t(e)}),\qquad
 h_i=\sum_{f:t(f)=i}q_f+b_i\exp(-m_i),\qquad
 a_e=\frac{q_e}{\rho(h_{t(e)})}.
$$

对每个接收组进行带权 softmax。$e,f$ 为输入项，$i$ 为组，$t(e)$ 给出归属。$\widetilde z_e$ 是可选软截断后的 logit，$m_i$ 是该组有效分量的最大 logit，$w_e$ 为输入权重，$D_e$ 为指数随机失活乘数，$q_e$ 为平移后的指数项。$h_i$ 是归约后的分母，$b_i$ 为原始指数坐标的分母偏置，$\rho$ 根据配置为分母加 $\epsilon$、设置下限或保持原值，$a_e$ 为输出权重。独立通道指标省略。

[ScatterSoftmax API](../primitives/scatter.md#equitorch.ScatterSoftmax)

### ScatterSum

$$
 y_i=\frac{1}{d_i^\alpha}\left(\sum_{e:t(e)=i}w_ex_e\right),\qquad
 d_i=\max(d_{\min},\sum_{e:t(e)=i}\eta_e).
$$

将输入项 $x_e$ 加权汇总到第 $i$ 组得到 $y_i$。$t(e)$ 给出每项归属，$w_e$ 为其权重，省略时取一。$d_i$ 是以 $d_{\min}$ 为下限的组度数，$\eta_e=1$ 表示计数，$\eta_e=w_e$ 表示加权计数。指数 $\alpha$ 在无归一化、平均、平方根归一化时分别为 $0,1,\frac{1}{2}$。零分母组输出零。

[ScatterSum API](../primitives/scatter.md#equitorch.ScatterSum)

## equitorch.core.o2.fourier

### FourierBasis

$$
\begin{gathered}
\Phi(\phi)=[1,\sqrt2\cos\phi,\sqrt2\sin\phi,\ldots,\sqrt2\cos(M\phi),\sqrt2\sin(M\phi)]
\end{gathered}
$$

把绕轴角 $\phi$ 映射为实 Fourier 特征向量 $\Phi(\phi)$。$M$ 是最大频率，正频率按 $1,\ldots,M$ 依次排列，每阶先余弦后正弦，$\sqrt2$ 使正频分量在均匀圆周下的二阶矩为一。关闭 `with_one` 时省去首项。

[FourierBasis API](../primitives/grid.md#equitorch.FourierBasis)

### ZRotation

$$
\begin{gathered}
Z(\phi)=1\oplus\bigoplus_{m=1}^M\begin{pmatrix}\cos(m\phi)&-\sin(m\phi)\\\sin(m\phi)&\cos(m\phi)\end{pmatrix}
\end{gathered}
$$

生成绕轴角 $\phi$ 的 SO(2) 作用。$m$ 是正频率，$M$ 是频率上限，每块以角度 $m\phi$ 作用在余弦、正弦对上。$\oplus$ 表示将零频单位块与各频率块作直和，实现按块打包，关闭 `with_one` 时省去零频单位块。

[ZRotation API](../primitives/grid.md#equitorch.ZRotation)

### RepresentationMatrixO2 / RepresentationActionO2

$$
\begin{gathered}
Q = R(\phi)\begin{pmatrix}1&0\\0&s\end{pmatrix},\quad s=\det Q\in\{+1,-1\},\quad \phi=\operatorname{atan2}(Q_{10},Q_{00}),\\[4pt]
\rho_{0e}(Q)=1,\quad \rho_{0o}(Q)=s,\quad
\rho_m(Q)=\begin{pmatrix}\cos(m\phi)&-s\sin(m\phi)\\\sin(m\phi)&s\cos(m\phi)\end{pmatrix}\ (m>0).
\end{gathered}
$$

将任意二维正交矩阵 $Q\in O(2)$（或旋转矩阵 $Q\in SO(2)$）分解为反射符号 $s$ 与旋转角 $\phi$，按 `cos/sin` 顺序构造 `IrrepsO2` 的分块对角表示矩阵并直接作用到特征张量；$SO(2)$ 表示拒绝 $\det Q < 0$。

[RepresentationMatrixO2 API](../primitives/o2_alignment.md#equitorch.RepresentationMatrixO2)

## equitorch.core.o2.gate

### GateO2（别名 SO2RealGate）

$$
\begin{gathered}
y_{a\alpha c}=\phi(g_{ac})x_{a\alpha c}\quad\text{(real)},\qquad \widetilde y_{ac}=\phi_{\mathbb C}(g_{ac})\widetilde x_{ac}\quad\text{(complex)}
\end{gathered}
$$

用标量门缩放（或仅在 $SO(2)$ 下复数混合）表示分量。$O(2)$ 模式下**强制 `mode="real"`**（禁用 `complex`），并对 `0e`、`0o` 与 $m>0$ 一律采用统一的实标量门控乘法规则，由上层保证门标量 $g_{ac}$ 为 $0^+$ 真标量。

[GateO2 API](../primitives/o2_ops.md#equitorch.GateO2)

## equitorch.core.o2.linear

### LinearO2（别名 SO2Linear）

$$
\begin{gathered}
\begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\quad y^{(0e)}=A_{0e}x^{(0e)}+b_{0e},\quad y^{(0o)}=A_{0o}x^{(0o)}
\end{gathered}
$$

逐表示块做等变线性映射。$SO(2)$ 模式默认允许 $B_m\ne 0$（`mixing="complex"`）；$O(2)$ 模式下**强制 `mixing="real"`**（即 $B_m=0$），`0e` 与 `0o` 各自独立映射且 **`0o` 禁止偏置**。

[LinearO2 API](../primitives/o2_ops.md#equitorch.LinearO2)

## equitorch.core.o2.norm

### NormO2（别名 SO2RealNorm）

$$
\begin{gathered}
y^{(m)}_{a\rho c}
=\gamma^{(m)}_{ac}\frac{x^{(m)}_{a\rho c}-\mu^{(m)}_{\rho c}}{\sqrt{v_m+\epsilon}}
+\mathbf1_{\text{trivial}}\beta^{(m)}_{ac}
\end{gathered}
$$

对 `IrrepsO2` 各块使用统一的范数归一化规则。$\rho$ 枚举零频标量或正频 `cos/sin` 分量，RMS 模式取 $\mu=0$；在 $O(2)$ 模式下，含 `0o` 时禁止 `center=True`，可选偏置 $\beta$ 仅允许作用于平凡表示 `0e`（`0o` 与 $m>0$ 禁用）。

[NormO2 API](../primitives/o2_ops.md#equitorch.NormO2)

## equitorch.core.o2.tensor_product

### FullTensorProductO2（别名 SO2FullTensorProduct）

$$
\begin{gathered}
z^{(m_3,b)}_{(i,j)\rho c}=s_b\sum_{\alpha,\beta}C^{m_3,b}_{\rho\alpha\beta}x^{(m_1)}_{i\alpha c}y^{(m_2)}_{j\beta c}
\end{gathered}
$$

为每个输入副本对和允许的耦合分支保留独立输出。在 $O(2)$ 模式下按宇称守恒建分支：`dot` $\to 0e$、`cross` $\to 0o$、`0o ⊗ 0o -> 0e`、`0e ⊗ 0o -> 0o`，且 `0o ⊗ m -> m` 采用左乘 $J$ 的 `pseudoproduct` 分支。

[FullTensorProductO2 API](../primitives/o2_ops.md#equitorch.core.FullTensorProductO2)

### TensorProductO2（别名 SO2TensorProduct）

$$
\begin{gathered}
z_{k\rho c}
=\sum_{\pi=(i,j,k',b)\in\mathcal P:\,k'=k}w_{\pi c}\,s_\pi
\sum_{\alpha,\beta}C^{\pi}_{\rho\alpha\beta}x_{i\alpha c}y_{j\beta c}
\end{gathered}
$$

固定输出副本 $k$，按宇称与频率选择律累加带权路径 $\pi=(i,j,k',b)$，在 $O(2)$ 下同样覆盖 `dot`（$0e$）、`cross`（$0o$）、`sum`/`difference` 与 `pseudoproduct`（$J$ 扭转）分支。

[TensorProductO2 API](../primitives/o2_ops.md#equitorch.core.TensorProductO2)

## equitorch.core.o2_o3

### FromEuc

$$
\begin{gathered}
(u_{-1},u_0,u_{+1})=(v_y,v_z,v_x)
\end{gathered}
$$

把笛卡尔向量 $v$ 的 $x,y,z$ 三个坐标重新排列为实 $l=1$ 表示系数 $u$。

[FromEuc API](../primitives/rotation.md#equitorch.FromEuc)

### O2AlignedToO3（别名 SO2AlignedToSO3）

$$
\begin{gathered}
x_{\mathrm{global}}=A_{\rm supplied}P_M^{\mathsf T}T_{s_0}^{-1}x_{\mathrm{local}}
\end{gathered}
$$

对局部标准 $O(2)$ 特征先执行逆标准基化 $T_{s_0}^{-1}$（对 $s_0=p(-1)^l=-1$ 的正频块应用 $J^{-1}(y_c,y_s)=(y_s,-y_c)$），零嵌入后由 $A_{\rm supplied}$ 逆旋转回全局 $O(3)$（$SO(2)$ 模式下 $T_{s_0}=I$）。

[O2AlignedToO3 API](../primitives/o2_alignment.md#equitorch.O2AlignedToO3)

### O2ToO3（别名 SO2ToSO3）

$$
\begin{gathered}
x^{(l,p)}_{0,a}=y^{(0^{s_0})}_{l,a},\qquad
\begin{pmatrix}x^{(l,p)}_{+m,a}\\x^{(l,p)}_{-m,a}\end{pmatrix}
=\begin{cases}
\begin{pmatrix}y^{(m)}_{\cos,l,a}\\y^{(m)}_{\sin,l,a}\end{pmatrix},&s_0=+1,\\[6pt]
\begin{pmatrix}y^{(m)}_{\sin,l,a}\\-y^{(m)}_{\cos,l,a}\end{pmatrix},&s_0=-1\ (\text{仅 }O(2))
\end{cases}
\end{gathered}
$$

把局部 `IrrepsO2` 系数 $y$ 还原并零填充到角阶主序 $x$，其中 $s_0 = p(-1)^l$（$SO(2)$ 模式按 $s_0=+1$ 纯重排）。

[O2ToO3 API](../primitives/o2_alignment.md#equitorch.O2ToO3)

### O3ToO2（别名 SO3ToSO2）

$$
\begin{gathered}
y^{(0^{s_0})}_{l,a}=x^{(l,p)}_{0,a},\qquad
\begin{pmatrix}y^{(m)}_{\cos,l,a}\\y^{(m)}_{\sin,l,a}\end{pmatrix}
=\begin{cases}
\begin{pmatrix}x^{(l,p)}_{+m,a}\\x^{(l,p)}_{-m,a}\end{pmatrix},&s_0=+1,\\[6pt]
\begin{pmatrix}-x^{(l,p)}_{-m,a}\\x^{(l,p)}_{+m,a}\end{pmatrix},&s_0=-1\ (\text{仅 }O(2))
\end{cases}
\end{gathered}
$$

将给定轴下的 $O(3)/SO(3)$ 系数 $x$ 按频率重排；在 $O(2)$ 模式下，$m=0$ 按 $s_0=p(-1)^l$ 拆分为 `0e`/`0o`，正频 $s_0=-1$ 块经 $J$-twist 进入统一标准 $O(2)$ 表示池。

[O3ToO2 API](../primitives/o2_alignment.md#equitorch.O3ToO2)

### O3ToO2Aligned（别名 SO3ToSO2Aligned）

$$
\begin{gathered}
x_{\mathrm{local}}=T_{s_0}\,P_M\!\left[\bigoplus_l D^l(R)\right]x_{\mathrm{global}}
\end{gathered}
$$

先用 $\det R=+1$ 的 $SO(3)$ 对齐矩阵 $D^l(R)$ 将全局 $O(3)/SO(3)$ 特征旋到局部 $z$ 轴，再经频率选择与标准基化 $T_{s_0}$（$O(2)$ 模式下对 $s_0=-1$ 块做索引交换与符号翻转）输出标准局部特征。

[O3ToO2Aligned API](../primitives/o2_alignment.md#equitorch.O3ToO2Aligned)

### ToEuc

$$
\begin{gathered}
(v_x,v_y,v_z)=(u_{+1},u_{-1},u_0)
\end{gathered}
$$

把实 $l=1$ 表示系数 $u$ 恢复为笛卡尔坐标 $v_x,v_y,v_z$。下标 $+1,-1,0$ 是相应系数槽，运算是 `FromEuc` 的逆置换。

[ToEuc API](../primitives/rotation.md#equitorch.ToEuc)

## equitorch.core.so3_grid

### SO3GridProjection

$$
\begin{gathered}
f_{gac}=\sum_{l,m,k}D^l_{km}(R_g)x^l_{makc},\qquad x^{l,a,\prime}_{mkc}=(2l+1)\sum_gw_gD^l_{km}(R_g)f_{gac}
\end{gathered}
$$

通过 Wigner 基对 SO(3) 网格做合成和分析。$x$ 与 $x'$ 为输入及重建系数，$f$ 为采样值。$l$ 是角阶，$m,k$ 是 Wigner 矩阵的两个磁指标，$a$ 为函数副本，$c$ 为通道。$R_g$ 是第 $g$ 个采样的全局至局部旋转，$w_g$ 是归一化 Haar 求积权重，$2l+1$ 为表示维数。公式对应 `basis="equitorch"`，SeZM 的固定基变换吸收入矩阵，布局定义无效系数槽。

[SO3GridProjection API](../primitives/grid.md#equitorch.SO3GridProjection)

## equitorch.core.spherical_grid

### FromSphericalGrid

$$
\begin{gathered}
x^{l,a}_{mc}=\sum_gB_{lm,a,g}f_{gac}
\end{gathered}
$$

对各函数副本的采样值作分析，恢复球谐系数。$f_{gac}$ 是网格点 $g$、函数副本 $a$、通道 $c$ 上的值。$B_{lm,a,g}$ 是实际分析矩阵元素，沿 $g$ 求和得到第 $l$ 阶第 $m$ 分量 $x^{l,a}_{mc}$。

[FromSphericalGrid API](../primitives/grid.md#equitorch.FromSphericalGrid)

### ToSphericalGrid

$$
\begin{gathered}
f_{gac}=\sum_{l,m}A_{g,lm,a}x^{l,a}_{mc},\qquad A_{g,lm,a}=s_{la}Y^l_m(\widehat{\mathbf r}_g)
\end{gathered}
$$

用实球谐合成网格值 $f_{gac}$。$x^{l,a}_{mc}$ 是角阶 $l$、分量 $m$、副本 $a$、通道 $c$ 的系数，$\widehat{\mathbf r}_g$ 为第 $g$ 个采样方向，$Y^l_m$ 为实球谐，$s_{la}$ 是对应归一化尺度。$A$ 为合成矩阵，求和沿 $l,m$，输出按 $(g,a)$ 展平。缺失的阶与副本组合视为零。

[ToSphericalGrid API](../primitives/grid.md#equitorch.ToSphericalGrid)

## equitorch.core.spherical_harmonics

### SphericalHarmonics

$$
\begin{gathered}
\mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}),\qquad Y^0=1,\quad\mathbf Y^1=\sqrt3\,\frac{(y,z,x)}{\|\mathbf r\|}
\end{gathered}
$$

由方向生成携带第 $l$ 阶表示的实向量 $\mathbf Y^l$。$\mathbf r=(x,y,z)$ 是笛卡尔输入，$\widehat{\mathbf r}$ 为其单位方向，$R$ 为旋转，$D^l(R)$ 是作用于该阶球谐分量的矩阵。低阶等式采用 component 归一化和规范 $y,z,x$ 顺序。关闭输入归一化时，`polynomial` 求值给出乘以 $\|\mathbf r\|^l$ 的齐次球谐，`legendre` 求值按其角度延拓定义。

[SphericalHarmonics API](../primitives/spherical_harmonics.md#equitorch.SphericalHarmonics)

## equitorch.core.symmetric_contraction

### SymmetricContraction

$$
\begin{gathered}
y_{k m c}=\sum_{\nu,\alpha}w_{k\nu\alpha c}\!\sum_{a_1\cdots a_\nu}U^{k m,\nu\alpha}_{a_1\cdots a_\nu}\prod_{q=1}^{\nu}x_{a_q c}
\end{gathered}
$$

用固定耦合基把同一输入的各次幂映射到输出。$k,m,c$ 分别是输出副本、表示分量、独立通道，$\nu$ 是次数，$\alpha$ 枚举该次数的耦合基，$w$ 为路径权重，$U$ 为固定耦合张量。$a_q$ 枚举第 $q$ 个因子的输入分量。沿全部 $a_q$ 缩并，并将各次数和基路径相加；启用 $\nu=0$ 时空乘积为一。

[SymmetricContraction API](../primitives/irreps_product.md#equitorch.core.symmetric_contraction.SymmetricContraction)

## equitorch.core.tensor_dot

### TensorDot

$$
\begin{gathered}
z_{ac}=\sum_{m=-l_a}^{l_a}x_{amc}y_{amc}
\end{gathered}
$$

在每个对应副本和通道内计算两个输入 $x,y$ 的内积。$a$ 是两输入共有的全局副本号，标签 $(l_a,p_a)$ 由它确定。$c$ 为通道，$m$ 只遍历该副本的分量，$z_{ac}$ 为输出不变量。两输入须使用相同表示和坐标，并受共同群作用。

[TensorDot API](../primitives/tensor_product.md#equitorch.core.TensorDot)

### TensorNorm

$$
\begin{gathered}
z_{ac}=\frac{1}{\sqrt{2l_a+1}}\sum_{m=-l_a}^{l_a}x_{amc}^2
\end{gathered}
$$

在每个副本和通道内计算归一化平方和。$x$ 为输入，$a$ 是标签 $(l_a,p_a)$ 对应的全局副本号，$c$ 为通道，$m$ 枚举第 $l_a$ 阶的 $2l_a+1$ 个分量。$\sqrt{2l_a+1}$ 是分母尺度，$z$ 是平方缩并结果，不再开方。

[TensorNorm API](../primitives/tensor_product.md#equitorch.core.TensorNorm)

## equitorch.core.tensor_product

### FullTensorProduct

$$
\begin{gathered}
z^{l_3,p_3,\alpha}_{m_3,(a,b),c}=s_\alpha\sum_{m_1,m_2}\mathrm{CG}^{l_3m_3}_{l_1m_1,l_2m_2}\,x^{l_1p_1}_{a m_1 c}y^{l_2p_2}_{b m_2 c}
\end{gathered}
$$

对每对输入副本独立保留每条耦合路径的输出。$x,y,z$ 分别是输入和输出，$l_i,p_i,m_i$ 是三端的角阶、宇称和表示分量，$a,b$ 是两输入的副本，$\alpha$ 是允许路径，$c$ 是独立通道。$\mathrm{CG}$ 是固定耦合系数，$s_\alpha$ 为路径尺度。此式以逐通道连接为例，`u1u` 使用第二输入的单通道，`uu1` 按所选归一化归约共同通道。

[FullTensorProduct API](../primitives/tensor_product.md#equitorch.core.FullTensorProduct)

### TensorProduct

$$
\begin{gathered}
z_{k m_3 c}=
\sum_{\alpha=(i,j,k')\in\mathcal P:\,k'=k}w_{\alpha c}s_\alpha\\
{}\cdot
\sum_{\substack{|m_1|\le l_1(i)\\ |m_2|\le l_2(j)}}
\mathrm{CG}^{\,l_3(k)m_3}_{l_1(i)m_1,\,l_2(j)m_2}\,x_{i m_1 c}y_{j m_2 c}
\end{gathered}
$$

固定输出副本 $k$，只累加终点 $k'=k$ 的路径 $\alpha=(i,j,k')$。$i,j,k'$ 是各自存储中的全局副本号，分别给出三端标签 $(l_1(i),p_1(i))$、$(l_2(j),p_2(j))$、$(l_3(k'),p_3(k'))$。$\mathcal P$ 只包含满足三角条件及 O(3) 宇称乘积规则的配置路径。$w_{\alpha c}$ 和 $s_\alpha$ 为路径权重和尺度。$\mathrm{CG}$ 对输入各自合法的 $m_1,m_2$ 耦合，$m_3$ 位于输出角阶 $l_3(k)$ 内。式中 $c$ 是 `uuu` 的共同通道，`u1u` 使用第二输入的单通道，`uu1` 再对共同通道归约。

[TensorProduct API](../primitives/tensor_product.md#equitorch.core.TensorProduct)

## equitorch.core.wigner_d

### WignerD

$$
\begin{gathered}
\rho_l(R(q))=D^l(q),\qquad D^l(q_1q_2)=D^l(q_1)D^l(q_2)
\end{gathered}
$$

从四元数 $q$ 生成第 $l$ 阶实旋转表示矩阵 $D^l(q)$。当求值使用单位四元数时，$R(q)$ 是对应的三维旋转，$\rho_l$ 是其第 $l$ 阶表示。$q_1q_2$ 是四元数乘法，等式给出先作用 $q_2$ 再作用 $q_1$ 的矩阵关系。近零或非单位输入的数值延拓按归一化策略定义。

[WignerD API](../primitives/rotation.md#equitorch.core.wigner_d.WignerD)
