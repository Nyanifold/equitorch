# Core Primitives

<details open markdown="1">
<summary>In-Page Index</summary>

[TOC]

</details>

See [Mathematical Definitions Overview](index.md) for notation and shared conventions. Each entry explains the role of the formula, defines its local symbols, and links to the corresponding API. Leading sample axes are usually omitted in the formulas.

## equitorch.core._execution

### configure_execution

$$
\begin{gathered}
f_{\rm execution}(x;\theta)=f_{\rm declared}(x;\theta)
\end{gathered}
$$

Selects an execution backend for the same mathematical operator. $x$ is the input, $\theta$ denotes learnable parameters (separated by a semicolon), $f_{\rm declared}$ is the map declared by the construction plan, and $f_{\rm execution}$ is the map implemented by the chosen backend. Equality indicates identical mathematical action, while floating-point rounding may vary with the execution strategy.

[configure_execution API](../nn/regularization.md#equitorch.core.configure_execution)

## equitorch.core.activations

### Gate

$$
\begin{gathered}
y_{a m c}=x_{a m c}\,\phi(g_{q(a),c})
\end{gathered}
$$

Scales each canonical copy by an invariant scalar gate. $x,y$ are the input and output, $a$ is the global irrep copy index determining its label $(l_a,p_a)$, $m=-l_a,\ldots,l_a$ enumerates only the components of that copy, and $c$ indexes independent channels. $q(a)$ denotes the gate group read by copy $a$, $g_{q(a),c}$ is the gate value, and $\phi$ is an optional gate activation. All $m$ components share the same gate; SO(3) uses trivial scalars and O(3) uses even scalars.

[Gate API](../primitives/activations.md#equitorch.Gate)

### PairProduct

$$
\begin{gathered}
y=x_A\odot x_B
\end{gathered}
$$

Splits the input evenly along the last axis into same-shaped $x_A,x_B$ and computes output $y$. $\odot$ denotes elementwise multiplication, and leading axes are preserved unchanged.

[PairProduct API](../primitives/activations.md#equitorch.PairProduct)

### ScalarActivation

$$
\begin{gathered}
y=s\,\phi(x)
\end{gathered}
$$

Applies activation $\phi$ elementwise to scalar $x$ and multiplies by a fixed scale $s$ to produce the same-shaped output $y$.

[ScalarActivation API](../primitives/activations.md#equitorch.ScalarActivation)

### SwiGLU

$$
\begin{gathered}
y=s\,\operatorname{SiLU}(x_A)\odot x_B,\qquad\operatorname{SiLU}(u)=u\sigma(u)
\end{gathered}
$$

Splits the input evenly along the last axis into same-shaped $x_A,x_B$, computes activations from the first half, and multiplies elementwise with the second half to obtain $y$. $s$ is a fixed scale, $u$ is the scalar argument of SiLU, and $\sigma(u)=\frac{1}{1+e^{-u}}$ is the sigmoid function.

[SwiGLU API](../primitives/activations.md#equitorch.SwiGLU)

## equitorch.core.aligned_convolution

### AlignedSO3Convolution

$$
\begin{gathered}
y=D_{\mathrm{out}}(R)^{-1}\,\mathcal K_{\mathrm{SO}(2)}\!\left(D_{\mathrm{in}}(R)x;w\right),\quad R\widehat{\mathbf r}=\widehat{\mathbf z}
\end{gathered}
$$

First rotates input coefficients $x$ into the edge frame, applies the local linear kernel, and then rotates output $y$ back to the global frame. $\widehat{\mathbf r}$ is the unit edge direction, $\widehat{\mathbf z}$ is the local positive Z axis, and $R$ is the corresponding rotation. $D_{\rm in}$ and $D_{\rm out}$ are the input and output representation matrices, and $\mathcal K_{\mathrm{SO}(2)}$ is the same-frequency kernel determined by weights $w$ and SO(3) `u1u` paths. Spherical harmonics on the local axis keep only the zero magnetic-component term.

[AlignedSO3Convolution API](../primitives/aligned_convolution.md#equitorch.AlignedSO3Convolution)

## equitorch.core.grid

### GridProjection

$$
\begin{gathered}
f_{g c}=\sum_j A_{gj}x_{jc},\qquad x_{jc}^{\prime}=\sum_g B_{jg}f_{gc}
\end{gathered}
$$

Connects coefficients and grid samples via fixed matrices. $x_{jc}$ is the $j$-th coefficient and $c$-th channel, and $f_{gc}$ is the value at the $g$-th grid slot. $A_{gj}$ is the synthesis matrix element summed over $j$, and $B_{jg}$ is the analysis matrix element summed over $g$ to obtain reconstructed coefficients $x'_{jc}$. Grid slots may combine sample points and function copies.

[GridProjection API](../primitives/grid.md#equitorch.GridProjection)

## equitorch.core.irreps_product

Each factor in the input direct product has dimension $D_i$, and the full product dimension is $D_\times=\prod_iD_i$. $C$ transforms the product orthonormal basis to the full coupled orthonormal basis, satisfying $C^{\mathsf T}C=CC^{\mathsf T}=I$. When selecting a permutation-symmetric subspace, let $Q$ be its orthonormal column basis with $Q^{\mathsf T}Q=I$, and the corresponding orthogonal projection is $P=QQ^{\mathsf T}$; the full space sets $P=I$. See [Direct Product Decomposition](../primitives/irreps_product.md#product) for input coordinates, actual subspaces, and construction methods.

### IrrepsProduct

$$
 M=CP,\qquad y=Mx.
$$

Projects the input product coordinates $x$ onto the declared permutation-symmetric subspace and transforms them into full coupled coordinates $y$. $P$ is the projection, $C$ is the orthogonal coupling basis transform, and the stored matrix $M=CP$ acts once on the component axis.

[IrrepsProduct API](../primitives/irreps_product.md#equitorch.core.irreps_product.IrrepsProduct)

### IrrepsFactorize

$$
 x'=M^{\mathsf T}y.
$$

Maps coupled coordinates $y$ back to product coordinates $x'$ using the transpose of $M=CP$.

By orthogonality of $C$ and $P^{\mathsf T}=P^2=P$, round-trip actions in the two directions are

$$
 M^{\mathsf T}M=P,\qquad MM^{\mathsf T}=CPC^{\mathsf T}.
$$

Lifts coupled coordinates $y$ back to product coordinates $x'$ using the transpose of the same matrix. $M^{\mathsf T}M$ describes a round trip starting from product coordinates, while $MM^{\mathsf T}$ describes a round trip starting from coupled coordinates. The right-hand sides $P$ and $CPC^{\mathsf T}$ are the projections in the respective coordinate systems, and both reduce to the identity matrix in the full space.

[IrrepsFactorize API](../primitives/irreps_product.md#equitorch.core.irreps_product.IrrepsFactorize)

## equitorch.core.linears

### PerIrrepLinear

$$
\begin{gathered}
y^{l,p}_{a m c}=s_{l,p}\sum_{b,c^\prime}W^{l,p}_{ac,bc^\prime}x^{l,p}_{bmc^\prime}+\mathbf1_{l=0,\ p\ne-1}\,b_{ac}
\end{gathered}
$$

Mixes input canonical copies and independent channels independently per $(l,p)$ block. $l,p$ are angular degree and parity, $m$ is the untouched representation component, $(b,c')$ and $(a,c)$ are the input and output copies and channels respectively, and $W$ is the matrix between these two axis pairs. $s_{l,p}$ is the forward normalization scale (one when disabled). $b_{ac}$ is the bias, and the indicator $\mathbf1_{l=0,\ p\ne-1}$ restricts the bias to SO(3) scalars or O(3) even scalars.

[PerIrrepLinear API](../primitives/linears.md#equitorch.PerIrrepLinear)

### PerIrrepsBilinear

$$
\begin{gathered}
y^{(l,p)}_{mo}=s_{l,p}\sum_{i,j}W^{(l,p)}_{oij}x^{(l,p)}_{mi}u_j+\mathbf1_{l=0,\ p\ne-1}b_o
\end{gathered}
$$

Modulates a linear map of same-label features with invariant attributes $u_j$. $m$ is the representation component sharing the matrix, $i,o$ are the actual input and output copies, $j$ enumerates the $A$ attributes, and $W_{oij}^{(l,p)}$ is the three-axis weight. $s_{l,p}$ equals $\frac{1}{\sqrt{\mathrm{mul}_{\rm in}A}}$ when channel normalization is enabled and one otherwise. The bias $b_o$ is added only to trivial outputs.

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

$b$ indexes canonical blocks with irrep label $(l_b,p_b)$, $a$ indexes intra-block copies, $m=-l_b,\ldots,l_b$, and $c$ indexes channels. $\mu^b_{mc}$ is the optional centering mean (zero in RMS mode). $u_b$ is the second moment of block $b$, and the variance $v_b$ actually used for block $b$ follows `aggregation` using the block itself, an unweighted mean across blocks, or a width-weighted mean across blocks. Preserved leading axes and statistical channel axes are omitted in the formula. $\gamma,\beta$ are shared across all $m$ per block or per copy, biases apply only to trivial blocks, and $\epsilon$ is a stabilizing constant. Under cross-sample centering, the same mean pool shares the group action.

[EquivariantNorm API](../primitives/normalization.md#equitorch.EquivariantNorm)

## equitorch.core.normalized_activation

### NormalizedActivation

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}f(x),\qquad c=\sqrt{m_2}\ \text{or}\ \sqrt{\max(m_2-m_1^2,10^{-12})},\quad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Divides a base scalar activation $f$ by a fixed scale $c$ to obtain $\varphi$, where $x$ is the actual input and $Z$ is the standard normal variable used for construction-time statistics. $m_1,m_2$ are the first and second moments of $f(Z)$ respectively, and sampling mode uses the corresponding sample estimates. Variance mode only scales without subtracting the activation mean; a fixed $c$ can also be specified directly.

[NormalizedActivation API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedActivation)

### NormalizedGeLU

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}x\Phi(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Modulates input $x$ by the standard normal CDF $\Phi$ and divides by fixed scale $c$ to obtain $\varphi(x)$. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to the standard normal variable $Z$.

[NormalizedGeLU API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedGeLU)

### NormalizedMish

$$
\begin{gathered}
\varphi(x)=\frac{x}{c}\tanh(\log(1+e^x)),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

First computes softplus via $\log(1+e^x)$, applies hyperbolic tangent, multiplies by input $x$, and divides by fixed scale $c$ to obtain $\varphi(x)$, where $e$ is the base of the natural exponential. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to $Z$.

[NormalizedMish API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedMish)

### NormalizedShiftedSoftplus

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\bigl(\log(1+e^x)-\log2\bigr),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Subtracts the zero-point value $\log 2$ of softplus from $\log(1+e^x)$ and divides by fixed scale $c$ to obtain $\varphi(x)$, where $x$ is the input and $e$ is the base of the natural exponential. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to $Z$.

[NormalizedShiftedSoftplus API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedShiftedSoftplus)

### NormalizedSiLU

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}x\sigma(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Multiplies input $x$ by its sigmoid $\sigma(x)=\frac{1}{1+e^{-x}}$ and scales by fixed constant $c$ to obtain $\varphi(x)$. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to $Z$.

[NormalizedSiLU API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedSiLU)

### NormalizedSigmoid

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\sigma(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Computes the sigmoid $\sigma(x)=\frac{1}{1+e^{-x}}$ of input $x$ and divides by fixed scale $c$ to obtain $\varphi(x)$. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to $Z$.

[NormalizedSigmoid API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedSigmoid)

### NormalizedSoftplus

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\log(1+e^x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Computes softplus $\log(1+e^x)$ on scalar $x$ and divides by fixed scale $c$ to obtain $\varphi(x)$, where $e$ is the base of the natural exponential. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to $Z$.

[NormalizedSoftplus API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedSoftplus)

### NormalizedTanh

$$
\begin{gathered}
\varphi(x)=\frac{1}{c}\tanh(x),\qquad Z\sim\mathcal N(0,1)
\end{gathered}
$$

Divides the hyperbolic tangent $\tanh(x)$ of input $x$ by fixed scale $c$ to obtain $\varphi(x)$. Depending on the selected second-moment or variance mode, $c$ is given by the precomputed theoretical constant corresponding to $Z$.

[NormalizedTanh API](../nn/scalar_networks.md#equitorch.core.normalized_activation.NormalizedTanh)

## equitorch.core.others

### Separable

$$
\begin{gathered}
y=\operatorname{concat}\bigl(f_1(x_{I_1}),\ldots,f_K(x_{I_K})\bigr)
\end{gathered}
$$

Dispatches each group of input $x$ independently to its corresponding submodule. $I_k$ is the $k$-th component interval, $x_{I_k}$ is the slice on that interval, $f_k$ is the corresponding submodule, and $K$ is the number of groups. When concatenation is enabled, outputs are joined along the representation component axis to give $y$; when disabled, a list of group outputs is returned.

[Separable API](../primitives/others.md#equitorch.Separable)

### SplitIrreps

$$
\begin{gathered}
\operatorname{Split}(x)=(x_{I_1},\ldots,x_{I_K}),\qquad I_1\mathbin{\dot\cup}\cdots\mathbin{\dot\cup}I_K=\{1,\ldots,D\}
\end{gathered}
$$

Splits coefficients $x$ along complete irrep blocks. $D$ is the width of the input component axis, $K$ is the number of groups, and $I_k$ is the component indices of the $k$-th group. $\dot\cup$ indicates that the groups are disjoint and jointly cover the entire axis, with independent channel axes preserved across slices.

[SplitIrreps API](../primitives/others.md#equitorch.SplitIrreps)

## equitorch.core.radials

### BridgingSwitch

$$
\begin{gathered}
s(r)=35t^4-84t^5+70t^6-20t^7,\qquad t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right)
\end{gathered}
$$

Maps distance $r$ to a smooth bridging coefficient $s(r)$ transitioning from zero to one via a smooth polynomial. $r_{\rm in}$ and $r_{\rm out}$ are the inner and outer radii, and $t$ is the coordinate normalized over the radial interval and clipped to $[0,1]$.

[BridgingSwitch API](../primitives/radials.md#equitorch.BridgingSwitch)

### C3Cutoff

$$
\begin{gathered}
f(r)=\mathbf1_{u<1}[1+a u^p+b u^{p+1}+c u^{p+2}+d u^{p+3}],\\
u=\operatorname{clip}(\frac{r}{r_c},0,1),\\a=-\frac{1}{6}(p+1)(p+2)(p+3),\qquad b=\frac{1}{2}p(p+2)(p+3),\\
c=-\frac{1}{2}p(p+1)(p+3),\qquad d=\frac{1}{6}p(p+1)(p+2)
\end{gathered}
$$

Generates a cutoff factor $f(r)$ that vanishes smoothly at the cutoff for distance $r$. $r_c$ is the cutoff radius, $u$ is the relative distance clipped to $[0,1]$, $p$ is the construction exponent, $a,b,c,d$ are polynomial coefficients determined by $p$, and the indicator returns zero for $u\ge1$. Both the value and its first three derivatives vanish at the outer boundary.

[C3Cutoff API](../primitives/radials.md#equitorch.C3Cutoff)

### CosineCutoff

$$
\begin{gathered}
f(r)=\frac{1}{2}\left[1+\cos\!\left(\pi\min(\frac{r}{r_c},1)\right)\right]
\end{gathered}
$$

Maps non-negative distance $r$ to a decay factor $f(r)$ using half a cosine period. $r_c$ is the cutoff distance, $\min(\frac{r}{r_c},1)$ ensures the output stays zero beyond the cutoff, and $\pi$ is pi.

[CosineCutoff API](../primitives/radials.md#equitorch.CosineCutoff)

### ExponentialBernsteinRadialBasis

$$
\begin{gathered}
B_n(r)=f_{\mathrm{cut}}(r){K\choose n}e^{-\alpha(K-n)r}(1-e^{-\alpha r})^n,\\ f_{\mathrm{cut}}(r)=\begin{cases}e^{-\frac{r^2}{r_c^2-r^2}},&r<r_c,\\0,&r\ge r_c.\end{cases}
\end{gathered}
$$

Uses $1-e^{-\alpha r}$ as Bernstein coordinates multiplied by the smooth cutoff $f_{\rm cut}(r)$. $r$ is distance, $r_c$ is the cutoff radius, $K=\text{num\_basis}-1$ is the polynomial degree, $n=0,\ldots,K$ indexes basis outputs $B_n$, and $\binom K n$ is the binomial coefficient. $\alpha$ controls radial decay and is either fixed to one or parameterized via softplus according to configuration.

[ExponentialBernsteinRadialBasis API](../primitives/radials.md#equitorch.ExponentialBernsteinRadialBasis)

### InnerClamp

$$
\begin{gathered}
\widetilde r=\begin{cases}r_{\rm in}+(r_{\rm out}-r_{\rm in})(20t^4-45t^5+36t^6-10t^7),&r<r_{\rm out},\\r,&r\ge r_{\rm out},\end{cases},\\
t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right)
\end{gathered}
$$

Smoothly clamps short-range input $r$ to produce $\widetilde r$. $r_{\rm in}$ is the lower bound, $r_{\rm out}$ is the outer boundary where the original distance is recovered, and $t$ is the normalized coordinate within the interval, clipped to zero or one outside it.

[InnerClamp API](../primitives/radials.md#equitorch.InnerClamp)

### PolynomialCutoff

$$
\begin{gathered}
f(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\qquad u=\frac{r}{r_c}
\end{gathered}
$$

Evaluates the envelope $f$ on the dimensionless relative distance $u=\frac{r}{r_c}$. $r$ is the actual distance, $r_c$ is the cutoff radius, and $p$ sets the lowest non-constant polynomial power. When `truncate` is enabled, values for $r\ge r_c$ are set directly to zero; when disabled, the polynomial is evaluated on the actual $u$.

[PolynomialCutoff API](../primitives/radials.md#equitorch.PolynomialCutoff)

### RadialBasis

$$
\begin{gathered}
\begin{aligned}u&=a r+b,& B_n^{\mathrm{Bessel}}&=A\frac{\sin(\omega_n u)}{u},\\ B_n^{\mathrm{Gaussian}}&=\exp[-\frac{(u-\mu_n)^2}{2\sigma_n^2}],&B_n^{\mathrm{Chebyshev}}&=T_{n+n_0}(u)\end{aligned}
\end{gathered}
$$

Applies an affine map $u=ar+b$ to distance $r$ and selects a basis family according to `kind`. $n$ is the output basis index, $A,\omega_n$ are Bessel amplitude and frequencies, $\mu_n,\sigma_n$ are Gaussian centers and widths, $T_j$ is the $j$-th Chebyshev polynomial, and $n_0$ is the starting degree. For Bessel bases, $u=0$ follows `zero_policy`; Gaussian bases may also use a fixed exponential coefficient in place of $-\frac{1}{2\sigma_n^2}$.

[RadialBasis API](../primitives/radials.md#equitorch.RadialBasis)

### XPLORCutoff

$$
\begin{gathered}
f(r)=\begin{cases}1,&r\le r_{\rm on},\\ \dfrac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3},&r_{\rm on}<r<r_c,\\0,&r\ge r_c.\end{cases}
\end{gathered}
$$

Smoothly transitions envelope $f$ from one to zero over distance $r$ via a piecewise function. $r_{\rm on}$ is the switch-on radius and $r_c$ is the cutoff radius. The piecewise form corresponds to `truncate` enabled; when disabled, the middle polynomial is evaluated directly.

[XPLORCutoff API](../primitives/radials.md#equitorch.XPLORCutoff)

## equitorch.core.rotation

### RepresentationAction

$$
\begin{gathered}
y^{(l,p)}_{a m c}=\sum_nD^l_{mn}(R)x^{(l,p)}_{a n c}
\end{gathered}
$$

Applies a given representation matrix to features. $x,y$ are the input and output, $(l,p)$ labels angular degree and parity, $a,c$ are canonical copy and independent channel indices, and $n,m$ are input and output representation components. $D^l_{mn}(R)$ denotes the matrix entry for rotation $R$, summation runs only over $n$, and copies and channels share the matrix. Improper O(3) operations use matrices whose parity sign has already been incorporated by the generator.

[RepresentationAction API](../primitives/rotation.md#equitorch.RepresentationAction)

### RepresentationMatrix

$$
\begin{gathered}
Y^l_m(R\widehat{\mathbf r})=\sum_{m^\prime}D^l_{mm^\prime}(R)Y^l_{m^\prime}(\widehat{\mathbf r}),\qquad D^l(R_1R_2)=D^l(R_1)D^l(R_2)
\end{gathered}
$$

Generates real representation matrices of each degree from Cartesian rotations. $\widehat{\mathbf r}$ is a direction, $Y^l_m$ is the $m$-th component of the degree-$l$ real spherical harmonic, and $m'$ enumerates components before rotation. $D^l(R)$ linearly combines them into post-rotation components, and $R_1,R_2$ are successive proper rotations. Improper O(3) operations additionally incorporate parity.

[RepresentationMatrix API](../primitives/rotation.md#equitorch.RepresentationMatrix)

### RotationBlockPlan

$$
\begin{gathered}
D=\bigoplus_{(l,p)}D^l(R),\qquad F=P_MD,\qquad G=D^{\mathsf T}P_M^{\mathsf T}S_M
\end{gathered}
$$

Extracts the retained frequency rows from the shared full matrix $D$ of each $(l,p)$ to obtain the forward matrix $F$, and transposes the full blocks while keeping the corresponding columns to obtain the inverse lift $G$. $P_M$ denotes row selection keeping $|m|\le M$, $S_M$ is an optional inverse scale, and $\bigoplus$ denotes assembling blocks into a block-diagonal matrix. Each irrep block is counted once, and canonical copies and independent channels are broadcast by the caller.

[RotationBlockPlan API](../nn/edge_frames.md#equitorch.core.RotationBlockPlan)

## equitorch.core.scatter

### ScatterSoftmax

$$
 q_e=D_ew_e\exp(\widetilde z_e-m_{t(e)}),\qquad
 h_i=\sum_{f:t(f)=i}q_f+b_i\exp(-m_i),\qquad
 a_e=\frac{q_e}{\rho(h_{t(e)})}.
$$

Computes weighted softmax per target group. $e,f$ are input entries, $i$ is a group, and $t(e)$ gives group assignment. $\widetilde z_e$ is the logit after optional soft clipping, $m_i$ is the maximum logit among valid entries in group $i$, $w_e$ is the input weight, $D_e$ is the exponential dropout multiplier, and $q_e$ is the shifted exponential term. $h_i$ is the reduced denominator, $b_i$ is the denominator bias in unshifted exponential coordinates, $\rho$ adds $\epsilon$, clamps a lower bound, or keeps the denominator as configured, and $a_e$ is the output weight. Independent channel indices are omitted.

[ScatterSoftmax API](../primitives/scatter.md#equitorch.ScatterSoftmax)

### ScatterSum

$$
 y_i=\frac{1}{d_i^\alpha}\left(\sum_{e:t(e)=i}w_ex_e\right),\qquad
 d_i=\max(d_{\min},\sum_{e:t(e)=i}\eta_e).
$$

Aggregates weighted input entries $x_e$ into group $i$ to obtain $y_i$. $t(e)$ gives each entry's group assignment, and $w_e$ is its weight (one if omitted). $d_i$ is the group degree lower-bounded by $d_{\min}$, where $\eta_e=1$ for counts and $\eta_e=w_e$ for weighted counts. The exponent $\alpha$ equals $0,1,\frac{1}{2}$ for unnormalized sum, mean, and square-root normalization respectively. Groups with zero denominator output zero.

[ScatterSum API](../primitives/scatter.md#equitorch.ScatterSum)

## equitorch.core.o2.fourier

### FourierBasis

$$
\begin{gathered}
\Phi(\phi)=[1,\sqrt2\cos\phi,\sqrt2\sin\phi,\ldots,\sqrt2\cos(M\phi),\sqrt2\sin(M\phi)]
\end{gathered}
$$

Maps axial angle $\phi$ to the real Fourier feature vector $\Phi(\phi)$. $M$ is the maximum frequency, positive frequencies are ordered sequentially for $1,\ldots,M$ with cosine before sine at each frequency, and $\sqrt2$ gives positive-frequency components unit second moment on a uniform circle. The leading `1` is omitted when `with_one` is disabled.

[FourierBasis API](../primitives/grid.md#equitorch.FourierBasis)

### ZRotation

$$
\begin{gathered}
Z(\phi)=1\oplus\bigoplus_{m=1}^M\begin{pmatrix}\cos(m\phi)&-\sin(m\phi)\\\sin(m\phi)&\cos(m\phi)\end{pmatrix}
\end{gathered}
$$

Generates the SO(2) action for axial rotation angle $\phi$. $m$ is the positive frequency, $M$ is the frequency ceiling, and each block acts by angle $m\phi$ on its cosine/sine pair. $\oplus$ denotes the direct sum of the zero-frequency identity block and the frequency blocks, packed by blocks in implementation; the zero-frequency block is omitted when `with_one` is disabled.

[ZRotation API](../primitives/grid.md#equitorch.ZRotation)

### RepresentationMatrixO2 / RepresentationActionO2

$$
\begin{gathered}
Q = R(\phi)\begin{pmatrix}1&0\\0&s\end{pmatrix},\quad s=\det Q\in\{+1,-1\},\quad \phi=\operatorname{atan2}(Q_{10},Q_{00}),\\[4pt]
\rho_{0e}(Q)=1,\quad \rho_{0o}(Q)=s,\quad
\rho_m(Q)=\begin{pmatrix}\cos(m\phi)&-s\sin(m\phi)\\\sin(m\phi)&s\cos(m\phi)\end{pmatrix}\ (m>0).
\end{gathered}
$$

Decomposes an arbitrary 2D orthogonal matrix $Q\in O(2)$ (or rotation matrix $Q\in SO(2)$) into reflection sign $s$ and rotation angle $\phi$, constructs the block-diagonal representation matrix of `IrrepsO2` in `cos/sin` order, and applies it directly to feature tensors; $SO(2)$ representations reject $\det Q < 0$.

[RepresentationMatrixO2 API](../primitives/o2_alignment.md#equitorch.RepresentationMatrixO2)

## equitorch.core.o2.gate

### GateO2 (alias SO2RealGate)

$$
\begin{gathered}
y_{a\alpha c}=\phi(g_{ac})x_{a\alpha c}\quad\text{(real)},\qquad \widetilde y_{ac}=\phi_{\mathbb C}(g_{ac})\widetilde x_{ac}\quad\text{(complex)}
\end{gathered}
$$

Scales irrep components with scalar gates (or performs complex mixing only under $SO(2)$). In $O(2)$ mode, **`mode="real"` is enforced** (`complex` is disallowed), and a uniform real scalar gating multiplication rule applies to `0e`, `0o`, and $m>0$, with the caller responsible for ensuring the gate scalars $g_{ac}$ are true $0^+$ scalars.

[GateO2 API](../primitives/o2_ops.md#equitorch.GateO2)

## equitorch.core.o2.linear

### LinearO2 (alias SO2Linear)

$$
\begin{gathered}
\begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\quad y^{(0e)}=A_{0e}x^{(0e)}+b_{0e},\quad y^{(0o)}=A_{0o}x^{(0o)}
\end{gathered}
$$

Performs an equivariant linear mapping per irrep block. $SO(2)$ mode allows $B_m\ne 0$ by default (`mixing="complex"`); in $O(2)$ mode, **`mixing="real"` is enforced** (i.e. $B_m=0$), `0e` and `0o` are mapped independently, and **biases are disallowed on `0o`**.

[LinearO2 API](../primitives/o2_ops.md#equitorch.LinearO2)

## equitorch.core.o2.norm

### NormO2 (alias SO2RealNorm)

$$
\begin{gathered}
y^{(m)}_{a\rho c}
=\gamma^{(m)}_{ac}\frac{x^{(m)}_{a\rho c}-\mu^{(m)}_{\rho c}}{\sqrt{v_m+\epsilon}}
+\mathbf1_{\text{trivial}}\beta^{(m)}_{ac}
\end{gathered}
$$

Applies a unified norm normalization rule across blocks of `IrrepsO2`. $\rho$ enumerates zero-frequency scalars or positive-frequency `cos/sin` components, and RMS mode sets $\mu=0$. In $O(2)$ mode, `center=True` is forbidden when `0o` is present, and optional biases $\beta$ are allowed only on the trivial `0e` representation (disallowed for `0o` and $m>0$).

[NormO2 API](../primitives/o2_ops.md#equitorch.NormO2)

## equitorch.core.o2.tensor_product

### FullTensorProductO2 (alias SO2FullTensorProduct)

$$
\begin{gathered}
z^{(m_3,b)}_{(i,j)\rho c}=s_b\sum_{\alpha,\beta}C^{m_3,b}_{\rho\alpha\beta}x^{(m_1)}_{i\alpha c}y^{(m_2)}_{j\beta c}
\end{gathered}
$$

Retains independent outputs for each pair of input canonical copies and each allowed coupling branch. In $O(2)$ mode, branches are built according to parity conservation: `dot` $\to 0e$, `cross` $\to 0o$, `0o ⊗ 0o -> 0e`, `0e ⊗ 0o -> 0o`, and `0o ⊗ m -> m` uses the `pseudoproduct` branch left-multiplied by $J$.

[FullTensorProductO2 API](../primitives/o2_ops.md#equitorch.core.FullTensorProductO2)

### TensorProductO2 (alias SO2TensorProduct)

$$
\begin{gathered}
z_{k\rho c}
=\sum_{\pi=(i,j,k',b)\in\mathcal P:\,k'=k}w_{\pi c}\,s_\pi
\sum_{\alpha,\beta}C^{\pi}_{\rho\alpha\beta}x_{i\alpha c}y_{j\beta c}
\end{gathered}
$$

Fixes output copy $k$ and accumulates weighted paths $\pi=(i,j,k',b)$ according to parity and frequency selection rules; under $O(2)$, it likewise covers `dot` ($0e$), `cross` ($0o$), `sum`/`difference`, and `pseudoproduct` ($J$-twist) branches.

[TensorProductO2 API](../primitives/o2_ops.md#equitorch.core.TensorProductO2)

## equitorch.core.o2_o3

### FromEuc

$$
\begin{gathered}
(u_{-1},u_0,u_{+1})=(v_y,v_z,v_x)
\end{gathered}
$$

Reorders the $x,y,z$ Cartesian coordinates of vector $v$ into real $l=1$ representation coefficients $u$.

[FromEuc API](../primitives/rotation.md#equitorch.FromEuc)

### O2AlignedToO3 (alias SO2AlignedToSO3)

$$
\begin{gathered}
x_{\mathrm{global}}=A_{\rm supplied}P_M^{\mathsf T}T_{s_0}^{-1}x_{\mathrm{local}}
\end{gathered}
$$

Applies the inverse canonicalization $T_{s_0}^{-1}$ to local canonical $O(2)$ features (applying $J^{-1}(y_c,y_s)=(y_s,-y_c)$ to positive-frequency blocks with $s_0=p(-1)^l=-1$), zero-pads them back to full magnetic orders, and rotates them back to global $O(3)$ via $A_{\rm supplied}$ ($T_{s_0}=I$ in $SO(2)$ mode).

[O2AlignedToO3 API](../primitives/o2_alignment.md#equitorch.O2AlignedToO3)

### O2ToO3 (alias SO2ToSO3)

$$
\begin{gathered}
x^{(l,p)}_{0,a}=y^{(0^{s_0})}_{l,a},\qquad
\begin{pmatrix}x^{(l,p)}_{+m,a}\\x^{(l,p)}_{-m,a}\end{pmatrix}
=\begin{cases}
\begin{pmatrix}y^{(m)}_{\cos,l,a}\\y^{(m)}_{\sin,l,a}\end{pmatrix},&s_0=+1,\\[6pt]
\begin{pmatrix}y^{(m)}_{\sin,l,a}\\-y^{(m)}_{\cos,l,a}\end{pmatrix},&s_0=-1\ (O(2)\text{ only})
\end{cases}
\end{gathered}
$$

Restores and zero-pads local `IrrepsO2` coefficients $y$ into degree-major order $x$, where $s_0 = p(-1)^l$ ($SO(2)$ mode performs pure permutation with $s_0=+1$).

[O2ToO3 API](../primitives/o2_alignment.md#equitorch.O2ToO3)

### O3ToO2 (alias SO3ToSO2)

$$
\begin{gathered}
y^{(0^{s_0})}_{l,a}=x^{(l,p)}_{0,a},\qquad
\begin{pmatrix}y^{(m)}_{\cos,l,a}\\y^{(m)}_{\sin,l,a}\end{pmatrix}
=\begin{cases}
\begin{pmatrix}x^{(l,p)}_{+m,a}\\x^{(l,p)}_{-m,a}\end{pmatrix},&s_0=+1,\\[6pt]
\begin{pmatrix}-x^{(l,p)}_{-m,a}\\x^{(l,p)}_{+m,a}\end{pmatrix},&s_0=-1\ (O(2)\text{ only})
\end{cases}
\end{gathered}
$$

Reorders $O(3)/SO(3)$ coefficients $x$ under a given axis by frequency; in $O(2)$ mode, $m=0$ is split into `0e`/`0o` according to $s_0=p(-1)^l$, and positive-frequency $s_0=-1$ blocks enter the unified canonical $O(2)$ representation pool via a $J$-twist.

[O3ToO2 API](../primitives/o2_alignment.md#equitorch.O3ToO2)

### O3ToO2Aligned (alias SO3ToSO2Aligned)

$$
\begin{gathered}
x_{\mathrm{local}}=T_{s_0}\,P_M\!\left[\bigoplus_l D^l(R)\right]x_{\mathrm{global}}
\end{gathered}
$$

First rotates global $O(3)/SO(3)$ features to the local $z$ axis using the $SO(3)$ alignment matrix $D^l(R)$ with $\det R=+1$, then performs frequency selection and canonicalization $T_{s_0}$ (swapping indices and flipping signs on $s_0=-1$ blocks in $O(2)$ mode) to output canonical local features.

[O3ToO2Aligned API](../primitives/o2_alignment.md#equitorch.O3ToO2Aligned)

### ToEuc

$$
\begin{gathered}
(v_x,v_y,v_z)=(u_{+1},u_{-1},u_0)
\end{gathered}
$$

Recovers Cartesian coordinates $v_x,v_y,v_z$ from real $l=1$ representation coefficients $u$. Subscripts $+1,-1,0$ denote the corresponding coefficient slots; this operation is the inverse permutation of `FromEuc`.

[ToEuc API](../primitives/rotation.md#equitorch.ToEuc)

## equitorch.core.so3_grid

### SO3GridProjection

$$
\begin{gathered}
f_{gac}=\sum_{l,m,k}D^l_{km}(R_g)x^l_{makc},\qquad x^{l,a,\prime}_{mkc}=(2l+1)\sum_gw_gD^l_{km}(R_g)f_{gac}
\end{gathered}
$$

Performs synthesis and analysis on an SO(3) grid via the Wigner basis. $x$ and $x'$ are input and reconstructed coefficients, and $f$ is the sampled grid value. $l$ is the angular degree, $m,k$ are the two magnetic indices of the Wigner matrix, $a$ indexes function copies, and $c$ indexes independent channels. $R_g$ is the global-to-local rotation of the $g$-th sample, $w_g$ is the normalized Haar quadrature weight, and $2l+1$ is the representation dimension. The formula corresponds to `basis="equitorch"`; the fixed basis transform of SeZM is absorbed into the matrix, and the layout defines invalid coefficient slots.

[SO3GridProjection API](../primitives/grid.md#equitorch.SO3GridProjection)

## equitorch.core.spherical_grid

### FromSphericalGrid

$$
\begin{gathered}
x^{l,a}_{mc}=\sum_gB_{lm,a,g}f_{gac}
\end{gathered}
$$

Analyzes grid samples for each function copy to recover spherical harmonic coefficients. $f_{gac}$ is the value at grid point $g$, function copy $a$, and channel $c$. $B_{lm,a,g}$ is the actual analysis matrix entry summed over $g$ to obtain the degree-$l$, component-$m$ coefficient $x^{l,a}_{mc}$.

[FromSphericalGrid API](../primitives/grid.md#equitorch.FromSphericalGrid)

### ToSphericalGrid

$$
\begin{gathered}
f_{gac}=\sum_{l,m}A_{g,lm,a}x^{l,a}_{mc},\qquad A_{g,lm,a}=s_{la}Y^l_m(\widehat{\mathbf r}_g)
\end{gathered}
$$

Synthesizes grid values $f_{gac}$ using real spherical harmonics. $x^{l,a}_{mc}$ is the coefficient at angular degree $l$, component $m$, copy $a$, and channel $c$; $\widehat{\mathbf r}_g$ is the $g$-th sampling direction; $Y^l_m$ is the real spherical harmonic; and $s_{la}$ is the corresponding normalization scale. $A$ is the synthesis matrix, summation runs over $l,m$, and the output is flattened along $(g,a)$. Missing degree-copy combinations are treated as zero.

[ToSphericalGrid API](../primitives/grid.md#equitorch.ToSphericalGrid)

## equitorch.core.spherical_harmonics

### SphericalHarmonics

$$
\begin{gathered}
\mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}),\qquad Y^0=1,\quad\mathbf Y^1=\sqrt3\,\frac{(y,z,x)}{\|\mathbf r\|}
\end{gathered}
$$

Generates the real vector $\mathbf Y^l$ carrying the degree-$l$ representation from a direction. $\mathbf r=(x,y,z)$ is the Cartesian input, $\widehat{\mathbf r}$ is its unit direction, $R$ is a rotation, and $D^l(R)$ is the matrix acting on the spherical harmonic components of that degree. The low-degree identities use `component` normalization and the canonical $(y,z,x)$ order. When input normalization is disabled, `polynomial` evaluation produces homogeneous spherical harmonics multiplied by $\|\mathbf r\|^l$, and `legendre` evaluation follows its angular continuation definition.

[SphericalHarmonics API](../primitives/spherical_harmonics.md#equitorch.SphericalHarmonics)

## equitorch.core.symmetric_contraction

### SymmetricContraction

$$
\begin{gathered}
y_{k m c}=\sum_{\nu,\alpha}w_{k\nu\alpha c}\!\sum_{a_1\cdots a_\nu}U^{k m,\nu\alpha}_{a_1\cdots a_\nu}\prod_{q=1}^{\nu}x_{a_q c}
\end{gathered}
$$

Maps powers of the same input to the output using a fixed coupling basis. $k,m,c$ are the output copy, representation component, and independent channel respectively, $\nu$ is the correlation order, $\alpha$ enumerates coupling basis elements at that order, $w$ is the path weight, and $U$ is the fixed coupling tensor. $a_q$ enumerates the input components of the $q$-th factor. Contraction runs over all $a_q$ and sums across correlation orders and basis paths; when $\nu=0$ is enabled, the empty product equals one.

[SymmetricContraction API](../primitives/irreps_product.md#equitorch.core.symmetric_contraction.SymmetricContraction)

## equitorch.core.tensor_dot

### TensorDot

$$
\begin{gathered}
z_{ac}=\sum_{m=-l_a}^{l_a}x_{amc}y_{amc}
\end{gathered}
$$

Computes the inner product of two inputs $x,y$ within each matching canonical copy and independent channel. $a$ is the global copy index shared by both inputs, determining the label $(l_a,p_a)$; $c$ is the channel; $m$ iterates only over the components of that copy; and $z_{ac}$ is the invariant output. Both inputs must use the same representation and coordinates and transform under a shared group action.

[TensorDot API](../primitives/tensor_product.md#equitorch.core.TensorDot)

### TensorNorm

$$
\begin{gathered}
z_{ac}=\frac{1}{\sqrt{2l_a+1}}\sum_{m=-l_a}^{l_a}x_{amc}^2
\end{gathered}
$$

Computes the normalized sum of squares within each canonical copy and independent channel. $x$ is the input, $a$ is the global copy index corresponding to label $(l_a,p_a)$, $c$ is the channel, and $m$ enumerates the $2l_a+1$ components of degree $l_a$. $\sqrt{2l_a+1}$ is the denominator scale, and $z$ is the squared contraction result without taking a square root.

[TensorNorm API](../primitives/tensor_product.md#equitorch.core.TensorNorm)

## equitorch.core.tensor_product

### FullTensorProduct

$$
\begin{gathered}
z^{l_3,p_3,\alpha}_{m_3,(a,b),c}=s_\alpha\sum_{m_1,m_2}\mathrm{CG}^{l_3m_3}_{l_1m_1,l_2m_2}\,x^{l_1p_1}_{a m_1 c}y^{l_2p_2}_{b m_2 c}
\end{gathered}
$$

Retains the output of each coupling path independently for every pair of input copies. $x,y,z$ are the inputs and output, $l_i,p_i,m_i$ are the angular degrees, parities, and representation components at the three ends, $a,b$ are the canonical copies of the two inputs, $\alpha$ is an allowed path, and $c$ is the independent channel. $\mathrm{CG}$ denotes the fixed coupling coefficients and $s_\alpha$ is the path scale. This equation illustrates the channelwise connection; `u1u` uses a single channel for the second input, and `uu1` reduces over the shared channel according to the selected normalization.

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

Fixes output copy $k$ and accumulates only paths $\alpha=(i,j,k')$ ending at $k'=k$. $i,j,k'$ are global copy indices in their respective layouts, specifying the three endpoint labels $(l_1(i),p_1(i))$, $(l_2(j),p_2(j))$, and $(l_3(k'),p_3(k'))$. $\mathcal P$ contains only configured paths satisfying the triangle inequality and the O(3) parity product rule. $w_{\alpha c}$ and $s_\alpha$ are the path weight and scale. $\mathrm{CG}$ couples valid $m_1,m_2$ of the respective inputs, with $m_3$ within output angular degree $l_3(k)$. Here $c$ is the shared channel in `uuu`; `u1u` uses a single channel for the second input, and `uu1` additionally reduces over the shared channel.

[TensorProduct API](../primitives/tensor_product.md#equitorch.core.TensorProduct)

## equitorch.core.wigner_d

### WignerD

$$
\begin{gathered}
\rho_l(R(q))=D^l(q),\qquad D^l(q_1q_2)=D^l(q_1)D^l(q_2)
\end{gathered}
$$

Generates the degree-$l$ real rotation representation matrix $D^l(q)$ from a quaternion $q$. When evaluated on unit quaternions, $R(q)$ is the corresponding 3D rotation and $\rho_l$ is its degree-$l$ representation. $q_1q_2$ is quaternion multiplication, and the identity gives the matrix composition rule for applying $q_2$ followed by $q_1$. Numerical continuation for near-zero or non-unit inputs is defined by the normalization policy.

[WignerD API](../primitives/rotation.md#equitorch.core.wigner_d.WignerD)
