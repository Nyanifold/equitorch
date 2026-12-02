# Network Implementations and Submodules

<details open markdown="1">
<summary>In-Page Index</summary>

[TOC]

</details>

See [Overview of Mathematical Definitions](index.md) for notation and shared conventions. Function and class names correspond to the concrete implemented submodules, while constructor arguments determine their actual activations, normalizations, and path selections.

## equitorch.nn.models.allegro._allegro

### Allegro_Module

Let $d$ be the coefficient index of the canonical base representation, $a(d)$ be its canonical copy, and $n_i$ be the per-node factor actually used by `AvgNumNeighborsNorm`; then

$$
\begin{gathered}
A_{idc}^{(k)}=n_i\sum_{e:t(e)=i}\alpha Y_{ed}w_{e,a(d),c}^{(k)},\\
h_e^{(k+1)}=\operatorname{Contracter}(h_e^{(k)},A_{t(e)}^{(k)}),\\
s_e^{(k+1)}=\operatorname{latent}_k([s_e^{(0:k)}\oplus P_0h_e^{(k+1)}])
\end{gathered}
$$

The actual environment weights are sliced from the current latent features, and $\alpha$ is the fixed scale of `MakeWeightedChannels`. Global or per-type fixed average neighbor statistics give $n_i=\bar N_i^{-\frac{1}{2}}$, while any provided valid cache is used with its stored value. The shared-copy-weight branch sets $w_{e,a,c}=w_{e,c}$. Layer-wise scalar outputs are concatenated as the final invariant features.

This formulation describes how layer $k$ aggregates weighted edge spherical harmonics sharing the same target center into the environment $A$, then couples it with each edge tensor $h$ and updates the scalar chain $s$. $e,i,d,c$ index the edge, center node, representation coefficient, and channel respectively; $P_0$ extracts even scalars, and $s^{(0:k)}$ denotes the concatenation of scalars from previous layers.

[Allegro_Module API](../networks/allegro.md#equitorch.nn.models.allegro.Allegro_Module)

## equitorch.nn.models.allegro.channels

### MakeWeightedChannels

Let $a$ be the canonical copy index, $m$ be its representation component, $c$ be the independent channel, and $\alpha$ be the fixed module scaling; then

$$
\begin{gathered}
y_{e,a,m,c}=\alpha Y_{e,a,m}w_{e,a,c}
\end{gathered}
$$

When `weight_individual_irreps=True`, weights are flattened as `(channel,canonical_copy)`, keeping each canonical copy independent. When set to `False`, shared $w_{e,c}$ is used instead. Multiple canonical copies of the same degree can therefore be weighted independently according to the constructor configuration.

This expression expands each edge's directional basis $Y$ into independent channels and adjusts the amplitude of each canonical copy using invariant weights $w$. $e,a,m,c$ index the edge, canonical copy, representation component, and channel respectively. All $m$ within the same $(a,c)$ share the same weight, so the scaling does not alter the group action on that copy.

[MakeWeightedChannels API](../networks/allegro.md#equitorch.nn.models.allegro.MakeWeightedChannels)

## equitorch.nn.models.allegro.contracter

### Contracter

$$
\begin{gathered}
y_e=\operatorname{TP}_{uuu}(x_{1,e},x_{2,\operatorname{idxs}(e)};w)
\end{gathered}
$$

This expression performs a weighted CG coupling between the first input on edge rows and the rows selected from the second input via $\operatorname{idxs}(e)$. The subscript $uuu$ indicates that channel indices across all three ends are strictly aligned; $w$ controls the allowed angular momentum and canonical copy paths without mixing independent channels.

[Contracter API](../networks/allegro.md#equitorch.nn.models.allegro.Contracter)

## equitorch.nn.models.allegro.edgeembed

### ProductTypeEmbedding

$$
\begin{gathered}
y_e=[E_{\rm center}(z_{t(e)})\oplus E_{\rm neighbor}(z_{s(e)})]\odot L(R_e)
\end{gathered}
$$

In Allegro, `edge_index[0]` is the target center $t(e)$ and `edge_index[1]` is the source neighbor $s(e)$, using independent type tables for the two endpoints.

This expression multiplies chemical information from the directed endpoints with the radial encoding to obtain per-edge invariants. $z$ is the model type index, $E_{\rm center}$ and $E_{\rm neighbor}$ are independent lookup tables, $R_e$ denotes radial features, and $L$ projects them to match the width of the concatenated endpoint embeddings.

[ProductTypeEmbedding API](../networks/allegro.md#equitorch.nn.models.allegro.ProductTypeEmbedding)

## equitorch.nn.models.allegro.edgewise

### EdgewiseReduce

$$
\begin{gathered}
y_i=\frac{n_i}{\sqrt2}\operatorname{reduce}_{e:\,\mathrm{edge}[0,e]=i}x_e
\end{gathered}
$$

`reduce` is one of `sum`, `mean`, `min`, or `max`, and $n_i$ is the actual scalar factor from `AvgNumNeighborsNorm`.

This expression aggregates per-edge values $x_e$ onto the target center $i$ at endpoint 0, then multiplies by the fixed neighbor normalization and bidirectional contribution scale. $n_i$ is the per-node factor actually used, $\operatorname{reduce}$ determines the reduction over edge rows sharing the same center, and trailing feature axes keep their original declarations.

[EdgewiseReduce API](../networks/allegro.md#equitorch.nn.models.allegro.EdgewiseReduce)

## equitorch.nn.models.allegro.scalarembed

### TwoBodySplineScalarEmbed

$$
\begin{gathered}
y_{ec}=\sum_j W_{z_{t(e)}T+z_{s(e)},c,j}B_j(\frac{r_e}{r_c})
\end{gathered}
$$

Type pairs are encoded as the center type multiplied by the number of types $T$ plus the neighbor type, $j$ is the basis function index, and endpoints follow the source/target convention defined on this page.

This expression selects a radial weight table per directed type pair and expands the window basis into edge scalar channels. $\frac{r_e}{r_c}$ is the normalized distance, $T$ is the number of types, $c$ is the output channel, $j$ is the basis function index, and the leading axis of $W$ is the class index jointly determined by the center and neighbor types.

[TwoBodySplineScalarEmbed API](../networks/allegro.md#equitorch.nn.models.allegro.TwoBodySplineScalarEmbed)

## equitorch.nn.models.allegro.spline

### PerClassSpline

$$
\begin{gathered}
y_{ec}=\sum_s W_{\operatorname{class}(e),c,s}B_s(r_e)
\end{gathered}
$$

This expression takes a per-class linear combination of window basis values for input row $e$. Here $r_e$ is the supplied normalized scalar coordinate, $\operatorname{class}(e)$ selects the weight table, $s$ is the spline window index, and $c$ is the output channel. Summation occurs only over the window axis.

[PerClassSpline API](../nn/scalar_conditions.md#equitorch.nn.models.allegro.spline.PerClassSpline)

## equitorch.nn.models.allegro.tensorembed

### TwoBodySphericalHarmonicTensorEmbed

$$
\begin{gathered}
b_{e,a,m}=Y^{l(a)}_m(\widehat{\mathbf r}_e),\qquad
h_{e,a,m,c}=w_{e,a,c}(s_e)b_{e,a,m}
\end{gathered}
$$

$a$ is the canonical copy index and $l(a)$ is its angular degree; multiple copies of the same degree may be included. Scalar projection produces per-copy or shared-channel weights, which are combined with spherical harmonics on the same edge row via `MakeWeightedChannels`, following the same weight flattening and sharing rules.

This expression first generates spherical harmonic bases from edge directions, and then produces amplitudes for each copy and channel from edge scalars $s_e$. $l(a)$ is the angular degree of copy $a$, $m$ runs over the components of that degree, and the weight $w$ is shared across all $m$ within the same copy.

[TwoBodySphericalHarmonicTensorEmbed API](../networks/allegro.md#equitorch.nn.models.allegro.TwoBodySphericalHarmonicTensorEmbed)

## equitorch.nn.models.deeph2.blocks

### ELCTBlock

$$
\begin{gathered}
\begin{aligned}u_e&=G_n(L_sD_eN_n(x_s)+L_tD_eN_n(x_t)),\quad v_e=D_eN_e(h_e),\\m_e&=G_m(u_e+L_mv_e),\quad\alpha_e=\operatorname{ScatterSoftmax}(\operatorname{logits}(m_e^{(0)})),\\x^\prime&=x+\sum_{e:t(e)=i}D_e^{-1}\sum_h\alpha_{eh}\operatorname{values}(m_e)_h,\\h_e^\prime&=h_e+D_e^{-1}L_{\rm last}G_e(L_{\rm first}v_e+L_nu_e).\end{aligned}
\end{gathered}
$$

Normalized global feedforward residuals are subsequently added to both nodes and edges; $N$ and $G$ correspond to the actual node/edge normalization and scalar gate modules respectively.

This formulation jointly processes endpoint node features and persistent edge features in the same edge-local frame: $u_e$ is the intermediate node representation, $v_e$ is the local edge state, and $m_e$ is the node message. $D_e$ performs global-to-local rotation, $h$ indexes attention heads in the summation, $\alpha_{eh}$ normalizes over neighbors sharing the same target node, and after inverse rotation the results are added to node and edge residuals respectively.

[ELCTBlock API](../networks/deeph2.md#equitorch.nn.models.deeph2.blocks.ELCTBlock)

## equitorch.nn.models.deeph2.model

### DeepH2

$$
\begin{gathered}
(x^{(k+1)},h^{(k+1)})=\operatorname{ELCT}_k(x^{(k)},h^{(k)},\mathcal G),\\ H_{ij}=\operatorname{Readout}(x^{(K)},h^{(K)})_{ij},\qquad H_{ji}=H_{ij}^{\dagger}
\end{gathered}
$$

$k$ is the interaction layer index, $K$ is the number of layers, $x^{(k)}$ and $h^{(k)}$ are node features and persistently updated edge features respectively, and $\mathcal G$ provides the fixed graph and edge geometry. $\operatorname{ELCT}_k$ updates both states simultaneously. $H_{ij}$ is the orbital block between atoms $i$ and $j$, and the matching reverse block $H_{ji}$ uses the conjugate transpose $\dagger$.

[DeepH2 API](../networks/deeph2.md#equitorch.nn.models.deeph2.DeepH2)

## equitorch.nn.models.equiformer_v2.gaussian_rbf

### GaussianRadialBasisLayer

$$
\begin{gathered}
B_n(r)=\frac{1}{\sqrt{2\cdot3.14159}\,s_n}\exp\!\left[-\frac{(\frac{1}{r_c}ar+b-\mu_n)^2}{2s_n^2}\right],\qquad s_n=|\sigma_n|+10^{-5}
\end{gathered}
$$

This expression expands scalar distance $r$ into Gaussian basis channels indexed by $n$. $r_c$ is the normalization radius, $a,b$ are input affine parameters, $\mu_n$ and $\sigma_n$ control the center and width of each basis respectively, and the positive lower bound keeps the actual width $s_n$ nonzero.

[GaussianRadialBasisLayer API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.GaussianRadialBasisLayer)

## equitorch.nn.models.equiformer_v2.input_block

### EdgeDegreeEmbedding

$$
\begin{gathered}
h_i=\bar d^{-1}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}[f_{\rm env}(r_e)\operatorname{rad\_func}(r_e,z_s,z_t)]
\end{gathered}
$$

When no edge envelope is provided, $f_{\rm env}=1$.

This expression generates local $m=0$ coefficients for each degree from edge radial and type scalars, then inversely rotates and accumulates them into initial directional node features. $e$ ranges over edges targeting node $i$, $z_s,z_t$ are the endpoint types, and $\bar d$ is a fixed reduction divisor. $\operatorname{Lift}_{m=0}$ places the axisymmetric coefficients into the local representation.

[EdgeDegreeEmbedding API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.EdgeDegreeEmbedding)

## equitorch.nn.models.equiformer_v2.model

### EquiformerV2EnergyModel

$$
\begin{gathered}
E_b=\bar N^{-1}\sum_{i:b(i)=b}L_E(x_i)_{l=0},\qquad\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{force\_block}(x)_i
\end{gathered}
$$

This formulation defines graph energy and independent direct force prediction separately, using distinct output networks. $b$ is the graph index, $i$ is the node index, and $\bar N$ is the fixed average node count. $P_{l=1}$ extracts the vector representation, and $C_{\rm Cartesian}$ converts the chosen coefficient basis into physical XYZ coordinates.

[EquiformerV2EnergyModel API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.EquiformerV2EnergyModel)

## equitorch.nn.models.equiformer_v2.radial_function

### RadialFunction

$$
\begin{gathered}
h_0=r_e,\quad h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad y=W_Kh_K+b_K
\end{gathered}
$$

Whether hidden layers include `LayerNorm` is determined by constructor arguments, and the output layer is the actual final linear map.

This expression maps per-edge radial features $r_e$ into subsequent modulation weights; $h_k$ is the scalar vector at hidden layer $k$. $W_k,b_k$ are the channel matrix and bias of that layer, `LayerNorm` computes statistics over the hidden scalar width, and the final layer performs only a linear mapping.

[RadialFunction API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.RadialFunction)

## equitorch.nn.models.equiformer_v2.so2_ops

### SO2_Convolution

$$
\begin{gathered}
\widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
\end{gathered}
$$

When radial gating is present, $g$ is generated by `rad_func` or supplied as precomputed weights by the caller; in internal fixed-weight mode, radial gating can be omitted.

This expression first modulates the input at frequency $m$ with radial invariants $g_m$, and then mixes copies and channels within the same frequency. $\widetilde x$ combines cosine and sine components in complex notation, and $A_m,B_m$ are the real and imaginary parts of the complex weights. Zero frequency consists of real scalars and can take a separate bias.

[SO2_Convolution API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO2_Convolution)

### SO2_Linear

$$
\begin{gathered}
y_{\alpha}^{(m)}=W_m[x_{\alpha}^{(m)}\odot g_m(r)]+\mathbf1_{m=0}b_0,\qquad\alpha\in\{\cos,\sin\}
\end{gathered}
$$

The two components of a positive frequency share the same real matrix, and $g=1$ when no radial condition is declared.

This expression applies the same real matrix to both cosine and sine components of a positive frequency, with the radial gate also shared between them. $\alpha$ only indicates the component type, $W_m$ mixes copies and channels at that frequency, and bias $b_0$ enters only the invariant zero frequency.

[SO2_Linear API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO2_Linear)

## equitorch.nn.models.equiformer_v2.so3

### SO3_LinearV2

$$
\begin{gathered}
y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o
\end{gathered}
$$

This expression mixes input channels within a fixed angular degree $l$ while keeping the same matrix across all representation components. Here $i,o$ are input and output channel indices respectively, $m$ is the representation component, and bias is only permitted for $l=0$.

[SO3_LinearV2 API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO3_LinearV2)

## equitorch.nn.models.equiformer_v2.transformer_block

### FeedForwardNetwork

$$
\begin{gathered}
y=L_2\mathcal A(L_1x;x^{(0)}),\qquad \mathcal A_{\rm grid}(u)=B\operatorname{MLP}(Au)\quad\text{ (pure grid branch)}
\end{gathered}
$$

Activation selects either spectral `Gate` or the $S^2$ grid path according to configuration, and the separate scalar branch replaces or adds to $l=0$ as declared.

$L_1,L_2$ are two per-degree channel projections, $y$ is the output, and $x^{(0)}$ is the degree-zero component of the original input. When separate scalars or gates are enabled, $\mathcal A$ uses both $L_1x$ and the branch produced from $x^{(0)}$. The pure grid branch takes $u=L_1x$ as input, where $A$ synthesizes onto the grid, MLP mixes pointwise, and $B$ projects back.

[FeedForwardNetwork API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.FeedForwardNetwork)

### SO2EquivariantGraphAttention

$$
\begin{gathered}
\alpha_{eh}=\operatorname{softmax}_{e:t(e)=i}(a_h^{\mathsf T}\phi(\operatorname{Norm}(s_{eh}))),\qquad y_i=L_{\rm proj}\sum_{e:t(e)=i}D(R_e)^{-1}[\alpha_e\odot v_e]
\end{gathered}
$$

This expression generates per-head weights from local invariant features and aggregates local representation values with those weights. $e,h$ index edges and heads, $s_{eh}$ is the scoring channel vector for that head, and $a_h$ is the contraction weight. All representation components of $v_e$ share the corresponding head weight, and after inverse rotation they are summed by target node $i$.

[SO2EquivariantGraphAttention API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.SO2EquivariantGraphAttention)

### TransBlockV2

$$
\begin{gathered}
u=x+\operatorname{Drop}(\operatorname{GA}(\operatorname{Norm}_1x)),\qquad y=\operatorname{shortcut}(u)+\operatorname{Drop}(\operatorname{FFN}(\operatorname{Norm}_2u))
\end{gathered}
$$

`Drop` includes the selected per-graph stochastic depth and equivariant dropout, and `shortcut` is the identity map when channels match.

This formulation organizes attention and node feedforward as two pre-normalized residuals. $x,u,y$ are the block input, intermediate state after attention update, and block output; $\operatorname{GA}$ and $\operatorname{FFN}$ are two separate update networks; and $\operatorname{shortcut}$ handles residual matching when output channels change.

[TransBlockV2 API](../networks/equiformer_v2.md#equitorch.nn.models.equiformer_v2.TransBlockV2)

## equitorch.nn.models.equiformer_v3.envelope

### PolynomialEnvelope

$$
\begin{gathered}
f(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\\
u=\frac{r}{r_c},\\
f(r\ge r_c)=0
\end{gathered}
$$

This expression gives a distance envelope so that edge contributions vanish at the cutoff radius $r_c$. $u$ is the dimensionless distance, $p$ determines the degree of the transition polynomial and smoothness at the endpoints, and $f$ is a per-edge scalar shared across all representation components of the same edge.

[PolynomialEnvelope API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.PolynomialEnvelope)

## equitorch.nn.models.equiformer_v3.input_block

### EdgeDegreeEmbedding

$$
\begin{gathered}
h_i=\bar d^{-1}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}[f_{\rm env}(r_e)\operatorname{rad\_func}(r_e,z_s,z_t)]
\end{gathered}
$$

When no edge envelope is provided, $f_{\rm env}=1$.

This expression generates axisymmetric local coefficients from radial and type features, multiplies by the envelope, inversely rotates, and aggregates by target node. $f_{\rm env}$ controls the distance support of edges, $z_s,z_t$ are endpoint types, $\bar d$ is the fixed neighbor reduction scale, and $h_i$ is the node directional increment.

[EdgeDegreeEmbedding API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EdgeDegreeEmbedding)

## equitorch.nn.models.equiformer_v3.model

### EquiformerV3EnergyModel

$$
\begin{gathered}
E_b=\bar N^{-1}\sum_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\\
\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{force\_block}(x)_i,\\
\sigma_b=\operatorname{stress\_block}(x)_b
\end{gathered}
$$

This formulation displays three independent physical readouts on a shared backbone: degree-zero node contributions produce graph energy, $l=1$ produces direct forces, and the stress head produces a per-graph tensor. $i,b$ index nodes and graphs, $\bar N$ is the fixed energy divisor, and $P$ and $C_{\rm Cartesian}$ perform representation extraction and conversion from coefficient basis to XYZ respectively.

[EquiformerV3EnergyModel API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquiformerV3EnergyModel)

### EquiformerV3GradientModel

$$
\begin{gathered}
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\qquad\sigma_b=|\det C_b|^{-1}\frac{\partial E}{\partial\epsilon_b}
\end{gathered}
$$

This expression obtains conservative forces and stress from geometric derivatives of the actual reported energy $E$. $\mathbf r_i$ is the node position, $\epsilon_b$ is the strain of graph $b$, and $C_b$ is the row-major unit cell matrix whose absolute determinant gives the volume. The differentiation target includes the energy model's own fixed normalization scale.

[EquiformerV3GradientModel API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquiformerV3GradientModel)

## equitorch.nn.models.equiformer_v3.radial_function

### RadialFunction

$$
\begin{gathered}
h_0=r_e,\quad h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad y=W_Kh_K+b_K
\end{gathered}
$$

Whether hidden layers include `LayerNorm` is determined by constructor arguments, and the output layer is the actual final linear map.

This expression uses a scalar MLP to produce gating parameters from per-edge radial encodings; $k$ indexes hidden layers rather than angular degree. $W_k,b_k$ mix scalar channels, hidden layers apply normalization and SiLU, and the final layer output is interpreted according to the subsequent degree or frequency parameter schedule.

[RadialFunction API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.RadialFunction)

## equitorch.nn.models.equiformer_v3.so2_ops

### SO2Linear

$$
\begin{gathered}
\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m)},\quad\widetilde x^{(m)}=x_{\cos}^{(m)}+ix_{\sin}^{(m)},\qquad y^{(0)}=W_0x^{(0)}+b_0
\end{gathered}
$$

Angular degree copies and channels at each frequency form the matrix axes, and optional extra zero-frequency outputs are sliced from the $m=0$ affine result.

This expression defines an intra-frequency complex linear mapping that allows cosine and sine components to mix. $A_m,B_m$ act on all angular degree copies and channels at frequency $m$, while $W_0,b_0$ handle zero frequency. Extra scoring or activation scalars are also sliced from the zero-frequency affine output.

[SO2Linear API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.SO2Linear)

### SO2MLinear

$$
\begin{gathered}
\begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\qquad m>0
\end{gathered}
$$

Copies and channels form the input and output matrix axes.

This expression is the block matrix form of complex multiplication in the real cosine and sine basis. $m>0$ fixes the current frequency, $A_m$ mixes in-phase components, and $B_m$ mixes the two components with opposite signs. Each matrix axis includes both angular degree copies and independent channels.

[SO2MLinear API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.SO2MLinear)

## equitorch.nn.models.equiformer_v3.so3

### SO3_Linear

$$
\begin{gathered}
y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o
\end{gathered}
$$

This expression applies a channel-wise linear mapping within each $l$ block, where sharing across the $m$ dimension ensures that the $SO(3)$ action commutes with this mapping. Summation index $i$ is the input channel, $o$ is the output channel, and the trivial representation $l=0$ may carry an independent bias.

[SO3_Linear API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.SO3_Linear)

## equitorch.nn.models.equiformer_v3.stress_block

### EquivariantGraphAttentionStressHead

$$
\begin{gathered}
\sigma_b=\operatorname{Reconstruct}\!\left[\frac{1}{N_b}\sum_{i:b(i)=b}P_{l\le2}\operatorname{GA}(x)_i\right]
\end{gathered}
$$

Reconstruction consumes only $l=0,2$. The coefficient basis is declared by `coefficient_basis`, choosing from `native` or `cyclic`.

This expression takes the per-graph mean of low-degree coefficients output by attention and then reconstructs the Cartesian symmetric stress. $N_b$ is the number of nodes in graph $b$, and $P_{l\le2}$ extracts the first three degrees, of which reconstruction uses only $l=0,2$. The recovery matrix must match the actual `native`/`cyclic` input basis.

[EquivariantGraphAttentionStressHead API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquivariantGraphAttentionStressHead)

### FeedForwardNetworkStressHead

$$
\begin{gathered}
\sigma_b=\operatorname{Reconstruct}\!\left[\frac{1}{N_b}\sum_{i:b(i)=b}P_{l\le2}\operatorname{FFN}(x)_i\right]
\end{gathered}
$$

Reconstruction consumes only $l=0,2$. The coefficient basis is declared by `coefficient_basis`, choosing from `native` or `cyclic`.

This expression averages scalar and quadrupole moments produced by the node FFN over each graph and combines them into a symmetric stress tensor. $i$ is the node, $b(i)$ is its graph membership, and $N_b$ is the actual node count. $\operatorname{Reconstruct}$ reads the $l=0,2$ parts matching the declared coefficient basis.

[FeedForwardNetworkStressHead API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.FeedForwardNetworkStressHead)

## equitorch.nn.models.equiformer_v3.transformer_block

### EquivariantGraphAttention

Let $z_{eh}$ be the softcapped logits, $c_e$ be the edge envelope, and $m_{ih}$ be the detached-gradient maximum within the target group. Let $d_{\rm exp}$ and $d_{\rm weight}$ denote dropout at the exponential and normalized-weight positions respectively; then

$$
\begin{aligned}
 q_{eh}&=d_{\rm exp}\!\left[c_e\exp(z_{eh}-m_{t(e),h})\right],\\
 \alpha_{eh}&=\frac{q_{eh}}{\sum_{f:t(f)=t(e)}q_{fh}+\epsilon},\qquad
 \beta_{eh}=d_{\rm weight}[c_e\alpha_{eh}],\\
 y_i&=L_{\rm proj}\sum_{e:t(e)=i}D(R_e)^{-1}[\beta_e\odot v_e].
\end{aligned}
$$

When no envelope weights are provided, $c_e=1$. $\epsilon$ is added in the max-shifted exponential coordinates with default value $10^{-16}$, and valid groups with zero denominator return zero weights. Scalar scores and equivariant values are generated by local $SO(2)$ projections and configured activations; see [V3 Attention](../networks/equiformer_v3.md#attention) for shapes and stochastic placements.

This formulation introduces the edge envelope in both the exponential normalization and final value weights while retaining two distinct dropout positions. $e,f$ are edge indices, $h$ is the head index, $\alpha$ is the normalized weight, $\beta$ is the multiplier actually applied to the values, and $L_{\rm proj}$ mixes value channels after node aggregation.

[EquivariantGraphAttention API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.EquivariantGraphAttention)

### FeedForwardNetwork

$$
\begin{gathered}
y=L_2\mathcal A(L_1x;x^{(0)}),\qquad \mathcal A_{\rm grid}(u)=B\operatorname{MLP}(Au)\quad\text{ (pure grid branch)}
\end{gathered}
$$

Activation selects either spectral `Gate` or the $S^2$ grid path according to configuration, and the separate scalar branch replaces or adds to $l=0$ as declared.

$L_1,L_2$ are two per-degree channel projections, and $x^{(0)}$ is the degree-zero component of the original input. $\mathcal A$ additionally uses this component under separate-scalar, gate, or `gates2` configurations, whereas the pure grid configuration uses only $u=L_1x$. $A,B$ are the grid synthesis and analysis matrices respectively, MLP is evaluated at each sample point, and $y$ is the final output.

[FeedForwardNetwork API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.FeedForwardNetwork)

### TransBlockV3

$$
\begin{gathered}
u=x+\operatorname{Drop}(\operatorname{GA}(\operatorname{Norm}_1x)),\qquad y=\operatorname{shortcut}(u)+\operatorname{Drop}(\operatorname{FFN}(\operatorname{Norm}_2u))
\end{gathered}
$$

`Drop` includes the selected per-graph stochastic depth and equivariant dropout, and `shortcut` is the identity map when channels match.

This expression represents two separate pre-normalized residuals for attention and FFN, with $u$ as the intermediate node state between them. `Drop` denotes the declared stochastic regularization, and `shortcut` performs per-degree linear projection when input and output channels differ, so both terms of each residual always share the same representation and channel shape.

[TransBlockV3 API](../networks/equiformer_v3.md#equitorch.nn.models.equiformer_v3.TransBlockV3)

## equitorch.nn.models.esen.backbone

### ESENBackbone

$$
\begin{gathered}
h_0=\operatorname{degree\_embedding}(\operatorname{embedding}(Z)),\quad h_{k+1}=\operatorname{block}_k(h_k),\quad x=\operatorname{norm}(h_K)
\end{gathered}
$$

This expression shows that the node state starts from the degree-zero embedding of atomic numbers $Z$ and geometric degree embedding, passes through $K$ blocks, and undergoes final normalization. $k$ is the layer index, $h_k$ holds global spherical node coefficients, and $x$ is the final state consumed by independent readout heads.

[ESENBackbone API](../networks/esen.md#equitorch.nn.models.esen.ESENBackbone)

### EdgeDegreeEmbedding

$$
\begin{gathered}
x_i^\prime=x_i+\frac{1}{\bar d}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}(\operatorname{radial}(r_e))
\end{gathered}
$$

This expression constructs a geometric node increment from axisymmetric radial coefficients and adds it to the existing type embedding $x_i$. $D(R_e)^{-1}$ restores the local $m=0$ lift back to global coefficients, $\bar d$ is the fixed scaling divisor, and contributions from edges targeting the same node are summed.

[EdgeDegreeEmbedding API](../networks/esen.md#equitorch.nn.models.esen.backbone.EdgeDegreeEmbedding)

## equitorch.nn.models.esen.blocks

### ESENBlock

$$
\begin{gathered}
h=x+\operatorname{edge\_wise}(\operatorname{norm}_1(x)),\qquad y=h+\operatorname{atom\_wise}(\operatorname{norm}_2(h))
\end{gathered}
$$

This expression splits edge message passing and node feedforward into two residual units. $x,h,y$ are the input, state after message residual, and output respectively. The two `norm` modules have independent parameters; `edge_wise` exchanges information with graph neighbors, while `atom_wise` mixes features only within each node.

[ESENBlock API](../networks/esen.md#equitorch.nn.models.esen.ESENBlock)

### Edgewise

$$
\begin{gathered}
m_e=D_e^{-1}L_2^{\rm SO(2)}\mathcal A\!\left(L_1^{\rm SO(2)}P_MD_e[x_s\oplus x_t];r_e\right),\quad y_i=\sum_{e:t(e)=i}f_{\rm env}(r_e)m_e
\end{gathered}
$$

This expression first concatenates endpoint node channels and rotates them into the local frame, restricts frequencies, and then produces edge messages via two $SO(2)$ mappings. $P_M$ retains $|m|\le M$, $r_e$ represents radial conditioning in the local network, $f_{\rm env}$ is the distance envelope, and messages are rotated back and summed onto target node $i$.

[Edgewise API](../networks/esen.md#equitorch.nn.models.esen.blocks.Edgewise)

### GridOperation

$$
\begin{gathered}
y=P_{\rm out}\,\operatorname{network}(P_{\rm in}x,s)
\end{gathered}
$$

$x,y$ are input and output coefficients. $P_{\rm in},P_{\rm out}$ perform only storage permutation between `m_block` and `l_major`. $s$ is an optional separate scalar. Spherical synthesis, per-sample-point channel operations, and analysis are executed inside `network`, with fixed basis transformations absorbed into its projection matrices.

[GridOperation API](../networks/esen.md#equitorch.nn.models.esen.blocks.GridOperation)

## equitorch.nn.models.esen.denoising

### ESENDeNSBackbone

$$
\begin{gathered}
h_0=\operatorname{embedding}(Z)+\operatorname{ForceEmbedding}(M\mathbf F),\qquad h_{k+1}=\operatorname{block}_k(h_k)
\end{gathered}
$$

This expression adds both element type and force conditioning to the initial nodes, then updates them along standard backbone blocks. $Z$ is the atomic number, $\mathbf F$ is the physical XYZ force, and $M$ is the per-node noise mask. Internally, `ForceEmbedding` consists of directional spherical harmonics, magnitude, and per-degree projections, with the mask applied at its designated positions.

[ESENDeNSBackbone API](../networks/esen.md#equitorch.nn.models.esen.ESENDeNSBackbone)

### ESENDeNSModel

$$
\begin{gathered}
\operatorname{output}=\operatorname{ESENDeNSReadout}(\operatorname{ESENDeNSBackbone}(\mathcal G,\mathbf F,M))
\end{gathered}
$$

This expression shows that the denoising model first computes the force-conditioned shared backbone and then passes it to the independent DeNS readout. $\mathcal G$ holds the prepared graph fields, $\mathbf F$ and $M$ are per-node continuous force conditioning and discrete mask, and the final energy/force output branches are determined by the readout mode.

[ESENDeNSModel API](../networks/esen.md#equitorch.nn.models.esen.ESENDeNSModel)

### ESENDeNSReadout

$$
\begin{gathered}
\mathbf f_{\rm denoise}=C_{\rm Cartesian}P_{l=1}L(x),\qquad\mathbf f_{\rm out}=M\mathbf f_{\rm denoise}+(1-M)\mathbf f_{\rm physical}
\end{gathered}
$$

This selection formula applies to denoising mode when `noise_mask` is provided; normal mode returns physical forces, and denoising mode without a mask uses all denoising vectors. Gradient denoising position mode sets the energy used for differentiation and returned as output to zero.

This expression generates denoising vectors from global $l=1$ coefficients and selects the output branch at training positions using a per-node boolean mask. $L$ is an independent per-degree linear map, $P_{l=1}$ extracts the vector block, and $C_{\rm Cartesian}$ recovers XYZ. The three Cartesian components of the same node share $M$.

[ESENDeNSReadout API](../networks/esen.md#equitorch.nn.models.esen.ESENDeNSReadout)

## equitorch.nn.models.esen.model

### ESENHydraModel

$$
\begin{gathered}
h=\operatorname{backbone}(\mathcal G),\qquad \operatorname{output}_k=\operatorname{head}_k(h)
\end{gathered}
$$

This expression shows that multiple named output heads reuse features $h$ from a single backbone evaluation. Here $k$ is the head index rather than message layer index; each head has its own parameters and physical output domain, while derivative heads still share the geometric computation graph of this backbone.

[ESENHydraModel API](../networks/esen.md#equitorch.nn.models.esen.ESENHydraModel)

### ESENModel

$$
\begin{gathered}
\operatorname{output}(\mathcal G)=\operatorname{readout}(\operatorname{backbone}(\mathcal G))
\end{gathered}
$$

This expression splits the model into a graph-to-hidden-state `backbone` and a hidden-state-to-physical-quantity `readout`. $\mathcal G$ contains node, topology, and continuous geometry fields, and the interface between the two is the same set of canonical spherical node coefficients together with the required geometric computation graph.

[ESENModel API](../networks/esen.md#equitorch.nn.models.esen.ESENModel)

### ESENReadout

$$
\begin{gathered}
E_b=\sum_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\quad\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\quad\sigma_b=\frac{1}{|\det C_b|}\frac{\partial E}{\partial\epsilon_b}
\end{gathered}
$$

`gradient` mode differentiates energy, `direct`/`force` mode reads out Cartesian forces with an $l=1$ linear layer, and `mean` output divides total energy by the number of atoms.

In `gradient` mode, this expression first computes graph energy and then differentiates with respect to positions and strain. $x_i^{(0)}$ is the node degree-zero channel, $b(i)$ is graph membership, $C_b$ is the unit cell, and $\epsilon_b$ is the strain. Direct force mode uses a separate vector head whose output cannot be substituted for the energy gradient here.

[ESENReadout API](../networks/esen.md#equitorch.nn.models.esen.ESENReadout)

## equitorch.nn.models.esen.radial

### EnvelopedBesselBasis

$$
\begin{gathered}
R_n(r)=f_{\rm envelope}(r)\sqrt{\frac{2}{r_c^3}}\,
       \frac{\sin(\frac{1}{r_c}\omega_n r)}{\frac{r}{r_c}}
\end{gathered}
$$

$\omega_n$ is the currently stored dimensionless trainable frequency, and $r_c$ is the physical cutoff radius. If rewritten in terms of the physical frequency $\omega_n^{\rm phys}=\frac{\omega_n}{r_c}$, the corresponding prefactor of $\frac{1}{r}\sin(\omega_n^{\rm phys}r)$ is $\sqrt{\frac{2}{r_c}}$.

This expression encodes positive distances $r$ into Bessel channels with a smooth envelope. $n$ indexes the radial basis, $\omega_n$ is the current dimensionless frequency, $\frac{r}{r_c}$ is the dimensionless input, and the leading power scaling determines output normalization across different cutoff radii.

[EnvelopedBesselBasis API](../networks/esen.md#equitorch.nn.models.esen.EnvelopedBesselBasis)

### GaussianSmearing

$$
\begin{gathered}
B_n(r)=\exp[a(r-\mu_n)^2]
\end{gathered}
$$

This expression expands scalar distance with fixed centers and width. $n$ is the basis function channel, $\mu_n$ is the center, and the negative coefficient $a$ controls Gaussian decay. Each edge distance independently produces a full row of basis values.

[GaussianSmearing API](../networks/esen.md#equitorch.nn.models.esen.radial.GaussianSmearing)

## equitorch.nn.models.esen.rank2

### ESENRank2Head

$$
\begin{gathered}
u_e=\operatorname{Norm}\!\left(\sum_{l,m}x_{t(e),mc}^{(l)}Y^l_m(\widehat{\mathbf r}_e)\right),\\
s=\operatorname{Aggregate}(\operatorname{MLP}_0(u_e)),\\
q_m=\operatorname{Aggregate}(\operatorname{MLP}_2(u_eY^2_m)),\\
T=\operatorname{Reconstruct}(s,q)
\end{gathered}
$$

This formulation corresponds to `decompose` mode; non-decomposed mode generates the tensor from $u_e(r_e\otimes r_e)$ via a scalar MLP and node/graph reduction. Whether the MLP sits at the edge level or node level is declared by `edge_level_mlp`.

This expression contracts edge spherical harmonics with node coefficients into channel quantities $u_e$, then forms scalar $s$ and five quadrupole components $q_m$ respectively, and finally recovers tensor $T$. $l,m,c$ are angular degree, representation component, and channel, and `Aggregate` encompasses the actual node and graph reductions. Component-wise nonlinear MLPs generally do not preserve the rotation transformation law of quadrupoles, and linear reconstruction cannot eliminate that defect.

[ESENRank2Head API](../networks/esen.md#equitorch.nn.models.esen.ESENRank2Head)

## equitorch.nn.models.esen.so2

### ESENSO2Convolution

$$
\begin{gathered}
\widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
\end{gathered}
$$

When radial gating is present, $g$ is generated by `rad_func` or supplied as precomputed weights by the caller; in internal fixed-weight mode, radial gating can be omitted.

This expression applies radial input gating and a complex linear mapping at each local frequency, serving as the basic unit in eSEN double convolution. $\widetilde x^{(m)}$ combines cosine and sine components, $A_m,B_m$ mix degree copies and channels at the same frequency, and $b_0$ enters only zero frequency.

[ESENSO2Convolution API](../networks/esen.md#equitorch.nn.models.esen.ESENSO2Convolution)

## equitorch.nn.models.fairchem.dataset_head

### DatasetExpertHead

Dataset labels select one-hot expert coefficients for the head parameters. $a_{bp}$ is the coefficient selecting expert $p$ for graph $b$, and outputs then select graph rows or node rows according to the dataset namespace.

$$
 y_{b,d}=\mathbf1_{\operatorname{dataset}(b)=d}\operatorname{head}_{W_b}(h)_b,
 \qquad W_b=\sum_pa_{bp}W_p.
$$

Node masks are broadcast by graph membership. Exported instances evaluate the selected namespace, while remaining namespaces are filled with NaN by convention.

This expression selects expert parameters according to each graph's dataset label and writes the result into the corresponding dataset namespace. $b,d,p$ are the graph, dataset name, and expert index respectively, and $a_{bp}$ is the one-hot routing coefficient. $W_b$ is the blended matrix actually executed, and masks for node outputs are broadcast by graph membership.

[DatasetExpertHead API](../networks/fairchem.md#equitorch.nn.models.fairchem.DatasetExpertHead)

### DatasetSharedHead

All datasets consume the same set of head parameters $W$, whose trainability is declared by the actual parameters, while labels control the output row mask.

$$
 y_{b,d}=\mathbf1_{\operatorname{dataset}(b)=d}\operatorname{head}_{W}(h)_b.
$$

Graph and node rows use the declared `output_domains`; see [Dataset Readout](../networks/fairchem.md#datasets) for namespaces and export rules.

This expression shares the same set of head parameters $W$ across all datasets, with labels only determining which namespace an output row enters. $b$ is the graph index, $d$ is the dataset name, the indicator function evaluates to zero on unselected rows, and node rows use the same selection as their parent graph.

[DatasetSharedHead API](../networks/fairchem.md#equitorch.nn.models.fairchem.DatasetSharedHead)

## equitorch.nn.models.fairchem.dataset_model

### DatasetExpertModel

$$
 h=\operatorname{backbone}(\mathcal G),\qquad
 y=\operatorname{head}(\mathcal G,h).
$$

Dataset labels are graph inputs, while output domains, parameter selection, and geometric derivative targets are evaluated according to the registered head's configuration. This composition connects a single backbone with a named readout, and the concrete physical targets are defined by the corresponding head entry.

This expression connects one backbone evaluation with a dataset readout composition. $\mathcal G$ carries geometry, graph membership, and dataset labels simultaneously; $h$ is the shared hidden state; and the head selects parameters, output naming, and graph/node row domains according to its own configuration.

[DatasetExpertModel API](../networks/fairchem.md#equitorch.nn.models.fairchem.DatasetExpertModel)

## equitorch.nn.models.fairchem.embedding

### ChgSpinEmbedding

$$
\begin{gathered}
E(q)=\begin{cases}[\sin(2\pi Wq),\cos(2\pi Wq)],&\mathrm{pos\_emb},\\Wq+b,&\mathrm{lin\_emb},\\T[q],&\mathrm{rand\_emb}.\end{cases}
\end{gathered}
$$

Positional encoding for spin sets output to zero when $q=0$, linear spin encoding first replaces zero values with $-100$, and categorical encoding consumes prepared integer indices.

This expression lists three scalar condition representations: continuous periodic encoding, continuous linear encoding, and discrete categorical lookup. $q$ is the charge or spin condition of a single graph, $W,b$ are learned parameters, and $T$ is the category table. The concatenation axis of sin/cos is the output channel axis, not spatial vector components.

[ChgSpinEmbedding API](../nn/scalar_conditions.md#equitorch.nn.models.fairchem.embedding.ChgSpinEmbedding)

### EdgeDegreeEmbedding

$$
\begin{gathered}
x_i^\prime=x_i+\bar d^{-1}\sum_{e:t(e)=i}D(R_e)^{-1}\operatorname{Lift}_{m=0}(\operatorname{rad\_func}(r_e,z_s,z_t))
\end{gathered}
$$

This expression inversely rotates local zero-frequency coefficients generated from radial and type conditions and adds them as an increment to nodes. $i$ is the target node, $e$ is its incoming edge, $z_s,z_t$ are ordered type labels, and $\bar d$ is a fixed scaling. The inverse matrix passed by the caller may already incorporate the edge envelope.

[EdgeDegreeEmbedding API](../networks/fairchem.md#equitorch.nn.models.fairchem.EdgeDegreeEmbedding)

## equitorch.nn.models.fairchem.escn_md

### GradRegressConfig

$$
\begin{gathered}
\mathbf F=\begin{cases}f_{\rm direct}(h),&\mathrm{direct\_forces},\\-\nabla_{\mathbf r}E,&\mathrm{forces},\end{cases}\qquad\sigma=\frac{1}{V}\frac{\partial E}{\partial\epsilon},\quad H=\nabla_{\mathbf r}^2E
\end{gathered}
$$

The configuration determines which physical outputs are requested and whether direct prediction branches are used, and the concrete model executes according to these flags.

This formulation shows how regression configuration chooses between direct prediction and energy derivatives, and determines whether stress and Hessian are requested. $h$ denotes backbone coefficients, $E$ is the corresponding physical derivative target, $\epsilon$ is strain, $V$ is volume, and $H$ here is the positional energy Hessian rather than a Hamiltonian.

[GradRegressConfig API](../networks/fairchem.md#equitorch.nn.models.fairchem.GradRegressConfig)

### eSCNMDBackbone

$$
\begin{gathered}
h_0=\operatorname{degree\_embedding}(\operatorname{embedding}(Z,c)),\\
h_{k+1}=\operatorname{balance\_channels}(\operatorname{block}_k(h_k)),\\
x=\operatorname{norm}(h_K)
\end{gathered}
$$

This formulation summarizes UMA node initialization, block-wise updates, channel-sum balancing, and final normalization. $Z,c$ are atomic numbers and graph-level invariant conditions, and $k$ is the residual block index. `balance_channels` enforces a charge/spin sum constraint on designated degree-zero channels of each graph.

[eSCNMDBackbone API](../networks/fairchem.md#equitorch.nn.models.fairchem.eSCNMDBackbone)

## equitorch.nn.models.fairchem.escn_md_block

### Edgewise

$$
\begin{gathered}
y_i=\sum_{e:t(e)=i}D(R_e)^{-1}L_2^{\rm SO(2)}\mathcal A\!\left(L_1^{\rm SO(2)}P_MD(R_e)[x_s\oplus x_t];r_e\right)
\end{gathered}
$$

The envelope can be absorbed into the inverse rotation matrix; checkpoint chunking splits along the edge domain and then sums onto node outputs.

This expression processes concatenated endpoint features in the edge-local coordinate frame, then inversely rotates and accumulates node messages. $P_M$ is frequency truncation, $L_1,L_2$ are local $SO(2)$ channel mappings, and $r_e$ is the radial scalar condition. Because the inverse matrix may include the edge envelope, it can no longer be treated as an unweighted pure rotation.

[Edgewise API](../networks/fairchem.md#equitorch.nn.models.fairchem.Edgewise)

### GridAtomwise

$$
\begin{gathered}
y=B\operatorname{grid\_mlp}(Ax)
\end{gathered}
$$

This expression executes a channel MLP inside each node via a spherical grid. $A$ synthesizes band-limited coefficients $x$ into sampled values, $B$ analyzes grid outputs back into coefficients, and `grid_mlp` mixes channels without mixing nodes. Finite quadrature error is jointly determined by the grid and the nonlinearity.

[GridAtomwise API](../networks/fairchem.md#equitorch.nn.models.fairchem.GridAtomwise)

### SpectralAtomwise

$$
\begin{gathered}
y=L_2\operatorname{Gate}(L_1x;\operatorname{scalar\_mlp}(x^{(0)}))
\end{gathered}
$$

This expression updates nodes in the spectral domain using two per-degree linear layers, with higher-degree gates generated from the degree-zero component $x^{(0)}$ of the original input. $L_1,L_2$ mix channels within the same angular degree, and `Gate` applies the same real gate to all representation components of the same degree, thus requiring no spherical sampling.

[SpectralAtomwise API](../networks/fairchem.md#equitorch.nn.models.fairchem.SpectralAtomwise)

### eSCNMD_Block

$$
\begin{gathered}
u=x+\operatorname{edge\_wise}(\operatorname{norm}_1(x)+\operatorname{Lift}_0c_{\rm system}),\qquad y=u+\operatorname{atom\_wise}(\operatorname{norm}_2u)
\end{gathered}
$$

This formulation injects the graph condition $c_{\rm system}$ into node degree zero before the message branch while retaining two residuals for message passing and feedforward. $\operatorname{Lift}_0$ writes only to the trivial scalar block, $u$ is the global node state after edge messages, and the second `norm` has parameters independent of the first `norm`.

[eSCNMD_Block API](../networks/fairchem.md#equitorch.nn.models.fairchem.eSCNMD_Block)

## equitorch.nn.models.fairchem.escn_moe

### eSCNMDMoeBackbone

$$
\begin{gathered}
a_b=\operatorname{router}(Z_b,q_b,s_b,d_b),\quad W_b^{(k)}=\sum_pa_{bp}W_p^{(k)},\quad h_{k+1}=\operatorname{block}_k(h_k;W_b^{(k)})
\end{gathered}
$$

This expression first generates expert coefficients from each system's elements/composition and graph conditions, then blends parameters of each layer in weight space. $b,p,k$ index systems, experts, and layers; $q_b,s_b,d_b$ denote charge, spin, and dataset conditions respectively. Related rows of the same system share $W_b^{(k)}$.

[eSCNMDMoeBackbone API](../networks/fairchem.md#equitorch.nn.models.fairchem.eSCNMDMoeBackbone)

## equitorch.nn.models.fairchem.expert_merge

### ExpertMergeGuard

$$
\begin{gathered}
c(\mathcal D)=c_{\rm exported},\qquad W_{\rm merged}=\sum_pa_p(c_{\rm exported})W_p
\end{gathered}
$$

Verifies that routing conditions such as charge, spin, dataset, and composition of the current input match the exported conditions, checking either exact composition or composition ratios according to the source policy.

This expression describes expert export under fixed routing conditions: only when the current conditions match the exported conditions does the merged matrix represent the original routing function. $c(\mathcal D)$ gathers the conditions and composition constraints actually used, $a_p$ are the expert coefficients under those conditions, and $W_p$ are the expert parameters.

[ExpertMergeGuard API](../networks/fairchem.md#equitorch.nn.models.fairchem.expert_merge.ExpertMergeGuard)

## equitorch.nn.models.fairchem.heads

### Linear_Energy_Head

$$
\begin{gathered}
E_b=\operatorname{reduce}_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)})
\end{gathered}
$$

This expression maps node degree-zero channels to atomic scalar contributions and reduces them to graph energies. $i$ is the node, $b(i)$ is its graph membership, and `energy_block` processes only degree-zero channels. `reduce` chooses `sum` or `mean` normalized by the actual node count.

[Linear_Energy_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.Linear_Energy_Head)

### Linear_Force_Head

$$
\begin{gathered}
\mathbf F_i=C_{\rm Cartesian}P_{l=1}L(x_i)
\end{gathered}
$$

This expression directly predicts physical vectors from full node coefficients. $L$ is a per-degree channel projection, $P_{l=1}$ extracts the 3D vector representation, and $C_{\rm Cartesian}$ recovers XYZ according to the specified coefficient basis. This head has different parameters and physical constraints from the energy-gradient route.

[Linear_Force_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.Linear_Force_Head)

### MLP_EFS_Head

First maps node degree zero to atomic contributions, distinguishing unnormalized energy from reported energy:

$$
 E_b^{part}=\sum_{i\in b}\operatorname{MLP}(x_i^{(0)}),\qquad
 E_b^{report}=E_b^{part}\ \mathrm{or}\ \frac{E_b^{part}}{n_b}.
$$

$b$ is the graph, $i$ is the node, and $n_b$ is the number of nodes in that graph. The MLP reads node degree-zero features $x_i^{(0)}$ and sums over the graph to yield $E_b^{\rm part}$ used for differentiation, while the reported energy $E_b^{\rm report}$ can be either summed or averaged.

`sum`/`mean` determines the reported value, while physical derivatives always use the energy unnormalized by node count. For declared force and stress configurations, the differentiation targets are

$$
 F_i=-\frac{\partial\sum_bE_b^{part}}{\partial r_i},\qquad
 \sigma_b=\frac{1}{V_b}\frac{\partial\sum_qE_q^{part}}{\partial\epsilon_b}.
$$

See [Standalone Physical Heads](../networks/fairchem.md#readout) for scalar reporting, positional forces, stress, and their graph lifetimes.

These two sets of equations distinguish the reported value of graph energy from the differentiation target, preventing `mean` reduction from altering the scale of physical derivatives. $n_b$ is the graph node count, $E_b^{part}$ is the unnormalized sum of atomic contributions, $i,b,q$ index nodes and graphs, and $V_b$ and $\epsilon_b$ are volume and graph strain.

[MLP_EFS_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.MLP_EFS_Head)

## equitorch.nn.models.fairchem.layer_norm

### EquivariantDegreeLayerScale

$$
\begin{gathered}
y^{(l)}_{mc}=\gamma_{lc}x^{(l)}_{mc},\qquad\gamma_{0c}^{\rm init}=1,\quad\gamma_{lc}^{\rm init}=(sl)^{-\frac{1}{2}}\quad(l>0)
\end{gathered}
$$

The actual forward pass uses the stored `affine_weight`, independent for each degree and channel.

This expression scales node coefficients by a real parameter per degree and per channel. $l,m,c$ are the angular degree, representation component, and channel respectively, and $s$ is the initialization scale parameter. All $m$ for the same $(l,c)$ share $\gamma_{lc}$, whose initial value is not equal to its actual value after training.

[EquivariantDegreeLayerScale API](../networks/fairchem.md#equitorch.nn.models.fairchem.EquivariantDegreeLayerScale)

## equitorch.nn.models.fairchem.model

### FairchemEnergyModel

$$
\begin{gathered}
E_b=\operatorname{reduce}_{i:b(i)=b}\operatorname{energy\_block}(x_i^{(0)}),\qquad\mathbf F_i=C_{\rm Cartesian}P_{l=1}\operatorname{direct\_force\_head}(x_i)
\end{gathered}
$$

Energy `reduce` is `sum` or `mean`, and direct forces are enabled according to the `direct_forces` configuration.

This formulation connects graph energy reduction with an optional independent vector head; the two outputs share the backbone but not readout parameters. $x_i^{(0)}$ is the degree-zero channel, $P_{l=1}$ is vector block extraction, $C_{\rm Cartesian}$ recovers physical coordinates, and the graph index is given by $b(i)$.

[FairchemEnergyModel API](../networks/fairchem.md#equitorch.nn.models.fairchem.FairchemEnergyModel)

### FairchemGradientModel

The model first sets up AD for positions and any required unit cells, then connects the backbone and `MLP_EFS_Head`. Using $E^{part}$ defined by that head and letting $E_{total}^{part}=\sum_bE_b^{part}$, the configured physical quantities are

$$
 \begin{aligned}
 F_i&=-\frac{\partial E_{total}^{part}}{\partial r_i},\\
 \sigma_b&=|\det A_b|^{-1}\frac{\partial E_{total}^{part}}{\partial\epsilon_b},\\
 H_{ij}&=\frac{\partial^2E_{total}^{part}}{\partial r_i\partial r_j}.
 \end{aligned}
$$

`mean` reduction applies to the returned energy, whereas the scalar target for geometric derivatives remains the unnormalized sum above.

This formulation connects the unnormalized scalar target $E_{total}^{part}$ to positional forces, stress, and the positional Hessian. $i,j$ refer to node position degrees of freedom, $b$ refers to the graph, $A_b$ is the unit cell, and $\epsilon_b$ is the strain. Each end of the Hessian carries a position vector axis.

[FairchemGradientModel API](../networks/fairchem.md#equitorch.nn.models.fairchem.FairchemGradientModel)

## equitorch.nn.models.fairchem.mole

### MOLE

$$
\begin{gathered}
y_n=\left(\sum_pa_{b(n),p}W_p\right)x_n+b
\end{gathered}
$$

This expression applies to the current input row $n$ the expert-blended matrix of its owning system, with bias $b$ shared across experts. $p$ is the expert index, $a_{b(n),p}$ are the system coefficients, and $b(n)$ here denotes row-to-system routing, not to be confused with the trailing bias symbol.

[MOLE API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLE)

### MOLEDGL

$$
\begin{gathered}
y_n=x_n\left(\sum_pa_{b(n),p}W_p\right)^{\mathsf T}+b
\end{gathered}
$$

This expression right-multiplies row-vector-stored inputs by the transpose of the blended matrix, implementing the same linear function as output-first weights. $n$ is the current routed row, $p$ is the expert, $a_{b(n),p}$ is shared within the system, and the trailing $b$ is an output bias invariant across experts.

[MOLEDGL API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLEDGL)

### MOLEGlobals

$$
\begin{gathered}
\mathcal R=(A,\{n_b\}_{b=1}^B,o),\quad A\in\mathbb R^{B\times P},\quad g_b=\sum_{q<b}n_q
\end{gathered}
$$

This formulation stores expert coefficients, contiguous row counts, and the current chunk offset for a single execution as routing metadata. The axes of $A$ are systems $B$ and experts $P$; $n_b$ is the system count in the current node or edge row domain; $g_b$ is the start of system $b$ in the full row domain, with $q$ enumerating prior systems; and $o$ is the start of the current chunk in the full row domain. Intersecting each system segment with the current chunk and subtracting $o$ from the endpoints gives in-chunk coordinates.

[MOLEGlobals API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLEGlobals)

### MOLERouting

$$
\begin{gathered}
W_b=\sum_pA_{bp}W_p,\qquad n_b=|\{j\in\mathcal J:b(j)=b\}|
\end{gathered}
$$

$A_{bp}$ is the mixing coefficient of system $b$ for expert $p$, $W_p$ is that expert's weights, and $W_b$ is the blended matrix. $\mathcal J$ is the contiguous row domain consumed by the current projection, $j$ is a row in it, and $n_b$ records the number of rows belonging to system $b$, which may correspond to either the node domain or the edge domain.

[MOLERouting API](../networks/fairchem.md#equitorch.nn.models.fairchem.mole.MOLERouting)

### MOLE_SO2Linear

$$
\begin{gathered}
\widetilde y_n^{(m)}=\left(\sum_pa_{b(n),p}W_p^{(m)}\right)\widetilde x_n^{(m)}
\end{gathered}
$$

This expression blends expert $SO(2)$ weights per system within each frequency $m$, then applies them to the local coefficients of the current row. $\widetilde x$ denotes the cosine/sine complex notation, $n$ is the routed row used by node or edge projection, and the matrix axes cover copies and channels at that frequency.

[MOLE_SO2Linear API](../networks/fairchem.md#equitorch.nn.models.fairchem.MOLE_SO2Linear)

## equitorch.nn.models.fairchem.radial

### GaussianSmearing

$$
\begin{gathered}
B_n(r)=\exp[a(r-\mu_n)^2]
\end{gathered}
$$

This expression expands scalar distance in fixed Gaussian channels. $n$ indexes centers $\mu_n$, and negative $a$ controls the decay width over squared distance. Here $B_n$ is a basis function value, not to be confused with the batch graph count $B$.

[GaussianSmearing API](../networks/fairchem.md#equitorch.nn.models.fairchem.GaussianSmearing)

### PolynomialEnvelope

$$
\begin{gathered}
f(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\\
u=\frac{r}{r_c},\\
f(r\ge r_c)=0
\end{gathered}
$$

This expression defines a polynomial envelope over dimensionless distance, where $p$ controls the transition order and $r_c$ is the external physical cutoff scale. The forward pass of this UMA wrapper directly consumes $u=\frac{r}{r_c}$ prepared by the caller, so the zero region is evaluated by checking input $u\ge 1$.

[PolynomialEnvelope API](../networks/fairchem.md#equitorch.nn.models.fairchem.PolynomialEnvelope)

### RadialMLP

$$
\begin{gathered}
h_0=r_e,\quad h_{k+1}=\operatorname{SiLU}(\operatorname{LayerNorm}(W_kh_k+b_k)),\quad y=W_Kh_K+b_K
\end{gathered}
$$

Whether hidden layers include `LayerNorm` is determined by constructor arguments, and the output layer is the actual final linear map.

This expression maps radial invariant features into modulation parameters needed for local convolution. $h_k$ is the hidden scalar vector, $k$ is the network layer index, $W_k,b_k$ are per-layer parameters, and the final $y$ preserves edge rows while changing the trailing weight channel width.

[RadialMLP API](../networks/fairchem.md#equitorch.nn.models.fairchem.RadialMLP)

## equitorch.nn.models.fairchem.so2_layers

### SO2_Convolution

$$
\begin{gathered}
\widetilde x^{(m),\prime}=\widetilde x^{(m)}\odot g_m(r),\quad\widetilde y^{(m)}=(A_m+iB_m)\widetilde x^{(m),\prime},\quad y^{(0)}=W_0x^{(0),\prime}+b_0
\end{gathered}
$$

When radial gating is present, $g$ is generated by `rad_func` or supplied as precomputed weights by the caller; in internal fixed-weight mode, radial gating can be omitted.

This expression multiplies by a radial gate and then executes a complex-weight mapping inside a local frequency block. $m$ is frequency, $g_m$ is shared across the same cosine/sine copy, $A_m,B_m$ mix intra-frequency copies and channels, and the zero-frequency real linear layer carries a separate bias.

[SO2_Convolution API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_Convolution)

### SO2_Linear

$$
\begin{gathered}
y_{\alpha}^{(m)}=W_m[x_{\alpha}^{(m)}\odot g_m(r)]+\mathbf1_{m=0}b_0,\qquad\alpha\in\{\cos,\sin\}
\end{gathered}
$$

The two components of a positive frequency share the same real matrix, and $g=1$ when no radial condition is declared.

This expression uses a constrained real-weight mapping in which the same $W_m$ acts separately on cosine and sine without producing complex mixing between them. $\alpha$ indexes the two component types, $g_m$ is the optional radial real gate, and bias exists only in the trivial zero frequency.

[SO2_Linear API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_Linear)

### SO2_m_Conv

$$
\begin{gathered}
\begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\qquad m>0
\end{gathered}
$$

Copies and channels form the input and output matrix axes.

This expression is the real-matrix expansion of a single positive-frequency convolution, with $m$ fixing the current frequency. The input and output axes of $A_m,B_m$ are jointly formed by angular degree copies and channels at that frequency, and the sign structure ensures the mapping commutes with local $SO(2)$ rotations.

[SO2_m_Conv API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_m_Conv)

### SO2_m_Conv_Block

$$
\begin{gathered}
\widetilde y^{(m)}=\operatorname{stopgrad}(W_{\rm snapshot}^{(m)})\widetilde x^{(m)}
\end{gathered}
$$

The snapshot is copied during preparation or explicit `refresh_cache`; the forward pass consumes the detached actual complex weights, and weight gradients follow the source snapshot contract.

This expression performs intra-frequency mapping with a saved actual complex-weight snapshot. $W_{\rm snapshot}^{(m)}$ is the matrix copied at preparation or refresh, and `stopgrad` indicates that the current forward pass does not propagate gradients back to its source weights while input coefficients $\widetilde x^{(m)}$ retain derivative connections.

[SO2_m_Conv_Block API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO2_m_Conv_Block)

## equitorch.nn.models.fairchem.so3

### SO3_Linear

$$
\begin{gathered}
y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o
\end{gathered}
$$

This expression shares a channel matrix across representation components within each angular degree. Summation index $i$ and output index $o$ are channels, $m$ is the representation component of that degree, and $b_o$ enters only the degree-zero trivial representation.

[SO3_Linear API](../networks/fairchem.md#equitorch.nn.models.fairchem.SO3_Linear)

## equitorch.nn.models.fairchem.stress_head

### MLP_Stress_Head

$$
\begin{gathered}
s_b=\operatorname{reduce}_{i\in b}\operatorname{scalar\_block}(x_i^{(0)}),\\
q_b=\operatorname{reduce}_{i\in b}P_{l=2}L_2(x_i),\\
\sigma_b=\operatorname{Reconstruct}(s_b,q_b)
\end{gathered}
$$

This expression extracts scalars and quadrupoles from nodes separately, reduces them by graph, and reconstructs a symmetric tensor. $s_b$ is the scalar coefficient corresponding to the trace, $q_b$ is the 5D traceless coefficient, $L_2$ is a per-degree projection, and `Reconstruct` recovers the Cartesian stress from both representations.

[MLP_Stress_Head API](../networks/fairchem.md#equitorch.nn.models.fairchem.MLP_Stress_Head)

## equitorch.nn.models.ggnn.atomic_reduce

### AtomicReduce

$$
\begin{gathered}
e_i=s_{z_i}L_2L_1(x_i)+b_{z_i},\qquad E_b=\sum_{i:b(i)=b}e_i
\end{gathered}
$$

This expression first maps node features linearly to atomic energies, then applies per-species scaling and shifting. $z_i$ is the model type index, $s_z,b_z$ are type parameters, there is no extra nonlinearity between $L_1$ and $L_2$, and the final summation runs only over the node axis within each graph.

[AtomicReduce API](../networks/ggnn.md#equitorch.nn.models.ggnn.AtomicReduce)

## equitorch.nn.models.ggnn.convolution

### IntegratedConv

$$
\begin{gathered}
y_i=\bar d^{-1}\sum_{e:t(e)=i}\operatorname{TP}(x_{s(e)},Y_e;\operatorname{weight\_nn}(r_e))
\end{gathered}
$$

This expression takes a radially weighted tensor product between the sender node and edge directional spherical harmonics to produce target node messages. $e,i$ are edges and nodes, $Y_e$ is the directional representation, $r_e$ denotes the expanded radial input, and $\bar d$ is the actual scalar denominator. Output copies from independent paths can subsequently be mixed by linear layers.

[IntegratedConv API](../networks/ggnn.md#equitorch.nn.models.ggnn.IntegratedConv)

## equitorch.nn.models.ggnn.edge_embedding

### BesselBasis

$$
\begin{gathered}
B_n(r)=\frac{2}{r_c}\frac{1}{r}\sin(\omega_n r),\qquad
 \omega_n^{\rm init}=\frac{1}{r_c}n\pi
\end{gathered}
$$

$\omega_n$ is the current `coeffs`, held as a trainable parameter when `trainable_coeff=True` and stored as a fixed buffer when `False`. Distance satisfies $r>0$, and zero distance follows the executed direct-quotient definition.

This expression expands positive distances $r$ into radially oscillating channels, where $n$ is the basis function index. $r_c$ is the length scale, $\omega_n$ is the current physical frequency rather than a fixed initialization index, $\frac{1}{r_c}n\pi$ specifies only the initial value, and the direct-quotient formula requires $r>0$.

[BesselBasis API](../networks/ggnn.md#equitorch.nn.models.ggnn.BesselBasis)

### EdgeEmbedding

$$
\begin{gathered}
R_e=B(\|\mathbf r_e\|)f_{\rm cut}(\|\mathbf r_e\|),\qquad a_e=\operatorname{SphericalEncoding}(\mathbf r_e)
\end{gathered}
$$

This expression constructs complementary distance invariants $R_e$ and directional coefficients $a_e$ from the same edge vector. $B$ is the radial basis, $f_{\rm cut}$ is the envelope, and $Y$ denotes spherical harmonics. The unit-direction formula corresponds to `normalize_sph=True`, while disabling it uses the corresponding homogeneous polynomials for angular features.

[EdgeEmbedding API](../networks/ggnn.md#equitorch.nn.models.ggnn.EdgeEmbedding)

### PolynomialCutoff

$$
\begin{gathered}
f(r)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}-\frac{1}{2}p(p+1)u^{p+2},\qquad u=\frac{r}{r_c}
\end{gathered}
$$

This expression gives the distance polynomial used by GGNN, where $u$ is the dimensionless distance and $p$ is the exponent parameter. This wrapper does not actively clamp values outside $r_c$ to zero, so the polynomial continuation of the formula together with the input neighbor graph determines the actual support domain of edges.

[PolynomialCutoff API](../networks/ggnn.md#equitorch.nn.models.ggnn.PolynomialCutoff)

### SphericalEncoding

$$
\begin{gathered}
h_{lm}(\mathbf r)=\begin{cases}Y^l_m(\widehat{\mathbf r}),&\text{normalize=True},\\ \|\mathbf r\|^lY^l_m(\widehat{\mathbf r}),&\text{normalize=False}.\end{cases}
\end{gathered}
$$

This expression maps physical directions to real spherical harmonic coefficients indexed by $(l,m)$. $l$ is the angular degree and $m$ is the component within that degree. When `normalize=True`, it depends only on the unit direction; when `False`, it outputs the corresponding homogeneous function $r^lY_m^l(\widehat r)$.

[SphericalEncoding API](../networks/ggnn.md#equitorch.nn.models.ggnn.SphericalEncoding)

### XPLORCutoff

$$
\begin{gathered}
f(r)=\begin{cases}1,&r<r_{\rm on},\\\dfrac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3},&r\ge r_{\rm on}.\end{cases}
\end{gathered}
$$

The GGNN wrapper uses `truncate=False`, preserving polynomial continuation.

This expression keeps edge weights equal to one below the inner scale $r_{\rm on}$ and uses a squared-distance polynomial thereafter. $r_c$ is the outer zero-crossing scale, and GGNN's `truncate=False` retains its continuation beyond $r_c$, so the edge domain remains bounded by graph preparation.

[XPLORCutoff API](../networks/ggnn.md#equitorch.nn.models.ggnn.XPLORCutoff)

## equitorch.nn.models.ggnn.equivariant_gate

### EquivariantGate

$$
\begin{gathered}
y=\phi_s(s)\oplus[\phi_g(g)\odot v]
\end{gathered}
$$

This expression splits the input into ordinary scalars $s$, separate gate slots $g$, and higher-degree values $v$, then activates and multiplies them. $\phi_s,\phi_g$ include the declared second-moment scaling; all representation components of a higher-degree copy share the same gate; and gate slots are consumed in the output.

[EquivariantGate API](../networks/ggnn.md#equitorch.nn.models.ggnn.EquivariantGate)

## equitorch.nn.models.ggnn.feed_foward

### FeedForward

$$
\begin{gathered}
y=x+L_2\operatorname{Gate}(L_1x)
\end{gathered}
$$

This expression produces a representation-preserving residual increment via a gated mapping inside each node. $L_1$ generates hidden values and gate slots, `Gate` activates scalars and scales higher-degree blocks, $L_2$ restores the output copy width, and the original input $x$ is retained at the outer level.

[FeedForward API](../networks/ggnn.md#equitorch.nn.models.ggnn.FeedForward)

## equitorch.nn.models.ggnn.force_output

### ForceStressOutputFromEdge

$$
\begin{gathered}
g_e=\frac{\partial E}{\partial\mathbf r_e},\quad\mathbf F_i=\sum_{e:\,\mathrm{edge}[0,e]=i}g_e-\sum_{e:\,\mathrm{edge}[1,e]=i}g_e,\quad\sigma_b=\frac{1}{V_b}\sum_{e\in b}\mathbf r_e\otimes g_e
\end{gathered}
$$

When `symmetrize=True`, the symmetric part of the tensor is taken before dividing by volume, and endpoint directions follow GGNN's current graph convention.

This formulation assembles positional forces and stress from energy gradients with respect to edge displacements. $g_e$ is the edge gradient, $i,b$ are the node and graph, and $\mathbf r_e$ is the neighbor-minus-center edge vector. Forces take opposite signs at the two endpoints, and $V_b$ is the signed unit cell determinant actually used by this wrapper.

[ForceStressOutputFromEdge API](../networks/ggnn.md#equitorch.nn.models.ggnn.ForceStressOutputFromEdge)

## equitorch.nn.models.ggnn.interaction_blocks

### InteractionBlock

$$
\begin{gathered}
u=\mathcal A\!\left(L_2\operatorname{Conv}(L_1x)+\operatorname{sc}(x)\right),\qquad y=\operatorname{FeedForward}(u)
\end{gathered}
$$

This formulation adds a self-connection onto the linearly projected directional convolution, followed by a node nonlinearity and optional feedforward. $x,u,y$ are input, intermediate state, and output; `sc` is the linear self-connection from original node features to current output; and $L_1,L_2$ sit before and after the convolution respectively.

[InteractionBlock API](../networks/ggnn.md#equitorch.nn.models.ggnn.InteractionBlock)

## equitorch.nn.models.ggnn.linear

### Linear

$$
\begin{gathered}
y=\operatorname{Route}\!\left(\bigoplus_{l,p}s_{lp}W^{lp}x^{lp}\right)+\operatorname{Route}_0(b)
\end{gathered}
$$

This expression mixes copies with the same $(l,p)$ label first and then routes to the full output representation. $s_{lp}$ is the normalization scale for that block, $W^{lp}$ is the learned matrix, `Route` zero-pads output blocks lacking input paths, and $\operatorname{Route}_0$ places bias only into trivial scalars.

[Linear API](../networks/ggnn.md#equitorch.nn.models.ggnn.Linear)

## equitorch.nn.models.ggnn.model

### EquFlash

$$
\begin{gathered}
x_0=\operatorname{NodeEmbedding}(Z),\quad x_{k+1}=\operatorname{Interaction}_k(x_k),\quad E=\operatorname{AtomicReduce}(x_K)
\end{gathered}
$$

This formulation describes the complete chain of EquFlash from model type embedding and stacked interaction layers to atomic energy reduction. $Z$ denotes species input, $k$ is the interaction layer index, $x_k$ are canonical node features, and $E$ is the scalar energy summed per graph.

[EquFlash API](../networks/ggnn.md#equitorch.nn.models.ggnn.EquFlash)

## equitorch.nn.models.ggnn.model_v2

### EquFlashV2

$$
\begin{gathered}
x_0=\operatorname{embedding}(Z),\quad x_{k+1}=\operatorname{block}_k(x_k),\quad E_b=\sum_{i:b(i)=b}\operatorname{readout}(x_i)
\end{gathered}
$$

This formulation represents the embedding, layer-wise updates, and graph energy readout of EquFlashV2. $k$ is the layer index, $i,b$ are the node and graph, `block` contains the selected interaction and configured feedforward composition, and `readout` produces atomic contributions from the final node features.

[EquFlashV2 API](../networks/ggnn.md#equitorch.nn.models.ggnn.EquFlashV2)

## equitorch.nn.models.ggnn.node_embedding

### OneHotNodeEmbedding

$$
\begin{gathered}
h_i=L\operatorname{onehot}(z_i)
\end{gathered}
$$

This expression generates a one-hot vector from zero-based type index $z_i$ and linearly projects it into initial node features. $i$ is the node, the input axis of $L$ corresponds to the model species table, and only matching trivial scalar outputs can be nonzero at initialization.

[OneHotNodeEmbedding API](../networks/ggnn.md#equitorch.nn.models.ggnn.OneHotNodeEmbedding)

## equitorch.nn.models.ggnn.scale

### SpeciesWiseRescale

$$
\begin{gathered}
y_i=s_{z_i}x_i+b_{z_i}
\end{gathered}
$$

This expression looks up independent scaling and shifting by model type $z_i$ to calibrate per-atom scalar properties. $i$ is the node, $s_z,b_z$ are broadcast across the property channels of the same node according to the parameter table shape, and the output node and property axes remain unchanged.

[SpeciesWiseRescale API](../networks/ggnn.md#equitorch.nn.models.ggnn.SpeciesWiseRescale)

## equitorch.nn.models.ggnn.v2

### EfficientConv

$$
\begin{gathered}
y_i=\bar d^{-1}\sum_{e:t(e)=i}\operatorname{TP}_{\mathcal P_{\rm diagonal}}(x_{s(e)},Y_e;\operatorname{weight\_nn}(r_e))
\end{gathered}
$$

Paths retain only the diagonal copy connections declared at construction time.

This expression executes directional messages only on the diagonal copy paths selected at construction time. $\mathcal P_{\rm diagonal}$ requires input and output canonical copy indices to align, $r_e$ is the radial encoding, $Y_e$ is directional spherical harmonics, and $\bar d$ is the actual denominator after message reduction.

[EfficientConv API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.EfficientConv)

### FeedForwardBlockV2

$$
\begin{gathered}
y=L_2\mathcal A(L_1\operatorname{norm}_2(x))+\operatorname{skip}(x)
\end{gathered}
$$

This formulation organizes pre-normalization, two-stage linear maps, and a nonlinearity into a node feedforward residual. $L_1$ generates the hidden representation required by the nonlinearity, $L_2$ restores the declared output, and `skip` is either fixed copy routing or a learned linear map so that the two branches can be added.

[FeedForwardBlockV2 API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.FeedForwardBlockV2)

### FullConv

$$
\begin{gathered}
y_i=\bar d^{-1}\sum_{e:t(e)=i}\operatorname{TP}_{\mathcal P}(x_{s(e)},Y_e;\operatorname{weight\_nn}(r_e))
\end{gathered}
$$

This expression generates radially conditioned messages for all CG paths allowed at construction time and reduces them to the target node. $\mathcal P$ is the complete path set, $e$ is the edge, $Y_e$ is the single-channel directional representation, and $r_e$ denotes radial features. Distinct valid paths may retain independent output copies.

[FullConv API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.FullConv)

### InteractionBlockV2

$$
\begin{gathered}
u=L_2\operatorname{Conv}(L_1\operatorname{Norm}(x)),\qquad y=L_3\mathcal A(u)+\operatorname{skip}(x)
\end{gathered}
$$

This formulation corresponds to the `equflash` architecture; the `nequip` architecture omits the pre-norm and $L_3$, and adds `skip` before the nonlinearity.

This formulation represents the pre-normalized convolution and post-nonlinearity residual of `equflash` interaction. $u$ is the hidden state after directional convolution, $L_3$ matches the actual nonlinear output with the target representation, and `skip` passes the original node independently. The `nequip` branch modifies the placement of normalization and self-connection as noted above.

[InteractionBlockV2 API](../networks/ggnn.md#equitorch.nn.models.ggnn.v2.InteractionBlockV2)

## equitorch.nn.models.mace.blocks

### AtomicEnergiesBlock

$$
\begin{gathered}
e_{ih}=\sum_z a_{iz}E_{hz}
\end{gathered}
$$

This expression mixes a fixed baseline energy table according to atomic element attributes to produce an atomic baseline for each output head. $i,h,z$ index nodes, heads, and element channels respectively; $a_{iz}$ is typically one-hot, though it can also act as mixing coefficients; and $E_{hz}$ is the baseline value indexed jointly by head and element.

[AtomicEnergiesBlock API](../networks/mace.md#equitorch.nn.models.mace.AtomicEnergiesBlock)

### EquivariantProductBasisBlock

$$
\begin{gathered}
y=L\operatorname{SymmetricContraction}(x;w(a))+\operatorname{sc},\qquad w(a)=\sum_z a_zW_z
\end{gathered}
$$

This expression linearly combines many-body contraction parameters using element attributes $a$ and then performs symmetric polynomial contraction on the same environment features $x$. $z$ indexes rows of the element table, $L$ mixes output copies and channels, and `sc` is an independent self-connection already matched to the target representation.

[EquivariantProductBasisBlock API](../networks/mace.md#equitorch.nn.models.mace.EquivariantProductBasisBlock)

### GatedEquivariantBlock

$$
\begin{gathered}
y=\phi_s(s)\oplus\bigoplus_a[\phi_g(g_a)x_a]
\end{gathered}
$$

This expression activates ordinary scalars and gate slots separately, then scales each gated copy by its corresponding gate. $a$ is the canonical copy index, $x_a$ contains all representation components of that copy, and $g_a$ is a shared invariant scalar. Outputs are assembled in the declared canonical representation order.

[GatedEquivariantBlock API](../networks/mace.md#equitorch.nn.models.mace.GatedEquivariantBlock)

### LinearNodeEmbeddingBlock

$$
\begin{gathered}
h_i=W\operatorname{onehot}(z_i)
\end{gathered}
$$

This expression maps element one-hot attributes into initial even node scalars. $z_i$ is the node species, the input axis of $W$ corresponds to element attribute channels, the output axis corresponds to node embedding channels, and node row $i$ remains unchanged during computation.

[LinearNodeEmbeddingBlock API](../networks/mace.md#equitorch.nn.models.mace.LinearNodeEmbeddingBlock)

### LinearReadoutBlock

$$
\begin{gathered}
e_i=L(x_i)
\end{gathered}
$$

This expression linearly extracts per-head invariant scalar contributions from node hidden representations. $i$ is the node, $L$ maps only input channels that can connect to the trivial representation into output heads, and graph-level summation has not yet been performed on the output columns.

[LinearReadoutBlock API](../networks/mace.md#equitorch.nn.models.mace.LinearReadoutBlock)

### NonLinearReadoutBlock

$$
\begin{gathered}
e_i=L_2\!\left(M_{h_i}\odot\phi(L_1x_i)\right)
\end{gathered}
$$

In multi-head selection, $M$ is a head one-hot broadcast mask; in single-head configurations, the mask is omitted.

This expression inserts an activation and a selected-head mask between two stages of scalar readout. $h_i$ is the head index of the graph containing node $i$, $M_{h_i}$ is the one-hot selection broadcast across hidden scalar columns, $L_1,L_2$ are two-stage linear maps, and $e_i$ is the per-head node contribution.

[NonLinearReadoutBlock API](../networks/mace.md#equitorch.nn.models.mace.NonLinearReadoutBlock)

### RadialEmbeddingBlock

$$
\begin{gathered}
R_e=B(T(r_e,z_s,z_t)),\qquad c_e=f_{\rm cutoff}(r_e)
\end{gathered}
$$

When `apply_cutoff=True`, it returns $c_e R_e$ and sets the standalone cutoff output to `None`.

This expression feeds the result of type-conditioned distance transformation $T$ into radial basis $B$, while computing envelope $c_e$ from the raw physical distance. $e$ is the edge, and $z_s,z_t$ are endpoint types. Whether the two are multiplied and returned together is determined by `apply_cutoff`.

[RadialEmbeddingBlock API](../networks/mace.md#equitorch.nn.models.mace.RadialEmbeddingBlock)

### ScaleShiftBlock

$$
\begin{gathered}
y_i=s_{h_i}x_i+b_{h_i}
\end{gathered}
$$

This expression calibrates interaction energies by the output head $h_i$ of the graph to which node $i$ belongs. $s_h,b_h$ are per-head or shared scales and shifts, $x_i$ is the summed atomic interaction contribution, and the head index does not act on spatial representation dimensions.

[ScaleShiftBlock API](../networks/mace.md#equitorch.nn.models.mace.ScaleShiftBlock)

## equitorch.nn.models.mace.interaction

### RealAgnosticResidualInteractionBlock

$$
\begin{gathered}
m_i=\bar d^{-1}L\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(L_{\rm up}x_s,Y_e;\operatorname{MLP}(r_e)c_e),\qquad\operatorname{sc}_i=\operatorname{skip\_tp}(x_i,a_i)
\end{gathered}
$$

This expression modulates $u1u$ directional messages with radial weights and the envelope, then normalizes by the fixed average neighbor count $\bar d$. $x_s,Y_e$ are sender node features and edge spherical harmonics, $a_i$ denotes node element attributes, and `skip_tp` independently generates self-connection `sc` matching the target of the subsequent product block.

[RealAgnosticResidualInteractionBlock API](../networks/mace.md#equitorch.nn.models.mace.RealAgnosticResidualInteractionBlock)

## equitorch.nn.models.mace.model

### MACE

$$
\begin{gathered}
E_b=\sum_{i:b(i)=b}\left(E_{z_i}^{0}+E_i^{pair}+\sum_k\operatorname{readout}_k(x_i^{(k)})\right)+E_b^{embed},\qquad \mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i}
\end{gathered}
$$

This expression sums atomic baselines, optional pair potentials, and layer-wise learned contributions, then adds an optional graph-conditioned baseline. $b,i,k$ are graph, node, and readout layer respectively, and $E_b^{embed}$ is the extra graph term. Forces are taken as the negative gradient of the entire actual scalar energy with respect to positions.

[MACE API](../networks/mace.md#equitorch.nn.models.mace.MACE)

### ScaleShiftMACE

$$
\begin{gathered}
E_b=\sum_{i:b(i)=b}\left[E_{z_i}^{0}+s_{h_i}[E_i^{pair}+\sum_k\operatorname{readout}_k(x_i^{(k)})]+b_{h_i}\right]+E_b^{embed}
\end{gathered}
$$

This expression applies a per-head affine transformation only to the atomic interaction sum composed of pair potentials and learned readouts, while atomic table baselines and extra graph baselines are added outside. $h_i$ is the output head, $s_{h_i},b_{h_i}$ are its scale and shift, and $k$ runs over enabled readout layers.

[ScaleShiftMACE API](../networks/mace.md#equitorch.nn.models.mace.ScaleShiftMACE)

## equitorch.nn.models.mace.radial

### AgnesiTransform

$$
\begin{gathered}
T(r)=\left[1+a\frac{(\frac{r}{r_0})^q}{1+(\frac{r}{r_0})^{q-p}}\right]^{-1},\qquad r_0=\frac{1}{2}(r_{\rm cov}(Z_s)+r_{\rm cov}(Z_t))
\end{gathered}
$$

This expression determines a reference length $r_0$ from the covalent radii of both endpoints and compresses raw distance into a type-dependent radial coordinate. $Z_s,Z_t$ are nuclear charges, and $a,p,q$ are transformation parameters. Here $q$ is a power exponent, not to be confused with representation components or charge conditions.

[AgnesiTransform API](../networks/mace.md#equitorch.nn.models.mace.AgnesiTransform)

### SoftTransform

$$
\begin{gathered}
T(r)=r_-+(r-r_-)\frac{1}{2}\left(1+\tanh[\frac{\alpha\bigl(r-\frac{1}{2}(r_-+r_+)\bigr)}{r_+-r_-}]\right)
\end{gathered}
$$

This expression smoothly connects near-field distance and raw distance between inner and outer scales $r_-,r_+$ via $\tanh$. $\alpha$ controls transition steepness, $r$ is scalar distance, $r_-,r_+$ are determined by endpoint type radii, and output $T(r)$ serves as the input to the radial basis.

[SoftTransform API](../networks/mace.md#equitorch.nn.models.mace.SoftTransform)

### ZBLBasis

$$
\begin{gathered}
e_i=\frac{1}{2}\sum_{e:t(e)=i}\frac{1}{r_e}k_CZ_sZ_t\left(\sum_n a_ne^{-\frac{b_nr_e}{a(Z_s,Z_t)}}\right)f_{\rm cutoff}\!\left(\frac{r_e}{r_{\rm cov}(Z_s)+r_{\rm cov}(Z_t)}\right)
\end{gathered}
$$

This expression accumulates half of the screened nuclear repulsion energy of each directed edge onto the target node. $Z_s,Z_t$ are endpoint nuclear charges, $k_C$ is the Coulomb constant, $a(Z_s,Z_t)$ is the screening length, $a_n,b_n$ are exponential expansion coefficients, and the sum of covalent radii sets the cutoff input scale.

[ZBLBasis API](../networks/mace.md#equitorch.nn.models.mace.ZBLBasis)

## equitorch.nn.models.nequip.atomwise

### AtomwiseReduce

$$
\begin{gathered}
y_b=c\sum_{i:b(i)=b}x_i\quad\text{or}\quad y_b=\frac{c}{N_b}\sum_{i:b(i)=b}x_i
\end{gathered}
$$

`sum` or `mean` is specified by `reduce`.

This expression reduces per-node fields to graph fields; $b(i)$ denotes the graph containing node $i$, and $N_b$ is the actual number of nodes in that graph. $c$ is the fixed multiplier of the reduction, equal to 1 for ordinary `sum`/`mean`, and equal to the reciprocal square root of the fixed average atom count for `normalized_sum`.

[AtomwiseReduce API](../networks/nequip.md#equitorch.nn.models.nequip.AtomwiseReduce)

### ScalarMLP

$$
\begin{gathered}
h_0=x,\qquad h_{k+1}=\phi_k(h_k(s_kW_k)+b_k),\qquad y=h_K
\end{gathered}
$$

This expression evaluates a scalar MLP layer by layer in row-vector coordinates. $k$ is the linear layer index, the axes of $W_k$ are input and output scalar channels, $s_k$ is the source parameterization scale, $b_k$ is the bias, and $\phi_k$ in the final layer is the identity map.

[ScalarMLP API](../networks/nequip.md#equitorch.nn.models.nequip.ScalarMLP)

## equitorch.nn.models.nequip.convnetlayer

### ConvNetLayer

$$
\begin{gathered}
y=\mathcal A(\operatorname{conv}(x))+\delta_{\rm resnet}x
\end{gathered}
$$

This expression first computes convolution and nonlinearity, then adds the original node residual when representations match exactly and residual connection is enabled. $\delta_{\rm resnet}$ is an effective switch taking 0 or 1, and $\mathcal A$ consumes the scalar, gate, and higher-degree slots declared at construction.

[ConvNetLayer API](../networks/nequip.md#equitorch.nn.models.nequip.ConvNetLayer)

## equitorch.nn.models.nequip.embedding

### ApplyFactor

$$
\begin{gathered}
y=\alpha x
\end{gathered}
$$

This expression multiplies the selected graph field by a fixed real number $\alpha$. $x$ and $y$ have identical node or edge rows and feature shapes, and the coefficient does not vary with representation components, thus preserving the input's transformation law.

[ApplyFactor API](../networks/nequip.md#equitorch.nn.models.nequip.ApplyFactor)

### BesselEdgeLengthEncoding

$$
\begin{gathered}
b_n(x)=f_{\rm cutoff}(x)\frac{\sin(\pi w_nx)}{\pi x},\qquad x=\frac{r}{r_c}
\end{gathered}
$$

This expression generates sinc-type radial channels indexed by $n$ over dimensionless distance $x=\frac{r}{r_c}$, multiplied by a distance envelope. $w_n$ is the currently stored frequency-number parameter, and $\pi w_n$ in the numerator governs oscillation. Zero distance uses the continuous extension of this quotient.

[BesselEdgeLengthEncoding API](../networks/nequip.md#equitorch.nn.models.nequip.BesselEdgeLengthEncoding)

### EdgeLengthNormalizer

$$
\begin{gathered}
\widetilde r_e=\frac{r_e}{r_{c,z_s,z_t}}
\end{gathered}
$$

This expression selects the cutoff radius according to the edge endpoint types and normalizes the physical distance. $e$ is the edge, $z_s,z_t$ are the model types at both endpoints, $r_{c,z_s,z_t}$ is the global or per-type-pair length scale, and output $\widetilde r_e$ is an invariant.

[EdgeLengthNormalizer API](../networks/nequip.md#equitorch.nn.models.nequip.EdgeLengthNormalizer)

### NodeTypeEmbed

$$
\begin{gathered}
h_i=E_Z[z_i]\oplus\bigoplus_kE_k[q_{k,i}]
\end{gathered}
$$

Graph-level conditions are first broadcast by the node's graph membership and then concatenated with node category embeddings.

This expression concatenates type embeddings with optional categorical condition embeddings along the channel axis to form node scalar attributes. $i$ is the node, $z_i$ is its model type, and $k$ enumerates independent condition tables. Graph-level $q_k$ is first gathered by node graph membership, so its final row domain matches the nodes.

[NodeTypeEmbed API](../networks/nequip.md#equitorch.nn.models.nequip.NodeTypeEmbed)

### SphericalHarmonicEdgeAttrs

$$
\begin{gathered}
a_e^{lm}=Y^l_m(\widehat{\mathbf r}_e)
\end{gathered}
$$

This expression maps unit edge directions to real spherical harmonic attributes of angular degree $l$ and component $m$. $e$ is the edge row, and $\widehat{\mathbf r}_e$ matches the model's neighbor-minus-center direction. The formula corresponds to the normalized configuration; disabling normalization uses the corresponding homogeneous angular functions.

[SphericalHarmonicEdgeAttrs API](../networks/nequip.md#equitorch.nn.models.nequip.SphericalHarmonicEdgeAttrs)

## equitorch.nn.models.nequip.interaction_block

### InteractionBlock

$$
\begin{gathered}
y_i=L_2\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(n_{z_s}L_1x_s,Y_e;\operatorname{edge\_mlp}(r_e))+\operatorname{sc}(x_i,a_i)
\end{gathered}
$$

This expression multiplies linearly projected sender nodes by type-wise neighbor normalization, couples them with directional spherical harmonics, and sums by target center. $n_{z_s}$ is the sender fixed factor, $r_e$ denotes radial encoding, $a_i$ is the initial node scalar attribute, and `sc` is an independent attribute-bilinear self-connection.

[InteractionBlock API](../networks/nequip.md#equitorch.nn.models.nequip.InteractionBlock)

## equitorch.nn.models.nequip.norm

### AvgNumNeighborsNorm

$$
\begin{gathered}
y_i=\frac{x_i}{\sqrt{\overline N_{z_i}}}
\end{gathered}
$$

This expression scales node features using fixed average neighbor statistics. $z_i$ is the model type, $\overline N_{z_i}$ is that type's or the global statistic, and all representation components and channels of the same node share its reciprocal square root.

[AvgNumNeighborsNorm API](../networks/nequip.md#equitorch.nn.models.nequip.AvgNumNeighborsNorm)

## equitorch.nn.models.nequip.pair_potential

### AddRadialCutoffToData

$$
\begin{gathered}
c_e=f_{\rm polynomial}(\frac{r_e}{r_{c,e}})
\end{gathered}
$$

This expression generates a per-edge scalar cutoff from normalized distance and writes it into the graph fields. $r_{c,e}$ is the cutoff length of that edge, $f_{\rm polynomial}$ is an envelope with fixed exponent, and whether an existing cutoff cache is reused is governed by the module's field contract.

[AddRadialCutoffToData API](../networks/nequip.md#equitorch.nn.models.nequip.AddRadialCutoffToData)

### ZBL

$$
\begin{gathered}
\Delta e_i=\frac{1}{2}\sum_{e:\,\mathrm{edge}[0,e]=i}f_{\rm cutoff}(\frac{r_e}{r_{c,e}})\,k_C\frac{1}{r_e}Z_sZ_t\sum_n a_n e^{-\frac{b_nr_e}{a(Z_s,Z_t)}}
\end{gathered}
$$

$k_C$ takes the actual Coulomb constant in `metal`/`real` units, and each directed edge is multiplied by $\frac{1}{2}$ before being summed into the target endpoint.

This expression reduces half of the directed-edge ZBL energy per center, adding screened Coulomb repulsion onto existing atomic contributions. $r_e$ is physical edge length, $Z_s,Z_t$ are nuclear charges, $a$ is the screening length, $a_n,b_n$ are expansion coefficients, and $r_{c,e}$ controls only the outer envelope.

[ZBL API](../networks/nequip.md#equitorch.nn.models.nequip.ZBL)

## equitorch.nn.models.qhnet.blocks

### BlockInnerProduct

$$
\begin{gathered}
s_{ac}=\frac{1}{2l_a+1}\sum_mx_{amc}y_{amc}
\end{gathered}
$$

This expression takes the inner product over the representation axis between corresponding copies and channels of two inputs with identical representations, dividing by the copy dimension. $a,m,c$ are copy, component, and channel; $l_a$ is the copy angular degree; and output $s_{ac}$ no longer carries a representation component axis, hence is rotation-invariant.

[BlockInnerProduct API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.BlockInnerProduct)

### ConvNetLayer

$$
\begin{gathered}
w_e=\operatorname{fc\_node}(r_e)\odot\operatorname{layer\_l0}(s_e),\\
u_i=\sum_{e:t(e)=i}\operatorname{TP}_{u1u}(x_{s(e)}^{\prime},Y_e;w_e),\\
y=L_{\rm out}(u+\delta x^{\prime})+\delta x
\end{gathered}
$$

$x^\prime$ is obtained from the configured `NormGate` and node `Linear`, $s_e$ concatenates endpoint scalars and normalized inner products, and $\delta$ indicates the residual switch when shapes match.

This formulation generates tensor product weights jointly from edge radial encodings and endpoint invariants, then forms node messages and dual residuals. $s_e$ is the concatenated scalar condition, $w_e$ is the path/channel weight, and $u_i$ is the target-node aggregation. $\delta$ enables both residuals only when the actual input and hidden representations match.

[ConvNetLayer API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.ConvNetLayer)

### FeatureLinear

$$
\begin{gathered}
y=\operatorname{Route}(\operatorname{PerIrrepLinear}(x))
\end{gathered}
$$

This expression first applies per-irrep channel linear maps to matching angular labels in the input, then embeds into the full target representation. `PerIrrepLinear` learns channel matrices, while `Route` positions canonical copies and zero-pads missing blocks; neither alters the component transformation law within the same irrep.

[FeatureLinear API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.FeatureLinear)

### PairNetLayer

$$
\begin{gathered}
w_e=\operatorname{fc\_node\_pair}(r_e)\odot\operatorname{fc}(s_e),\\
y_e=h_{e,\rm previous}+L\operatorname{NormGate}(\operatorname{TP}_{uuu}(x_{s(e)}^{\prime},x_{t(e)}^{\prime};w_e))
\end{gathered}
$$

This expression couples endpoint nodes across the directed complete pair domain to form accumulable off-diagonal hidden features. Here $e$ enumerates matrix pairs, $s_e$ denotes endpoint invariants, $r_e$ is the pair radial encoding, $uuu$ requires matching channels across all three ends, and $h_{e,\rm previous}$ is the same-shaped state from the previous head layer.

[PairNetLayer API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.PairNetLayer)

### SelfNetLayer

$$
\begin{gathered}
u=L_1\operatorname{NormGate}_1(x),\\
v=L_2\operatorname{NormGate}_2(x),\\
y=h_{\rm previous}+L_3\operatorname{NormGate}(\operatorname{TP}_{uuu}(u,v)+x)
\end{gathered}
$$

This expression generates $u,v$ using two separate norm-gates and linear maps on the same node, then produces diagonal hidden increments via an internally weighted $uuu$ tensor product. $L_1,L_2,L_3$ are independent channel mappings, $x$ is the original node, and $h_{\rm previous}$ is the previously accumulated diagonal feature.

[SelfNetLayer API](../networks/qhnet.md#equitorch.nn.models.qhnet.blocks.SelfNetLayer)

## equitorch.nn.models.qhnet.model

### QHNet

$$
\begin{gathered}
x^{(k+1)}=\operatorname{Conv}_k(x^{(k)}),\\
f_{ii}^{(k+1)}=\operatorname{Self}_k(x^{(k+1)},f_{ii}^{(k)}),\\
f_{ij}^{(k+1)}=\operatorname{Pair}_k(x^{(k+1)},f_{ij}^{(k)}),\\
H_{ij}=\operatorname{Expansion}_{ij}(f_{ij})+\operatorname{Expansion}_{ji}(f_{ji})^{\mathsf T}
\end{gathered}
$$

This formulation connects node messages, diagonal self features, and off-diagonal pair features into a Hamiltonian prediction chain. $k$ is the effective update layer index, $i,j$ are atom endpoints, and $f_{ii},f_{ij}$ are matrix-head hidden coefficients. After orbital expansion, adding the transpose of the reverse block fixes the final symmetry relation and output scale.

[QHNet API](../networks/qhnet.md#equitorch.nn.models.qhnet.QHNet)

## equitorch.nn.models.qhnet_v2.blocks

### QHNetV2Block

$$
\begin{gathered}
\begin{aligned}x^\prime&=\operatorname{node\_norm}(x+\operatorname{after}\!\sum_e m_e),\\x_i^{\prime\prime}&=x_i^\prime+\operatorname{Mean}_{e\in\mathcal N_{\rm nearest}(i)}D(R_e)^{-1}\operatorname{node\_gate}\operatorname{polynomial}(P D(R_e)x_i^\prime),\\p_{ij}^\prime&=\operatorname{pair\_norm}\!\left(p_{ij}+L_{\rm out}\operatorname{pair\_gate}(L_Lx_{i,\rm local}^{\prime\prime}+L_Rx_{j,\rm local}^{\prime\prime})\right).\end{aligned}
\end{gathered}
$$

$m_e$ consists of `before`, local `message_linear`/`message_gate`, radial and endpoint inner-product modulation, and inverse rotation; the nearest-neighbor branch averages over tied directions.

This formulation sequentially updates global node messages, nearest-neighbor local many-body increments, and persistent local pair states. $P D(R_e)$ is the full global-to-local mapping, and $\mathcal N_{\rm nearest}(i)$ is the set of tied nearest directions selected per target node. $p_{ij}$ belongs to an independent pair row domain, with local features of both endpoints summed in the same pair frame.

[QHNetV2Block API](../networks/qhnet_v2.md#equitorch.nn.models.qhnet_v2.blocks.QHNetV2Block)

## equitorch.nn.models.qhnet_v2.model

### QHNetV2

$$
\begin{gathered}
(x^{(k+1)},p^{(k+1)})=\operatorname{block}_k(x^{(k)},p^{(k)},\mathcal G),\\
p_{ij}^{\rm global}=D(R_{ij})^{-1}P^{\mathsf T}p_{ij}^{(K)},\\
H=\operatorname{readout}(x^{(K)},p^{\rm global})
\end{gathered}
$$

Nodes are embedded from type scalars, while local pairs are initialized from endpoint types and radial conditioning scalars. Currently `SO2Polynomial` uses full copy paths; its correspondence to paper channel pairing is documented under the research boundaries on the network page.

This formulation co-evolves node states $x$ and local pair states $p$ across $K$ layers, finally restoring pair coefficients to the global frame before reading out orbital blocks. $R_{ij}$ is determined by that pair direction, and $P^{\mathsf T}$ denotes lifting routing to the full local representation, not to be confused with the orbital parity operator.

[QHNetV2 API](../networks/qhnet_v2.md#equitorch.nn.models.qhnet_v2.QHNetV2)

## equitorch.nn.models.qhnet_v2.normalization

### SO2MagnitudeNorm

$$
\begin{gathered}
\rho_a=\sqrt{x_{\cos,a}^2+x_{\sin,a}^2+\epsilon_{\rm norm}^2},\\
y_{\alpha,a}=x_{\alpha,a}\frac{1}{\rho_a}\operatorname{LayerNorm}(\rho)_a\quad(m>0),\\
y^{(0)}=\operatorname{LayerNorm}(x^{(0)})
\end{gathered}
$$

This expression computes a smoothed norm for each positive-frequency copy, applies scalar `LayerNorm` along the intra-frequency copy axis, and scales the original 2D vector by the normalized norm. $a$ is the copy index, $\alpha$ is the cosine or sine component, and $\epsilon_{\rm norm}$ is the norm-smoothing term. For $m=0$, signed scalar values are normalized directly.

[SO2MagnitudeNorm API](../networks/qhnet_v2.md#equitorch.nn.models.qhnet_v2.SO2MagnitudeNorm)

## equitorch.nn.models.qhflow2.blocks

### MatrixCondition

The fixed orbital direct sum is `3x0+2x1+1x2`. Let $q_a(H)$ be the 14 degree-zero coupled coordinates selected under this bi-orbital representation; then the native parameters are defined by

$$
s_c(H)=\sum_{a=1}^{14}W_{ca}q_a(H)+\sum_{\ell=0}^{2}b_{c\ell}.
$$

$W$ and $b$ are the actual parameters of `linear.weight` and `bias_paths` respectively, and initialization as well as source parameter mappings already incorporate their respective scales. See [QHFlow2 Condition Encoding](../networks/qhflow2.md#conditions) for the dual-axis action on the input matrix and the definition of degree-zero paths.

This expression compresses all degree-zero coupled coordinates of the bi-orbital matrix $H$ into invariant conditioning channels. $a$ enumerates the $3^2+2^2+1^2=14$ same-degree shell-pair paths, $c$ is the output conditioning channel, and $\ell$ enumerates three separate bias paths rather than summing over spatial axes of the matrix.

[MatrixCondition API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.MatrixCondition)

### PairReadout

$$
p_e=\operatorname{FFN}\circ\operatorname{Norm}_2
\left[D_e^{-1}L_2\mathcal A\left(L_1D_e[\bar x_s,\bar x_t];
 r_e\odot f(\bar x_s^0\bar x_t^0)\right)f_{\rm env}(d_e)\right],
\qquad\bar x=\operatorname{Norm}_1(x).
$$

This expression jointly reads normalized endpoint nodes in the edge-local frame, using radial features and the product of degree-zero endpoint features as conditioning modulation to generate global edge features $p_e$. $D_e$ is the edge-frame mapping, $r_e$ is the radial input vector, $f$ is a scalar network, and $f_{\rm env}$ is the distance envelope. After inverse rotation, the output passes through an independent normalization and spectral FFN.

[PairReadout API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.blocks.PairReadout)

## equitorch.nn.models.qhflow2.model

### QHFlowBackbone

$$
h_k=x_k+\operatorname{Edge}\left(\operatorname{Norm}_1(x_k)+E_{cs}\right),
\qquad x_{k+1}=h_k+\operatorname{FFN}\left(\operatorname{Norm}_2(h_k)\right).
$$

Initial scalars include element, time, matrix condition, and system embeddings. Edge readouts are generated from the node state prior to the final normalization.

This expression represents the message-passing and feedforward dual residuals of the conditional spectral backbone. $k$ is the layer index, $x_k,h_k$ are global node coefficients, $E_{cs}$ is the system term generated by graph-level charge/spin encoding and injected only into degree zero, and `Edge` exchanges node information over the explicit graph.

[QHFlowBackbone API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.QHFlowBackbone)

### QHFlow2

$$
\begin{gathered}
\widehat H=\operatorname{Hermitize}\circ\operatorname{Expansion}
\circ\operatorname{QHNetHead}\circ\operatorname{ConditionalESEN}(\mathbf r,H_t,t),\\
F_{O(3)}(\mathbf r,H)=\frac{1}{2}\left(F(\mathbf r,H)+PF(-\mathbf r,PHP)P\right).
\end{gathered}
$$

Physical parity $P$ acts on both orbital axes, and the second branch simultaneously inverts all enabled matrix conditions.
See [QHFlow2](../networks/qhflow2.md) for fields, construction, and current source limitations.

The first equation gives the prediction pipeline from matrix conditions to orbital blocks, where `Hermitize` applies transpose averaging to diagonal blocks and reverse pairs. The second equation extends to $O(3)$ by averaging two parameter-shared branches for identity and inversion: $F$ is the original $SO(3)$ prediction function, $\mathbf r$ denotes all positions, $H$ is the current matrix condition, and $P$ is the physical parity matrix acting on both orbital axes.

[QHFlow2 API](../networks/qhflow2.md#equitorch.nn.models.qhflow2.QHFlow2)

## equitorch.nn.models.deeptb_e3

### DeePTBSO2Linear

$$
\begin{gathered}
y_e = D(R_e)^{-1}\,L_{\mathrm{SO(2)}}\!\left(D(R_e)\,x_e;\,z_e\right),\\
\widetilde{y}^{(m)} = \left(W_u^{(m)} + i W_v^{(m)}\right)\widetilde{x}^{(m)},\quad m \ge 1,\qquad
y^{(0)} = W_0 x^{(0)} + b_0.
\end{gathered}
$$

Here $R_e$ aligns the center-to-neighbor direction $\hat{\mathbf{v}}_e = -\hat{\mathbf{d}}_e$ to $+\hat{\mathbf{z}}$ (zero phase shift, $l \le 8$), and $\widetilde{x}^{(m)} = x_{\cos}^{(m)} + i x_{\sin}^{(m)}$ follows `(+m, -m)` ordering. Optional radial weights produced from two-body scalars $z_e$ are applied before the linear map when `front=True` and after when `front=False`. Because complex positive-frequency mixing is parity-free in the local frame, this operator is strictly $SO(3)$-equivariant and breaks spatial inversion $-I$.

[DeePTBSO2Linear API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBSO2Linear)

### DeePTBSlemBackbone and DeePTBLemBackbone

Let $m_e = \mathbf{1}_{f_{\mathrm{cut}}(r_e) > 0}$ be the active-edge mask. Both backbones initialize edge features $h_e^{(0)}$, two-body scalars $z_e^{(0)}$, and degree-normalized node features $x_i^{(0)}$ from radial bases and spherical harmonics, then iterate under the static active-edge mask:

$$
\begin{aligned}
\text{SLEM:}\quad & u_i^{(k+1)} = \operatorname{UpdateHidden}\!\left(u_i^{(k)}, h_e^{(k)}, z_e^{(k)}\right),\\
& x_i^{(k+1)} = \operatorname{UpdateNode}\!\left(x_i^{(k)}, u_i^{(k+1)}, z_e^{(k)}\right),\\
& (h_e^{(k+1)}, z_e^{(k+1)}) = \operatorname{UpdateEdge}_{\mathrm{SLEM}}\!\left(x^{(k+1)}, u^{(k+1)}, h_e^{(k)}, z_e^{(k)}\right),\\
\text{LEM:}\quad & x_i^{(k+1)} = \operatorname{UpdateNode}\!\left(x_i^{(k)}, h_e^{(k)}, z_e^{(k)}\right),\\
& (h_e^{(k+1)}, z_e^{(k+1)}) = \operatorname{UpdateEdge}_{\mathrm{LEM}}\!\left(x^{(k+1)}, h_e^{(k)}, z_e^{(k)}\right).
\end{aligned}
$$

All edge updates and node aggregations explicitly zero inactive edges via $m_e$ on static graph tensors, ensuring graph-break-free compilation and arbitrary-order autodiff.

[DeePTBSlemBackbone API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBSlemBackbone) | [DeePTBLemBackbone API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBLemBackbone)

### DeePTBE3 and DeePTBReadout

$$
\begin{gathered}
\widetilde{x}_i = s_{\mathrm{node}}(t_i) \odot x_i + \mathbf{1}_{l=0,p=+1}\,b_{\mathrm{node}}(t_i),\qquad
\widetilde{h}_e = m_e\left(s_{\mathrm{edge}}(b_e) \odot h_e + \mathbf{1}_{l=0,p=+1}\,b_{\mathrm{edge}}(b_e)\right),\\
\left(H^{\mathrm{block}}_{a \le b}\right)_{m_1 m_2} = \sum_{L=|l_a-l_b|}^{l_a+l_b} \sum_{M=-L}^{L} C^{L M}_{l_a m_1,\, l_b m_2}\, q^{(a,b)}_{L M}.
\end{gathered}
$$

With `factorize=False`, the head outputs canonical `ir_mul` coupled RMEs $q$. With `factorize=True`, Clebsch-Gordan coefficients $C^{LM}_{l_a m_1, l_b m_2}$ expand all upper-triangular orbital pairs $(a \le b)$ (supporting `s, p, d, f, g` up to $L \le 8$) into flattened orbital blocks transforming under active $SO(3)$ rotations as $H_{ab} \mapsto D^{l_a}(R)\,H_{ab}\,D^{l_b}(R)^{\mathsf T}$.

[DeePTBE3 API](../networks/deeptb_e3.md#equitorch.nn.models.deeptb_e3.DeePTBE3)
