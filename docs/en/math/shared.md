# Shared Network Compositions

<details open markdown="1">
<summary>On This Page</summary>

[TOC]

</details>

See [Math Definitions Overview](index.md) for notation and common conventions. Heading names correspond to the implemented submodules, while constructor arguments determine the actual activations, normalizations, and path selections.

## equitorch.nn.attention

### AttentionValueAggregation

$$
\begin{gathered}
y_{i m h c}=g_{i h}\sum_{e:t(e)=i}\alpha_{e h}v_{e m h c}
\end{gathered}
$$

This expression aggregates edge values by target node and then multiplies by the node-domain attention head gate: `i` is the target node, `e` is an edge, `t(e)` is the target endpoint, `h` is the head, `c` is the channel within a head, and `m` is the representation coefficient. `alpha` is the invariant attention weight and `g` is the invariant output gate, both shared across all representation components of that head. An explicit feature-group axis `f` is omitted from the equation, and each group follows the same rule independently.

[AttentionValueAggregation API](../nn/attention.md#equitorch.nn.AttentionValueAggregation)

### DepthAttentionResidual

$$
\begin{gathered}
\alpha_{ik}=\operatorname{softmax}_k(q_i^{\mathsf T}\operatorname{Norm}(s(x_i^{(k)}))),\qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}
\end{gathered}
$$

`k` indexes the selectable historical sources, `i` is the node, and `x_i^(k)` is the feature from the `k`-th source with the same irreps at that node. `s` extracts invariant scalars, `Norm` normalizes the scalar keys, and `q_i` is the query generated from the current state or learned directly. The softmax normalizes only along the historical source index `k`, and the resulting `alpha` rescales the entire equivariant state.

[DepthAttentionResidual API](../nn/attention.md#equitorch.nn.DepthAttentionResidual)

### EnvelopeAttentionWeights

$$
\begin{gathered}
w_e=\max(c_e,0)^2\max(s_e,0),\qquad
\alpha_{e f h}=\frac{w_e e^{z_{e f h}}}{\operatorname{softplus}(b_{f h})+\epsilon e^{m_{t(e),fh}}+\sum_{e^\prime:t(e^\prime)=t(e)}w_{e^\prime}e^{z_{e^\prime f h}}}
\end{gathered}
$$

$e$ is an edge, $f$ is a feature group, and $h$ is an attention head. $c_e$ is the envelope and $s_e$ is an optional source weight, which together form the non-negative weight $w_e$. $z_{efh}$ is the scalar score, and $b_{fh}$ is the raw parameter mapped to a positive bias via softplus. $m_{t(e),fh}$ is the maximum effective score of the corresponding target group, taken as zero when no valid term exists. $\epsilon$ is the denominator stabilization constant after shifting by the maximum. The denominator sums over edges $e'$ sharing the same target endpoint $t(e)$ to yield the output weight $\alpha_{efh}$.

[EnvelopeAttentionWeights API](../nn/attention.md#equitorch.nn.EnvelopeAttentionWeights)

### FocusCompetition

$$
\begin{gathered}
\alpha_f=(1-\eta)\operatorname{softmax}_f\!\left(\frac{1}{T}\operatorname{logits}(\operatorname{Norm}(s_f))\right)+\frac{\eta}{F},\qquad y_f=\alpha_f x_f
\end{gathered}
$$

`f` indexes the `F` feature groups at the same position, `x_f` is the full group feature, `s_f` is the invariant scalar used for competition, and `Norm` and `logits` denote scalar normalization and the scoring projection, respectively. `T` is a positive temperature, and `eta` mixes the group-wise softmax weights with the uniform weight $\frac{1}{F}$. `alpha_f` is shared across all representation components and channels within that group.

[FocusCompetition API](../nn/interactions.md#equitorch.nn.FocusCompetition)

### FocusEdgeAttention

$$
\begin{gathered}
z_{e f h}=\frac{q_{t(e),f,h}^{\mathsf T}k_{s(e),f,h}}{\sqrt{d_h}}+\operatorname{radial\_logits}(r_e)_{fh},\qquad y_i=L_{\rm out}\!\left(g_i\odot\sum_{e:t(e)=i}\alpha_e L_v(v_e)\right)
\end{gathered}
$$

`e`, `f`, and `h` denote the edge, feature group, and head, respectively. The source endpoint `s(e)` provides the key `k`, the target endpoint `t(e)` provides the query `q`, `d_h` is the per-head query/key width, and `r_e` denotes radial features here. `z` is the sum of the dot product and radial logits, and `alpha` is produced by envelope-weighted target-group normalization. `L_v` and `L_out` are the value and output projections, and `g` is the node head gate. Both `alpha` and `g` are shared across the representation components of the head, and the resulting `y_i` lies in the target node domain.

[FocusEdgeAttention API](../nn/interactions.md#equitorch.nn.FocusEdgeAttention)

### SourceFreezeGate

$$
\begin{gathered}
g_e=\prod_{f:s(f)=s(e)}[k_f b(r_f)+(1-k_f)]
\end{gathered}
$$

`e` is the output edge, while `f` inside the product also indexes edges, ranging over all outgoing edges that share the same source node `s(e)` as `e` (`f` is not a feature group here). `r_f` is the distance, `b` is a bridge switching function taking values in `[0,1]`, and `k_f` is the keep mask. Setting `k_f=0` makes that edge contribute the multiplicative identity `1`. All outgoing edges from the same source node receive the same `g_e`, and the zero plateau of the switch must satisfy the declared distance derivative conditions.

[SourceFreezeGate API](../nn/attention.md#equitorch.nn.SourceFreezeGate)

## equitorch.nn.conditioning

### AliasedScalarEmbedding

$$
\begin{gathered}
c_b=T_{\operatorname{alias}(\lambda_b)}[0]
\end{gathered}
$$

`b` is the graph index, `lambda_b` is the source label of that graph, and `alias` resolves the label to the actual parameter table name. `T_name[0]` denotes reading the single row scalar vector of that table, and the resulting `c_b` is the graph-level condition encoding. Alias selection belongs to discrete data routing.

[AliasedScalarEmbedding API](../nn/scalar_conditions.md#equitorch.nn.AliasedScalarEmbedding)

### ScalarConditionEmbedding

$$
\begin{gathered}
c_i=\operatorname{SiLU}\!\left(W\operatorname{concat}_k E_k(q_{k,i})\right)
\end{gathered}
$$

Categorical conditions use parameter tables, continuous conditions use two-layer SiLU encodings, and graph-level conditions are broadcast to nodes by batch.

`i` is the node, `k` indexes conditions in declaration order, `q_k,i` is the prepared condition value, and `E_k` is the corresponding categorical lookup table or continuous scalar encoder. `concat` concatenates the condition encodings along the feature axis, `W` applies a joint projection, and `SiLU` yields the node condition `c_i`. Graph-level conditions are first gathered to the node domain according to each node's parent graph.

[ScalarConditionEmbedding API](../nn/scalar_conditions.md#equitorch.nn.ScalarConditionEmbedding)

### atomic_edge_features

$$
\begin{gathered}
a_e=R_e\oplus E_s[Z_{s(e)}]\oplus E_t[Z_{t(e)}]
\end{gathered}
$$

`e` is an edge, `s(e)` and `t(e)` are its two endpoint nodes, `Z` here denotes the discrete index in the model type table, and `E_s`, `E_t` are the embedding tables for the source and target endpoints, respectively. `R_e` is the radial feature vector rather than a rotation matrix, `oplus` denotes concatenation along the scalar feature axis, and `a_e` is the final per-edge invariant condition.

[atomic_edge_features API](../nn/scalar_conditions.md#equitorch.nn.atomic_edge_features)

## equitorch.nn.contraction

### ContractionWeights

$$
\begin{gathered}
w_{\alpha c}(z)=W_{z,\alpha c},\qquad w_{\alpha c}(a)=\sum_z a_z W_{z,\alpha c}
\end{gathered}
$$

`z` is the row index of the model's global element or type table, `alpha` denotes the logical basis-path coordinate in the contraction plan, and `c` is an independent channel. The first equation performs direct table lookup, while the second linearly mixes the table rows using scalar coefficients `a_z`. Here `a` is not an irreps copy index, nor are the coefficients required to be non-negative or sum to one. The output weights are organized by the degrees, output copies, and path segments of the same `ContractionPlan`.

[ContractionWeights API](../nn/interactions.md#equitorch.nn.contraction.ContractionWeights)

## equitorch.nn.readouts.denoising

### DenoisingFitting

$$
\begin{gathered}
E=\operatorname{energy}(d),\quad \mathbf f_{\rm clean}=\operatorname{clean}(h),\quad\mathbf f_{\rm selected}=(1-M)\mathbf f_{\rm clean}+M\operatorname{denoising}(h)
\end{gathered}
$$

`d` is the per-node invariant descriptor, `h` is the equivariant hidden feature, and `energy`, `clean`, and `denoising` denote the scalar energy head, clean vector head, and denoising vector head, respectively. `M` is a per-node Boolean noise mask selecting between the two vector predictions, shared across all vector components. Here `E` and the vectors are normalized outputs of the fitting module; restoration of physical statistics and graph-level energy reduction are performed by the subsequent readout.

[DenoisingFitting API](../networks/dpa4.md#equitorch.nn.DenoisingFitting)

### ForceEmbedding

$$
\begin{gathered}
h_i=M_i\,L\!\left(s\|\mathbf F_i\|\,Y\!\left(\frac{\mathbf F_i}{\max(\|\mathbf F_i\|,\epsilon)}\right)\right)
\end{gathered}
$$

Cartesian signs and spherical harmonic basis conversions follow the constructor declaration, and `M` is an optional force mask.

`i` is the node, `F_i` is the input Cartesian force vector, `Y` maps its direction onto the declared spherical harmonic representation, and `L` linearly maps channels within each allowed angular degree `l`. `s` controls the force magnitude scale, `epsilon` prevents division by zero during direction normalization, and `M_i` is an optional node force mask multiplied into all output representation components of that node. The sign and basis transformation between spherical harmonic coefficients and the source Cartesian convention are determined by constructor arguments.

[ForceEmbedding API](../networks/dpa4.md#equitorch.nn.ForceEmbedding)

### SphericalVectorHead

$$
\begin{gathered}
\mathbf v_i=s\,C_{\mathrm{Cartesian}}\,P_{l=1}L(h_i)
\end{gathered}
$$

`h_i` is the node hidden feature, `L` first applies a per-angular-degree channel projection, and `P_l=1` selects only the three components of the `l=1` representation. `C_Cartesian` maps the `l=1` coefficients in the declared real basis to physical `xyz` components, `s` is the output scale, and the resulting `v_i` is the Cartesian vector for each node.

[SphericalVectorHead API](../networks/dpa4.md#equitorch.nn.SphericalVectorHead)

## equitorch.nn.models.dpa4

### SeZMDescriptor

$$
\begin{gathered}
h^{(0)}=\operatorname{embedding}(Z,\mathbf r,c),\quad h^{(k+1)}=\operatorname{interaction}_k(h^{(k)}),\quad d=\operatorname{invariant}(h^{(K)})
\end{gathered}
$$

`Z` denotes the model type index, `r` summarizes graph coordinates and edge geometry, `c` is the invariant condition, `h^(k)` is the node equivariant representation after the `k`-th interaction stage, and `K` is the number of interaction stages. `embedding` constructs the initial node state, `interaction_k` chains local message passing and feed-forward updates, and `invariant` summarizes reading the `l=0` scalars after the terminal residual feed-forward block to obtain the per-node descriptor `d`.

[SeZMDescriptor API](../networks/dpa4.md#equitorch.nn.SeZMDescriptor)

### SeZMModel

$$
\begin{gathered}
(d,h)=\operatorname{descriptor}(\mathcal G),\quad E=\operatorname{fitting}(d,Z,c),\quad(\mathbf F,\mathcal V)=\operatorname{readout}(E,\mathcal G)
\end{gathered}
$$

`G` is the graph data containing types, geometry, edges, and conditions. `descriptor` produces both the invariant descriptor `d` and node hidden representation `h`, and `fitting` predicts energy from the descriptor, type `Z`, and condition `c`. Prior to `readout`, `E` also follows the atomic statistics and graph reduction declared by the model. In the conservative branch, `F` and `V` are forces and virial, respectively, whereas the denoising mode uses an independent vector fitting head and the corresponding physical readout.

[SeZMModel API](../networks/dpa4.md#equitorch.nn.SeZMModel)

## equitorch.nn.execution

### checkpoint_call

$$
\begin{gathered}
\operatorname{Checkpoint}(f,x)=f(x),\qquad D_x\operatorname{Checkpoint}(f,x)=D_xf(x)
\end{gathered}
$$

`f` is the function to recompute, `x` summarizes all its explicit tensor and metadata inputs, and `D_x` denotes the derivative map with respect to the inputs. The identities state that checkpointing changes how intermediate values are saved and recomputed without altering the declared function or its derivatives. When stochastic operations are involved, the same random decisions must be replayed according to the interface contract.

[checkpoint_call API](../nn/regularization.md#equitorch.nn.execution.checkpoint_call)

## equitorch.nn.experts

### ExpertCoefficientNorm

$$
\begin{gathered}
a_{bp}=\begin{cases}\operatorname{softmax}_p(z_b)+0.005,&\mathrm{softmax\_floor},\\ \dfrac{|z_{bp}|+\frac{2}{B}}{\sum_q(|z_{bq}|+\frac{2}{B})},&\mathrm{absolute\_l1}.\end{cases}
\end{gathered}
$$

`B` is the number of systems in the passed logits, and `P` is the number of experts.

`b` is the system index, `p` and `q` in the denominator are expert indices, `z_bp` is the expert logit, and `a_bp` is the generated mixing coefficient. `B` is the number of system rows in the current logits and `P` is the number of experts, so $\frac{2}{B}$ in `absolute_l1` depends on the number of systems. `softmax_floor` adds `0.005` elementwise after softmax, giving a row sum of `1+0.005P`, in contrast to `absolute_l1` whose rows sum to `1`.

[ExpertCoefficientNorm API](../nn/experts.md#equitorch.nn.ExpertCoefficientNorm)

### ExpertLinear

$$
\begin{gathered}
W_b=\sum_p a_{bp}W_p,\qquad y_n=W_{b(n)}x_n+b_0
\end{gathered}
$$

`p` indexes experts, `b` is the system, `a_bp` is the scalar mixing coefficient for that system, `W_p` are the individual expert matrices, and `W_b` is the blended effective matrix. `n` is the input row, and `b(n)` is specified by the contiguous row-segment plan. `b_0` is a shared output bias independent of the expert coefficients, not a system index.

[ExpertLinear API](../nn/experts.md#equitorch.nn.ExpertLinear)

### ExpertSO2Linear

$$
\begin{gathered}
W_b^{(m)}=\sum_p a_{bp}W_p^{(m)},\qquad y_n=\operatorname{SO2Linear}(x_n;W_{b(n)})
\end{gathered}
$$

`m` is the `SO(2)` absolute frequency, `p` is the expert, `b` is the system, and `W_p^(m)` is the real or complex linear weight of that expert at frequency `m`. `a_bp` remains invariant across representation components; `W_b` is blended first, and then the same `SO2Linear` is invoked per row according to its system `b(n)`. The complex block structure of cosine/sine pairs at positive frequencies is preserved by the primitive.

[ExpertSO2Linear API](../nn/experts.md#equitorch.nn.ExpertSO2Linear)

### SegmentPartition

$$
\begin{gathered}
\mathcal S=\{(b,s_b,t_b)\},\qquad [s_b,t_b)\subseteq[0,N),\quad\bigcup_b[s_b,t_b)=[0,N)
\end{gathered}
$$

Each triple records system `b` and its half-open row interval `[s_b,t_b)` along the leading axis of the current input, where `N` is the total number of rows in the current block. The segments cover all rows without overlap in declaration order, and empty systems may correspond to empty intervals. Here `s_b` and `t_b` are row boundaries, not graph edge source and target functions.

[SegmentPartition API](../nn/experts.md#equitorch.nn.SegmentPartition)

### merge_expert_layers

$$
\begin{gathered}
W_{\rm merged}^{(k)}=\sum_pa_{b,p}W_p^{(k)}
\end{gathered}
$$

`b` is the system selected for this export, `p` indexes experts, `k` indexes expert layers in the model, and `a_b,p` is the fixed row of mixing coefficients for that system. Each layer weights the expert matrices at the same coordinates into a single ordinary effective matrix to evaluate that system in a model copy. Non-expert state such as shared biases is preserved as in the original layer.

[merge_expert_layers API](../nn/experts.md#equitorch.nn.merge_expert_layers)

## equitorch.nn.feature_normalization

### IrrepsRMSNorm

$$
\begin{gathered}
v=\sum_{a,m,c}w_{amc}\widetilde x_{amc}^2,\qquad y_{amc}=\gamma_{ac}\frac{\widetilde x_{amc}}{\sqrt{v+\epsilon}}+\mathbf1_{l_a=0,\ p_a\ne-1}\beta_{ac}
\end{gathered}
$$

`a` is the canonical copy, `m` is its component, and `c` is the independent channel. $\widetilde{x}$ is centered only for valid trivial scalars as configured, and `w_amc` is the fixed second-moment weight that already incorporates statistical scaling. `v` is the invariant weighted sum of squares at each leading position, `gamma_ac` is shared across all `m` of that copy, and `beta` is added only to `O(3)` even scalars or `SO(3)` scalars. Explicit `w` must be uniform across the `m` components within each copy and channel so that `v` remains invariant under rotations.

[IrrepsRMSNorm API](../nn/normalization.md#equitorch.nn.IrrepsRMSNorm)

### NormalizationPolicy

$$
\begin{gathered}
y=\operatorname{cast}_{\rm out}\!\left(\gamma\odot\operatorname{Norm}_{\epsilon,\rm compute}(x)+\beta\right)
\end{gathered}
$$

$\operatorname{Norm}_{\epsilon,\rm compute}$ normalizes input $x$ using the stabilization constant $\epsilon$ in the declared compute precision and along the declared statistics axes. $\gamma,\beta$ are optional scale and bias parameters, and $\operatorname{cast}_{\rm out}$ denotes casting to the output precision selected by the policy after the affine transform, yielding $y$.

[NormalizationPolicy API](../nn/normalization.md#equitorch.nn.NormalizationPolicy)

### ScalarNorm

$$
\begin{gathered}
y_c=\frac{\gamma_c\,x_c}{\sqrt{\frac{1}{C}\sum_{c^\prime}x_{c^\prime}^2+\epsilon}}
\end{gathered}
$$

`c` and `c′` index the `C` invariant scalar channels at the same position, and the mean of squared channels gives the RMS second moment. `epsilon` is inside the square root, and `gamma_c` is the per-channel scale. This formula does not subtract the mean or add a shift bias, and statistics are computed independently across all other leading axes.

[ScalarNorm API](../nn/normalization.md#equitorch.nn.ScalarNorm)

### SphericalNorm

$$
\begin{gathered}
\widetilde x^{(l)}=x^{(l)}-\mathbf1_{l=0}\mu,\quad v=\sum_{l,m,c}a_{lm}(\widetilde x^{(l)}_{mc})^2,\quad y^{(l)}=\gamma_l\widetilde x^{(l)}(v+\epsilon)^{-\frac{1}{2}}+\mathbf1_{l=0}\beta
\end{gathered}
$$

$l$ is the source angular degree, $m$ is its retained component, and $c$ is the channel. $\mu$ is the `l=0` mean computed as configured, and $a_{lm}$ is the effective weight that already absorbs channel averaging and statistical-scope reduction scaling; by default channel averaging includes $\frac{1}{C}$, where $C$ is the number of channels. $v$ is the second moment over the selected scope, $\epsilon$ is the stabilization constant, $\gamma_l$ may vary per channel, and $\beta$ applies only to `l=0`. The scalar LayerNorm branch has separate statistics. Statistics on a truncated layout are interpreted under local `SO(2)` action, while full `SO(3)` requires retaining all components of each degree.

[SphericalNorm API](../nn/normalization.md#equitorch.nn.SphericalNorm)

## equitorch.nn.ffn

### EquivariantFeedForward

$$
\begin{gathered}
y=L_{\rm out}\!\left(\mathcal A(L_{\rm in}(x))\right)
\end{gathered}
$$

`L_in` and `L_out` are the preceding and succeeding per-irrep channel projections, and `A` is the declared equivariant activation or function-space nonlinear composition. The input `x` and output `y` reside in the same sampling domain, and the transformation law of representation components is preserved by each submodule. This expression gives the feed-forward branch itself; any outer residual addition is orchestrated by the interaction block.

[EquivariantFeedForward API](../nn/interactions.md#equitorch.nn.EquivariantFeedForward)

### FocusSphericalGate

$$
\begin{gathered}
y^{(0)}_{fc}=\phi(x^{(0)}_{fc}),\qquad y^{(l)}_{mfc}=x^{(l)}_{mfc}\sigma(W_{lfc}x^{(0)}_f+b_{lfc})
\end{gathered}
$$

When an external gate branch is present, the scalar output is the raw scalar multiplied by the activated external branch, and the gate is also generated from that branch.

`f` is the independent feature group, `c` is the channel, `l` is the angular degree, and `m` is the retained component of that degree. `x_f^(0)` is the invariant scalar vector of that group. `W_lfc` is a row of weights generating the gate from scalar channels, `b_lfc` is its bias, the `sigma` gate is shared across all `m` of the same group, degree, and channel, and `phi` activates only `l=0`. When an independent gate source is present, its `l=0` slice is used to generate the gate, modifying the scalar product branch as described in the main documentation.

[FocusSphericalGate API](../networks/dpa4.md#equitorch.nn.FocusSphericalGate)

## equitorch.nn.readouts.fitting

### ScalarFiLM

$$
\begin{gathered}
(a,b)=\operatorname{projector}_{t}(c),\qquad y=x\odot[1+e^{s_t}\tanh(a)]+e^{b_t}\tanh(b)
\end{gathered}
$$

`c` is the condition encoding, `t` specifies the FiLM target, and `s_t`, `b_t` are the respective log-strengths for that target.

`c` is the shared condition encoding, `t` is the index of the modulated target rather than a time variable, and `projector_t` splits the condition into a channel scaling signal `a` and shift signal `b`. `s_t` and `b_t` are log-parameters of the two strengths for that target, each exponentiated to ensure positive strength. `b_t` is distinct from the `b` produced by the condition projection. Modulation acts per scalar channel, and the output `y` preserves the shape of the target `x`.

[ScalarFiLM API](../nn/scalar_conditions.md#equitorch.nn.ScalarFiLM)

### ScalarFittingNetwork

$$
\begin{gathered}
h_0=\operatorname{film}_0(d,c)\oplus a,\qquad h_{k+1}=\operatorname{film}_{k+1}(\operatorname{layer}_k(h_k),c),\qquad y=\operatorname{output}(h_K)
\end{gathered}
$$

`d` is the input descriptor part, `a` is the immediately following auxiliary scalar column, `c` is the shared condition, and `oplus` denotes feature concatenation. `k` indexes hidden units, `h_k` is their scalar state, and `film_k` applies conditional modulation at the corresponding entry or hidden layer, reducing to the identity map when unconfigured. After `K` hidden units, `output` projects `h_K` to the desired property channels.

[ScalarFittingNetwork API](../nn/scalar_conditions.md#equitorch.nn.ScalarFittingNetwork)

### ScalarGatedLayer

$$
\begin{gathered}
(v,g)=Wx+b,\qquad y=v\odot\phi(g)
\end{gathered}
$$

The scalar linear map `Wx+b` simultaneously produces an equal-width value branch `v` and gate branch `g`, and `phi` is the declared activation applied solely to `g`. `odot` denotes elementwise multiplication across corresponding output channels; since both branches are invariant scalars, the product remains valid as an invariant fitting feature.

[ScalarGatedLayer API](../nn/scalar_conditions.md#equitorch.nn.ScalarGatedLayer)

### ScalarPropertyFitting

$$
\begin{gathered}
\widetilde d_i=d_i\oplus a_i,\\
\widetilde d_i^{0}=0\oplus a_i,\\
y_i=m_{z_i}[F_{z_i}(\widetilde d_i,c)-v_{z_i}F_{z_i}(\widetilde d_i^0,c)+b_{z_i}],\\
h_i=H_{z_i}(\widetilde d_i,c)
\end{gathered}
$$

`a_i` collects frame, atomic, and conditional auxiliary inputs, with frame/atomic inputs normalized by declared statistics. `F`/`H` are the output and hidden features, respectively, `v` controls vacuum descriptor baseline subtraction, and `m` is the type keep mask. This layer returns both per-node scalars and hidden features.

`i` is the node, `z_i` is the model type, `F_z` and `H_z` denote the property output and hidden features routed for that type, `b_z` is the atomic offset, and `m_z` is the output keep mask. $\widetilde{d}^0$ zeroes out only the descriptor `d_i` while retaining the auxiliary input `a_i` and condition `c`, constructing the vacuum baseline controlled by switch `v_z`. `y_i` is the per-node property and `h_i` is the additionally returned hidden feature, which is not automatically zeroed by the output mask.

[ScalarPropertyFitting API](../nn/scalar_conditions.md#equitorch.nn.ScalarPropertyFitting)

## equitorch.nn.gating

### GlobalGatedLinear

$$
\begin{gathered}
(s,g,v)=\operatorname{Linear}(x),\qquad y=\phi(s)\oplus[\sigma(g)\odot v]
\end{gathered}
$$

`Linear` is a per-degree linear projection of the input `SO(3)` irreps, whose outputs are organized into actual scalars `s`, extra invariant scalar gates `g`, and higher-degree values `v`. `phi` activates the scalar branch, `sigma(g)` is shared across all representation components of each higher-degree copy, and `oplus` reassembles the scalar outputs and gated higher-degree outputs according to the declared irreps.

[GlobalGatedLinear API](../nn/gating.md#equitorch.nn.gating.GlobalGatedLinear)

### IrrepsGatedActivation

$$
\begin{gathered}
y=\bigoplus_{a:l_a=0}\phi_a(x_a)\ \oplus\ \bigoplus_{a:l_a>0}\phi_g(g_a)x_a
\end{gathered}
$$

`a` indexes canonical copies, `l_a` is its angular degree, `x_a` is the value of that copy, and `g_a` is the independent invariant gate paired with each higher-degree copy. `phi_a` processes `l=0` scalars and `phi_g` processes gates. Any `phi_a` used for `O(3)` odd scalars must also be compatible with the parity declared for the output. `oplus` denotes reassembly according to output `irreps`, and cannot be used to omit the layout requirements of the actual gate slots in the input.

[IrrepsGatedActivation API](../nn/gating.md#equitorch.nn.IrrepsGatedActivation)

### SphericalGate

$$
\begin{gathered}
y^{(0)}=\phi_0(x^{(0)}),\qquad y^{(l)}_{mc}=x^{(l)}_{mc}\phi_g(g_{lc})\quad(l>0)
\end{gathered}
$$

The superscript `l` is the source angular degree, `m` indexes retained components of that degree, and `c` is the independent channel. `g_lc` is the independent scalar gate source supplied for `l>0`. `phi_0` activates only the global `l=0` degree, while `phi_g(g_lc)` is shared across all retained `m` with the same `l` and `c`. Full coefficients are interpreted under `SO(3)`, and truncated coefficients follow the local `SO(2)` contract.

[SphericalGate API](../nn/gating.md#equitorch.nn.SphericalGate)

### SO2GatedMLP

$$
\begin{gathered}
y^{(0)}=\operatorname{MLP}_0(x^{(0)}),\qquad y^{(m)}=\sigma(\operatorname{MLP}_{g,m}(x^{(0)}))\,x^{(m)}
\end{gathered}
$$

`m` is the `SO(2)` absolute frequency, `x^(0)` contains local zero-frequency invariants, and `x^(m)` is a canonical copy of positive-frequency cosine/sine components. `MLP_0` updates scalars, while `MLP_g,m` generates an invariant gate from the same zero-frequency scalars and scales both components of the positive-frequency pair after `sigma`. Zero-frequency invariants are invariant only under the `SO(2)` action around the declared local axis and are not automatically global rotation invariants.

[SO2GatedMLP API](../nn/interactions.md#equitorch.nn.gating.SO2GatedMLP)

### IrrepsNormGate

$$
\begin{gathered}
n_{ac}=\sqrt{\sum_m x_{amc}^2},\quad g=\operatorname{fc}(x^{(0)}\oplus n^{(l>0)}),\quad y=g^{(0)}\oplus(g^{(l>0)}\odot x^{(l>0)})
\end{gathered}
$$

`a` is the canonical copy, `m` is the representation component, `c` is the channel, and `n_ac` is the norm computed across all `m` of that copy. `fc` maps the concatenation of original trivial scalars `x^(0)` and higher-degree norms to invariants; one part of its output directly updates the scalars, and the other rescales the original higher-degree values per copy. All `m` of the same copy share a gate, and derivatives at zero norm follow the actual ReLU and square-root branch conventions.

[IrrepsNormGate API](../networks/qhnet.md#equitorch.nn.gating.IrrepsNormGate)

## equitorch.nn.geometry

### EdgeFrame

$$
\begin{gathered}
\widehat{\mathbf e}_{\parallel}=\frac{\mathbf r}{\|\mathbf r\|},\qquad \mathcal D=\bigoplus_l D^l(R(\mathbf r))
\end{gathered}
$$

`R` is generated by the declared random, masked, or smooth frame strategy, and the roll degree of freedom about the axis and the actual coefficient basis follow that strategy.

`r` is the edge displacement, $\widehat{\mathbf e}_{\parallel}$ is the ideal unit axis direction, and `R(r)` is the global-to-local frame selected by the declared strategy. `D^l` is the action of that frame in the degree-`l` real representation, and $\mathcal{D}$ organizes the representation blocks of each declared angular degree into the feature transform, shared across copies and channels. Smooth norms, masking, and roll gauge freedom about the axis belong to the frame strategy, and the ideal direction formula cannot substitute for the definitions of these actual branches.

[EdgeFrame API](../nn/edge_frames.md#equitorch.nn.EdgeFrame)

### random_edge_frame

$$
\begin{gathered}
RR^{\mathsf T}=I,\quad\det R=1,\qquad R\widehat{\mathbf a}=\widehat{\mathbf y}
\end{gathered}
$$

`a` is the masked unit direction, which equals the raw unit direction when `rotation_mask` is off.
The roll orientation of the frame about the axis is chosen according to the declared random strategy.

`R` is a `3×3` active proper rotation in physical Cartesian coordinates; orthogonality and `det R = 1` ensure it belongs to `SO(3)`. $\widehat{\mathbf a}$ is the unit direction after the masking strategy, and $\widehat{\mathbf y}$ is the local target axis specified by that strategy. The remaining roll angle around `a` is chosen via the random strategy and is independent of the magnetic component `m` in the representation.

[random_edge_frame API](../nn/edge_frames.md#equitorch.nn.geometry.random_edge_frame)

### smooth_edge_quaternion

$$
\begin{gathered}
q_+=\operatorname{norm}(1+z,y,-x,0),\quad q_-=\operatorname{norm}(-x,0,1-z,y),\\q=\operatorname{nlerp}(q_-,q_+,w(\frac{1}{2}(z+1)))
\end{gathered}
$$

`(x,y,z)` is the edge direction using the epsilon-smoothed norm, `w` is a $C^\infty$ switch, and when `random_roll=True` it is left-multiplied by a random rotation quaternion about the local Z axis.

`x`, `y`, `z` are edge direction components processed with the epsilon-smoothed norm, and `q_+`, `q_-` represent candidate quaternions in `(w,x,y,z)` order in the two charts. `norm` denotes the quaternion normalization of this strategy, `nlerp` denotes normalized linear interpolation, and `w` is the smooth switching function acting on $\frac{1}{2}(z+1)$. This blending determines the edge local frame, and an additional `random_roll` injects a random gauge rotation along the local Z axis.

[smooth_edge_quaternion API](../nn/edge_frames.md#equitorch.nn.geometry.smooth_edge_quaternion)

## equitorch.nn.readouts.gradient

### ForceStressOutput

$$
\begin{gathered}
\mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\qquad\mathcal V=-\frac{\partial E}{\partial\epsilon},\qquad\sigma=-\frac{\mathcal V}{V}
\end{gathered}
$$

`E` is the model's scalar energy sum, `r_i` is the node position, and `epsilon` here is the strain tensor applied to positions and the unit cell rather than a numerical stabilization constant. `F` is the negative position gradient, $\mathcal{V}$ is the virial (the negative strain gradient), and `V` is the positive physical unit cell volume `|det(cell)|`, so `sigma` follows the convention of negative virial divided by volume. The position/strain formulas correspond to their respective derivative branches, while source outputs with precomputed edge vectors use their separately declared `edge_forces` convention.

[ForceStressOutput API](../nn/physical_readout.md#equitorch.nn.readouts.gradient.ForceStressOutput)

### GradientOutput

$$
\begin{gathered}
g_k=-\frac{\partial\sum s}{\partial x_k}
\end{gathered}
$$

`s` is a precomputed differentiable target tensor in the dictionary, with the sum spanning all its elements. `k` identifies the field to differentiate with respect to, and `x_k` may have any declared shape. `g_k` is the negative gradient with respect to that field and shares its shape; the field must already be connected to the autograd graph when the target is produced, and cannot be retroactively attached by setting `requires_grad` only at readout time.

[GradientOutput API](../nn/gradient_output.md#equitorch.GradientOutput)

## equitorch.nn.linears

### DegreeChannelLinear

$$
\begin{gathered}
y^{(l)}_{mfo}=\sum_iW^{(l)}_{foi}x^{(l)}_{mfi}+\mathbf1_{l=0}b_{fo}
\end{gathered}
$$

`l` and `m` are the source angular degree and its retained component, `f` is the feature group, and `i` and `o` here are input and output channel indices rather than node indices. `W^(l)_foi` may be independent per group or shared across groups as configured, with all `m` and canonical copies of the same degree sharing the same channel matrix. The bias `b_fo` acts only on `l=0`. If frame slots are folded into the channel axis, their unpacking and restoration are declared by the calling layout.

[DegreeChannelLinear API](../nn/linears.md#equitorch.nn.linears.DegreeChannelLinear)

### SphericalChannelLinear

$$
y^{(l)}_{mo}=\sum_i W^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o.
$$

$x,y$ are full single-copy spherical inputs and outputs. $l,m$ are the angular degree and component, and $i,o$ index input and output channels. $W^{(l)}$ is the matrix shared at that degree, and $b_o$ is an optional `l=0` bias whose write target is gated by the indicator function $\mathbf1_{l=0}$.

[SphericalChannelLinear API](../nn/linears.md#equitorch.nn.linears.SphericalChannelLinear)

## equitorch.nn.graph_model

### GraphModel

$$
\begin{gathered}
\operatorname{output}=\operatorname{model}(\{(k,\mathcal D[k]):k\in\mathcal K_{\rm input}\cap\operatorname{keys}(\mathcal D)\})
\end{gathered}
$$

$\mathcal D$ is the input field dictionary, $k$ is a field name, $\mathcal K_{\rm input}$ is the whitelist, and $\operatorname{keys}(\mathcal D)$ are the keys actually present. The intersection of the two is taken to construct the working dictionary before passing it to the inner model.

[GraphModel API](../networks/nequip.md#equitorch.nn.graph_model.GraphModel)

### SequentialGraphNetwork

$$
\begin{gathered}
\mathcal D_K=f_K\circ\cdots\circ f_1(\mathcal D_0)
\end{gathered}
$$

`D_0` is the initial graph dictionary, `f_1` through `f_K` are graph modules executed in registration order, and `K` is the number of modules. Composition starts from the rightmost `f_1`; each module's returned working dictionary becomes the input to the next module, while added fields, overwrite behavior, and irreps follow the contracts of the respective submodules.

[SequentialGraphNetwork API](../networks/nequip.md#equitorch.nn.graph_model.SequentialGraphNetwork)

## equitorch.nn.grid

### FocusFrameProjection

$$
\begin{gathered}
f_{g f c}=\sum_jA_{gj}x_{jfc},\qquad x_{jfc}^{\prime}=\sum_gB_{jg}f_{gfc}
\end{gathered}
$$

Feature groups, channels, and frame indices are unpacked and restored according to the layout declaration, and matrices `A`/`B` are shared grid synthesis/analysis operators.

`j` is the coefficient-and-frame coordinate after layout unpacking, `g` is the grid sampling coordinate, `f` is the independent feature group, and `c` is the channel. On the left-hand side `f_gfc`, the letter `f` is also the name of the sampled field and does not denote summing over feature groups. `A` and `B` are fixed synthesis and analysis matrices contracting only over `j` or `g`, keeping feature groups and channels independent throughout. The grid axis may include function copies, and frame slots are unpacked and restored around the projection according to the layout.

[FocusFrameProjection API](../nn/grid.md#equitorch.nn.grid.FocusFrameProjection)

### GatedSphericalGridActivation

$$
\begin{gathered}
u=B[(Ax_A)\odot(Ax_B)],\qquad y=\operatorname{Gate}(u,\sigma(g))+\operatorname{Lift}_0[\operatorname{SiLU}(s_A)\odot s_B]
\end{gathered}
$$

The input value channels are split into `x_A` and `x_B`, the independent scalars are split into `s_A`, `s_B`, and `g`, and the scalar increment is added only to `l=0`.

`A` and `B` are the synthesis and analysis matrices, `x_A` and `x_B` are the two halves of the value input split evenly along channels, and `u` is the coefficient obtained by pointwise multiplication of the two sampled fields followed by backward projection. Independent scalar inputs are split into `s_A`, `s_B`, and gate source `g`; the first two form a SwiGLU scalar increment, while `sigma(g)` modulates `u` with an invariant gate. `Lift_0` writes the scalar increment only to `l=0`, while higher degrees retain the gated output of the grid product.

[GatedSphericalGridActivation API](../nn/grid.md#equitorch.nn.grid.GatedSphericalGridActivation)

### SphericalGridActivation

$$
\begin{gathered}
y=B\,\phi(Ax)
\end{gathered}
$$

`x` is spherical coefficients, `A` synthesizes them into a sampled field, `phi` is a scalar-channel function shared across grid points, and `B` analyzes the processed field back into the retained coefficients. Input and output channels may be changed by `phi`, while leading axes such as graphs or feature groups are processed independently. If an independent scalar branch is enabled, the `l=0` degree is additionally replaced or added according to `scalar_mode`. Non-polynomial `phi` on a finite grid generally incurs quadrature and aliasing errors.

[SphericalGridActivation API](../nn/grid.md#equitorch.nn.SphericalGridActivation)

## equitorch.nn.grid_network

### PolynomialGridNetwork

$$
\begin{gathered}
p=s(x_A)\oplus s(x_B),\\
u,v=\operatorname{branches}(x_A,x_B),\\
z=L_{\rm out}B[(Au)\odot(Av)],\\
y=\mathcal R\!\left(\operatorname{Gate}(z,\sigma(W_gp))+\operatorname{Lift}_0\phi(p)\right)
\end{gathered}
$$

`self` mode splits the input into two halves `x_A` and `x_B`, while `cross` mode uses `query`/`context`. `product` directly uses the two branches, and both projections in `mlp`/`self` consume the concatenated input. `branch` sums the grid-product branches with `softmax`. `R` denotes the declared frame contraction and residual scaling.

`s` extracts the `l=0`, `k=0` scalars from each operand, `p` is the concatenation of the two scalar sets, and `branches` generates the coefficients `u`, `v` to be multiplied. `A` and `B` are fixed synthesis and analysis operators, `L_out` is the post-product channel projection, `W_g p` produces the invariant gate, and `phi(p)` gives the scalar branch added to `l=0`. $\mathcal{R}$ denotes optional frame contraction and output residual scaling. Feature groups `F` and independent channels `C` are not quadrature coordinates.

[PolynomialGridNetwork API](../nn/grid.md#equitorch.nn.PolynomialGridNetwork)

## equitorch.nn.readouts.hamiltonian

### OrbitalExpansion

$$
\begin{gathered}
z^{L,\alpha}_M=\left(\sum_c W^{L}_{\alpha c} x^{L,c}_M + \mathbf{1}_{L=0,\,p\ne -1} b_\alpha\right) M^{\mathrm{irrep}}_{L,\alpha},\\
H_{\mu\nu}=\sum_{L,M,\alpha}C^{LM\alpha}_{\mu\nu}z^{L,\alpha}_M \quad(\text{spinless}),\qquad
T_{\mu\nu q}=\sum_{L,M,\alpha}C^{LM\alpha}_{\mu\nu q}(z_{\mathrm{re}}^{L,\alpha}{}_M + i\,z_{\mathrm{im}}^{L,\alpha}{}_M),\quad
H_{\mu s,\nu s'}=\sum_{q=0}^3 T_{\mu\nu q}(\sigma_q)_{ss'} \quad(\text{spinful})
\end{gathered}
$$

`L` is the coupled angular degree, `M` is its magnetic component, `c` is the same-degree input coordinate, and `alpha` indexes output orbital-coupled copies; `W` (internal static or external dynamic weights) and true-scalar bias (`0` under $SO(3)$, `0e` under $O(3)$) produce coupled coefficients masked directly in irreps space by $M^{\mathrm{irrep}}_{L,\alpha} = M_L(s_L(\alpha)) \wedge M_R(s_R(\alpha))$. Spinless mode applies two-factor $(\mathcal O_L, \mathcal O_R)$ inverse CG expansion; spinful mode applies dual real/imaginary three-factor $(\mathcal O_L, \mathcal O_R, \mathcal S)$ expansion (`1x0+1x1` under $SO(3)$, `1x0e+1x1e` under $O(3)$) followed by Pauli contraction in $(I, \sigma_y, \sigma_z, \sigma_x)$.

[OrbitalExpansion API](../nn/tensor_readout.md#equitorch.nn.readouts.hamiltonian.OrbitalExpansion)

## equitorch.nn.readouts.operator_readout

### OperatorBlockReadout

$$
\begin{gathered}
\widetilde H_{ii}=\operatorname{Expand}_{\mathrm{onsite}}(h_i;\, M^{\mathrm{irrep}}_{Z_i,Z_i}),\qquad
\widetilde H_{e}=\operatorname{Expand}_{\mathrm{offsite}}(p_e;\, M^{\mathrm{irrep}}_{Z_{\mathrm{dst}(e)},Z_{\mathrm{src}(e)}}),\\
H_{ii}=s\,(\widetilde H_{ii}+\widetilde H_{ii}^\dagger),\qquad
H_{e}=s\,(\widetilde H_{e}+\widetilde H_{\mathrm{rev}(e)}^\dagger)
\end{gathered}
$$

Combines two `OrbitalExpansion` branches (`onsite` for nodes and `offsite` for directed pairs). For element-mapping `orbitals`, common padded slots and shell masks are derived per canonical `(l, p)` and applied in coupled irreps space; single common `Irreps` disables element masking. Finally, graph-level Hermitian symmetrization is applied according to `symmetrize` ($s=\tfrac12$ for `"mean"`, $s=1$ for `"sum"`, or skipped for `None`).

[OperatorBlockReadout API](../nn/tensor_readout.md#equitorch.nn.OperatorBlockReadout)

## equitorch.nn.initial_embedding

### ChargeSpinCondition

$$
\begin{gathered}
c_b=\operatorname{mixing}\!\left(E_q(q_b)\oplus E_s(s_b)\right)
\end{gathered}
$$

`b` is the graph index, and `q_b` and `s_b` are zero-based charge and spin category indices after data preparation rather than continuous physical charge/spin values directly. `E_q` and `E_s` are two embedding tables, `oplus` concatenates their scalar vectors, and `mixing` generates the graph-level condition `c_b`. Broadcasting to nodes is handled by subsequent modules.

[ChargeSpinCondition API](../networks/dpa4.md#equitorch.nn.ChargeSpinCondition)

### EnvironmentSeed

The edge displacement is $\boldsymbol v_e\in\mathbb R^3$, the envelope is $c_e$, and the smoothed distance is $r_e=\sqrt{\|\boldsymbol v_e\|^2+\epsilon^2}$. Radial features and endpoint model types produce the invariant filter $f_e\in\mathbb R^S$, where `S` is `embed_dim`. The environment consisting of one scalar and three vector components is $u_e\in\mathbb R^4$. $s_e$ is the source scalar weight, and $\eta_i$ is the passed `inverse_degree`.

$$
 u_e=c_e\begin{pmatrix}\frac{1}{r_e}\\\frac{\boldsymbol v_e}{r_e^2}\end{pmatrix},\qquad
 A_i=\eta_i\sum_{e:t(e)=i}s_e\,u_e f_e^{\mathsf T}\in\mathbb R^{4\times S}.
$$

$e$ is an edge and $i$ is a target node. $u_e$ combines one radial scalar and three directional components, $f_e$ is the radial filter, $s_e$ is the source weight, and $\eta_i$ is the node normalization factor. The outer product $u_e f_e^{\mathsf T}$ is accumulated over incoming edges to obtain the environment matrix $A_i$.

Let `a` be `axis_dim` with $0<a<S$. Retaining the first $a$ columns along the filter axis, we compute $G_i\in\mathbb R^{S\times a}$ and the output modulation feature

$$
 G_i=A_i^{\mathsf T}A_i[:,0:a],\qquad
 h_i=\operatorname{projection}(\operatorname{vec}G_i).
$$

Rotations act only on the three vector components of the environment, i.e., $A_i'=\operatorname{diag}(1,R)A_i$. This left-multiplied matrix is orthogonal and therefore cancels in the inner product of $G_i$. Truncating the filter columns preserves this invariance, and the output can serve as the scalar FiLM modulation feature for SeZM; see [Initialization Modules](../networks/dpa4.md#geometry) for the interface.

Both indices of `G_i` belong to filter columns: if `j` ranges over all `S` columns and `k` over the first `a` columns, then `G_i,jk` is the inner product of the corresponding two columns of `A_i` over one scalar plus three vector components. `vec` flattens the `S×a` matrix in declaration order, from which `projection` generates node-invariant modulation channels. Here `a` is `axis_dim`, not an atom index or irreps copy.

[EnvironmentSeed API](../networks/dpa4.md#equitorch.nn.EnvironmentSeed)

### GeometricSeed

$$
\begin{gathered}
h^{(l)}_{i m c}=d_i^{-1}\sum_{e:t(e)=i}w_e R_{e l c}Y^l_m(\widehat{\mathbf r}_e),\quad l>0,\qquad h_i^{(0)}=0
\end{gathered}
$$

`i` is the node, `e` is an edge pointing to that node, `l` and `m` are the output angular degree and component, and `c` is the independent channel. Here `R_elc` is the radial coefficient rather than a rotation matrix. `Y` summarizes the directional lifting coefficients supplied by the caller; the actual interface reads `zonal`, whose spherical harmonic normalization or inverse Wigner column scaling is determined by the input producer. `w_e` is an optional invariant source weight, `d_i^(-1)` summarizes the passed `inverse_degree`, and `l=0` is explicitly zeroed so that only directional features are supplemented.

[GeometricSeed API](../networks/dpa4.md#equitorch.nn.GeometricSeed)

### lift_zonal

Let $a$ be the zero-frequency coefficients of each local copy, $Z_0$ fill them into the zero-frequency slots of the local `m_block`, and $P^{\mathsf T}$ zero-pad the retained coefficients back to the full space. Denoting the supplied inverse operator as $A_{\rm supplied}$, we have

$$
\begin{gathered}
x_{\rm global}=A_{\rm supplied}P^{\mathsf T}Z_0a
\end{gathered}
$$

The operator directly uses the currently supplied matrix. Inverse scaling or edge envelopes may already be baked into that matrix, and the `full` format also permits a full feature-space matrix. Its layout, scaling, and derivatives are jointly determined by the matrix producer and the [alignment interface](../primitives/o2_alignment.md#aligned).

`a` collects the local zero-frequency amplitude for each source canonical copy and channel, and `Z_0` is the fixed embedding that populates these zero-frequency slots rather than an atomic number. `P^T` pads the omitted representation components, and `A_supplied` maps the local coefficients back to the full global space. Independent channels share the same geometric matrix. This expression lifts under the given inverse matrix and cannot recover non-zero-frequency information that was truncated and omitted from the input.

[lift_zonal API](../primitives/o2_alignment.md#equitorch.nn.lift_zonal)

## equitorch.nn.interaction

### SphericalInteraction

$$
\begin{gathered}
h_0=x+\operatorname{message}(x),\qquad h_{k+1}=h_k+\operatorname{ffn}_k(h_k)
\end{gathered}
$$

This expression is for the configuration without depth-attention. When depth attention is enabled, each unit first aggregates the declared history set via `DepthAttentionResidual` before executing the corresponding `message`/`ffn`, and the historical state is updated according to the `unit` or `block` strategy.

`x` is the node state entering the interaction block, `message` is the message update branch, and `h_0` is the state after the first residual addition. `k` indexes subsequent feed-forward units, and `ffn_k` produces increments in the same representation space as `h_k`. The sequential addition form written above corresponds to the configuration with depth attention disabled. When depth attention is enabled, the weights of historical sources and update scope are separately declared by the `unit` or `block` strategy.

[SphericalInteraction API](../networks/dpa4.md#equitorch.nn.SphericalInteraction)

## equitorch.nn.local_frames

### LocalFrameMap

$$
\begin{gathered}
x_{\rm local}=P D(R)x,\qquad x_{\rm global}=D(R)^{-1}P^{\mathsf T}x_{\rm local}
\end{gathered}
$$

`R` constructs a frame from the edge direction aligned precisely to local `+Z`, `D(R)` is the full `SO(3)` representation action, and `P` permutes coefficients from global angular-degree-major order to local `SO(2)` frequency-block order. This interface retains all frequencies, so `P` is a layout permutation rather than a truncating projection that discards frequencies, and `P^T` is the inverse permutation. The inverse direction first restores the coefficient ordering and then maps back to the global frame via `D(R)^(-1)`, with copies and channels sharing the geometric action.

[LocalFrameMap API](../nn/edge_frames.md#equitorch.nn.LocalFrameMap)

## equitorch.nn.low_rank

### LowRankWeight

$$
\begin{gathered}
W_{\rm eff}=W_{\rm base}+sBA,\qquad A\in\mathbb R^{r\times I},\quad B\in\mathbb R^{O\times r}
\end{gathered}
$$

`I` and `O` are the matrix input width and flattened output width, `r` is the low-rank factor width, `A` is the `r×I` input basis, and `B` is the `O×r` output coefficients. `s` is the fixed post-contraction multiplier, `W_base` is the independent base matrix, and `W_eff` is the effective matrix actually handed to the underlying linear layer. An explicit group axis may be folded into `O` while sharing `A`, and `batch_shape` declares mutually independent factor batches.

[LowRankWeight API](../nn/low_rank.md#equitorch.nn.LowRankWeight)

### merge_low_rank

$$
\begin{gathered}
W_{\rm merged}\leftarrow W_0+sBA
\end{gathered}
$$

`W_0` is the current base matrix, `A` and `B` are the registered low-rank factors, and `s` is the declared scale of that increment. The arrow indicates materializing the current effective value `W_0+sBA` into the merged weight; the forward maps before and after merging agree under the same effective parameter values, and existing biases do not belong to this increment.

[merge_low_rank API](../nn/low_rank.md#equitorch.nn.merge_low_rank)

### parametrize_low_rank

$$
\begin{gathered}
W=W_0+sBA
\end{gathered}
$$

`W_0` is the original matrix of the parametrized layer, `A` and `B` are the added input basis and output coefficients, and `s` is the increment multiplier. The equation describes the effective weight `W` obtained upon parameter access. The original linear operator continues to consume `W`, while the base matrix and low-rank factors retain their own parameter coordinates.

[parametrize_low_rank API](../nn/low_rank.md#equitorch.nn.parametrize_low_rank)

## equitorch.nn.message_passing

### TensorProductMessage

$$
\begin{gathered}
m_e=\operatorname{TP}_{u1u}(x_{s(e)},Y_e;w_e),\qquad y_i=\operatorname{ScatterSum}_{t(e)=i}(m_e)
\end{gathered}
$$

Tensor product paths, copy connections, and aggregation normalization are declared by the constructor, while edge attributes keep a single shared channel.

`e` is an edge, `s(e)` and `t(e)` are the source and target endpoints, `x` is node features, `Y_e` is the single-channel edge irreps, and `w_e` is the invariant weights arranged by copy path and channel. `TP_u1u` shares the edge irreps across node channels; `m_e` remains in the edge domain, and `ScatterSum` then aggregates it to the target node `y_i`. Envelope or source scaling and degree normalization are declared by the aggregation constructor rather than determined by CG coupling rules.

[TensorProductMessage API](../nn/interactions.md#equitorch.nn.TensorProductMessage)

## equitorch.nn.mlp

### ScalarMLPFunction

$$
\begin{gathered}
h_0=x,\quad h_{k+1}=\phi_k(h_k(s_kW_k)+b_k),\qquad y=h_K
\end{gathered}
$$

`k` indexes scalar linear layers, `h_k` is the layer input, `W_k` is stored as input width × output width for right multiplication, `s_k` is the declared variance scale for that layer, and `b_k` is the output bias. `phi_k` is the configured per-scalar activation, typically the identity for the final layer, and `K` is the total number of linear layers. This equation describes the actual scaled parametrization and does not guarantee that arbitrary input data achieve the target variance used at initialization.

[ScalarMLPFunction API](../nn/scalar_networks.md#equitorch.nn.mlp.ScalarMLPFunction)

## equitorch.nn.normalization

### IrrepsScaleShift

$$
\begin{gathered}
y_{iam}=\frac{1}{s_{z_i,a}}\left(x_{iam}-\mathbf1_{l_a=0,\ p_a\ne-1}b_{z_i,a}\right)
\end{gathered}
$$

`i` is the node, `z_i` is its model type, `a` is the canonical copy, and `m` is the component of that copy. `s_z_i,a` is the nonzero scalar scale for that type and copy, shared across all `m`. `b_z_i,a` is subtracted only from trivial scalars to avoid introducing a fixed direction for non-trivial irreps. Here the inverse normalization $\frac{1}{s}(x-b)$ is computed; restoring physical scale uses $sx+b$.

[IrrepsScaleShift API](../nn/scalar_scaling.md#equitorch.nn.IrrepsScaleShift)

## equitorch.nn.readouts.physical_readout

### ConservativeEdgeReadout

The canonical edge vector is $\mathbf v_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathrm{shift}_e$. A conservative interpretation of position forces requires all position dependence of the energy to enter through these vectors, with periodic shifts held fixed in position derivatives. Let $k_e$ be the numeric value of Boolean `keep`; actual assembly uses the masked gradient

$$
\begin{gathered}
g_e=\frac{\partial\sum E}{\partial\mathbf v_e},\quad
\widetilde g_e=k_eg_e,\quad
\mathbf F_i=\sum_{e:s(e)=i}\widetilde g_e-\sum_{e:t(e)=i}\widetilde g_e,\quad
\mathcal V=-\sum_e\widetilde g_e\otimes\mathbf v_e
\end{gathered}
$$

Atomic virials are obtained by splitting evenly between the two endpoints, adding $\mathbf F_i\otimes\Delta\mathbf r_i$ when coordinate corrections are provided. Scatter endpoints must correspond to the vector's position dependence. Zero energy gradient on dropped edges is a sufficient condition for preserving conservative forces of the reported energy, which synchronized energy masking satisfies. See [Conservative Edge Readout](../nn/physical_readout.md#conservative-edges) for the physical scope of general filtering.

`g_e` is the covector of energy with respect to canonical edge vectors, and $\widetilde{g}$ is the gradient filtered by `keep`. The two terms of `F_i` accumulate positive contributions at the source endpoint and negative contributions at the target endpoint, respectively. In the outer product $\widetilde{g}\otimes v$, the first index comes from gradient components and the second from vector components; $\mathcal{V}$ is the virial summed from negative outer products rather than stress already divided by volume. When used per graph, the sums fall within the scatter node and edge domains declared for that graph.

[ConservativeEdgeReadout API](../nn/physical_readout.md#equitorch.nn.readouts.physical_readout.ConservativeEdgeReadout)

### DenoisingReadout

Let $\bar z_i=\max(z_i,0)$ be the safe type index and $a_i=\mathbf1_{z_i\ge0}\operatorname{int32}(\mathrm{type\_keep}_{\bar z_i})$ be the valid atom mask, where the keep table takes Boolean or `0`/`1` values. Taking $e_i$ as the input normalized energy and $M_i$ as the Boolean noise mask, define

$$
\begin{aligned}
 \widetilde e_i&=a_ie_i,&
 E_b&=\sum_{i:b(i)=b}\left[\widetilde e_i(a_i\sigma_{\bar z_i})+a_i\mu_{\bar z_i}\right],\\
 \widetilde{\mathbf f}_{i,\rm clean}&=a_i\mathbf f_{i,\rm clean},&
 \widetilde{\mathbf f}_{i,\rm denoise}&=a_i\mathbf f_{i,\rm denoise},\\
 \widetilde{\mathbf f}_i&=(1-M_i)\widetilde{\mathbf f}_{i,\rm clean}
     +M_i\widetilde{\mathbf f}_{i,\rm denoise},&
 \mathbf F_i^{\rm phys}&=s_F\widetilde{\mathbf f}_{i,\rm clean}.
\end{aligned}
$$

Non-negative types must lie within the table domain. See [Physical Readouts](../nn/physical_readout.md#denoising) for graph reduction precision, fixed output keys, and target normalization.

`sigma_z` and `mu_z` here are the per-type energy standard deviation and atomic energy offset, respectively, not stress or representation components. `b(i)` specifies the graph to which node `i` belongs, and `E_b` is the total energy of the corresponding graph. `M_i` only selects the training output between the two sets of normalized fitting vectors, and `s_F` is the scalar scale that restores the clean fitting vector to physical forces. Thus the exposed physical force `F_phys` always takes the clean branch rather than the blended vector selected by the noise mask.

[DenoisingReadout API](../nn/physical_readout.md#equitorch.nn.readouts.physical_readout.DenoisingReadout)

### ScreenedPairEnergy

$$
\begin{gathered}
e_i=\frac{1}{2}\sum_{e\in\mathcal E_{\rm keep}:t(e)=i}k_{\rm C}\frac{1}{r_e}Z_{s(e)}Z_i\sum_n a_n\exp[-\frac{b_nr_e}{a(Z_{s(e)},Z_i)}]
\end{gathered}
$$

This is the nuclear potential energy $e_i$ at target node $i$, where each directed edge contributes half of the pair energy. $\mathcal E_{\rm keep}$ contains only edges with `keep` true and raw types at both endpoints strictly less than `real_type_count`. $Z_{s(e)},Z_i$ are looked-up nuclear charges, $r_e$ is the lower-bounded edge length, $k_{\rm C}$ is Coulomb's constant, $a(Z_{s(e)},Z_i)$ is the screening length, and $a_n,b_n$ are the amplitude and decay coefficient of the $n$-th fixed screening term.

[ScreenedPairEnergy API](../nn/physical_readout.md#equitorch.nn.readouts.physical_readout.ScreenedPairEnergy)

## equitorch.nn.polynomial

### BilinearGatedProduct

$$
\begin{gathered}
y=\phi(s)\oplus\operatorname{TP}_{\mathcal P}(x_A,x_B;\phi(g))
\end{gathered}
$$

`x_A` and `x_B` are two sets of canonical representation values split from the same input, `s` is the actual scalar feature, and `g` is the scalar gate supplied for each selected coupling path. $\mathcal{P}$ is the set of tensor product paths constrained by copy pairing and angular-degree rules, and `phi` in this composition is `SiLU`, applied separately to `s` and path weights `g`. `oplus` merges the independent scalar output and the gate-modulated coupled result according to the output irreps.

[BilinearGatedProduct API](../nn/interactions.md#equitorch.nn.BilinearGatedProduct)

### SO2Polynomial

$$
\begin{gathered}
h_1=x,\quad h_k=\operatorname{SO2FullTP}(h_{k-1},x),\qquad y=\operatorname{SO2Linear}(h_\nu)
\end{gathered}
$$

`k` is the degree of consecutive products, `h_1=x`, `SO2FullTP` couples the existing product `h_(k-1)` with the same raw input `x` once more, and `nu` is the final degree. Intermediate positive-frequency labels obey the `SO(2)` sum/difference rules, and finally `SO2Linear` learns combinations across copies at the retained output frequencies. Whether intermediate frequencies are clipped alters the actual polynomial map.

[SO2Polynomial API](../nn/interactions.md#equitorch.nn.polynomial.SO2Polynomial)

### SymmetricPolynomial

$$
\begin{gathered}
y_{k m c}=\sum_{\nu,\alpha}w_{k\nu\alpha c}\sum_{a_1\cdots a_\nu}U^{k m,\nu\alpha}_{a_1\cdots a_\nu}\prod_{q=1}^{\nu}x_{a_q c}
\end{gathered}
$$

`k` labels both the output irreducible representation and its canonical copy, `m` is the output component, `c` is the independent channel, `nu` is the input product order, and `alpha` is the fixed coupled basis path at that order. `a_1` through `a_nu` each index the canonical copies and representation components of the full input; inputs of the same channel are multiplied repeatedly, `U` is the fixed basis tensor, and `w` is the corresponding trainable or external logical weights. The set of orders, zeroth-order constant term, and redundant paths depend on the chosen `ContractionPlan` and basis mode.

[SymmetricPolynomial API](../nn/interactions.md#equitorch.nn.SymmetricPolynomial)

## equitorch.nn.radial

### GaussianSmearing

$$
\begin{gathered}
B_n(r)=\exp[a(r-\mu_n)^2],\qquad a<0
\end{gathered}
$$

`n` indexes fixed Gaussian centers `mu_n`, `r` is the input scalar distance, and `B_n` is the corresponding basis function channel. The negative coefficient `a` equals negative one over twice the squared width, where the width is determined by the spacing of adjacent uniform centers and `basis_width_scalar`. This module flattens the input distances first, so the number of output sampling rows is `r.numel()`, unlike the general `RadialBasis` which preserves all input axes.

[GaussianSmearing API](../primitives/radials.md#equitorch.nn.GaussianSmearing)

### RadialFeatures

$$
\begin{gathered}
R_n(r)=B_n(r)f_{\rm cutoff}(r)
\end{gathered}
$$

`n` is the basis function channel, `B_n(r)` is the declared radial expansion, `f_cutoff(r)` is the scalar envelope at the same distance position, and `R_n` is their product. The envelope is shared across the basis function axis while other axes of the input remain position-wise independent; support domain and boundary derivatives are jointly determined by the selected basis and cutoff.

[RadialFeatures API](../primitives/radials.md#equitorch.nn.RadialFeatures)

## equitorch.nn.regularization

### EquivariantDropout

$$
\begin{gathered}
y_{i a m c}=\frac{M_{i,q(a),c}}{1-p}x_{i a m c},\qquad M\sim\operatorname{Bernoulli}(1-p)\quad(p<1)
\end{gathered}
$$

This expression applies to default sampling during active training. When training with `p=1`, the default sampled multiplier is zero, and an explicitly passed pre-scaled `mask` can override default sampling. Evaluation mode and `p=0` return the input. All `m` of a single canonical copy share a mask, `SO(2)` cosine/sine pairs share a mask, and graph-level and feature-group sharing are broadcast as configured.

`i` is the sampling position, `a` is the canonical copy, `m` is its component, `c` is the channel, and `q(a)` maps the copy to its mask-sharing group. `M` is a Bernoulli variable with keep probability `1-p`, $\frac{1}{1-p}$ is the expectation-preserving scale during training, and all `m` of the same copy must use the same random multiplier. Explicit group, graph, or channel sharing is determined by the mask layout, while evaluation and the `p=1` boundary are handled separately as described in the main documentation.

[EquivariantDropout API](../nn/regularization.md#equitorch.nn.EquivariantDropout)

### GraphDropPath

$$
\begin{gathered}
y_i=\frac{M_{b(i)}}{1-p}x_i,\qquad M_b\sim\operatorname{Bernoulli}(1-p),\quad0\le p<1
\end{gathered}
$$

Sampled per graph during training; acts as the identity map during evaluation.

`i` is a node or leading-axis row of the input, `b(i)` is its parent graph, `M_b` is the path-keep variable sampled once per graph, and `p` is the drop probability of the entire residual branch. This scalar is shared across all nodes, representation components, feature groups, and channels of the same graph, and $\frac{1}{1-p}$ preserves the training sampling expectation. During evaluation, the original input is returned, and adding the residual to the main branch is orchestrated by the caller.

[GraphDropPath API](../nn/regularization.md#equitorch.nn.GraphDropPath)

### spherical_dropout

$$
\begin{gathered}
y_{i l a m c}=\frac{M_{i,q(l,a,|m|),c}x_{ilamc}}{1-p},\quad M\sim\operatorname{Bernoulli}(1-p)\quad(p<1)
\end{gathered}
$$

All components of a single canonical copy share a mask, while other broadcast axes, evaluation behavior, and `p=1` follow the contract of `EquivariantDropout`.

`l`, `a`, and `m` are the source angular degree, canonical copy, and signed component, respectively; `i` is the sampling position, and `c` is the channel. `q(l,a,|m|)` gives the mask-sharing group corresponding to the current spherical layout. Full `SO(3)` copies share across all `m`, whereas local `SO(2)` copies share at least across positive/negative `m` pairs of the same absolute frequency, with specific `q` generated by constructor declarations. `M` is the unscaled Bernoulli keep variable, whereas explicitly replaying a mask uses pre-scaled multipliers per the interface.

[spherical_dropout API](../nn/regularization.md#equitorch.nn.spherical_dropout)

## equitorch.nn.routing

### IrrepsRoute

$$
\begin{gathered}
y_{jmc}=\sum_{i:(i,j)\in\mathcal R}s_{ij}x_{imc}
\end{gathered}
$$

Routing connects only copies of the same irrep, and uncovered output coordinates are zero.

Here `i` and `j` are source and target canonical copy indices rather than graph nodes. `m` is the component of the same irreducible representation, and `c` is the independent channel. $\mathcal{R}$ is the fixed same-label routing set, and `s_ij` is a real coefficient shared across all `m` and `c`; multiple routes arriving at the same target are summed. Target coordinates not covered by any route are zero.

[IrrepsRoute API](../irreps/layout.md#equitorch.nn.IrrepsRoute)

## equitorch.nn.scalar_network

### DeepLinearProduct

$$
\begin{gathered}
y=s\,x(W_1W_2\cdots W_K)
\end{gathered}
$$

`x` is right-multiplied as a row vector by the chain of `K` matrices `W_k`, whose adjacent inner dimensions must match, with no biases or activations at any layer. `s` is the product of the individual layer weight scales and the output scale; the composite matrix is computed first and then applied to samples, while each `W_k` retains independent parameters.

[DeepLinearProduct API](../nn/scalar_networks.md#equitorch.nn.DeepLinearProduct)

### ScalarAffine

$$
\begin{gathered}
y=\tau\,\phi(Wx+b)+\mathcal R(x)
\end{gathered}
$$

When `timestep` is disabled, `tau=1`; when `residual` is `none`, `add`, or `double`, `R` is zero, `x`, or concatenated `(x,x)`, respectively.

`x` and `y` are invariant scalar vectors, `W` and `b` are ordinary affine parameters, `phi` is a scalar activation, and `tau` is an optional learned per-output-channel multiplier rather than an external time coordinate. `R(x)` is the residual path taking zero, the original value, or a duplicated concatenation of the compute-precision input, whose shape must match the activated branch.

[ScalarAffine API](../nn/scalar_networks.md#equitorch.nn.ScalarAffine)

### ScalarFeedForward

$$
\begin{gathered}
y=W_2\operatorname{Dropout}\!\left(\phi(W_1x+b_1)\right)+b_2
\end{gathered}
$$

`W_1` and `b_1` project the invariant scalar `x` to the hidden width, `phi` applies elementwise activation, and `W_2`, `b_2` map to the output width. `Dropout` acts after the hidden activation and before the output projection, with stochastic behavior following the training mode declaration. The formula itself does not include an outer residual addition.

[ScalarFeedForward API](../nn/scalar_networks.md#equitorch.nn.ScalarFeedForward)

### ScalarGatedProduct

$$
\begin{gathered}
y=W_2\operatorname{Dropout}\!\left((W_Lx)\odot\sigma(W_gc+b_g)\odot(W_Rx)\right)
\end{gathered}
$$

`x` is the value feature of scalar samples such as grid points, and `c` is the invariant condition vector shared across those samples (here `c` is not a channel index). `W_L x` and `W_R x` give two value branches, `W_g c + b_g` produces the Sigmoid condition gate, and the three are multiplied channel-wise, dropped out stochastically, and projected by `W_2`. The value branches maintain a quadratic product structure, with conditioning entering only through the gate.

[ScalarGatedProduct API](../nn/scalar_networks.md#equitorch.nn.ScalarGatedProduct)

### ScalarLayerNorm

$$
\begin{gathered}
\mu=\langle x\rangle,\quad v=\langle(x-\mu)^2\rangle,\quad y=\gamma\odot\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta
\end{gathered}
$$

Angle brackets denote taking the mean along the trailing scalar axes declared by `normalized_shape`, and `mu` and `v` are the mean and mean squared deviation of that pool, respectively. `gamma` and `beta` apply an elementwise affine transform along the normalized coordinates, `epsilon` stabilizes the square-root denominator, and leading sample axes as well as excluded feature-group axes are computed independently. All coordinates processed component-wise in this interface are invariant scalars.

[ScalarLayerNorm API](../nn/normalization.md#equitorch.nn.ScalarLayerNorm)

### ScaledScalarLinear

$$
\begin{gathered}
y=s_o\,\phi(x\widetilde W+b),\qquad \widetilde W=s_wW\ \text{or}\ \frac{W}{s_w}
\end{gathered}
$$

Whether activation is applied and the direction of weight scaling are specified by constructor arguments.

`x` is right-multiplied as a row vector by $\widetilde{W}$ stored as input width × output width, `b` is the output bias, and `phi` is an optional activation. `s_w` determines the multiplicative or divisive parametrization before the matrix, `s_o` is the post-activation output multiplier, and the two scales cannot be swapped inside the bias or nonlinearity.

[ScaledScalarLinear API](../nn/scalar_networks.md#equitorch.nn.ScaledScalarLinear)

### ShiftedSoftplus

$$
\begin{gathered}
y=\log(1+e^x)-\log2
\end{gathered}
$$

`x` is any invariant scalar coordinate, `log` is the natural logarithm, and subtracting `log 2` sets the output to zero at `x=0`. This shift does not equal subtracting the mean of a particular input distribution, nor does it prescribe an output variance.

[ShiftedSoftplus API](../nn/scalar_networks.md#equitorch.nn.scalar_network.ShiftedSoftplus)

### VarianceScalarMLP

$$
\begin{gathered}
h_{k+1}=\begin{cases}\sqrt{v_{k+1}}\,\widehat\phi_k\!\left(\dfrac{h_kW_k}{\sqrt{d_kv_k}}\right),&\text{activated},\\h_kW_k\sqrt{\dfrac{v_{k+1}}{d_kv_k}},&\text{linear}.\end{cases}
\end{gathered}
$$

`d_k` is the input width, `v_k` is the declared input variance, hidden layers use `v=1`, and the final layer uses `variance_out`. Activations are normalized by sampled second moments. The denominators above correspond to positive-input-width branches; empty-matrix branches define the linear term as zero preserving computational-graph connectivity, then continue applying the declared activation and output scaling. If the activation satisfies $\phi(0)\ne0$, a full layer may produce a nonzero constant.

`k` is the layer index, `h_k` is the input scalar state, `d_k` is the input width of that layer, and `v_k`, `v_(k+1)` are the declared input and target output variance scales. `W_k` is the layer matrix, and $\widehat{\phi}$ is normalized by the standard normal second moment. `activated` and `linear` correspond to configurations keeping or omitting the activation, respectively. Hidden layers typically take target scale `1` while the final layer uses `variance_out`; these are parametrization and initialization conventions rather than exact guarantees on arbitrary actual data variance.

[VarianceScalarMLP API](../nn/scalar_networks.md#equitorch.nn.VarianceScalarMLP)

### batched_scalar_mlps

$$
\begin{gathered}
Y_{b,\ell,:}=\operatorname{MLP}_{\ell}(X_{b,:})
\end{gathered}
$$

`b` indexes input samples, `ell` indexes parallel scalar MLPs, and the colon denotes the full output channels of that MLP. Each network reads the same `X_b` and retains its own parameters, and the results are stacked along network index `ell` into `Y`. `ell` is not angular degree `l`, nor is `b` required to be an atomic graph index.

[batched_scalar_mlps API](../nn/scalar_networks.md#equitorch.nn.batched_scalar_mlps)

## equitorch.nn.scalar_snapshot

### ScalarMLPSnapshot

$$
\begin{gathered}
h_1=\operatorname{SiLU}(\operatorname{LN}_1(W_1x+b_1)),\quad h_2=\operatorname{SiLU}(\operatorname{LN}_2(W_2h_1+b_2)),\quad y=W_3h_2+b_3
\end{gathered}
$$

`W_1`, `W_2`, `W_3` and their corresponding biases form three scalar affine transforms, `h_1` and `h_2` are two hidden states, and `LN_1`, `LN_2` denote `LayerNorm` on hidden channels, respectively. The two `LayerNorm`s are followed by `SiLU`, and the final layer directly outputs `y`. The individual scales and biases of each `LN` are absorbed into the `LN` symbol.

[ScalarMLPSnapshot API](../nn/scalar_networks.md#equitorch.nn.ScalarMLPSnapshot)

## equitorch.nn.scalars

### GroupedScalarLinear

$$
\begin{gathered}
y_{f,o}=\sum_i W_{f,o,i}x_{f,i}+b_{f,o}
\end{gathered}
$$

`f` is the independent feature group, `i` is the input channel, `o` is the output channel, and `W_f` and `b_f` are that group's own parameters. Summation runs only over input channel `i` without mixing across groups, and all leading sampling axes share the corresponding group matrix.

[GroupedScalarLinear API](../nn/scalar_networks.md#equitorch.nn.scalars.GroupedScalarLinear)

### LinearPairProduct

$$
\begin{gathered}
(u,v)=Wx+b,\qquad y=u\odot v
\end{gathered}
$$

An ordinary scalar projection `Wx+b` produces two equal-width outputs `u` and `v`, and `y` multiplies them elementwise across corresponding channels with a width equal to half the total projection width. Both value branches come from the same input while having their own linear output coordinates, and their product can express quadratic combinations of invariant scalars.

[LinearPairProduct API](../nn/gating.md#equitorch.nn.LinearPairProduct)

### LinearSwiGLU

$$
\begin{gathered}
(u,v)=Wx+b,\qquad y=s\,\operatorname{SiLU}(u)\odot v
\end{gathered}
$$

The two halves of `Wx+b` are `u` and `v`, `SiLU(u)=u·sigmoid(u)`, and `s` is the fixed scale applied to this activated branch. `y` multiplies the scaled activation by `v` at corresponding output channels, yielding invariant scalar features of half the projection width.

[LinearSwiGLU API](../nn/gating.md#equitorch.nn.LinearSwiGLU)

### SmoothLeakyReLU

$$
\begin{gathered}
f(x)=s\left[\frac{1}{2}\left(1+\alpha\right)x+\frac{1}{2}\left(1-\alpha\right)x(2\sigma(x)-1)\right]
\end{gathered}
$$

`alpha` controls the asymptotic slope in the negative direction, `sigma` is `Sigmoid`, and `s` is the overall output scale. The function inside the brackets approaches `x` for large positive inputs and `alpha*x` for large negative inputs, replacing the kink of `LeakyReLU` at the origin with a smooth transition.

[SmoothLeakyReLU API](../nn/scalar_networks.md#equitorch.nn.scalars.SmoothLeakyReLU)

### TanhLimitedSiLU

$$
\begin{gathered}
f(x)=\begin{cases}x\sigma(x),&x<t,\\ \tanh[a(x-t)]+b,&x\ge t.\end{cases}
\end{gathered}
$$

By default $a=f_{\rm SiLU}^{\prime}(t)$ and $b=f_{\rm SiLU}(t)$; explicit `slope` and `offset` use the passed values.

`t` is the piecewise junction; the left branch is `SiLU`, and the right branch scales the `tanh` input by slope parameter `a` and shifts the output by `b`. By default `a` and `b` match the first derivative and value of `SiLU` at `t`, respectively, making the junction continuous and first-order differentiable, while second derivatives need not match. When `a` and `b` are passed explicitly, continuity depends on whether these two matching conditions are still satisfied.

[TanhLimitedSiLU API](../nn/scalar_networks.md#equitorch.nn.scalars.TanhLimitedSiLU)

## equitorch.nn.readouts.scaling

### AtomwiseAffine

$$
\begin{gathered}
y_i=s_{z_i}x_i+b_{z_i}
\end{gathered}
$$

`i` is the atom, `z_i` is the model type index, and `s_z_i` and `b_z_i` are the scale and shift looked up by type. This expression restores or calibrates the scale of each atom's scalar output `x_i`, with atoms of the same type sharing parameters. If the output has multiple scalar channels, they are broadcast across channels per the interface.

[AtomwiseAffine API](../nn/scalar_scaling.md#equitorch.nn.AtomwiseAffine)

### ScalarScaleShift

$$
\begin{gathered}
y=s\odot x+b\quad\text{or}\quad y=(x-b)\oslash s
\end{gathered}
$$

`scale` and `shift` are read independently from shared or indexed parameter tables, and the operation is specified by `operation`.

`s` and `b` are scalar scale and shift read either directly as shared parameters or from explicit index tables, and `odot` and `oslash` denote multiplication and division at corresponding feature coordinates. `operation` selects affine restoration `sx+b` or inverse normalization $\frac{1}{s}(x-b)$, where the scale used for inverse normalization must be nonzero. Scale and shift may adopt independent index-sharing schemes.

[ScalarScaleShift API](../nn/scalar_scaling.md#equitorch.nn.ScalarScaleShift)

### scale_shift

$$
\begin{gathered}
y=sx+b\quad\text{(affine)},\qquad y=\frac{1}{s}(x-b)\quad\text{(normalize)}
\end{gathered}
$$

`x` is an invariant scalar tensor, and `s`, `b` are scale and shift broadcastable to `x`. `affine` and `normalize` give the forward calibration and its inverse evaluation, respectively. This function operates directly on the passed coefficients without holding parameter tables, and division mode requires the actual scale to be nonzero.

[scale_shift API](../nn/scalar_scaling.md#equitorch.nn.scale_shift)

## equitorch.nn.so2

### FocusSO2Linear

$$
\begin{gathered}
\widetilde y^{(m)}_f=W_f^{(m)}\widetilde x^{(m)}_f+\mathbf1_{m=0}b_f
\end{gathered}
$$

`f` is the independent feature group, and `m` is the `SO(2)` absolute frequency. At positive frequencies, $\widetilde{x}$ forms a complex representation from cosine and sine components, while at zero frequency it is a real scalar. `W_f^(m)` mixes the source copies and channels at that frequency with independent parameters per group, and `b_f` may be added only to declared zero-frequency output copies. The complex block structure at positive frequencies guarantees commutation with rotations about the local axis.

[FocusSO2Linear API](../nn/linears.md#equitorch.nn.FocusSO2Linear)

### RadialDegreeMixing

$$
\begin{gathered}
y^{(m,l_o)}_{ec}=\sum_{l_i}K^{(m)}_{e,c,l_o,l_i}x^{(m,l_i)}_{ec},\quad K_e=\operatorname{projection}(r_e)
\end{gathered}
$$

In low-rank configurations, the channel dependence of `K` is further synthesized by `channel_basis`, and the two components of real `SO(2)` share the same degree mixing.

`e` is the edge, `c` is the independent value channel, `m` is the absolute frequency, and `l_i`, `l_o` index input and output angular degrees contributing to the same frequency. `K_e` is a per-edge real matrix generated from invariant radial features `r_e`; summation runs over source angular degrees while value channels `c` are computed channel-wise. The cosine and sine components of a positive frequency share `K`, and a low-rank `channel_basis` changes only the parametrization that generates the kernel.

[RadialDegreeMixing API](../networks/dpa4.md#equitorch.nn.RadialDegreeMixing)

## equitorch.nn.spherical_harmonics

### SphericalHarmonicEmbedding

$$
\begin{gathered}
h^{(l)}_m(\mathbf r)=Y^l_m(\widehat{\mathbf r})\quad\text{or}\quad\|\mathbf r\|^lY^l_m(\widehat{\mathbf r})
\end{gathered}
$$

`r` is the 3D Cartesian input in the declared order, $\widehat{\mathbf r}$ is the unit direction, `l` and `m` are the angular degree and magnetic component, respectively, and `Y` is the spherical harmonic with the chosen normalization and real basis. The two expressions summarize directional spherical harmonics and homogeneous polynomial spherical harmonics with normalization disabled, respectively. Sparse output degrees and repeated copies are declared by routing, and input parity determines the `O(3)` output labels.

[SphericalHarmonicEmbedding API](../nn/interactions.md#equitorch.nn.SphericalHarmonicEmbedding)

## equitorch.nn.spherical_message

### SphericalMessagePassing

$$
\begin{gathered}
u=L_{\rm in}x,\qquad m_e=B_e\mathcal F(A_eu_{s(e)},A_eu_{t(e)};r_e),\\
a=\operatorname{Aggregate}(m,u,r),\qquad y_i=L_{\rm out}\bigl(a_i+\mathcal P_{\rm msg}(a_i,u_i)\bigr)
\end{gathered}
$$

$x$ is node features, $u=L_{\rm in}x$ is the projected node state, and $s(e),t(e)$ are the source and target endpoints of the edge. $A_e,B_e$ perform edge alignment and back-lifting, respectively; $r_e$ is radial features; and $\mathcal F$ summarizes the local stack, requiring the target endpoint as local context only when `node_product` is enabled. $m_e$ is the rotated-back edge message, and $a_i$ is the aggregated result at node $i$. Attention aggregation may read $u,r$ as well as envelopes and source weights, $\mathcal P_{\rm msg}$ is an optional post-aggregation node-conditioned increment, and $L_{\rm out}$ outputs $y_i$.

[SphericalMessagePassing API](../nn/interactions.md#equitorch.nn.SphericalMessagePassing)

## equitorch.nn.readouts.tensor_readout

### SymmetricTensorReadout

$$
\begin{gathered}
T_{ij}=\frac{s}{\sqrt3}\delta_{ij}+\sum_{m=-2}^2 C^{(2m)}_{ij}q_m
\end{gathered}
$$

The input is ordered as `l=0`/`1`/`2`, `l=1` coefficients are structurally masked, and Cartesian axes as well as the `native`/`cyclic` coefficient basis are determined by constructor arguments.

Here `i` and `j` are Cartesian tensor axes rather than node indices, `delta_ij` is the identity matrix, `s` is the `l=0` scalar, and `q_m` are the five coefficients of the `l=2` representation with `m=-2` to `2`. Fixed `C^(2m)_ij` reconstructs `q` into the traceless symmetric part while `s/sqrt3` provides the normalized isotropic part, thus yielding a symmetric rank-2 tensor `T`. The Cartesian basis and structural masking of input `l=1` are handled according to the constructor declaration.

[SymmetricTensorReadout API](../nn/tensor_readout.md#equitorch.nn.readouts.tensor_readout.SymmetricTensorReadout)
