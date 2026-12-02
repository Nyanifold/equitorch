# Conversion and Verification

<details open markdown="1">
<summary>In-Page Index</summary>

[TOC]

</details>

For the mathematical relationships and executable contracts of conversion objects, see [Conversion and Verification](../conversion/index.md). This page lists the definitions of parameter mappings, bases, fixed states, and numerical checks.

## ContracterConversionPlan

`equitorch/convert/strided.py`

$$
w^\prime_{pc}=s_p w_{\pi(p),c}
$$

This equation reorders and scales the weight columns of an Allegro source path into target coordinates. Here $p$ is the target path, $c$ is the independent channel, $\pi(p)$ is the corresponding source column, and $s_p$ absorbs the normalization ratio of that path. When channels are shared, the $c$ axis is omitted.

[ContracterConversionPlan API](../conversion/local_potentials.md#equitorch.convert.modules.strided.ContracterConversionPlan)

## CouplingBasisTransform

`equitorch/convert/contraction.py`

$$
B_{\rm target}M=B_{\rm source},\quad\theta_{\rm target}=M\theta_{\rm source},\quad\det M\ne0
$$

Each column of $B$ gives the symmetric polynomial coefficients of a weight path, and $M$ maps the source path coordinates $\theta$ to the target coordinates while leaving the represented polynomial unchanged. The condition $\det M\ne0$ requires full parameter-coordinate invertibility; even when the polynomial has an unobservable nullspace, those parameter directions must be preserved.

[CouplingBasisTransform API](../conversion/contractions.md#equitorch.convert.modules.contraction.CouplingBasisTransform)

## MaceContractionConversionPlan

`equitorch/convert/contraction.py`

$$
B_{\rm eqt}M=B_{\rm MACE},\qquad w_{\rm eqt}=Mw_{\rm MACE}
$$

This equation matches the actual MACE $U$ coefficients with the equitorch coupling basis for one correlation order and output-copy segment. The columns of $B$ correspond one-to-one with the path axis of $w$. After aligning the input component order, $M$ acts on the path axis while the species table and independent channel axis retain their respective meanings.

[MaceContractionConversionPlan API](../conversion/contractions.md#equitorch.convert.modules.contraction.MaceContractionConversionPlan)

## JointContractionConversionPlan

`equitorch/convert/contraction.py`

$$
B_{\rm eqt}M=B_{\rm joint},\qquad w_{\rm eqt}=Mw_{\rm joint}
$$

This equation converts one segment of path weights from a cuEq joint polynomial into the equitorch joint basis, where $B_{\rm joint}$ and $B_{\rm eqt}$ are the coefficient columns under the same input coordinates. $M$ transforms only the path coordinates of that segment, which are subsequently concatenated in target order; independent channels do not participate in basis mixing.

[JointContractionConversionPlan API](../conversion/contractions.md#equitorch.convert.modules.contraction.JointContractionConversionPlan)

## ProjectedContractionConversionPlan

`equitorch/convert/contraction.py`

$$
B_{\rm eqt}M=B_{\rm source},\qquad M=M_{\rm observable}+M_{\rm null},\quad\det M\ne0
$$

$B_{\rm source}$ already includes the action of the source fixed projection on the original weight rows; $M_{\rm observable}$ matches the observable polynomials, and $M_{\rm null}$ connects the source parameter nullspace to the target nullspace. Together, both terms preserve full parameter-coordinate invertibility rather than discarding redundant weight directions via a pseudoinverse alone.

[ProjectedContractionConversionPlan API](../conversion/contractions.md#equitorch.convert.modules.contraction.ProjectedContractionConversionPlan)

## QHNetTPConversionPlan

`equitorch/convert/qhnet.py`

$$
w^\prime_{pc}=\frac{1}{s^{\rm eqt}_p}s^{\rm ref}_{\pi(p)}w_{\pi(p),c}
$$

Here $p$ is the target tensor product path, $c$ is the independent channel for that path, and $\pi$ selects the corresponding source path column. The ratio of the actual source path coefficient to the target CG normalization scale is multiplied into the weights so that the reordered tensor product preserves the same output coordinates.

[QHNetTPConversionPlan API](../conversion/orbital_models.md#equitorch.convert.models.qhnet.QHNetTPConversionPlan)

## OrbitalExpansionConversionPlan

`equitorch/convert/qhnet.py`

$$
W^{\prime,L}_{\alpha c}=s_{L\alpha c}W^L_{cuv},\qquad\alpha\leftrightarrow(u,v,L)
$$

Here $L$ is the coupled output angular degree of two orbital angular momenta, $u,v$ index the left and right orbital shell copies, and $\alpha$ enumerates the coupled orbital-pair copies with degree $L$. This formula reorders the source weights stored by input channel $c$ and shell pair into target per-degree matrices, with $s$ absorbing the difference in expansion normalization between the two sides.

[OrbitalExpansionConversionPlan API](../conversion/orbital_models.md#equitorch.convert.models.qhnet.OrbitalExpansionConversionPlan)

## StateEntry

`equitorch/convert/report.py`

$$
x\in\mathbb R^{d_1\times\cdots\times d_k},\qquad x_a\equiv x_b\ \text{(shared alias)}
$$

$d_1,\ldots,d_k$ are the shape of the state tensor $x$, $a,b$ point to different registered paths of the same parameter object, and $\equiv$ denotes object sharing. The real-domain notation illustrates real-valued states; actual metadata also records integer, boolean, or complex dtypes.

[StateEntry API](../conversion/index.md#equitorch.convert.base.report.StateEntry)

## StateTransform

`equitorch/convert/report.py`

$$
\theta^{\rm target}_{J}=T(\theta^{\rm source}_{I})
$$

$I$ lists all source state keys in call order, $J$ is a single complete target state key, and $T$ is an executable tensor mapping. The mapping may combine multiple source tensors, and parameter derivatives are pulled back through the genuine autograd path of $T$.

[StateTransform API](../conversion/index.md#equitorch.convert.base.report.StateTransform)

## ConstantTransform

`equitorch/convert/report.py`

$$
C^{\rm target}_{J}=T(C^{\rm source}_{I})
$$

$C$ denotes fixed buffers rather than trainable parameters, and $I,J$ label the source and target state keys respectively. $T$ may include permutation, scaling, or basis transforms. For non-persistent buffers, source values are migrated from an independent snapshot saved during planning.

[ConstantTransform API](../conversion/index.md#equitorch.convert.base.report.ConstantTransform)

## CacheStateTransform

`equitorch/convert/report.py`

$$
\operatorname{ready}_{\rm target}=\mathbf1_{\text{declared source cache exists}}
$$

The indicator function converts the condition "the optional source buffer is non-`None` at planning time" into the boolean flag $\operatorname{ready}_{\rm target}$ on the target. If the cached value itself must also be migrated, a separate [ConstantTransform](#constanttransform) or standard state mapping should be registered.

[CacheStateTransform API](../conversion/index.md#equitorch.convert.base.report.CacheStateTransform)

## ConversionReport

`equitorch/convert/report.py`

$$
\mathcal S=\mathcal S_{\rm converted}\cup\mathcal S_{\rm ignored},\qquad\mathcal S_{\rm missing}=\mathcal S_{\rm unsupported}=\varnothing
$$

$\mathcal S$ is the set of source states requiring verification, while `converted` and `ignored` denote the subsets consumed by mappings and classified by fixed-state roles, respectively. The target must also be completely populated or explicitly generated, and training roles, parameter sharing, parameter counts, and failures are checked. State coverage alone does not prove numerical equivalence of the network.

[ConversionReport API](../conversion/index.md#equitorch.convert.base.report.ConversionReport)

## ConversionSession

`equitorch/convert/session.py`

Here validation refers to full coverage, evaluation of all mappings, and numerical checks, performed before the first copy into the target. After validation passes, strict loading and cache-state commits execute according to the [standard commit](../conversion/index.md#planning), which defines the boundary for loading and hooks.

$$
\theta_{\rm target}^{\rm new}=\begin{cases}T(\theta_{\rm source}),&\text{validation passes},\\\theta_{\rm target}^{\rm old},&\text{validation fails}.\end{cases}
$$

$\theta_{\rm target}^{\rm old}$ and $\theta_{\rm target}^{\rm new}$ denote the target parameters before and after commit, respectively, and $T$ is the complete state mapping registered with the session. The piecewise condition describes the boundary for coverage, mapping evaluation, and numerical validation prior to the first target copy, and does not provide rollback guarantees after an arbitrary failure in target `load_state_dict` hooks.

[ConversionSession API](../conversion/index.md#equitorch.convert.base.session.ConversionSession)

## ChannelwiseTPConversionPlan

`equitorch/convert/tensor_product.py`

$$
w^\prime_p=s_pw_{\pi(p)},\qquad z^{\rm eqt}_{K(p)}=s^{\rm out}_p z^{\rm ref}_{\pi_{\rm out}(p)}
$$

The first equation permutes path weights by $\pi$ and scales them by $s$. The second equation connects source and target output copies, where $K$ and $\pi_{\rm out}$ specify the respective output positions and $s^{\rm out}$ is the corresponding output coordinate scale. The final radial layer producing the weights and the subsequent linear layer consuming the outputs must be connected along the same copy mapping.

[ChannelwiseTPConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.tensor_product.ChannelwiseTPConversionPlan)

## PolynomialTPConversionPlan

`equitorch/convert/tensor_product.py`

$$
\sum_p w_p C_p^{\rm source}=\sum_q w_q^\prime C_q^{\rm target},\qquad w^\prime=Mw
$$

$C_p$ is the fixed bilinear coupling coefficient tensor multiplied by a source weight column, and $q$ enumerates the corresponding target coefficient columns. $M$ acts on the weight column axis so that the weighted coefficient sums match on both sides. This is a parameter-coordinate mapping rather than input mixing along sample or representation-component axes.

[PolynomialTPConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.tensor_product.PolynomialTPConversionPlan)

## TensorComparison

`equitorch/convert/verification.py`

$$
\delta_{\max}=\max_{n,c}\|x_{n,:,c}-y_{n,:,c}\|_2,\qquad\delta_{\rm mean}=\|\operatorname{mean}_{n,c}(x-y)\|_2
$$

$n$ and $c$ summarize the sample and independent channel axes, and the colon spans all representation components under one group action. $\delta_{\max}$ records the worst-case L2 error of a representation vector, while $\delta_{\rm mean}$ averages the difference vectors over non-representation axes before taking the L2 norm; together they check both worst local errors and mean bias.

[TensorComparison API](../conversion/verification.md#equitorch.convert.base.verification.TensorComparison)

## VerificationReport

`equitorch/convert/verification.py`

$$
\operatorname{passed}=\bigwedge_{k\in\mathcal K_{\rm checked}}\operatorname{check}_k,\qquad\mathcal K_{\rm checked}\ne\varnothing
$$

$\mathcal K_{\rm checked}$ is the set of checks actually completed, $\operatorname{check}_k$ indicates that a numerical comparison satisfied its budget, and `passed` can only be reported when this set is non-empty. This flag describes only executed observations; `fully_verified` additionally checks input, parameter, and mixed-derivative scopes as well as unchecked reasons, and does not imply that every coordinate of the full Jacobian/Hessian has been checked individually.

[VerificationReport API](../conversion/verification.md#equitorch.convert.base.verification.VerificationReport)

## FixedBasisRotation

`equitorch/convert/layout.py`

$$
y^{(l)}_{amc}=\sum_nD^l_{mn}(R_{\rm basis})x^{(l)}_{anc}
$$

$R_{\rm basis}$ is the declared fixed proper rotation between the two coordinate bases, and $D^l$ is the matrix of that rotation on the real degree-$l$ representation. $m,n$ are the target and source representation components, $a$ indexes canonical copies, and $c$ indexes independent channels. The same matrix acts solely on the component axis.

[FixedBasisRotation API](../conversion/tensor_maps.md#equitorch.convert.base.layout.FixedBasisRotation)

## LinearPath

`equitorch/convert/linear.py`

$$
W^{\rm target}_{J}=sW^{\rm source}_{I}
$$

$I$ points to the flattened weight slice of one matrix path on the source, $J$ points to the corresponding copy row/column interval on the target, and $s$ is the path normalization ratio. This formula summarizes the numerical correspondence of a single path; input/output axis transposition of the source matrix and copy-interval embedding are determined by the path metadata.

[LinearPath API](../conversion/tensor_maps.md#equitorch.convert.modules.linear.LinearPath)

## LinearConversionPlan

`equitorch/convert/linear.py`

$$
W^{\rm target}_{lp}=\sum_{q\in\mathcal P_{lp}}s_qP_{q,\rm out}W_q^{\rm source}P_{q,\rm in}^{\mathsf T}
$$

$l,p$ label angular degree and parity, and $q$ enumerates source matrix paths for that irrep label. $P_{q,\rm out}$ and $P_{q,\rm in}$ embed each path's copy rows and columns into the full target matrix, and $s_q$ absorbs the normalization ratio. Source matrices are summed under a unified output/input axis convention; reversed storage orders on the source must be transposed first.

[LinearConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.linear.LinearConversionPlan)

## ScalarBilinearConversionPlan

`equitorch/convert/linear.py`

$$
W^{\rm target}_{oij}=s_{oij}W^{\rm source}_{\pi(o,i,j)},\qquad y_{mo}=\sum_{ij}W^{\rm target}_{oij}x_{mi}a_j
$$

$m$ indexes equivariant representation components, $i,o$ are the actual input and output copy/channel coordinates, and $j$ enumerates the invariant scalar attributes $a$. $\pi$ and $s$ reorder and scale the three-axis source path parameters into target weights, which then contract only the copy and attribute axes, with all $m$ components sharing the same map.

[ScalarBilinearConversionPlan API](../conversion/tensor_maps.md#equitorch.convert.modules.linear.ScalarBilinearConversionPlan)

## QHFlow2

Matrix conditioning uses the coordinate matrix $A$ between the actual source CG constants and the canonical scalar projection.

$$
W_{\rm eqt}=\frac{1}{14}W_{\rm ref}A,\qquad
b^l_{\rm eqt}=\frac{b^l_{\rm ref}}{14},\qquad
w^\alpha_{\rm eqt}=\frac{1}{s^\alpha_{\rm eqt}}s^\alpha_{\rm ref}w^{\pi(\alpha)}_{\rm ref}.
$$

The last equation gives the path permutation and actual normalization for the QHNet weighted TP.
Fixed CG constants are migrated as actual state satisfying $CG_{\rm eqt}=\operatorname{cast}(CG_{\rm ref,stored})$.
This state participates in strict saving and reloading of the native network. Orbital expansion uses existing conversion plans for external per-irrep `Linear`
and fixed `Factorize`. All learnable and frozen parameters retain source coordinates, with gradients pulled back through the mapping Jacobian.

$W$ is the linear weight for matrix conditioning, $b^l$ is the bias stored per angular degree $l$, and $A$ connects the source CG scalar projection to the canonical matrix-conditioning coordinates. The factor $14$ is the path normalization factor actually used by this orbital template. $\alpha$ indexes TP paths, $\pi(\alpha)$ selects the matching coordinate, and $s_{\rm ref},s_{\rm eqt}$ are the path scales on the two sides.

[QHFlow2 Conversion API](../conversion/orbital_models.md#equitorch.convert.models.qhflow2.from_reference)
