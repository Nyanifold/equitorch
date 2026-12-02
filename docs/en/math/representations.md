# Representations, Layouts, and Graph Data

<details open markdown="1">
<summary>In-page index</summary>

[TOC]

</details>

This page provides a formula index organized by source module. The meanings of categorical conditions and graph row domains are established in [Data Preparation](../data/index.md); the reading path for representations proceeds through [Group Actions and Labels](../irreps/o3.md#representations), [SO(2) Representations](../irreps/o2.md), [Canonical Copies and Channels](../irreps/channeled.md), [Memory Layout](../irreps/layout.md), and then [Coupling Paths](../irreps/coupling.md). Each entry specifies the concrete computation on these objects.

Shared notation is given in [Mathematical Definitions Overview](index.md). Below, when each computation is first used, the meanings of its local inputs, indices, and bases are supplemented, while construction arguments determine the actual branches.

## equitorch.data.conditions

### ConditionSpec

Categorical conditions convert raw values $q$ into prepared integer table rows $q'$. $o$ is the schema `offset`, $K$ is `num_classes`, and $\operatorname{trunc}$ denotes truncation toward zero. The order of offsetting and integer casting belongs to the source data contract and can change the selected table row; see [Condition Encoding](../data/index.md#conditions) for concrete preparation rules.

$$
\begin{gathered}
q^\prime=\operatorname{trunc}(q+o)\quad\text{or}\quad q^\prime=\operatorname{trunc}(q)+o,\qquad0\le q^\prime<K
\end{gathered}
$$

This formula applies to categorical conditions, with the operation order specified by `category_cast`, while continuous conditions retain their declared floating-point feature width.

[ConditionSpec API](../data/index.md#equitorch.data.ConditionSpec)

### LabelRoute

$$
\begin{gathered}
\lambda_b=\operatorname{table\_names}[\operatorname{indices}_b]
\end{gathered}
$$

`b` is the graph index, `indices_b` is the resolved parameter table index for that graph, and `λ_b` is the actual table name pointed to by that index. The route stores only the discrete per-graph label-to-table connection without copying or merging parameter tables.

[LabelRoute API](../data/index.md#equitorch.data.LabelRoute)

### prepare_conditions

$$
\begin{gathered}
q^\prime=\begin{cases}\operatorname{trunc}(q+o),&\mathrm{offset\_first},\\\operatorname{trunc}(q)+o,&\mathrm{truncate\_first}.\end{cases}
\end{gathered}
$$

This formula implements the actual preparation order of `category_cast` for categorical values `q`, where `o` is the configured offset. After evaluation, the integer table row range must also be checked. Node or graph scope and the floating-point width of continuous conditions are declared separately by each `ConditionSpec`.

[prepare_conditions API](../data/index.md#equitorch.data.prepare_conditions)

### prepare_label_route

$$
\begin{gathered}
\operatorname{table\_names}[\operatorname{indices}_b]=\operatorname{mapping}(\operatorname{labels}_b)
\end{gathered}
$$

`labels_b` is the raw label of the `b`-th graph, `mapping` resolves it to the actual parameter table name, and `indices_b` encodes that table's position in `table_names`. Multiple raw aliases can point to the same table, so the per-graph label sequence and the order of active parameter tables in the current batch are two distinct coordinate domains.

[prepare_label_route API](../data/index.md#equitorch.data.prepare_label_route)

## equitorch.data.routing

### GraphPartition

$$
\begin{gathered}
n_b=\sum_i\mathbf1_{b(i)=b},\qquad e_b=\sum_e\mathbf1_{b(s(e))=b},\qquad s_b=\sum_{q<b}n_q
\end{gathered}
$$

`b(i)` is the graph assignment of node `i`, `s(e)` is the `source` endpoint of edge `e`, `n_b` and `e_b` count the nodes and edges in each graph respectively, and `s_b` is the cumulative starting offset of each contiguous node segment. This plan maps graph assignments to the contiguous row intervals required for segmented execution without altering physical values on nodes or edges.

[GraphPartition API](../data/index.md#equitorch.data.GraphPartition)

## equitorch.data.species

### SpeciesTable

$$
\begin{gathered}
\tau(Z_k)=k,\qquad \tau^{-1}(k)=Z_k,\quad 0\le k<T
\end{gathered}
$$

`Z_k` is the atomic number of the `k`-th element declared by the model, `τ` encodes atomic numbers into model type rows, and `τ⁻¹` recovers the element. `T` is the global number of species, and its ordering determines the rows of parameter tables such as embeddings and scaling factors; it must not be renumbered according to the elements present in a single frame.

[SpeciesTable API](../data/index.md#equitorch.data.SpeciesTable)

### validate_atomic_numbers

$$
\begin{gathered}
Z\in\mathbb Z_{>0}^{N},\qquad Z_i<K\ \text{(when table upper bound is declared)}
\end{gathered}
$$

`Z` is the atomic number vector for `N` nodes, requiring each entry to be a positive integer. The optional `K` is an exclusive upper bound on an external lookup domain. This check constrains the element number range and is not equivalent to verifying that the element is included in a particular `SpeciesTable`.

[validate_atomic_numbers API](../data/index.md#equitorch.data.validate_atomic_numbers)

### validate_type_indices

$$
\begin{gathered}
t\in\mathbb Z^{\mathcal S},\qquad0\le t_i<K
\end{gathered}
$$

`t` is a model type index tensor of shape `S`, `i` enumerates its positions, and `K` is the number of rows in the type table. This formula checks the valid integer row domain, where `S` may contain node, edge, or other discrete batch axes declared by the caller.

[validate_type_indices API](../data/index.md#equitorch.data.validate_type_indices)

## equitorch.irreps.blocks

The $b$-th canonical block has $\mu_b$ canonical copies and irreducible dimension $d_b$, with its starting offset $\operatorname{start}_b$ accumulated from $\mu_q d_q$ of preceding blocks. $m_{\rm index}=0,\ldots,d_b-1$ is the representation component index within the block, and $a=0,\ldots,\mu_b-1$ is the copy index. The number of independent channels is $C$, with channel index $c=0,\ldots,C-1$. These roles correspond to concrete tensor views in [Representation Layout](../irreps/layout.md).

### IrrepBlock

$$
\begin{gathered}
\operatorname{stop}=\operatorname{start}+\mu d,\qquad k=\operatorname{start}+m_{\rm index}\mu+a
\end{gathered}
$$

`stop` gives the half-open ending position of a canonical block, and `k` locates component `m_index` and copy `a` along the coefficient axis. The component-major, copy-minor indexing order is used for subsequent shared representation matrix actions. Independent channels are not yet included here.

[IrrepBlock API](../irreps/layout.md#equitorch.irreps.IrrepBlock)

### IrrepsLayout

$$
\begin{gathered}
k(b,m_{\rm index},a,c)=C[\operatorname{start}_b+m_{\rm index}\mu_b+a]+c,\qquad D=\sum_b\mu_b d_b
\end{gathered}
$$

`k` converts block index, representation component, canonical copy, and independent channel into a canonical flat position, with channel `c` as the innermost coordinate. `D` counts only representation coefficients; the flattened trailing axis width of a complete channeled tensor is `D×C`.

[IrrepsLayout API](../irreps/layout.md#equitorch.irreps.IrrepsLayout)

## equitorch.irreps.channeled

### ChanneledIrreps

$$
\begin{gathered}
V=\left(\bigoplus_aV_a\otimes\mathbb R^{\mu_a}\right)\otimes\mathbb R^C,\qquad\dim V=C\sum_a\mu_ad_a
\end{gathered}
$$

`V_a` is the `a`-th type of irreducible representation, `μ_a` is its number of canonical copies, `d_a` is its irreducible dimension, and `R^C` is the space of independent channels. The group acts on `V_a`, while canonical copies and channels are preserved as mutually independent shared or learnable coordinates.

[ChanneledIrreps API](../irreps/channeled.md#equitorch.ChanneledIrreps)

### channeled_coerce

$$
\begin{gathered}
(\mathcal I,C)\longmapsto\operatorname{ChanneledIrreps}(\mathcal I,C)
\end{gathered}
$$

This formula unifies a representation specification `I` and an independent channel count `C` into the `ChanneledIrreps` type. It normalizes metadata without performing channel mixing or layout transposition on input tensors.

[channeled_coerce API](../irreps/channeled.md#equitorch.channeled_coerce)

## equitorch.irreps.contraction

Symmetric many-body contraction forms outputs from products of inputs within the same channel. $k$ labels the output irreducible representation and its copy, $m$ is its representation component, and $c$ is the independent channel. $\mathcal C_k$ gives the selected product degrees $\nu$, $\alpha$ enumerates the fixed coupling basis, and $U^{km,\nu\alpha}$ is the basis tensor mapping $\nu$ input coefficient axes to the output component. The colon contracts over these $\nu$ input axes, and $w$ denotes the corresponding learnable weights. For the selection of degrees and bases, see [Symmetric Powers](../primitives/irreps_product.md#contraction) and [Coupling Basis](../primitives/irreps_product.md#basis).

### ContractionPlan

$$
\begin{gathered}
y_{kmc}=\sum_{\nu\in\mathcal C_k}\sum_\alpha w_{k\nu\alpha c}\,U^{km,\nu\alpha}:x_c^{\otimes\nu}
\end{gathered}
$$

This formula specifies how the output of the full symmetric contraction is combined from each degree and fixed coupling basis, where the colon indicates contracting the `ν` input coefficient axes of the same channel. The plan stores degree, basis, and weight-segment metadata, while the actual tensor evaluation is executed by the contraction operator.

[ContractionPlan API](../primitives/irreps_product.md#equitorch.irreps.contraction.ContractionPlan)

### ContractionSegment

$$
\begin{gathered}
y_{kmc}^{(\nu)}=\sum_\alpha w_{k\nu\alpha c}\!\sum_{a_1\ldots a_\nu}U^{km,\nu\alpha}_{a_1\ldots a_\nu}\prod_{q=1}^\nu x_{a_qc}
\end{gathered}
$$

This formula extracts the contribution of a fixed output copy `k` and degree `ν`, where `a₁…a_ν` enumerate the participating input coefficients and `α` enumerates the coupling paths in that segment. `c` maintains the same independent channel across all input factors and the output, without contracting across channels.

[ContractionSegment API](../primitives/irreps_product.md#equitorch.irreps.contraction.ContractionSegment)

## equitorch.irreps.grid

### SO3FrameLayout

$$
\begin{gathered}
\mathcal J=\{(l,a,m,k):(l,a,m)\in\mathcal J_{S^2},\ -K\le k\le K\},\qquad\operatorname{support}_{lamk}=\mathbf1_{|k|\le l}
\end{gathered}
$$

`J` adds the frame order `k` on top of the spherical coefficient labels `(l,a,m)`, where `K` is the maximum retained absolute frame order. `support` marks valid positions with `|k|≤l`. Remaining slots in regular storage are structural zeros, and `k` is not equivalent to independent feature channels.

[SO3FrameLayout API](../primitives/grid.md#equitorch.irreps.grid.SO3FrameLayout)

### SphericalGridLayout

$$
\begin{gathered}
\mathcal J=\{(l,a,m):0\le a<\mu_l,\ |m|\le\min(l,M)\},\\
K=\max_l\mu_l,\\
\operatorname{grid\_index}(g,a)=gK+a
\end{gathered}
$$

Each copy corresponds to an independent spherical function; missing degree/copy combinations are zero-padded, and grid function copies remain separate from channels.

`J` enumerates each angular degree `l`, function copy `a`, and retained signed component `m`, with `M` controlling component truncation. Here `K` is the maximum number of function copies, and `grid_index` flattens sampling point `g` and function copy `a`. It does not play the same role as the frame-order upper bound in `SO3FrameLayout`.

[SphericalGridLayout API](../primitives/grid.md#equitorch.irreps.grid.SphericalGridLayout)

## equitorch.irreps.layout

### IrrepsReshape

$$
\begin{gathered}
x_{\rm flat}[jC+c]=x_{\rm channels}[j,c]
\end{gathered}
$$

`j` is the canonical representation coefficient position, `c` is the independent channel, and `C` is the channel count. This formula only converts views between explicit `(...,D,C)` and trailing-axis-flattened `(...,D×C)`, preserving the correspondence between coefficients and channels.

[IrrepsReshape API](../irreps/layout.md#equitorch.IrrepsReshape)

### TransposeIrrepsLayout

$$
\begin{gathered}
x_{\rm canonical}[m\mu+a]=x_{\rm source}[ad+m]
\end{gathered}
$$

Within a single representation block, the source stores copy `a` first and component `m` second, whereas the canonical layout stores component first and copy second. `μ` and `d` are the block's copy count and irreducible dimension, respectively. This transformation is a storage permutation, not a spatial rotation.

[TransposeIrrepsLayout API](../irreps/layout.md#equitorch.TransposeIrrepsLayout)

## equitorch.irreps.order

### IrrepsOrderPlan

$$
\begin{gathered}
x_{\rm canonical}=P x_{\rm source},\qquad x_{\rm source}=P^{\mathsf T}x_{\rm canonical}
\end{gathered}
$$

`P` is the permutation matrix generated from the source's original block order and copy order; the canonical tensor and source tensor recover each other via `P` and its transpose. This plan changes storage positions while preserving all declared coefficients and independent parameter copies.

[IrrepsOrderPlan API](../irreps/layout.md#equitorch.irreps.IrrepsOrderPlan)

## equitorch.irreps.routing

### CopyRoute

$$
\begin{gathered}
(i,j,s)\in\mathcal R\quad\Longrightarrow\quad y_{jm}\mathrel{+}=s x_{im},\quad\operatorname{irrep}(i)=\operatorname{irrep}(j)
\end{gathered}
$$

`i` and `j` are input and output representation copies, `m` is the component of the same irrep, and `s` is a fixed scalar routing coefficient. A single route adds a complete copy component-wise into the target copy, and multiple inputs may accumulate into the same target.

[CopyRoute API](../irreps/layout.md#equitorch.irreps.CopyRoute)

### IrrepsRoutingPlan

$$
\begin{gathered}
R_{jm,in}=\sum_{(i,j,s)\in\mathcal R}s\delta_{mn},\qquad y=Rx
\end{gathered}
$$

Rows of `R` are indexed by output copy `j` and component `m`, and columns by input copy `i` and component `n`. `δ_mn` ensures that routing connects only matching components. Because the fixed coefficient `s` is identical across all representation components of the same copy, selection, zero-padding, and summation between identical irreps preserve the group action law.

[IrrepsRoutingPlan API](../irreps/layout.md#equitorch.irreps.IrrepsRoutingPlan)

## equitorch.irreps.o2

### SO2Irrep

$$
\begin{gathered}
\rho_m(\phi)=\begin{cases}1,&m=0,\\\begin{pmatrix}\cos(m\phi)&-\sin(m\phi)\\\sin(m\phi)&\cos(m\phi)\end{pmatrix},&m>0,\end{cases}\quad d_m=1+\mathbf1_{m>0}
\end{gathered}
$$

`m` is the nonnegative frequency, and `φ` is the local rotation angle about the axis. Frequency zero is an invariant scalar, whereas positive frequencies rotate a two-component cosine/sine pair by angle `mφ`. `d_m` is therefore `1` or `2` respectively, rather than `2l+1` as in `SO(3)`.

[SO2Irrep API](../irreps/o2.md#equitorch.SO2Irrep)

### SO2RealIrreps

$$
\begin{gathered}
\mathcal I=\bigoplus_m\mu_m\rho_m,\qquad D_{\mathcal I}=\sum_m\mu_m(1+\mathbf1_{m>0})
\end{gathered}
$$

`μ_m` is the number of independent copies of frequency `m`, and `I` is the direct sum of these real `SO(2)` representations. `D_I` sums the one component of zero frequency and the two components of each positive frequency copy by copy, not yet including any separately declared independent channel axis.

[SO2RealIrreps API](../irreps/o2.md#equitorch.SO2RealIrreps)

## equitorch.irreps.o2_tensor_product

### SO2ProductCopyPath

$$
\begin{gathered}
\lambda=(I,J,K,b)\in\mathcal P,\qquad m_K\in\{m_I+m_J,|m_I-m_J|\}
\end{gathered}
$$

`I`, `J`, and `K` label the canonical copies of the two inputs and the output respectively, and `b` distinguishes independent real coupling branches. Sum and difference frequencies give the allowed output frequencies. Same-frequency inputs can also produce two independent zero-frequency branches, `dot` and `cross`.

[SO2ProductCopyPath API](../irreps/coupling.md#equitorch.irreps.SO2ProductCopyPath)

### SO2TensorProductPlan

$$
\begin{gathered}
z_K=\sum_{(I,J,K,b)\in\mathcal P}w_{IJKb}s_{IJKb}\,C_b(x_I,y_J)
\end{gathered}
$$

`P` is the actually selected set of copy/branch paths, `C_b` is the fixed real coupling formula for branch `b`, and `s` is the declared normalization scale. `w` provides weights over paths and allowed independent channel coordinates, and all path contributions accumulate into output copy `K`.

[SO2TensorProductPlan API](../irreps/coupling.md#equitorch.irreps.SO2TensorProductPlan)

## equitorch.irreps.o3

### Irrep

$$
\begin{gathered}
\dim(l,p)=2l+1,\qquad \rho_{l,p}(R)=D^l(R),\quad\rho_{l,p}(-I)=pI\ \text{(O(3))}
\end{gathered}
$$

`l` is the angular momentum degree, `p` is the `O(3)` inversion parity, and `D^l(R)` is the real representation matrix for a proper rotation `R`. `SO(3)` uses only the proper rotation part. `O(3)` additionally specifies inversion via `pI`; `p` does not form an extra tensor component.

[Irrep API](../irreps/o3.md#equitorch.Irrep)

### Irreps

$$
\begin{gathered}
\mathcal I=\bigoplus_a\mu_a(l_a,p_a),\quad D_{\mathcal I}=\sum_a\mu_a(2l_a+1),\quad\rho_{\mathcal I}=\bigoplus_a(\rho_{l_a,p_a}\otimes I_{\mu_a})
\end{gathered}
$$

`a` enumerates irreducible representation label blocks, `μ_a` is the number of canonical copies, and `D_I` is the coefficient dimension of the direct sum. Writing `ρ⊗I_μ` within a block means the same group matrix acts on each copy without mixing them, corresponding to the canonical storage with components outer and copies inner.

[Irreps API](../irreps/o3.md#equitorch.Irreps)

## equitorch.irreps.spherical

### SphericalCopy

$$
\begin{gathered}
\lambda=(l,p,b,a,m),\qquad 0\le m\le\min(l,M),\quad 0\le a<\mu_b
\end{gathered}
$$

This label tracks the origin of a restricted `SO(2)` copy: `l` and `p` are the source angular degree and parity, `b` is the source canonical block, and `a` is the copy within the block. Here `m` is the absolute `SO(2)` frequency. The two real components of a positive frequency are represented separately by the layout, so `m` should not be read as a signed component index.

[SphericalCopy API](../irreps/layout.md#equitorch.irreps.SphericalCopy)

### SphericalLayout

$$
\begin{gathered}
\mathcal J=\{(l,a,m):0\le l\le L,\ 0\le a<\mu_l,\ |m|\le M_{l,a}\},\\
D=\sum_l\sum_{a=0}^{\mu_l-1}(2M_{l,a}+1)
\end{gathered}
$$

$\mathcal J$ lists the retained $(l,a,m)$ coordinates. $l$ is the angular degree with upper bound $L$. $a$ enumerates the $\mu_l$ canonical copies of that degree, and $m$ is the signed component. $M_{l,a}$ is the maximum absolute frequency actually retained for that copy—taking $\min(l,M)$ under uniform truncation, while per-resolution layouts may vary by copy. $D$ is the total count of these components.

[SphericalLayout API](../irreps/layout.md#equitorch.irreps.SphericalLayout)

## equitorch.irreps.tensor_product

### ProductCopyPath

$$
\begin{gathered}
(I,J,K)\in\mathcal P,\qquad |l_I-l_J|\le l_K\le l_I+l_J,\quad p_K=p_Ip_J\ \text{(O(3))}
\end{gathered}
$$

`I`, `J`, and `K` are concrete representation copies, and `P` is the selected set of three-terminal paths. The triangle condition constrains allowed output angular degrees, and `O(3)` additionally requires parity products to match. Satisfying the selection rules does not imply that all allowed paths must be enabled.

[ProductCopyPath API](../irreps/coupling.md#equitorch.irreps.ProductCopyPath)

### TensorProductPlan

$$
\begin{gathered}
y_K=\sum_{(I,J,K)\in\mathcal P}w_{IJK}s_{IJK}\,\mathrm{CG}_{IJ\to K}(x_I,y_J)
\end{gathered}
$$

Each path couples input copies `I` and `J` using a fixed CG bilinear map, then accumulates into output copy `K` with path scale `s` and weight `w`. On the right-hand side of this equation, `y_J` is the value of the second input copy, while `y_K` on the left-hand side denotes the output. Actual channel sharing and copy connectivity are declared separately by the plan.

[TensorProductPlan API](../irreps/coupling.md#equitorch.irreps.TensorProductPlan)

## equitorch.irreps.tp_execution

### TensorProductExecutionGroup

$$
\begin{gathered}
\mathcal P_g\subseteq A_g\times B_g\times T_g,\qquad\mathcal P=\bigcup_g\mathcal P_g
\end{gathered}
$$

Each group stores the actual copy paths of the same base coupling block along with the original weight column coordinates; `pattern` describes Cartesian product, aligned, two-terminals-to-third binding, or sparse connectivity.

`g` labels a group of paths sharing the same base coupling block and branch, and `A_g`, `B_g`, and `T_g` are the local copy index sets of the two inputs and the output, respectively. `P_g` records the connections actually present among them; grouping only organizes execution batches and correspondence to original weight columns without adding or removing mathematical paths.

[TensorProductExecutionGroup API](../irreps/coupling.md#equitorch.irreps.tp_execution.TensorProductExecutionGroup)

## equitorch.processing.graph

### ase_neighborlist

$$
\begin{gathered}
\mathcal E=\{(i,j,\mathbf n):\mathbf n\in\Lambda_{\rm pbc},\ (i,j,\mathbf n)\ne(i,i,0),\ \|\mathbf r_j-\mathbf r_i+\mathbf n C\|<r_c\}
\end{gathered}
$$

$\mathcal E$ contains directed endpoints $i,j$ and integer lattice shifts $\mathbf n$ within cutoff $r_c$. $\mathbf r$ denotes positions, and $C$ is the unit cell storing lattice vectors by rows. $\Lambda_{\rm pbc}$ allows nonzero shift coefficients only along periodic axes. The set excludes self-loops at the same node with zero shift.

[ase_neighborlist API](../data/processing.md#equitorch.processing.ase_neighborlist)

### edge_displacements

$$
\begin{gathered}
\mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\boldsymbol\delta_e,\qquad\boldsymbol\delta_e=\mathbf n_eC_{b(s(e))}
\end{gathered}
$$

When `cartesian_shifts` is provided, `delta` directly takes that Cartesian shift; when no shift is provided, `delta=0`.

`s(e)` and `t(e)` are the source and target endpoints of the same canonical directed edge, and `b(s(e))` selects the unit cell of its belonging graph. `δ_e` converts integer lattice shifts into Cartesian offsets before adding them to the node difference. Under a fixed topology, continuous derivatives with respect to positions and unit cells are still preserved.

[edge_displacements API](../data/processing.md#equitorch.processing.edge_displacements)

### edge_geometry

$$
\begin{gathered}
\mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathbf n_eC_{b(e)},\qquad d_e=\|\mathbf r_e\|
\end{gathered}
$$

`r_e` is the canonical edge vector with periodic offset, `d_e` is its Euclidean length, and `b(e)` is the graph to which the edge belongs. This formula connects directional and radial inputs on the same edge order, and the output length is rotationally invariant.

[edge_geometry API](../data/processing.md#equitorch.processing.edge_geometry)

### radius_graph

$$
\begin{gathered}
\mathcal E=\bigcup_b\{(i,j,\mathbf n):b(i)=b(j)=b,\ \mathbf n\in\Lambda_b,\ (i,j,\mathbf n)\ne(i,i,0),\ \|\mathbf r_j-\mathbf r_i+\mathbf nC_b\|<r_c\}
\end{gathered}
$$

Searches independently per graph $b$ and merges directed neighbors. $i,j$ are nodes, $b(i)$ is the graph index of node $i$, $\mathbf r_i$ is position, and $r_c$ is the cutoff radius. $C_b$ is the unit cell of that graph, and $\mathbf n\in\Lambda_b$ is the allowed integer shift for that graph, whose components along non-periodic axes must be zero.

[radius_graph API](../data/processing.md#equitorch.processing.radius_graph)

## equitorch.processing.graph

### prepare_edge_domain

$$
\begin{gathered}
\mathcal P=\{(i,j):i\ne j,\ b(i)=b(j)\},\qquad\operatorname{reverse}(i,j)=(j,i)
\end{gathered}
$$

`P` is the set of directed matrix pairs formed by all distinct nodes within the same molecule, `b(i)` is the molecular graph assignment, and `reverse` maps each pair to its opposite direction. This complete pair domain is used for orbital matrix blocks and symmetry constraints, independently of the distance-cutoff message neighbor graph.

[prepare_edge_domain API](../data/processing.md#equitorch.processing.prepare_edge_domain)
