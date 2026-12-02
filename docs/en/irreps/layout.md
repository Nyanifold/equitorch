# Representation Layouts, Source Ordering, and Spherical Truncation

Representation types specify group actions and multiplicities, while layout plans further determine where each component sits in a tensor. When building a network, distinguish among canonical block layouts, independent channel reshaping, source block-order mapping, and spherical frequency truncation. Each plan generates slices or indices at construction time, and runtime modules execute according to those declarations.

## Canonical Blocks and Independent Channels {#canonical}

`IrrepsLayout` builds a canonical block list for SO(3)/O(3) or SO(2) representations. Plain declarations use `(...,D)`, while explicit `ChanneledIrreps` or `(base,C)` use `(...,D,C)`, including $C=1$. The default is `group=Irreps`; SO(2) objects and strings must explicitly specify `group=SO2RealIrreps`.

Each `IrrepBlock` records the label, canonical multiplicity $\mu$, half-open component interval `[start,stop)`, and half-open copy interval `[copy_start,copy_stop)`. Component positions inside a block are

$$
 j=\operatorname{start}+m_{\rm index}\mu+a,
 \qquad 0\le a<\mu,\quad 0\le m_{\rm index}<d.
$$

In SO(3)/O(3), $m_{\rm index}$ runs over $-l,\ldots,l$; in SO(2), positive-frequency blocks index cosine then sine. `dim` is $D$, `num_copies` is the total number of canonical copies, `channels` is $C$, and `flat_dim=D*C`. `component_copies` labels the global canonical copy index for each component, which can be used to broadcast per-copy scalars to representation coefficients.

`validate(x)` checks only that the trailing tensor axes match the declaration. Leading sample axes, data type, device, and physical meaning are declared by consuming modules.

`IrrepsReshape` explicitly expands or merges channels for SO(3)/O(3) coefficients:

$$
 x_{\rm flat}[jC+c]=x_{\rm channels}[j,c].
$$

It requires a channeled declaration: `to_channels` converts `(...,D*C)` to `(...,D,C)`, and `to_flat` performs the inverse. Both directions validate shapes and support non-uniform canonical multiplicities, non-contiguous inputs, and empty leading axes. Internally it uses `reshape`, returning a view when memory layout permits or a reshaped copy otherwise.

```python
import torch
from equitorch import ChanneledIrreps, Irreps, IrrepsReshape

reshape = IrrepsReshape(ChanneledIrreps(Irreps("2x0e+3x1o"), 4))
flat = torch.randn(2, 44)
channels = reshape.to_channels(flat)  # (2,11,4)
assert torch.equal(reshape.to_flat(channels), flat)
```

## Source Block Order and Intra-Block Transposition {#source-order}

`IrrepsOrderPlan` maps an ordered sequence of actual source blocks to a canonical representation. It preserves non-adjacent duplicate blocks, zero-sized blocks, and original copy identities. When constructed directly, block labels must expose `l` and `p` attributes. Strings or `(l,p)` labels can be parsed item by item via `from_spec`, preserving pre-canonicalization order.

`storage="ir_mul"` declares source blocks to be `(m,copy)` internally, while `"mul_ir"` declares `(copy,m)`. The canonical target is always `(m,copy)`. Mathematically, the two directions are

$$
 x_{\rm canonical}=Px_{\rm source},\qquad
 x_{\rm source}=P^{\mathsf T}x_{\rm canonical}.
$$

`to_canonical` gives the source index read for each canonical position, and `from_canonical` is the inverse index. The plan stores Python metadata, and callers apply the indices to actual tensor operations. `source_block_slices` records source coefficient intervals, `source_copy_slices` records source copy intervals (preserving empty slices for zero-sized blocks), `copy_ranges` records each source block's copy interval after merging identical irreps, and `copy_totals` gives the actual total copies per label.

An already canonicalized `Irreps` retains only canonical block order. When source order is required, pass the actual source blocks or an uncanonicalized string.

`TransposeIrrepsLayout` handles intra-block transposition between `ir_mul` and `mul_ir` on canonical blocks, with input and output `(...,D)` in both directions. It stores bidirectional `int64` indices and fixed block metadata at construction time, and runs via block views, transposes, and concatenation in `forward`, which defaults to `ir_mul_to_mul_ir`. An identity permutation returns the input directly.

For features concatenated from multiple independent segments, `from_segments` preserves segment boundaries separately so same-named irreps from different layers are not merged. For example, node features formed by concatenating outputs from multiple interaction layers require segment-wise transposition. Source block reordering and network weight mapping must also preserve copy identity; see [Conversion and Verification](../conversion/index.md).

## Fixed Copy Routing {#routing}

Selecting, embedding, or summing copies of the same irrep uses `CopyRoute`, `IrrepsRoutingPlan`, and the executable module `IrrepsRoute`. They apply to SO(3)/O(3), requiring identical channel declarations and channel counts for input and output, and both must belong to SO(3) or both to O(3). Mixing group types raises an error at construction time.

$$
 y_{jmc}=\sum_{i:(i,j)\in\mathcal R}s_{ij}x_{imc}.
$$

Each `CopyRoute` specifies the shared irrep, intra-block source copy, target copy, and a finite real coefficient. Multiple routes targeting the same copy are summed, and uncovered outputs are zero. When routes are omitted, leading copies of matching labels are paired sequentially, dropping excess inputs and zero-padding missing outputs. Coefficients are shared across all $m$ and channels, while leading axes remain independent.

The planner expands source indices, target indices, and coefficients at construction time. `IrrepsRoute` gathers coefficients and aggregates by target at runtime, returning the input directly for an identity route. This combination enables sparse spherical-harmonic degree selection or canonical-copy duplication without creating extra trainable linear layers for fixed equivariant maps.

## Spherical Coefficients and Their SO(2) Restriction {#spherical}

`SphericalLayout` describes full or truncated spherical coefficients. A single truncation configuration keeps $|m|\le\min(l,M)$ for each angular-degree copy:

$$
 \mathcal J=\{(l,a,m):0\le a<\mu_l,\ |m|\le\min(l,M)\},\qquad
 D_{\rm kept}=\sum_l\mu_l[2\min(l,M)+1].
$$

`SphericalLayout(L,M,multiplicities=...)` requires integers $0\le M\le L$, with per-degree multiplicities as a sequence of $L+1$ non-negative integers defaulting to one copy per degree. This entry point produces a parity-free full source representation. `from_irreps(irreps,M)` accepts canonical SO(3)/O(3) sources and preserves the source identity of distinct parity blocks.

| `order` | Coefficient Ordering |
|---|---|
| `l_major` | Canonical source block order, `(m,copy)` inside blocks, ascending signed $m$ |
| `m_block` | Zero frequency first, then $+m$ cosine and $-m$ sine segments, ordered by angular degree and source copy within each segment |
| `m_negative` | Zero frequency first, then $-m$ and $+m$ segments |

Once a local axis is fixed, multiple source angular degrees can contribute to the same SO(2) frequency, and `so2_irreps` assembles those copies into a frequency direct sum. For each SO(2) copy, `SphericalCopy` records the original irrep, canonical source block, intra-block copy, and absolute frequency. Copy indices for the same $l$ in `components` are numbered continuously across parity blocks, while `copy_sources` retains the original parity identity.

| Field | Definition |
|---|---|
| `components` | Sequence of `(l,copy,signed_m)` in current storage |
| `component_order[j]` | Canonical SO(2) position corresponding to current storage position $j$ |
| `inverse_component_order[k]` | Current storage position corresponding to canonical SO(2) position $k$ |
| `order_multiplicities` | Number of copies per absolute frequency, including possible zeros |
| `order_sizes` | Number of components per frequency; twice the copy count for positive frequencies |
| `full_indices` | Position of each current coefficient in the untruncated canonical source storage |
| `full_dim` | Dimension of the untruncated full source coefficients |
| `copy_mmax` | Maximum frequency actually retained for each full source copy |

Thus `x_stored[j]=x_so2[component_order[j]]` and `x_so2[k]=x_stored[inverse_component_order[k]]`. Extraction from full storage uses `full_indices`, and inverse embedding zero-pads missing positions. Magnitude scaling for inverse rotation maps is declared by [RotationBlockPlan](../nn/edge_frames.md).

```python
from equitorch import Irreps
from equitorch.irreps import SphericalLayout

layout = SphericalLayout.from_irreps(
    Irreps("2x0e+1x1e+2x1o+1x3o"), 1, order="m_block"
)
assert layout.order_multiplicities == (6, 4)
```

## Independent Truncation for Different Copies {#resolutions}

`from_resolutions(lmax_list,mmax_list)` declares $L$ and $M$ separately for each resolution. Different copies of the same angular degree may retain different frequencies, and the plan builds indices over the actual support domain.

```python
from equitorch.irreps import SphericalLayout

layout = SphericalLayout.from_resolutions([3, 1], [2, 0])
assert layout.order_multiplicities == (6, 3, 2)
assert layout.dim == 16 and layout.full_dim == 20
assert not layout.is_full_so3
```

`resolution_components` records source-resolution-first `l`-major positions and is provided only by this constructor. `is_full_so3` checks whether full components of every source copy are retained; global maximum $M=L$ alone does not determine completeness. `so3_irreps` additionally requires `order="l_major"`, raising an error if completeness or ordering conditions are not met.

`require` validates maximum degree, maximum retained frequency, order, and optional per-degree multiplicities, returning the verified plan. Model compositions can add further structural constraints, such as requiring one copy per degree or matching resolutions. Channels, feature groups, attention heads, and spatial coordinate frames are declared separately by the caller.

## Feature Groups and Attention Heads {#feature-groups}

**Feature groups** correspond to `focus` in the SeZM source code, with group count declared by `n_focus` in SeZM or `num_focus` in `equitorch` interfaces. In message shape `(E,D,F,C_f)`, $E$ is the number of edges, $D$ is the representation coefficient axis, $F$ is the number of groups, and $C_f$ is the number of channels per group. Each group has a complete $D$ axis; group actions act on each group's representation coefficients, leaving group and channel indices unchanged. The number of groups is declared by the network, while angular degrees, parities, and canonical multiplicities are declared by `Irreps`.

For example, reshaping 64 channels into `(F=4,C_f=16)` assigns each channel to a group. The computational meaning of grouping is determined by subsequent operators. Given a fixed shared condition $z$ (such as edge geometry), a group-wise operator satisfies

$$
 y_f=T_f(x_f;z).
$$

Here $f$ is the group index, and $x_f$ and $y_f$ are the input and output of that group. Changing another group $x_g$ ($g\ne f$) while holding $x_f$ and $z$ fixed leaves $y_f$ unchanged. Groups may use independent parameters or share the same parameters. For instance, a group-wise linear layer with 16 input and 16 output channels per group and independent parameters stores `(4,16,16)` weights, which after merging group and channel axes is equivalent to a matrix with four $16\times 16$ diagonal blocks. Group-wise normalization and gates generated from each group's scalars obey the same dependency.

Feature-group competition and neighbor attention normalize along different axes.

- **Group competition** fixes an edge and applies softmax across the $F$ feature groups. One weight per group multiplies all representation components and channels of that group. Scores across groups influence one another's weights through the softmax denominator, and the output retains the group axis. See [Feature-Group Competition](../nn/interactions.md#competition).
- **Neighbor attention** in group-wise scoring configurations further splits each group's channels into $H_a$ heads of width $d_a$, satisfying $C_f=H_a d_a$. Attention fixes the group, head, and receiver node, normalizing across that node's incoming edges. When groups are merged for attention, all $FC_f$ channels are first combined into a single attention group before splitting heads. See [Edge Attention](../nn/interactions.md#edge-attention).

SeZM's group axis is created in the local message branch, passes through group-wise operations and neighbor aggregation, and is fused back to node width by an output linear layer. [Actual Configuration and Shapes in the SeZM Water Model](../networks/dpa4.md#message-feature-groups) illustrates this path.

Base blocks, copy paths, and execution grouping for tensor products are covered in [Coupling Plans](coupling.md).

## API {#api}

::: equitorch.irreps.IrrepBlock
::: equitorch.irreps.IrrepsLayout
::: equitorch.irreps.IrrepsOrderPlan
::: equitorch.TransposeIrrepsLayout
::: equitorch.IrrepsReshape
::: equitorch.irreps.CopyRoute
::: equitorch.irreps.IrrepsRoutingPlan
::: equitorch.nn.IrrepsRoute
::: equitorch.irreps.SphericalLayout
::: equitorch.irreps.SphericalCopy
