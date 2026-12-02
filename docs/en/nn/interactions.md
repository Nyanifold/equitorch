# Local Nonlinearities, Messages, and Feature-Group Compositions

Shared network compositions connect representation operations, explicit geometry, and graph domains. First, local frequency operations are defined in edge coordinate frames; next, how messages compete and reduce by target node is determined; finally, channel projections feed into the next layer. Modules on this page consume explicit tensors, with input row domains and layouts declared jointly by constructors and call arguments.

## Generating Real Gates from Local Zero Frequency {#local-gates}

`SO2GatedMLP` requires inputs to contain frequency zero and supports both flat and explicit-channel SO(2) representations, with different multiplicities allowed per frequency. It flattens all zero-frequency copies and channels and passes them separately into a scalar update network and a gate generation network:

$$
 y^{(0)}=\operatorname{MLP}_0(x^{(0)}),\qquad
 y^{(m)}_{ac}=\sigma[\operatorname{MLP}_g(x^{(0)})]_{ac}x^{(m)}_{ac}.
$$

The scalar network is a shared `ScalarFeedForward` whose default hidden width equals the total zero-frequency width, though `hidden` can be specified explicitly. Each nonzero-frequency copy and channel receives an independent real gate, with cosine and sine sharing the same value. Inputs and outputs are `(...,D)` or `(...,D,C)`, preserving leading axes and overall shape. Pure zero-frequency inputs perform only the scalar update.

Local blocks in DeepH2 and QHNetV2 use this composition, where local zero frequencies can originate from different global angular momenta. Geometry and global restoration are provided by compositions such as [LocalFrameMap](edge_frames.md).

## Full SO(2) Multi-Products and Final Projection {#so2-polynomial}

`SO2Polynomial(in,out,correlation=nu)` computes successive products up to the specified polynomial order:

$$
 h_1=x,\qquad h_k=\operatorname{SO2FullTP}(h_{k-1},x),\qquad
 y=\operatorname{SO2Linear}(h_\nu).
$$

`nu` is the positive number of input factors, performing `nu-1` full tensor products (or directly applying the final linear when `nu=1`). All intermediate full copies and frequency coordinates are retained with both irrep and path normalization set to `none`. The final `SO2Linear` mixes copies and channels of the selected frequencies and may add a bias to frequency zero. Output frequencies must exist in that full product.

Input and output may each declare flat or explicit-channel layouts, and the final linear allows a different number of output channels. The product stage preserves input channels, while the output layout is specified by `irreps_out`. This composition returns a linear projection of the `nu`-factor product, while parameterization of repeated intermediate coordinates and [symmetric power reduction](../primitives/irreps_product.md#basis) are defined separately.

```python
import torch
from equitorch import ChanneledIrreps, SO2RealIrreps
from equitorch.nn import SO2GatedMLP, SO2Polynomial

source = ChanneledIrreps(SO2RealIrreps("3x0+2x1+1x2"), 2)
target = ChanneledIrreps(SO2RealIrreps("2x0+1x1"), 3)
x = torch.randn(4, 9, 2)
assert SO2GatedMLP(source)(x).shape == x.shape
assert SO2Polynomial(source, target, correlation=2)(x).shape == (4, 4, 3)
```

## Paired CG Products and Input Gate Slots {#bilinear}

`BilinearGatedProduct` constructs a constrained paired product on base SO(3)/O(3) representations. The base representation must start with trivial scalars, and degree-0 odd scalars are rejected. When higher-degree inputs are present, both ends of participating matching paths must have identical multiplicity. Paths matching higher degrees with trivial scalars are also checked, so every higher-degree block and the scalar block must share the same number of canonical copies.

The constructor selects allowed outputs from the higher-degree first branch and the full base second branch, retaining paths where the left angular degree is at least the right angular degree and copy indices within both blocks match. The scalar slot of the second branch uses the constant $1$. Each path uses one input scalar gate, and both gates and independent scalar outputs apply SiLU:

$$
 y=\operatorname{SiLU}(s)\oplus
   \operatorname{TP}_{\mathcal P}(x_A,x_B;\operatorname{SiLU}(g)).
$$

The constructor representation generates the actual input and output declarations. `irreps_in` first includes all path gates followed by scalar features in the trivial block, and higher-degree blocks contain two sets of copies. `irreps_out` contains activated scalars and selected products, canonically merging degree-0 outputs therein.

Flat inputs or `storage="flat"` use `(...,D_actual)`, while explicit channels default to `(...,D_base,C)`. Actual widths and slices are exposed by `input_view`, `output_view`, `scalar_slice`, and `feature_slices`. The module executes gated paths using an external-weight `TensorProduct`, with learnable parameters held by an upstream input-generating layer. The `BiLinearGate` route of GGNN V2 consumes this composition.

## Aggregating Global Edge Values via Invariant Scoring {#edge-attention}

`FocusEdgeAttention` accepts full `l_major` spherical coefficients; queries, keys, and output gates read the degree-0 coefficient of nodes, so that slot must be a trivial scalar. Its node and edge value matching is:

| Argument | Shape and Role |
|---|---|
| nodes | `(N,D,F,C)` global node values |
| values | `(E,D,F,C)` generated global edge messages |
| radial | `(E,F,C)` invariant radial features |
| edge_index | `(2,E)`, source first, target second |
| envelope, source_weight | Per-edge scalars following `EnvelopeAttentionWeights` shapes |
| Return | `(N,D,F,C)` in the target node domain |

By default, each [feature group](../irreps/layout.md#feature-groups) is scored independently, yielding $F H$ scores per edge. `merge_focus=True` treats $FC$ channels as one attention group: queries, keys, and radial scoring read the merged channels, and edge values first pass through a layer of degree-wise linear mixing. The number of heads $H$ must evenly divide the active partitioned width, which defaults to $C$ per group or $FC$ when merged.

Node scalars are RMS-normalized to produce queries (from target) and keys (from source), then summed with radial scores:

$$
 z_{efh}=q_{t(e),fh}^{\mathsf T}k_{s(e),fh}/\sqrt{d_h}+L_r(r_e)_{fh}.
$$

`EnvelopeAttentionWeights` performs normalization per target node with envelopes and denominator biases, and `AttentionValueAggregation` broadcasts weights across all representation components of each head. Optional `value_projection` and `output_projection` are degree-wise channel linears. Output head gates are produced by an independent RMS branch with Sigmoid; see [attention weights](../primitives/scatter.md#attention) for the exact normalization definition.

Computation precision is declared by the attention parameters; values and radials are cast at the corresponding stages, and results are returned in the active parameter dtype. Value mixing before feature-group merging also requires dtype compatibility between inputs and matrices. The $F$ axis is explicitly restored in the final output.

## Competition Between Feature Groups {#competition}

`FocusCompetition` uses invariant scalars to score the groups on the same edge. Fixing one edge in the formulas below, $s_f$ is the passed scalar vector for group $f$, and $x_f$ is the full feature tensor of group $f$ to be scaled:

$$
 u_f=\frac{L_f(\operatorname{RMS}_f(s_f))}{T},
 \qquad
 \alpha_f=(1-\eta)\frac{\exp u_f}{\sum_{g=1}^{F}\exp u_g}
            +\frac{\eta}{F},
 \qquad
 y_f=\alpha_fx_f.
$$

In-group RMS computes the scale of that group's scalar channels, and a per-group linear $L_f$ maps them to a scalar score. $T>0$ is the temperature, and $\eta\in[0,1]$ is the uniform smoothing ratio, defaulting to $0.02$. The softmax denominator sums over all groups $g$, so one group's score affects the weights assigned to other groups. Weights satisfy $\sum_f\alpha_f=1$ and are shared across all representation components and channels within the same group.

Input values are `(...,D,F,C)`, scalars are `(...,F,C)` with matching leading axes, and outputs remain `(...,D,F,C)`. Every group finishes computing inside the local stack before entering soft competition together. By contrast, neighbor attention fixes the group and head and normalizes along incoming edges of the target node.

Gates are constructed over a spherical layout with one copy per degree, supporting either full or locally truncated orders. Statistics follow the scalar parameter dtype, and competition weights are cast to the value dtype before application. In the SeZM message stack, `scalar_source` for scoring is captured before the first local linear layer, and weights scale local values after the last layer.

## Connection Order of the Local Message Stack {#message}

`SphericalMessagePassing` connects the compositions above to a graph. The local layout has one copy per degree in `m_block` or `m_negative` order, while global node projections use full `l_major` storage. Inputs are:

| Input | Shape |
|---|---|
| x | `(N,(L+1)**2,C_in)` |
| radial | `(E,L+1,C_in)` |
| edge_index | `(2,E)` source/target |
| rotation, optional rotation_inverse | `(E,D,D)` full feature-space matrices, D=(L+1)**2 |
| envelope | `(E,1)` |
| inverse_degree | `(N,1,1)` |
| source_weight | `(E,1)` for standard aggregation; `(E,)` or `(E,1)` supported on the attention branch |

Input projection produces `F*C_focus` hidden channels; source features are gathered onto edges and rotated/truncated into local values. Radials are expanded by source angular degree, optionally channel-projected and mixed across angular degrees, and may then enter `node_product` with the local target values on the same edge.

After radial channel projection, the trailing axis must be `F*C_focus`, serving both local gates and subsequent `radial_scalar (E,F,C_focus)`. Omitting `radial_projection` requires `C_in=F*C_focus`. When `radial_mixer` is unconfigured, expanded radial coefficients act directly as per-copy gates; when configured, it consumes local values and projected radial coefficients, returning local values of the same shape. Both routes preserve the radial width requirement above.

The local stack has matching counts of `linears`, `norms`, and `activations`, executing pre-normalization, SO(2) linear, activation, optional LayerScale, and residual addition per unit. Linears and activations must restore `F`, `C_focus`, and coefficient axes matching the residual. LayerScale is a floating-point `Parameter` of shape `(F,C_focus)` that can hold negative values and has independent trainability.

When the first unit has a bias, `bias*(radial_scalar*envelope-1)` is additionally added to the first local coefficient slot, preserving the source's radial bias modulation. Optional depth residuals flatten the group and channel axes of degree 0 to compute scores when multiple historical states exist, applying softmax along the historical state axis and broadcasting the same history weight to all groups. Inter-group competition uses `scalar_source` captured before the stack and applies softmax along the group axis.

The inverse step uses the provided `rotation_inverse` (or the transpose of `rotation` if omitted), then multiplies globally per coefficient by persistent `inverse_scale`. The attention route consumes global edge values and envelopes, whereas the standard route sums weighted by `envelope*source_weight` and multiplies by `inverse_degree`. `source_weight` defaults to $1$, with the standard route using `(E,1)` weights verbatim to multiply elementwise with same-shaped `envelope`, while the attention branch parses `(E,)` or `(E,1)` weights via `EnvelopeAttentionWeights`. The normalization formulas of both routes are declared separately.

Optional `message_product` pairs each group's aggregated value with the corresponding group of the projected nodes in the node domain. All groups are then merged into the channel axis, and an output linear mixes group channels and restores `(N,D,C_out)`. The number of output nodes is determined by the row count of `x`, and both graph endpoints and geometric inputs maintain the same edge ordering. See [per-stage shapes in the water model](../networks/dpa4.md#message-feature-groups).

## Global Degree-wise Feed-Forward {#ffn}

`EquivariantFeedForward` accepts `(...,D,1,C)` with `D=(L+1)**2` and returns the same shape. It sequentially runs degree-wise input projection, gated or grid nonlinearity, and degree-wise output projection, with the output matrix initialized to zero.

`grid="none"` uses `FocusSphericalGate`, where `glu` determines whether hidden values are split into `value` and an independent `gate` half. When `grid` is set to `s2_equiangular`, `s2_lebedev`, or `so3`, hidden values are organized as two operands processed by `product`, `mlp`, or `branch` in `PolynomialGridNetwork`. This route preserves coordinate frames per the projection declaration before merging into output channels.

`activation` acts on the coefficient-gate branch, while the grid route uses the declared polynomial operation. Gate computation or grid projection uses FP64 when parameter dtype is FP64 and FP32 for all other parameter dtypes, while surrounding linears keep parameter construction dtype. Each stage's dtype must satisfy its linear and projection contracts.

Feature-group attention, competition, the local stack, and this feed-forward block are composed for SeZM model configurations, where geometry, radials, interaction units, and task readouts connect via their explicit interfaces. Global and local group actions depend on representations, frequency support, and chosen restorations; see [coordinate frames](edge_frames.md) and [grid quadrature boundaries](../primitives/grid.md#quadrature).

## Directional Embeddings, Bilinear Messages, and Symmetric Polynomials {#embedding}

### Sparse Spherical Harmonic Directional Embedding {#sh-embedding}

Beyond full [SphericalHarmonics](../primitives/spherical_harmonics.md), `SphericalHarmonicEmbedding` composes coordinate permutation and `IrrepsRoute`: it outputs only the degrees and copies declared in non-empty `irreps_out` (in canonical `(m, copy)` order with one independent channel). `input_parity` declares polar vectors (`-1`), axial vectors (`+1`), or SO(3) (`None`); `cartesian_order=(2,0,1)` produces the `e3nn`-ordered coefficient basis from physical `xyz` inputs. NequIP, Allegro, GGNN, and MACE all consume this shared composition.

### Bilinear Graph Messages {#messages}

`TensorProductMessage` combines source node gathering, weighted `u1u` coupling, and target reduction: nodes and outputs declare explicit channels while edge attributes use a shared single channel; node features are `(N, D_node*C)`, edge attributes are `(E, D_edge)`, and the weight generator outputs `(E, P*C)`.

$$
 m_e=\operatorname{TP}_{u1u}(x_{s(e)},Y_e;w_e),\qquad
 h_i=\operatorname{ScatterSum}_{t(e)=i}(m_e).
$$

`edge_messages` returns per-edge results, while `forward` also performs aggregation. When parity-free SO(3), `u1u` single-channel spherical harmonics, and $l_{\max}\le 8$ are satisfied, refer to the local SO(2) execution contract in [aligned spherical harmonic convolution](../primitives/aligned_convolution.md).

### Conditional Symmetric Polynomials and Table Weights {#symmetric-polynomial}

`ContractionWeights(plan, num_elements)` stores `(num_elements, P_segment, C)` parameter tables per segment, supporting integer element indexing `forward(indices)`, soft-attribute linear mixing `mix(coefficients)`, and single-row sharing `shared()`. `SymmetricPolynomial` sets both input and output to the same base representation, encapsulating layouts, contraction primitives, and weight strategies (`joint` or `recursive`), supporting `(..., D, C)` and `storage="flat"`.

### Representation Splitting and Task Orchestration {#separable-orchestration}

On top of [representation splitting and independent processing](../primitives/others.md), `Separable` routes `(l, p)` block groups of the same feature tensor to different submodules (e.g., routing even scalar groups to scalar activations and higher-degree groups to gating, per-irrep linears, or normalization).

## API {#api}

::: equitorch.nn.SphericalHarmonicEmbedding
::: equitorch.nn.TensorProductMessage
::: equitorch.nn.contraction.ContractionWeights
::: equitorch.nn.SymmetricPolynomial
::: equitorch.nn.gating.SO2GatedMLP
::: equitorch.nn.polynomial.SO2Polynomial
::: equitorch.nn.BilinearGatedProduct
::: equitorch.nn.FocusEdgeAttention
::: equitorch.nn.FocusCompetition
::: equitorch.nn.SphericalMessagePassing
::: equitorch.nn.EquivariantFeedForward
