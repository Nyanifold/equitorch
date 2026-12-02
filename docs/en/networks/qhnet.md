# QHNet's Nodes, Atom Pairs, and Orbital Expansion

QHNet updates directional node features layer by layer, builds diagonal node features and directed atom-pair features, and predicts real spinless Hamiltonians via orbital expansion. Node messages reuse weighted `u1u`, atom-pair compositions use channel-aligned `uuu`, and orbital heads consist of externally weighted `Linear` and fixed `Factorize` layers.

The implementation corresponds to the paper [Efficient and Equivariant Graph Networks for Predicting Quantum Hamiltonian](https://proceedings.mlr.press/v202/yu23i.html) and the `QHNet` class in the [QHNet original implementation](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenDFT/QHNet/models/QHNet.py).

## Rotational Representations and Predicted Targets {#symmetry}

The model organizes features in SO(3) representations, and global translations of positions preserve outputs. The message branch uses angular path filtering corresponding to natural parity, while the self/pair branches use all rotationally allowed paths; together they define the network's SO(3)/SE(3) contract. While source code uses different parity tags for these branches, their actual pure-rotational representations are unified as parity-free declarations in the native implementation.

For a pair with source atom `s` and target atom `t`, orbital matrix blocks transform as

$$
 H_{t,s}\mapsto D_t(R)H_{t,s}D_s(R)^{\mathsf T}
$$

Atom permutations induce corresponding permutations on nodes, pairs, and full orbital matrix axes. Orbital coefficient bases, shell orders, and physical output rotations must use the same convention.

## Inputs, Message Edges, and Complete Pair Domain {#inputs}

Raw inputs include floating-point `pos` `(N,3)` and positive-integer `atomic_numbers` `(N,)`; `atoms` can supply the same atomic numbers. Positions and `max_radius` use the same length unit, while output energy units are determined by training targets. Atomic numbers directly index the `num_nodes`-row embedding table and must be within range; the default table has 10 rows.

`prepare_edge_domain` returns a shallow copy that preserves position tensors and their AD connections while populating graph domains. Only full-matrix outputs additionally require the last two entries in the table below, which can be generated via `pair_matrix_indices`.

| Field | Shape and Row Domain |
|---|---|
| `batch`, `ptr` | `(N,)`, `(B+1,)`, contiguous non-empty molecular segments |
| `edge_index` | `(2,E)`, truncated message domain, row 0 `source`, row 1 `target` |
| `pair_index` | `(2,P)`, complete directed off-diagonal atom pairs per molecule |
| `pair_reverse` | `(P,)`, reverse index for each directed pair |
| `matrix_index` | Flat gather indices from node/pair orbital blocks to the full matrix |
| `matrix_shape` | Batch matrix `(B,O,O)`, or `None` when orbital counts differ across molecules |

Message geometry and direction are

$$
 v_e=r_{target(e)}-r_{source(e)},\qquad
 source=edge[0],\quad target=edge[1].
$$

Pairs use the same endpoint and displacement definitions, with geometry recomputed from current positions in forward passes. This network entry targets non-periodic molecules, so edge displacements are generated directly from position differences.

When graph indices are missing, preparation calls `torch_cluster` on CPU. Message search uses its default `max_num_neighbors`, which is 32 in this environment. Pair search uses radius 10000 and checks full matrix-block coverage. To control message neighbor counts yourself, pass `edge_index` explicitly; `pair_index` may also be supplied beforehand, but must cover all same-graph off-diagonal blocks and include every reverse pair.

The model directly consumes prepared `atomic_numbers`, `edge_index`, `pair_index`, and `pair_reverse`, filling missing graph domains automatically. `keep_blocks=True` consumes only the graph domain, whereas full-matrix mode builds an assembly plan if `matrix_index` and `matrix_shape` are missing. Prior to full compilation, discrete plans needed for the target output can be prepared beforehand.

## Hidden Representations and Component-Wise Matching {#representations}

Initial nodes are `(0,C_h)`, and hidden nodes as well as self/pair features are

$$
 \mathcal I_h=0\oplus1\oplus2\oplus3\oplus4,\qquad C_h=hidden\_size.
$$

There is one canonical copy per degree for a base dimension of 25; node features use canonical flat `(N,25*C_h)` and pair features use `(P,25*C_h)`. Initial embeddings are `(N,C_h)`. Construction preserves full hidden declarations, while actual reachable messages on the first layer are determined by `sh_lmax` and path filtering, and `FeatureLinear` embeds results into declared outputs.

`sh_lmax` controls only the maximum degree of directional spherical harmonics, which have shape `(E,(sh_lmax+1)^2)`. Output projections mix channels to $C_b=bottle\_hidden\_size$, producing `(N,25*C_b)` and `(P,25*C_b)`. Input/output `C` are declared independently by constructor parameters.

`BlockInnerProduct` computes across the same irrep, matching copy, and matching channel:

$$
 s_{lc}=\frac{1}{2l+1}\sum_m x^{l}_{mc}y^{l}_{mc}.
$$

Weight conditions concatenate only higher-order inner products with endpoint degree-zero features, removing the degree-zero slice of the inner product. Condition width is `2*C_h` on the first layer and `6*C_h` on subsequent node and pair layers. These compositions use the network's single canonical copy per degree and shared `C`, with scalar network widths sized accordingly.

## Node Convolution Weights and Dual Residuals {#convolution}

Message paths in `ConvNetLayer` satisfy triangle rules with $l_{in}+l_{SH}+l_{out}$ even. Path coefficients are generated from endpoint invariants and distance encodings:

$$
 w_e=\operatorname{fc}_{radial}(R_e)\odot\operatorname{fc}_{scalar}(s_e),
 \qquad m_i=\sum_{e:target(e)=i}\operatorname{TP}_{u1u}
 (x'_{source(e)},Y_e;w_e).
$$

`TensorProductMessage` handles node reads, weighted coupling, and aggregation, keeping spherical harmonics single-channel. When norm gates are used, $x'=L_{node}\operatorname{NormGate}(x)$, and endpoint invariants are computed from another pre-linear output. The first layer disables this gate branch.

Layers whose input and hidden declarations match compute

$$
 y=L_{out}(m+x')+x,
$$

while other layers compute $y=L_{out}(m)$. The original node and gated node in the dual residual enter distinct computation sites. `FeatureLinear` mixes channels for matching irreps and places them into full target irreps via fixed routing, contributing zero on blocks without paths.

Distances are encoded by `ExponentialBernsteinRadialBasis`, whose smooth envelope vanishes outside `max_radius`. The model uses a fixed `alpha=1` configuration while preserving source parameter coordinates; see [Radial Functions](../primitives/radials.md) for radial definitions.

## Diagonal Node and Off-Diagonal Pair Updates {#pairs}

Starting from the 4th node message layer, each layer generates self/pair features from updated node states. `num_gnn_layers` must be at least 4, and both branches have `num_gnn_layers-3` layers. They accumulate onto their respective `previous` states, with final states feeding into orbital heads.

`SelfNetLayer` first generates `u` and `v` via two independent norm gates and linear layers, then runs internal-weight `uuu`:

$$
 f_{ii}^{new}=f_{ii}^{previous}
 +L_3\operatorname{NormGate}\!\left[\operatorname{TP}_{uuu}(u_i,v_i)+x_i\right].
$$

`PairNetLayer` computes on complete directed atom pairs:

$$
 \begin{aligned}
 w_{s,t}&=\operatorname{fc}_{radial}(R_{s,t})\odot\operatorname{fc}_{scalar}(s_{s,t}),\\
 f_{t,s}^{new}&=f_{t,s}^{previous}
 +L\operatorname{NormGate}\!\left[\operatorname{TP}_{uuu}(x'_s,x'_t;w_{s,t})\right].
 \end{aligned}
$$

The first call has no `previous` term. All three channel axes of `uuu` are aligned, and angular-momentum paths enumerate all rotationally allowed couplings. Atom-pair states are stored in `pair_index` column order, and receiving/sending orbital axes are determined by subsequent matrix assembly.

### QHNet's Norm Gate {#norm-gate}

`IrrepsNormGate` generates updated values from raw trivial scalars and higher-order copy norms:

$$
 n_{ac}=\sqrt{\operatorname{ReLU}(\sum_mx_{amc}^2)},\qquad
 g=\operatorname{MLP}(x^{(0)}\oplus n^{(l>0)}).
$$

Degree-zero outputs take the corresponding slice of `g` directly, while higher-order outputs scale original features per copy with the remaining gates. Inputs must be explicit `ChanneledIrreps` whose first block is trivial scalars and whose degree-zero block has trivial parity. Both inputs and outputs use flat `(...,D*C)`, and MLP width equals total canonical copies times `C`. Distinct degrees, canonical copies, and channels receive separate gates, while `m` components of the same copy share a gate.

This composition contracts a two-input `TensorDot` with itself followed by ReLU and square root; first-order derivatives at zero norm follow that branch, while second-order AD at that point can yield `NaN`. QHNet uses it to construct invariant conditions and scaling for nodes/self/pairs, keeping norms and gates in the same computation graph.

## From Irreducible Features to Orbital Matrices {#expansion}

The complete orbital template at both ends is $3\times0+2\times1+1\times2$ of dimension 14. `OrbitalExpansion` first mixes channels and orbital-pair copies per `L` with external invariant weights:

$$
 z^{L,\alpha}_M=\sum_cW^L_{\alpha c}x^{L,c}_M+\delta_{L0}b_\alpha.
$$

This part uses `PerIrrepLinear` with output channel `C_out=1`, where `alpha` enumerates coupled copies of shell pairs for that `L`. Two independent scalar heads produce matrix weights and degree-zero biases: the diagonal head reads atomic embeddings, while the off-diagonal head concatenates target and source atomic embeddings.

`IrrepsFactorize` then restores the orbital direct product, and a fixed layout transform produces shell-copy-major `(14,14)` matrices. Coupled outputs have representation

$$
 \mathcal I_z=14\times0+21\times1+15\times2+5\times3+1\times4,
 \qquad \dim\mathcal I_z=196.
$$

Default bottleneck inputs have 32 channels per degree for total dimension 800. Each `L` shares its matrix across all `m` components, and full expansion combines all `L`. Source Wigner-3j and channel scales are absorbed by coordinate mapping of head parameters, and native initialization adopts that parameter scale. Full heads consume external weights, and state also holds independent auxiliary parameter coordinates from the source protocol.

Raw orbital blocks are expanded and symmetrized by summation through the shared `OperatorBlockReadout(..., internal_weights=False, symmetrize="sum")` (combining `onsite`/`offsite` `OrbitalExpansion` branches):

$$
 H_{i,i}=A_i+A_i^{\mathsf T},\qquad
 H_{t,s}=B_{t,s}+B_{s,t}^{\mathsf T}.
$$

This sum directly defines the output scale; when `keep_blocks=False`, the already-symmetrized diagonal and off-diagonal blocks are assembled directly into the symmetric full matrix. See [Tensor Readouts](../nn/tensor_readout.md#expansion) for orbital bases and shared expansion details.

## Return Dictionary and Orbital Slots {#outputs}

| `keep_blocks` | Return Key | Shape |
|---|---|---|
| `True` | `hamiltonian_diagonal_blocks` | `(N,14,14)` |
| `True` | `hamiltonian_non_diagonal_blocks` | `(P,14,14)`, matching `pair_index` column order |
| `False` | `hamiltonian` | `(B,O,O)`, requiring identical actual orbital counts within a batch |

Block outputs always use the full template. Full matrices select slots `[0,1,3,4,5]`—two s shells and one p shell—for atomic numbers 1 and 2, and all 14 slots for other atoms. Batches of molecules with varying actual orbital counts use `keep_blocks=True`. `forward` returns a new dictionary containing only the corresponding physical outputs, while features flow through local tensors.

```python
import torch
from equitorch.nn.models.qhnet import QHNet
from equitorch.processing import pair_matrix_indices, prepare_edge_domain

model = QHNet(hidden_size=2, bottle_hidden_size=2,
              num_gnn_layers=4, radius_embed_dim=3)
data = {
    "pos": torch.tensor([[0., .1, 0.], [.7, -.2, .3], [.2, .8, -.3]]),
    "atomic_numbers": torch.tensor([1, 8, 1]),
}
prepared = prepare_edge_domain(
    data, cutoff=model.max_radius, shifts_key=None,
    max_num_neighbors=32, flow="target_to_source", contiguous=True,
)
prepared = prepare_edge_domain(
    prepared, edge_index_key="pair_index", shifts_key=None,
    reverse_key="pair_reverse", complete=True, require_complete=True, contiguous=True,
)
blocks = model(prepared, keep_blocks=True)
slots = [(0, 1, 3, 4, 5) if z <= 2 else tuple(range(14)) for z in prepared["atomic_numbers"].tolist()]
plan = pair_matrix_indices(
    prepared["pair_index"], prepared["ptr"], block_width=14, node_slots=slots, layout="stack"
)
index, shape = plan["gather_index"], plan["matrix_shape"]
full = model(dict(prepared, matrix_index=index, matrix_shape=shape))["hamiltonian"]
assert blocks["hamiltonian_diagonal_blocks"].shape == (3, 14, 14)
assert blocks["hamiltonian_non_diagonal_blocks"].shape == (6, 14, 14)
assert full.shape == (1, 24, 24)
```

## Source Inputs, Parameter Mapping, and Verification {#conversion}

`equitorch.convert.models.qhnet.convert_atomic_data` reads source positions, atomic numbers, and graph segments; source `edge_index`/`full_edge_index` each flip their two rows into native message/pair domains before calling shared preparation functions.

`from_reference` constructs the model from the actual source configuration, transfers `dtype`/`device`, training mode, and parameter freeze flags, and runs `convert_weights`. Linear instructions determine block matrix transposes and scales, TP instructions determine actual path weights and radial head columns, and Expansion plans determine orbital coupling coordinates. `ConversionSession` commits state after structure and coverage verification.

See [Orbital Matrix Conversion](../conversion/orbital_models.md) for direct calls to path and expansion plans, actual source whole-network construction, and parameter-target callbacks.

`verify_conversion` checks physical outputs, position gradients, and input HVPs by default, while `parameter_check` can plug in additional checks on source parameter coordinates. The reference `Expansion` relies on global default `dtype` during forward passes, so source comparisons must run with matching construction and evaluation precision. See [Conversion and Verification](../conversion/index.md) for parameter mappings and reports.

## API {#api}

::: equitorch.nn.models.qhnet.QHNet
::: equitorch.nn.models.qhnet.blocks.features
::: equitorch.nn.models.qhnet.blocks.channel_product
::: equitorch.nn.models.qhnet.blocks.FeatureLinear
::: equitorch.nn.models.qhnet.blocks.BlockInnerProduct
::: equitorch.nn.models.qhnet.blocks.ConvNetLayer
::: equitorch.nn.models.qhnet.blocks.SelfNetLayer
::: equitorch.nn.models.qhnet.blocks.PairNetLayer
::: equitorch.nn.gating.IrrepsNormGate

See [OrbitalExpansion](../nn/tensor_readout.md#expansion) and [QHNet Graph Domain](../data/processing.md#qhnet-matrix-plan) for orbital expansion and preparation entry points.
