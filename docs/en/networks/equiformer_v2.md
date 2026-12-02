# EquiformerV2's Local Attention and Spherical Feed-Forward

EquiformerV2 rotates spherical node states into each edge's local `SO(2)` representation, updates messages with radial modulation, per-frequency convolutions, and invariant attention, and then rotates back and aggregates onto target nodes. Global feed-forward blocks form nonlinearities via scalar gates or spherical grids, while energy and direct forces use separate output compositions.

The reference source consists of `EquiformerV2_OC20`, input blocks, Transformer, `SO(2)`/`SO(3)` linear layers, and radial modules in the [EquiformerV2 codebase](https://github.com/atomicarchitects/equiformer_v2/tree/d5ad4be729b56f74012ebb7f097f77c5b00a1004/nets/equiformer_v2). `EquiformerV2EnergyModel` organizes the full native network on explicit prebuilt graphs, while shared primitives handle representations, alignment, linear layers, gates, grids, reductions, and stochastic regularization.

## Explicit Geometry and Single-Resolution Node Chain {#inputs}

| Input Field | Shape and Consumption |
|---|---|
| `pos`, `atomic_numbers` | `(N,3)`, `(N,)`, node domain, precision, and atomic number lookup |
| `edge_index` | `(2,E)`, row 0 is `source`, row 1 is `target` |
| `edge_vectors`, `edge_lengths` | `(E,3)`, `(E,1)`, prepared canonical geometry |
| `batch`, `ptr` | `(N,)`, `(B+1,)`, graph membership and explicit graph count |

The model writes `total_energy` `(B,)` and `forces` `(N,3)` in place and returns the same dictionary; default field names can be remapped via `key_mapping`. `pos` supplies the node count and storage precision, while angular and distance operations consume `edge_vectors`/`edge_lengths`. After positions or unit cells change, the caller recomputes these two continuous geometry fields over the current topology, and actual AD connections are preserved by geometry preparation.

Network nodes have shape `(N,D,C)` with `D=(L+1)^2`, one `SO(3)` canonical copy per angular degree, and `C=sphere_channels`. Locally `|m|≤M` is retained, with `DM=sum_l[2*min(l,M)+1]`. The full network uses single-resolution lists `[L]` and `[M]`, and the direct force head consumes `l=1` (requiring `L≥1`).

## Coordinate Frames, Truncation, and Real Basis {#frames}

`frame_policy=smooth` uses canonical edge vectors and dual-atlas `+Z` geometry; node coefficients use the canonical global real basis, and direct vector readout recovers XYZ via `ToEuc`. `frame_policy=random_detached` consumes negated canonical vectors, constructs an intermediate `+Y` frame with a source random auxiliary axis, and generates local `+Z` representation matrices via `EdgeFrame`'s cyclic basis transform. This policy detaches rotation gradients, global coefficients use the `cyclic` basis, and the direct vector head returns XYZ according to that basis's readout coordinates.

`EdgeFrame` returns `(E,DM,D)` forward and `(E,D,DM)` inverse matrices. When `M<L`, retained inverse columns are scaled by `sqrt((2*l+1)/(2*M+1))`, and forward alignment and inverse restoration use `SO3ToSO2Aligned`/`SO2AlignedToSO3`, respectively.

Random source frames sample the transverse axis on every call. Native `smooth` geometric gradients and source detached-rotation input AD are declared by each policy; exact definitions are given in [edge coordinate frames](../nn/edge_frames.md). Exact source numerical conversion builds targets according to its frame and coefficient coordinates.

## Type, Radial, and Axisymmetric Edge Initialization {#embedding}

`sphere_embedding` initializes node `l=0`. Distance expansion defaults to fixed `GaussianSmearing`; `distance_expansion_factory` can construct the actual source distance module with output width matching `num_distance_basis`. The factory is called after the node table to preserve the declared initialization order.

`GaussianRadialBasisLayer` provides the source Gaussian composition with learnable input affine, centers, and widths:

$$
 B_n(r)=\frac{1}{\sqrt{2\cdot3.14159}\,s_n}
        \exp\!\left[-\frac{(ar/r_c+b-\mu_n)^2}{2s_n^2}\right],\qquad
 s_n=|\sigma_n|+10^{-5}.
$$

`use_atom_edge_embedding` enables endpoint type embeddings: when `share_atom_edge_embedding=True`, edge scalars are generated from a model-shared table; otherwise each input/attention composition holds its own endpoint tables. `RadialFunction` uses hidden `Linear`/`ScalarLayerNorm`/`SiLU` layers followed by a final linear layer.

`EdgeDegreeEmbedding` generates per-degree `m=0` coefficients from edge scalars, inverse-rotates and reduces by `target`, divides by `avg_degree`, and adds the result to initial nodes. This composition uses the actual truncation/scaling of the passed inverse matrices, and the model computes radial values from input distances.

## Endpoint Alignment and Dual SO(2) Convolutions {#local-message}

`SO2EquivariantGraphAttention` reads both endpoint nodes and concatenates them into `2*C` channels. When `use_m_share_rad=True`, it first modulates by radial gates per global `degree` before rotating/truncating; when `False`, the first `SO2_Convolution` applies radial gates inside the local frequency space.

The first convolution outputs `hidden_channels` tensor channels and returns extra attention/activation scalars at zero frequency. Positive frequencies use shared `SO2Linear` complex matrices, while zero frequency uses a biased real linear layer. Local activations are computed in truncated `l_major` order, with `m_block` and that order linked by an explicit index plan.

`use_gate_act=True` uses per-degree scalar gates with extra scalar width `H*A+L*C_hidden`; otherwise spherical `SiLU` is used, and when `use_sep_s2_act=True` it additionally returns `H*A+C_hidden` and replaces `l=0` with an independent scalar branch. Here `H=num_heads` and `A=attn_alpha_channels`.

The second convolution maps messages to `H*V` channels (`V=attn_value_channels`). Each head's `V` value channels are independent of the representation axis, and all components are scaled by the same invariant head weight.

## Invariant Scoring, Neighbor Normalization, and Aggregation {#attention}

Extra attention scalars output by the first layer are reshaped to `(E,H,A)`, optionally undergo last-axis `LayerNorm`, pass through `SmoothLeakyReLU`, and contract with `alpha_dot` `(H,A)`:

$$
 q_{eh}=a_h^{\mathsf T}\phi(\operatorname{Norm}(s_{eh})),\qquad
 \alpha_{eh}=\frac{\exp(q_{eh}-m_{ih})}
 {\sum_{e':target(e')=i}\exp(q_{e'h}-m_{ih})+10^{-16}}.
$$

The group maximum `m_ih` detaches gradients in the stabilization branch. `ScatterSoftmax` groups by `target`, and `alpha_drop` is applied after softmax. The independent scoring branch of `use_s2_act_attn` is constrained by the current constructor assertion, and the public composition uses `False`.

Messages have shape `(E,DM,H,V)`; weights broadcast across the representation and `V` axes, are inverse-rotated and summed by `target`, and `SO3_LinearV2` maps `H*V` to `output_channels`:

$$
 y_i=L_{proj}\sum_{e:target(e)=i}D_e^{-1}[\alpha_e\odot v_e].
$$

`wigner`/`wigner_inv` in this layer are explicit arguments for the current forward pass, and rows of atomic numbers and edge scalars correspond to current nodes and edges, respectively.

## Spherical Feed-Forward and Active Nonlinearity Branches {#ffn}

`FeedForwardNetwork` organizes nonlinearities between two per-degree channel linear layers, with `(N,D,C_in/C_out)` inputs and outputs.

When `use_grid_mlp=True`, first-layer hidden coefficients are projected onto the full sphere, passed through a three-layer unbiased hidden-channel MLP with two `SiLU` activations, and projected back. `use_sep_s2_act` also generates independent scalars from the raw input `l=0` and replaces the back-projected `l=0`.

When `use_grid_mlp=False` and `use_gate_act=True`, spectral gating is used, defined by the gate's scalar channels. When both are `False`, `use_sep_s2_act` selects either plain spherical `SiLU` or independent `l=0` replacement. `FFN` constructs the active branch according to these mutually exclusive conditions. Grids use `component` normalization, `e3nn` projection scaling, and the declared sampling resolution; finite-sampling properties are detailed in [grid primitives](../primitives/grid.md#quadrature).

## Pre-Normalized Residuals and Stochastic Regularization {#transformer}

The two pre-normalized residuals of `TransBlockV2` are

$$
 u=x+\operatorname{Drop}_{attn}[\operatorname{GA}(\operatorname{Norm}_1x)],\qquad
 y=L_{shortcut}u+\operatorname{Drop}_{ffn}[\operatorname{FFN}(\operatorname{Norm}_2u)].
$$

`Norm` adopts the source `degree`/`higher`/`all` presets. `GraphDropPath` samples per graph, and projection dropout masks are shared across the full representation. The two residual branches invoke their stochastic operations separately, and when output channels change, the shortcut uses a per-degree linear layer.

Attention `alpha_drop` is fixed to `0` across the full network, while `drop_path_rate` and `proj_drop` are passed to all blocks. Explicit `num_graphs` allows graph drop-path to preserve empty graph domains. Contracts for masks and per-call random samples are documented in [stochastic regularization](../nn/regularization.md).

## Energy and Independent Direct Forces {#readout}

After final normalization, nodes enter two independent compositions. `energy_block` is a global FFN outputting a single channel, taking only `l=0`, summing per graph, and dividing by the fixed `avg_num_nodes`. `force_block` is a local attention block outputting a single channel, taking `l=1`, and generating physical forces via the coordinate readout for `frame_policy`:

$$
 E_b=\bar N^{-1}\sum_{i\in b}\operatorname{FFN}_E(x_i)_{0},\qquad
 F_i=C_{vector}\operatorname{GA}_F(x)_i^{(1)}.
$$

The two heads have separate parameters. Canonical graphs can be prepared with `atomic_geometries`, and the model directly consumes these geometry fields.

```python
import torch
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.processing import ase_neighborlist
from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel

graph = atomic_geometries({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
model = EquiformerV2EnergyModel(
    lmax=1,mmax=1,sphere_channels=3,attn_hidden_channels=4,
    num_heads=1,attn_alpha_channels=2,attn_value_channels=2,
    ffn_hidden_channels=4,num_layers=1,max_num_elements=10,
    edge_channels=3,num_distance_basis=4,cutoff=3.,use_gate_act=True,
)
result = model(graph)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (3,3)
```

## Multi-Resolution SO(2) Submodules {#resolutions}

Standalone `SO2_Convolution` and `SO2_Linear` accept `SphericalLayout.from_resolutions(lmax_list,mmax_list)`. Canonical copies within the same frequency come from the angular degrees actually retained in each resolution:

$$
 \mu_m=\sum_r\mathbf1_{|m|\le M_r}\max(L_r-|m|+1,0).
$$

Canonical copy indices and `component_order` enter both radial gates and `SO2Linear`. Positive-frequency `cos`/`sin` share the same radial scalar; complex convolutions can mix both components, while real `SO2_Linear` applies the same matrix to both components. Raw resolution-first data is converted to the declared canonical storage via a layout plan, and local coefficient support domains for multiple resolutions are described in [spherical layout](../irreps/layout.md).

## Source State and Numerical Verification {#conversion}

`equitorch.convert.models.equiformer_v2` provides graph input conversion, source graph objects, full/standalone linear state conversion, and numerical verification. Full reference numerical comparison constructs targets using the source `random_detached` frame, actual distance module, fixed average node count, and initialization reduction scale.

Entry selection, object preparation, and runnable paired examples for standalone matrices, attention/FFNs, and full source models are given in [spherical model conversion](../conversion/spherical_models.md).

The source `RotationToWignerDMatrix` allocates representation matrices in Torch's default dtype, and FP64 source forward passes are evaluated under the same default precision context. Actual source matrix precision and native geometric computation precision are recorded separately per endpoint call.

Actual matrices of spherical grids are transferred from the source, and activation selection, dropout sites, and softmax arithmetic of the model and submodules are verified structurally. The conversion report covers actual learnable parameters and fixed states, numerical scopes are recorded in [verification reports](../conversion/verification.md), and composition checks are described in [attention and stochastic conversion](../conversion/stochastic.md).

## API {#api}

::: equitorch.nn.models.equiformer_v2.EquiformerV2EnergyModel
::: equitorch.nn.models.equiformer_v2.EdgeDegreeEmbedding
::: equitorch.nn.models.equiformer_v2.SO2EquivariantGraphAttention
::: equitorch.nn.models.equiformer_v2.FeedForwardNetwork
::: equitorch.nn.models.equiformer_v2.TransBlockV2
::: equitorch.nn.models.equiformer_v2.SO2_Convolution
::: equitorch.nn.models.equiformer_v2.SO2_Linear
::: equitorch.nn.models.equiformer_v2.SO3_LinearV2
::: equitorch.nn.models.equiformer_v2.RadialFunction
::: equitorch.nn.models.equiformer_v2.GaussianRadialBasisLayer
::: equitorch.nn.models.equiformer_v2.make_grid_activation
::: equitorch.nn.models.equiformer_v2.get_normalization_layer
