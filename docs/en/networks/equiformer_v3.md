# EquiformerV3's Radial Endpoint Merging, Spherical Products, and Physical Outputs

EquiformerV3 organizes interactions via spherical node states and edge-local attention, where radial networks govern per-degree/per-frequency modulation of endpoint features and invariant scalars control attention and spherical nonlinearities. Global feed-forward layers, pre-normalized residuals, and independent output heads connect energy, direct vector/tensor, and energy-derivative tasks.

The reference source consists of `EquiformerV3_OC`, Transformer, input/output blocks, and mathematical modules in the [EquiformerV3 codebase](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3). Shared primitives execute `SO(2)` linear maps, representation alignment, gates, spherical grids, reductions, and tensor reconstruction, while the network composition preserves the source's parameter structure, stochastic sites, and geometric configuration.

## Fields, Node Representations, and Graph Domain {#inputs}

| Field | Shape and Purpose |
|---|---|
| `pos`, `atomic_numbers` | `(N,3)`, `(N,)`, physical coordinates and atomic number lookup |
| `batch`, `ptr` | `(N,)`, `(B+1,)`, node membership and explicit graph count |
| `edge_index` | `(2,E)` for prebuilt graphs, first row `source`, second row `target` |
| `edge_vectors`, `edge_lengths` | optional paired geometry caches `(E,3)`, `(E,1)` |
| `unit_shifts`, `cell` | periodic lattice shifts `(E,3)` and unit cell `(B,3,3)` |
| `edge_cell_shift` | optional Cartesian edge shift `(E,3)` |
| `pbc` | used per actual periodic axes for on-the-fly graph construction |

Nodes have shape `(N,D,C)` with `D=(L+1)^2`, `C=num_channels`, and one `SO(3)` canonical copy per angular degree `l`. Local messages have shape `(E,DM,C_local)` with `DM=sum_l[2*min(l,M)+1]`, where frequency `m` has `L-m+1` angular-degree copies. The model writes physical outputs in place into the passed working dictionary, and `key_mapping` resolves declared field names.

On every forward pass, the full model generates `source_atomic_numbers` and `target_atomic_numbers` from `edge_index`, each of shape `(E,)`. Standalone `EquivariantGraphAttention` receives these two edge-row label tensors, and geometry, radial values, and endpoint types must align along the same edge order.

## On-the-Fly Graphs, Prebuilt Graphs, and Continuous Geometry {#geometry}

`otf_graph=True` uses the shared `radius_graph` to construct the graph from `pos`, `batch`, `ptr`, and `cell`/`pbc`, writing `edge_index`, `unit_shifts`, `edge_cell_shift`, `edge_vectors`, and `edge_lengths`. The current radius graph takes the full neighbor set, and `max_neighbors` stores construction metadata.

Prebuilt graphs first consume simultaneously provided `edge_vectors`/`edge_lengths`. When vector caches are absent, if `unit_shifts` and `cell` are present they are recomputed from current positions and unit cells; otherwise displacements and lengths are computed using `edge_cell_shift` or zero shift:

$$
 v_e=r_{target(e)}-r_{source(e)}+s_eA_{batch(source(e))}.
$$

`lattice_dtype` specifies the per-edge lattice product precision; the source policy is FP32, and `None` uses input precision. Cartesian shifts in the strain computation graph are corrected correspondingly via the fixed internal key `_displacement`. Row-domain relationships among topology, integer shifts, and continuous geometry are described in [graph processing](../data/processing.md#displacements).

## Coordinate Frames, Coefficient Bases, and Inverse Scaling {#frames}

`smooth` uses canonical displacements and a differentiable dual atlas, with global coefficients in the canonical real basis. `random_detached`/`random_masked` use negated canonical displacements, first form the source random `+Y` intermediate frame, and generate local `+Z` representation matrices via the cyclic basis transform, with global coefficients in the `cyclic` basis.

`random_detached` detaches rotation gradients, whereas `random_masked` preserves geometric derivatives after source polar-axis masking. Direct source prediction and gradient source prediction are constructed according to their respective policies, and random transverse frames are evaluated on every forward pass. Forward/inverse matrices have shapes `(E,DM,D)` and `(E,D,DM)`; when `M<L`, retained inverse columns include `sqrt((2*l+1)/(2*M+1))` scaling.

Canonical vector readout uses `ToEuc`, while `cyclic` configurations read out according to their `l=1` coefficient coordinates. The direct stress head likewise receives the corresponding `coefficient_basis`; detailed conventions are given in [edge coordinate frames](../nn/edge_frames.md).

## Radial Envelope and Axisymmetric Initialization {#embedding}

`GaussianSmearing` expands physical distances into `num_radial_basis` fixed Gaussians, and `PolynomialEnvelope` evaluates a `p=5` polynomial at `cutoff`, outputting `(E,1)`. The model computes the envelope first and then expands radial values.

The type table initializes node degree 0. `EdgeDegreeEmbedding` concatenates optional endpoint type embeddings, generates `(E,L+1,C)` zero-frequency coefficients via `RadialFunction`, multiplies by the envelope, inverse-rotates, sums by `target`, and divides by `avg_degree` to obtain the initial node increment.

`RadialFunction` uses hidden `Linear`/`ScalarLayerNorm`/`SiLU` layers followed by a final linear layer. When `use_expand=True`, degree parameterization requires `L=M` and copies per-degree gates to all `m`; frequency parameterization copies gates for the same frequency pair across `m_block` copies. `use_expand=False` returns raw last-axis weights, which attention and initial embeddings organize according to their respective plans.

## Endpoint Concatenation, Addition, and Radial Parameter Domains {#merging}

Attention reads both endpoint nodes and radial weights. When `use_add_merge=False`, endpoints are concatenated into `2*C` channels: `use_rad_l_parametrization=True` multiplies by gates per global `degree` before rotating, whereas `False` multiplies by gates per local frequency copy after alignment/truncation.

`use_add_merge=True` requires degree parameterization: the two endpoints are multiplied by their respective radial weights and added to form `C` channels before rotation:

$$
 u_e=P_MD_e[g_{e,s}\odot x_{source(e)}+g_{e,t}\odot x_{target(e)}].
$$

The additive branch multiplies the final radial linear matrix by `1/sqrt(2)` at initialization. Radial gates across configurations are executed by pure `Gate`, and `SO2Linear` then mixes angular-degree copies and channels with a biased real linear layer at `m=0` and shared complex matrices at positive frequencies.

## Local Activations and Extra Zero-Frequency Scalars {#activation}

The first `SO2Linear` returns local coefficients and extra `m=0` scalars. Extra scalars first provide `(E,H,A)` attention scoring features, and the remainder are used per activation configuration for independent scalars, gates, or grid conditioning.

| Configuration Family | Mathematical Role and Matching |
|---|---|
| `gate` | per-degree gates `(E,L,C_hidden)`, scalars activated separately |
| `s2` / `sep_s2` | spherical `SiLU`; `sep` replaces degree 0 with independent scalars |
| `s2_swiglu` / `sep_s2_swiglu` | channel-halved `SwiGLU`; `sep` combines independent degree 0 |
| `sep-merge_s2_swiglu` | independent scalars added to grid degree 0 |
| `sep_s2_square` | pointwise product of two channel halves and independent degree 0 |
| `sep-merge_gates2_swiglu` | grid product with independent-scalar conditioned gate and degree-0 merge |

Producers for `SwiGLU`/`square` double the local hidden channels and restore the declared hidden width after activation. Excluding the `H*A` scoring channels, the independent scalar width is `C_hidden` in `sep_s2`, `2*C_hidden` in `sep` `SwiGLU`/`square`, `3*C_hidden` in `gates2`, and `L*C_hidden` in `gate`. The second `SO2Linear` maps activation outputs to `H*V` value channels.

The `_mem` suffix declares the shared checkpointing policy, and `get_activation` separately configures the mathematical operation, independent scalar placement, and grid recomputation. Finite spherical quadrature scope is given in [grids](../primitives/grid.md#quadrature), and gate/product formulas in [nonlinearities](../primitives/activations.md).

## Enveloped Attention and Stochastic Sites {#attention}

Scoring features pass through the declared normalization, activation, and dropout, then contract with `alpha_dot` `(H,A)`. When `alpha_drop` is nonzero, `SiLU` with scalar dropout is used; when zero, `SmoothLeakyReLU` is used. The `RMS` source preset sets scoring normalization to FP32 `ScalarNorm` in both the Transformer and the direct force head.

`softcap` applies `tanh` clamping to logits. Letting `z` denote the clamped log-weights, `c_e` the envelope, and `d_exp` the dropout at the exponential site, the stabilized normalization and effective value weights are

$$
 \begin{aligned}
 q_{eh}&=d_{exp}[c_e\exp(z_{eh}-m_{ih})],\\
 \alpha_{eh}&=q_{eh}/\left(\sum_{e':target(e')=i}q_{e'h}+\epsilon\right),\\
 \beta_{eh}&=d_{weight}[c_e\alpha_{eh}].
 \end{aligned}
$$

When no envelope is present, `c=1`, and the stabilizing maximum detaches gradients. `attn_mask_rate` controls exponential dropout, `attn_weights_drop` controls post-normalization weight dropout, and `value_drop` acts on the configured local scalar/gate/grid branch. Local values are reshaped to `(E,DM,H,V)`, `beta` broadcasts across `DM`/`V`, and inverse rotation, `target` reduction, and per-degree projection return `(N,D,C_out)`.

## Global Feed-Forward, Degree-0 Merging, and Residuals {#ffn}

`FeedForwardNetwork` takes and outputs `(N,D,C_in/C_out)`. When `use_grid_mlp=True`, hidden coefficients are projected onto the full-`L` spherical grid and run through `SiLU`, `SwiGLU`, two-half product, or conditioned-gate product networks according to the activation configuration. Configurations containing `sep` generate independent scalars from the raw input degree 0; those containing `-merge` add them to the back-projected degree 0, while other `sep` configurations replace degree 0.

`grid_resolution_list` of the global grid MLP uses `(num_latitudes, num_longitudes)` pairs or `None`. When `use_grid_mlp=False`, `FFN` accepts `gate`, `s2`, `sep_s2`, and `sep-merge_gates2_swiglu`, applying the corresponding shared compositions between two `SO(3)` linear layers. `-merge` multiplies the second-layer degree-0 input matrix by `1/sqrt(2)` at initialization.

`TransBlockV3` uses two pre-normalized residuals for attention and FFN. Graph drop-path samples per graph, and projection dropout shares masks across representation components per `degree`. When input/output channels differ, the residual shortcut uses a per-degree linear layer.

The normalization names `equivariant_layer_norm`, `sep_layer_norm`, `merge_layer_norm`, `merge_layer_norm_attn_rms_norm`, and `merge_rms_norm` correspond to source statistical presets. Merged statistics use the declared channel-first moment order, and `merge_rms_norm` uses uncentered degree-0 statistics per its preset; see [spherical normalization](../primitives/normalization.md).

## Energy, Direct Forces, and Direct Stress {#direct-readout}

After final node normalization, degree 0 enters an independent `ScalarFeedForward`, is summed per graph, and is divided by the fixed `avg_num_nodes` to yield `total_energy` `(B,)`.

When `direct_prediction=True` and `regress_forces=True`, an independent graph attention block outputs a single channel at `l=1` and returns `forces` `(N,3)` in the selected global basis; scalar, exponential, and weight dropouts in this head are all fixed to zero. The direct force head consumes `l=1` and requires `L≥1`.

When `direct_prediction=True` and `regress_stress=True`, the model uses a `gate` FFN stress head. `FeedForwardNetworkStressHead` and the standalone-usable `EquivariantGraphAttentionStressHead` require `L≥2` and a single output channel, first mean-reducing `l≤2` coefficients per graph and then reconstructing `stress` `(B,9)` from `l=0`/`l=2`. `SymmetricTensorReadout` uses the declared `native`/`cyclic` fixed matrices.

## Energy-Derivative Model and Geometric Computation Graph {#gradient-readout}

`EquiformerV3GradientModel` registers the energy network at `force_out.func`, selects the energy branch at construction time, and generates position forces via `ForceStressOutput`. `regress_stress` controls the strain, stress, and virial branches.

The entry creates a shallow working copy, enables gradients on `pos`, and removes `edge_vectors`, so the energy network recomputes from current geometry. Derivatives target the actual `total_energy`, including its fixed `avg_num_nodes` scaling:

$$
 F=-\frac{\partial\sum_bE_b}{\partial r},\qquad
 \mathcal V_b=-\frac{\partial E_b}{\partial\epsilon_b},\qquad
 \sigma_b=-\mathcal V_b/|\det A_b|.
$$

Forces have shape `(N,3)`, stress/virial have shape `(B,3,3)`, and the batched strain path requires `ptr`. Stress is divided by cell volume when a unit cell is present, and is an empty tensor when absent. `requires_grad` takes effect along the input position reference, existing non-leaf geometric connections are preserved on the actual graph, and graph lifetime is determined by the training/evaluation policy of the shared physics wrapper.

```python
import torch
from equitorch.convert.base.graphs import atomic_geometries
from equitorch.processing import ase_neighborlist
from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel,EquiformerV3GradientModel

graph = atomic_geometries({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,8]),
},r_max=3.,neighborlist=ase_neighborlist)
config = dict(
    lmax=2,mmax=1,num_channels=3,attn_hidden_channels=4,num_heads=1,
    attn_alpha_channels=2,attn_value_channels=2,ffn_hidden_channels=4,
    num_layers=1,max_num_elements=10,num_radial_basis=4,edge_channels=3,
    cutoff=3.,otf_graph=False,attn_activation="gate",ffn_activation="gate",
    use_grid_mlp=False,regress_stress=True,
)
direct = EquiformerV3EnergyModel(**config)(dict(graph))
assert direct["forces"].shape == (3,3)
assert direct["stress"].shape == (1,9)
gradient = EquiformerV3GradientModel(**config)(dict(graph))
assert gradient["forces"].shape == (3,3)
assert gradient["stress"].shape == (1,3,3)
```

## Recomputation, Source State, and Verification {#conversion}

`gradient_checkpointing_block_list` holds integer `0`/`1` per block; enabled full blocks run via the shared `checkpoint_call` and configure that block with the effective mathematical activation name. `_mem` on standalone `FFN` controls its grid MLP recomputation, with RNG states and current continuous geometry replayed per each execution contract.

Full conversion in `equitorch.convert.models.equiformer_v3` reads the source `direct_prediction`, regression outputs, actual frame, lattice precision, average node count, and initial reduction scale. Source direct configurations map to `random_detached`, source gradient configurations map to `random_masked`, and lattice products follow the source FP32 definition.

Conversion workflows for standalone modules and full models, as well as how source pure-energy callbacks connect position and parameter derivatives, are detailed in [spherical model conversion](../conversion/spherical_models.md).

Activation branches, envelope/softmax/dropout sites, and actual grid matrices are checked individually during conversion. Invalid calls to source-specific memory-grid implementations are identified by the conversion entry point according to the actually active branch, and the verification report records specific source functions and differentiable observations. Numerical and parameter/mixed/higher-order scopes are given in [conversion verification](../conversion/verification.md).

## API {#api}

::: equitorch.nn.models.equiformer_v3.EquiformerV3EnergyModel
::: equitorch.nn.models.equiformer_v3.EquiformerV3GradientModel
::: equitorch.nn.models.equiformer_v3.EdgeDegreeEmbedding
::: equitorch.nn.models.equiformer_v3.EquivariantGraphAttention
::: equitorch.nn.models.equiformer_v3.FeedForwardNetwork
::: equitorch.nn.models.equiformer_v3.TransBlockV3
::: equitorch.nn.models.equiformer_v3.SO2Linear
::: equitorch.nn.models.equiformer_v3.SO2MLinear
::: equitorch.nn.models.equiformer_v3.SO3_Linear
::: equitorch.nn.models.equiformer_v3.RadialFunction
::: equitorch.nn.models.equiformer_v3.PolynomialEnvelope
::: equitorch.nn.models.equiformer_v3.get_normalization_layer
::: equitorch.nn.models.equiformer_v3.get_activation
::: equitorch.nn.models.equiformer_v3.has_scalars
::: equitorch.nn.models.equiformer_v3.check_activation_name
::: equitorch.nn.models.equiformer_v3.activation.add_dropout
::: equitorch.nn.models.equiformer_v3.activation.prepare_activation_forward_param
::: equitorch.nn.models.equiformer_v3.FeedForwardNetworkStressHead
::: equitorch.nn.models.equiformer_v3.EquivariantGraphAttentionStressHead
