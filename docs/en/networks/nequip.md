# NequIP's Graph Pipeline and Directional Messages

NequIP builds graph features from atom-type scalars and edge spherical harmonics, then reads out atomic energies after layer-wise direction-conditioned convolutions. Shared compositions handle field routing, scalar networks, weighted `u1u` messages, nonlinearities, type-wise scaling, and energy derivatives.

This implementation corresponds to the graph models, embeddings, interactions, and readouts in the [NequIP model factory](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/model/nequip_models.py) and [NequIP graph network components](https://github.com/mir-group/nequip/tree/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn). The full builder corresponds to `FullNequIPGNNModel`, and the convenience builder corresponds to `NequIPGNNModel`, both model factories provided by that reference package.

## Constructors and Actual Representation Chains {#construction}

`build_simple_nequip_model` generates per-layer declarations from the number of layers, maximum degree, parity option, and width, then calls `build_nequip_model`. An integer `num_features` denotes shared `C` with one canonical copy per block. A per-degree width list is represented with `C=1` and the actual number of copies per degree.

With `parity=True`, candidate hidden representations include both parities at every degree, while `False` uses natural parity $(-1)^l$. Edge spherical harmonics also use natural parity. The first and subsequent layers filter hidden labels by CG reachability from actual inputs and edge attributes, with actual outputs declared by each `ConvNetLayer.irreps_out`. The final layer and energy readout require matching even-scalar inputs.

The full builder takes per-layer `ChanneledIrreps`, allowing canonical multiplicity and independent `C` to be declared separately; radial width/depth lists must match the number of layers. Initial node scalar `C` is the total width of type embeddings and additional categorical embeddings, and different layers can output different `C`.

Graph fields use canonical flat `(N,D_base*C)`, which messages internally expand to `(E,D_base,C)` according to fixed declarations. For example, one can sequentially request `(0e+1o,C=16)`, `(2x0e+1o,C=8)`, and `(0e,C=4)`, connecting each layer via its actual reachable outputs.

## `GraphModel`, Filtering, and Module Ownership {#graph-model}

The constructed registration hierarchy is `GraphModel.model → ForceStressOutput.func → SequentialGraphNetwork`. The latter registers `type_embed`, `spharm`, `edge_norm`, `bessel_encode`, `factor`, each `layer{i}_convnet` (e.g., `layer0_convnet`), and energy readout modules by name. Conversion maps through these actual modules and parameter metadata.

`GraphModel` selects keys present in the input via `model_input_fields`, constructs a new dictionary, calls the inner model, and returns its result. The whitelist can be a sequence of keys or a dictionary whose values do not participate in runtime validation. `None` prefers keys from inner `model.irreps_in`, falling back to the default graph field set if empty. Missing fields are handled by consuming modules.

The default field set includes geometry caches as well as condition and hidden fields. Filtering preserves tensor references, while concrete tensor states and subsequent writes are declared by inner modules. `SequentialGraphNetwork` passes the working dictionary in registration order, with each default graph module updating and returning it.

## Input Geometry, Types, and Conditions {#inputs}

The standard position-derivative entry point uses the following data.

| Field | Shape and Meaning |
|---|---|
| `pos` | Floating-point `(N,3)`; position-derivative mode requires `requires_grad=True` prior to forward |
| `atom_types` | `N` model type indices, typically `(N,)` |
| `edge_index` | `(2,E)`, row 0 receiving center, row 1 sending neighbor |
| `batch`, `ptr` | `(N,)` graph indices and `(B+1,)` explicit graph boundaries |
| `cell`, `unit_shifts` | Unit cell and integer periodic lattice shifts per edge |
| `conditions` | Optional fixed outer dictionary; graph categories stored under prepared names with `(B,)` indices |

Type ordering is determined by `type_names`, which must be alphanumeric characters in the full builder. `avg_num_neighbors` must explicitly provide a scalar or a complete per-type table, and configured average neighbor counts must make normalization valid.

Edge vectors are computed from the given indices:

$$
 \mathbf v_e=\mathbf r_{edge[1,e]}-\mathbf r_{edge[0,e]}+\mathrm{shift}_e.
$$

Messages are sent from row 1 to row 0, with vectors pointing toward the neighbor. Source/target semantics here must be wired to general `[source,target]` ordering per module conventions; see [Edge Directions](../nn/edge_frames.md) for existing network directions.

`with_edge_vectors_` prefers reading existing vectors and generates them from positions and periodic fields only when missing. When lengths are needed, `(E,1)` lengths are updated only if vectors were recomputed or lengths are missing. Numerical values and graph dependencies of cached tensors are maintained by the preparer.

`equitorch.convert.models.nequip.model_input` strips geometric caches from prepared data so the position-derivative wrapper executes on current geometry. If `edge_vectors` is passed directly, `ForceStressOutput` selects the positive edge-gradient output branch; see [Physical Readouts](../nn/physical_readout.md#strain) for the exact interface.

## Types, Spherical Harmonics, and Radial Pipeline {#embedding}

`NodeTypeEmbed` looks up model types and writes `node_attrs`, and by default also writes `node_features`. Both fields initially share the embedding tensor, while subsequent node-feature updates preserve initial attributes. Additional graph categories each have their own table, gathered along `batch` and concatenated; `condition_specs` exposes category preparation rules corresponding to original `min`/`max`.

`SphericalHarmonicEdgeAttrs` uses the shared `SphericalHarmonicEmbedding`, supporting sparse degrees and repeated canonical copies. `cartesian_order=(2,0,1)` yields the reference e3nn coefficient basis for physical XYZ, outputting canonical `(m,copy)`. Construction-time `_output_dtype` is a fixed output policy preserved across module dtype transfers, so inputs and subsequent operators must match it.

`EdgeLengthNormalizer` produces `(E,1)` `norm_length`. Global mode computes $x=r/r_{max}$, while per-type mode reads cutoffs from endpoint types. Existing `edge_type` is consumed first per cache rules, and when missing is validated and generated as `(2,E)` type pairs by shared `edge_type_pairs`.

`BesselEdgeLengthEncoding` computes with initial frequency indices $b_n=n$:

$$
 R_n(x)=b_n\operatorname{sinc}(\pi xb_n)\,c(x),\qquad
 \operatorname{sinc}(u)=\sin(u)/u.
$$

Frequencies can be trainable or stored as buffers. `cutoff` takes inputs restored to physical scale `x*cutoff.r_max`, writes `edge_cutoff`, and multiplies into `edge_embedding`. `ApplyFactor` further multiplies radial features by fixed $2\pi/r_{max}^2$. See [Radial Primitives](../primitives/radials.md) for lower-order functions and continuation at the origin.

## Convolutions, Self-Connections, and Outer Residuals {#convolution}

`InteractionBlock` builds linear layers and messages from input/output `ChanneledIrreps`. Normalization factors $n_z=1/\sqrt{\overline N_z}$ act on nodes before weighted messages:

$$
 u_i=L_2\sum_{e:edge[0,e]=i}\operatorname{TP}_{u1u}
 [n_{z_{edge[1,e]}}L_1h_{edge[1,e]},Y_e;\operatorname{MLP}(R_e)]
 +\delta_{sc}\operatorname{sc}(h_i,a_i).
$$

`TensorProductMessage` keeps single-channel spherical harmonics, while the radial `ScalarMLPFunction` outputs weights in actual path-and-channel order. `PerIrrepsBilinear` generates self-connections from initial node scalar attributes. By default, the full builder disables this self-connection on the first layer, and subsequent layers are controlled by `convnet_sc`.

`AvgNumNeighborsNorm` uses global or per-type fixed coefficients and writes `feature_norm_factor`. When an existing cache's leading row count matches the current node count, it is reused directly; cached types and contents must still match the current model and input.

`ConvNetLayer` applies nonlinearity after convolution and adds back the original node values if `resnet` is active:

$$
 h^{next}=\mathcal A(u)+\delta_{resnet}h.
$$

`resnet` is enabled only when input and actual nonlinear output representations match, and the full builder disables this branch on the first layer. This switch and the internal `sc` inside convolution control two separate computation sites.

## Scalar Gates and Norm Nonlinearities {#nonlinearity}

The gate branch first generates independent even-scalar gates for higher-order outputs, so convolution outputs include scalars, gates, and gated features. Scalar and gate activations are evaluated according to declared parities and sample-second-moment coefficients, and gates are expanded via the shared `Gate`. O(3) gates are `0e`, which can also scale odd scalar features.

The `norm` branch computes per copy:

$$
 n=\sqrt{\max(\sum_mx_m^2,\epsilon^2)},\qquad
 y_m=x_m\phi(n)/n.
$$

Full layer configs use `epsilon=1e-8` and unbiased norm activations, differentiating according to the actual clamp branch. The nonlinear output representation and consumption of input gate slots are fixed at construction, while standalone input/output tensors remain flat node fields.

## Atomic Energies, Type Scaling, and Reduction {#readout}

`ScalarMLP` produces `atomic_energy` `(N,1)` from final even-scalar node features. `AtomwiseAffine` applies per-type `scale` and `shift`, defaulting to FP64 computation. Optional `pair_potential` runs after this affine transform, followed by `AtomwiseReduce` writing `total_energy` `(B,1)`.

Standalone `AtomwiseReduce` supports `sum`, `mean`, and `normalized_sum`. Batch mode preserves empty graphs via the length of `ptr`, and `normalized_sum` uses the inverse square root of fixed `avg_num_atoms`. Without `batch`, it executes as a single graph with leading axis length 1.

`ZBL` uses the nuclear charge table corresponding to model types, screened Coulomb scalars, and a normalized polynomial envelope. Each directed edge accumulates half the pair potential at endpoint 0, and any multiple atomic energy channels receive the same scalar. `units` supports `metal`/`real`, distances are in Å, and the envelope exponent can be any real number at least two. `AddRadialCutoffToData` passes through existing `edge_cutoff` directly, and its `weight` method provides the same scalar formula.

## Return Fields and Derivative Graphs {#outputs}

| Field | Typical Shape |
|---|---|
| `node_attrs` | `(N,C_embed_total)` |
| `node_features` | Final scalars `(N,D_last*C_last)` |
| `edge_vectors`, `edge_lengths` | `(E,3)`, `(E,1)` |
| `edge_attrs`, `edge_embedding` | `(E,D_SH)`, `(E,num_bessels)` |
| `edge_cutoff`, `norm_length` | `(E,1)` |
| `feature_norm_factor` | `(N,1)` |
| `atomic_energy`, `total_energy` | `(N,1)`, `(B,1)`, FP64 after default scaling |
| `forces` | `(N,3)` on the position-derivative route |
| `virial`, `stress` | `virial` is `(B,3,3)`; `stress` has the same shape when `cell` is present, or is empty when `cell` is absent |

When `do_derivatives=False`, the energy pipeline result is returned. The default physical wrapper uses strict geometric connectivity and symmetric strain, requiring position inputs to have gradients enabled beforehand. `cell` is optional; when provided, its volume must be finite and nonzero. Batched stress and graph-reduction paths require `ptr`; see [Physical Readouts](../nn/physical_readout.md) for unit-cell and volume rules.

```python
import torch
from equitorch.nn.models.nequip import build_simple_nequip_model

model = build_simple_nequip_model(
    num_layers=2, l_max=1, parity=False, num_features=2,
    type_names=["H", "C"], type_embed_num_features=2,
    radial_mlp_width=4, num_bessels=3, r_max=4., avg_num_neighbors=1.,
)
data = {
    "pos": torch.tensor([[0., 0., 0.], [1., 0., 0.]], requires_grad=True),
    "atom_types": torch.tensor([0, 1]), "edge_index": torch.tensor([[0, 1], [1, 0]]),
    "batch": torch.zeros(2, dtype=torch.long), "ptr": torch.tensor([0, 2]),
    "cell": torch.eye(3).unsqueeze(0), "unit_shifts": torch.zeros(2, 3),
}
output = model(data)
assert output["total_energy"].shape == (1, 1)
assert output["forces"].shape == (2, 3)
```

## Source Conversion and Verification Scope {#conversion}

Data preparation fixes type ordering via `SpeciesTable` and encodes additional conditions via `condition_specs`. `reference_input` generates reference `num_atoms` from `ptr` and writes `unit_shifts` into reference lattice `edge_cell_shift`. In canonical data, `edge_cell_shift` is a Cartesian offset; the format of same-named fields is explicitly interpreted by each entry point.

`convert_weights` checks active `resnet`/`sc`, paths and output copies, linear and radial scales, fixed constants, and parameterization states. The verification scope of `verify_conversion` is reported via `VerificationReport`, with parameter gradients and higher-order targets evaluated in actual source coordinates. See [Conversion and Verification](../conversion/index.md) for exact methods.

Outer `key_mapping` acts on keys directly accessed by that module. Sub-convolution mappings in `ConvNetLayer` are configured separately via `convolution_kwargs`, while `InteractionBlock`'s `avg_num_neighbors_norm` keeps its own default keys. These compositions must keep field names matched across layers.

## API {#api}

::: equitorch.nn.models.nequip.build_nequip_model
::: equitorch.nn.models.nequip.build_simple_nequip_model
::: equitorch.nn.graph_model.GraphModel
::: equitorch.nn.graph_model.SequentialGraphNetwork
::: equitorch.nn.models.nequip.NodeTypeEmbed
::: equitorch.nn.models.nequip.EdgeLengthNormalizer
::: equitorch.nn.models.nequip.BesselEdgeLengthEncoding
::: equitorch.nn.models.nequip.SphericalHarmonicEdgeAttrs
::: equitorch.nn.models.nequip.ApplyFactor
::: equitorch.nn.models.nequip.InteractionBlock
::: equitorch.nn.models.nequip.ConvNetLayer
::: equitorch.nn.models.nequip.AvgNumNeighborsNorm
::: equitorch.nn.models.nequip.ScalarMLP
::: equitorch.nn.models.nequip.AtomwiseReduce
::: equitorch.nn.models.nequip.ZBL
::: equitorch.nn.models.nequip.AddRadialCutoffToData

::: equitorch.nn.models.nequip.embedding.with_edge_vectors_
::: equitorch.nn.models.nequip.interaction_block.tp_path_exists
