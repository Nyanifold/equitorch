# Allegro's Edge Tensor Track, Center Environment, and Scalar Readout

Allegro maintains both equivariant tensor states and invariant scalar states for each directed center–neighbor edge. The center-conditioned aggregated environment repeatedly couples with the edge tensor, and the even scalars produced at each layer enter the edge energy readout together. Center reduction of messages, tensor products, and scalar networks reuse shared aggregation, `TensorProduct`, and scalar MLPs, respectively.

The reference source is the [Allegro model factory](https://github.com/mir-group/allegro/blob/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/model/allegro_models.py) and [Allegro network modules](https://github.com/mir-group/allegro/tree/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/nn). Graph geometry, normalization, the model working dictionary, and physical derivative composition use shared NequIP facilities. `AllegroModel` declares the natural-parity spherical harmonics and hidden representation sets, while `FullAllegroModel` wires the actual stages and returns a `GraphModel`.

## Graph Direction, Species, and Multiple Feature Chains {#inputs}

| Input or Intermediate Field | Shape and Role |
|---|---|
| `pos`, `atom_types` | `(N,3)`, `(N,)`, atomic positions and model-global species indices |
| `edge_index` | `(2,E)`, row 0 is the receiving center, row 1 is the sending neighbor |
| `cell`, `unit_shifts` | shared or per-graph unit cell and `(E,3)` periodic lattice shifts |
| `batch`, `ptr` | `(N,)`, `(B+1,)`, batch membership and explicit graph boundaries |
| `edge_vectors`, `edge_lengths` | `(E,3)`, `(E,1)`, obtained from current geometry or cached by the selected entry point |
| `norm_length` | `(E,1)`, distance normalized by the global or per-edge-type cutoff |
| `edge_embedding` | `(E,S_in)`, two-body invariants |
| `edge_attrs` | `(E,D_sh)`, one canonical copy per spherical harmonic block |
| `edge_features` | `(E,D_k,C)` initially / within layers, `(E,S*(K+1))` at the end |

`K=num_layers`, `C=num_tensor_features`, `S=num_scalar_features`, and `D_k` is the dimension of the canonical representations actually retained at layer `k`. Spherical harmonics and tensors share the representation dimension, while the scalar width is independent. Canonical copies per angular degree/parity and independent `C` are declared at construction time; scalar inputs use flat even scalars or an `SO(3)` scalar representation with `C=1`.

The displacement is `r_neighbor - r_center` plus periodic lattice shifts, and both the environment and atomic edge energies are reduced onto `edge_index[0]`. Species tables, graph direction, and periodic fields are determined by [input preparation](../conversion/input_fields.md), and explicit source directions are documented in [edge conventions](../nn/edge_frames.md).

## Two-Body Radial and Chemical Scalars {#scalar-embedding}

`TwoBodyBesselScalarEmbed` feeds `norm_length=x` into a sinc radial encoding and polynomial envelope, and `ProductTypeEmbedding` concatenates the center/neighbor type tables:

$$
 R_n(x)=b_n\frac{\sin(\pi b_nx)}{\pi b_nx}c(x),\qquad
 s_e=[E_c(Z_c)\oplus E_n(Z_n)]\odot WR(x).
$$

$b_n$ is initialized to `1..num_bessels` and can be a parameter or a fixed buffer. The module's `r_max` matches the physical cutoff, and the envelope is evaluated at `cutoff(x*r_max)`. Each endpoint embedding in `ProductTypeEmbedding` occupies half of the output, so `initial_embedding_dim` is even, and the output width of the full network's default Bessel chemical embedding follows this constraint as well.

`ProductTypeEmbedding` preferentially consumes a provided `edge_type` `(2,E)`, and when absent extracts it from `atom_types`/`edge_index`, writing to the declared scalar field and filling `edge_type` as needed. `irreps_in` provides the invariant radial input width at construction time.

`TwoBodySplineScalarEmbed` uses the directed type class index `c=type_center*T+type_neighbor` and calls `PerClassSpline`. Each class holds `(C_out,num_splines)` weights, and compactly supported cosine windows are evaluated according to the declared `lower`/`upper`/`frequency`:

$$
 y_{ec}=\sum_s W_{class(e),c,s}\psi_s(x_e).
$$

Standalone `PerClassSpline` consumes `(E,1)` distances and `(E,)` class indices, returning `(E,C_out)`. Source window definitions and fixed numerical states are described in [radial functions](../primitives/radials.md).

## Spherical Harmonic Basis and Initial Tensors {#tensor-embedding}

`TwoBodySphericalHarmonicTensorEmbed` forms `tensor_basis` from component-normalized unit-direction spherical harmonics, and produces weights for `MakeWeightedChannels` via an unactivated scalar projection:

$$
 X_{edc}=Y_d(\widehat v_e)w_{e,copy(d),c}.
$$

The module uses `cartesian_order=(2,0,1)` and the declared input parity. The tensor basis has shape `(E,D_sh)` and the output tensor has shape `(E,D_sh,C)`, matching the geometric and scalar input chains on the same edge rows. When `weight_individual_irreps=True`, weights are flattened as `(E,C*num_copies)` in `(channel,canonical_copy)` order; when `False`, they have shape `(E,C)` and all canonical copies share the channel weights.

`MakeWeightedChannels` scales coefficients via expanded views and a pure `Gate`. The independent-copy branch uses `alpha` in the construction-time tensor dtype, while the shared branch applies a Python `alpha` to the basis values.

The output dtype policies of `TwoBodySphericalHarmonicTensorEmbed` and `TwoBodySplineScalarEmbed` read the default precision at construction time, and after `.to(...)` on parameters this declaration continues to take effect according to its own policy. Construct modules at the target output precision and specify the source layout explicitly for comparison.

## Center Environment and Per-Channel Tensor Product {#tensor-track}

`Allegro_Module` first projects the two-body scalars to the initial `S` scalars and environment weights. Each layer modulates the fixed tensor basis with the current weights, aggregates by center, and multiplies by the inverse square root of the fixed average number of neighbors:

$$
 A_{idc}^{(k)}=\bar N_i^{-1/2}\sum_{e:center(e)=i}
       Y_d(\widehat v_e)w_{e,copy(d),c}^{(k)},\qquad
 X_e^{(k+1)}=\operatorname{Contracter}(X_e^{(k)},A_{center(e)}^{(k)}).
$$

The environment has shape `(N,D_sh,C)`, is temporarily flattened when written to `node_features_allegro_env` `(N,D_sh*C)`, and restores the original axes after neighbor normalization. Normalization reads or generates `feature_norm_factor` `(N,1)`; when the caller supplies a cache, its values, dtype, and device must match the current graph and statistics. `avg_num_neighbors` is a required positive statistic and can be a global scalar or a complete per-type dictionary aligned with `type_names`.

The two base inputs of `Contracter` may have different `irreps`, while the independent channels `C` are fully aligned, using a weighted `uuu` `TensorProduct` with explicit `copy_paths`. The second input is gathered from nodes by `idxs`, and the output has shape `(E,D_out,C)`. `instructions` specifies source canonical block triples; each constructed block has multiplicity 1, and repeated labels become independent canonical copies via `IrrepsOrderPlan`.

When `path_channel_coupling=True`, `(C,P)` parameters are stored per channel/path; when `False`, `(P,)` parameters are stored and shared across all channels. Duplicate instructions retain independent parameters and feed into the same mathematical path at execution time. `component` normalization uses shared CG coefficients, while `None` further scales by the output dimension to form unit Wigner-3j symbols. The original block order, canonical copies, and parameter ordering are linked by the same plan.

## Scalar Accumulation and Effective Representation Paths {#latent}

Each layer extracts only the `C` invariants from the first `0e` block of the tensor output, concatenates them with all existing scalars, and passes them through that layer's latent MLP to produce `S` new scalars and the required next-layer environment weights:

$$
 (s^{(k+1)},w^{(k+1)})=
 \operatorname{Latent}_k([s^{(0)},\ldots,s^{(k)},X^{(k+1)}_{0e}]).
$$

The input width of the `k`-th latent MLP is `S*(k+1)+C`, and the final layer outputs only `S`. The returned scalar chain is concatenated to `(E,S*(K+1))` and written to `scalar_out_field`, which defaults to `edge_features` in the full network.

`tensor_track_allowed_irreps` for non-final layers is filtered first by forward reachability and then pruned backward by dependency on the final layer's even scalars. The effective representations in `tps` give the per-layer `D_k`, with the final layer containing only `0e`. The first-layer environment projection uses the default construction of the passed latent factory, while each iterative latent uses `latent_kwargs`.

`AllegroModel(parity=True)` allows intermediate blocks of both parities up to the maximum angular degree `l`, whereas `False` restricts intermediate representations to natural spherical harmonic parity. Both options take natural-parity `O(3)` spherical harmonics as input. Intermediate tensors may contain odd scalar paths, while scalar latents consume `0e` quantities.

## Edge Energy, Atomic Affine, and Geometric Derivatives {#readout}

An unbiased scalar readout maps the accumulated features to `edge_energy` `(E,1)`. `EdgewiseReduce` sums over centers, scales by the same average neighbor statistic, and divides by `sqrt(2)`:

$$
 e_i=\frac{1}{\sqrt{2\bar N_i}}\sum_{e:center(e)=i}e_e,\qquad
 E_b=\sum_{i\in b}[a_{Z_i}e_i+b_{Z_i}+e_i^{pair}].
$$

`AtomwiseAffine` multiplies by per-type `scale` and adds `shift`, registering trainability separately for each. An optional constructed `pair_potential` adds atomic contributions after the type affine transform, and the final sum is taken per graph. `EdgewiseReduce` can also independently select `mean`, or `min`/`max` for explicitly invariant scalars; `min`/`max` over empty neighborhoods return positive/negative infinity accordingly.

`FullAllegroModel` returns `GraphModel(ForceStressOutput(energy_model))`, with the energy network registered at `model.func`. `GraphModel` builds a working dictionary according to an allowlist, and submodules write fields in place into the working dictionary. Outputs include `atomic_energy` `(N,1)`, `total_energy` `(B,1)`, and the selected physical derivatives.

The position-force branch computes `forces` `(N,3)` with respect to `pos`; the strain branch returns `virial` `(B,3,3)`, with `stress` of shape `(B,3,3)` when `cell` is present or an empty tensor when `cell` is absent. Raw positions must have gradients enabled, and the batched strain path requires `ptr`. Precomputed `edge_vectors` selects the edge-derivative entry point, whereas energy or position-force calls clear geometric caches via `model_input` so that current positions participate in evaluation. Details on graph lifetime, field restoration, and stress definitions are given in [physical readout](../nn/physical_readout.md#strain).

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.convert.models.allegro import convert_atomic_data,model_input
from equitorch.nn.models.allegro import AllegroModel

data = convert_atomic_data({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]]),
    "atomic_numbers":torch.tensor([1,6,1]),
},r_max=3.,species=SpeciesTable((1,6)))
model = AllegroModel(
    l_max=1,r_max=3.,type_names=["H","C"],num_layers=2,
    num_scalar_features=4,num_tensor_features=2,avg_num_neighbors=2.,
    scalar_embed_mlp_hidden_layers_width=4,allegro_mlp_hidden_layers_width=4,
    readout_mlp_hidden_layers_width=4,
)
graph = model_input(data)
graph["pos"].requires_grad_(True)
result = model(graph)
assert result["total_energy"].shape == (1,1)
assert result["forces"].shape == (3,3)
```

## Source Parameters and Input/Output Connections {#conversion}

`equitorch.convert.models.allegro` provides `convert_atomic_data`, `model_input`, `reference_input`, `convert_weights`, `convert_output`, and `verify_conversion`. Full conversion registers scalar networks, type affines, spherical harmonics, environment weights, and `Contracter` paths item by item, and `ContracterConversionPlan` connects source block order, canonical copies, and parameter columns.

Source strided tensors have shape `(E,C,D)`, whereas native tensors have shape `(E,D,C)`; input/output storage is compared through explicit layout transforms. Source `edge_cell_shift` uses lattice coordinates, whereas the native canonical field with the same name is a Cartesian shift, and the corresponding input adapter preserves the actual geometry. Scope and higher-order comparisons in source coordinate parameters are described in [conversion verification](../conversion/verification.md).

## API {#api}

::: equitorch.nn.models.allegro.AllegroModel
::: equitorch.nn.models.allegro.FullAllegroModel
::: equitorch.nn.models.allegro.TwoBodyBesselScalarEmbed
::: equitorch.nn.models.allegro.TwoBodySplineScalarEmbed
::: equitorch.nn.models.allegro.ProductTypeEmbedding
::: equitorch.nn.models.allegro.PerClassSpline
::: equitorch.nn.models.allegro.TwoBodySphericalHarmonicTensorEmbed
::: equitorch.nn.models.allegro.MakeWeightedChannels
::: equitorch.nn.models.allegro.Contracter
::: equitorch.nn.models.allegro.Allegro_Module
::: equitorch.nn.models.allegro.EdgewiseReduce
