# MACE's Environment Messages, Many-Body Contractions, and Energy Readouts

MACE aggregates direction-conditioned messages into atomic environments, expresses many-body correlations via symmetric powers of those environments, and reads out atomic contributions layer by layer to obtain graph energies. This package connects those steps to shared tensor-product messages, conditional contractions, scalar networks, and energy derivative wrappers.

The implementation is based on `models.py`, `blocks.py`, `irreps_tools.py`, `symmetric_contraction.py`, and `gate.py` in the [MACE network components](https://github.com/ACEsuit/mace/tree/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules). The native entry points are `equitorch.nn.models.mace.MACE` and `ScaleShiftMACE`, with foundational blocks in the same subpackage.

## Representations and Cross-Layer Matching {#representations}

In standard O(3) configurations, edge directions are polar vectors, spherical harmonics use `0e+1o+2e+...`, and the spherical harmonic composition uses `cartesian_order=(2,0,1)`, producing the source e3nn coefficient basis for physical XYZ vectors. Rotation actions on hidden features must match this basis; see [Spherical Harmonics Basis Declarations](../primitives/spherical_harmonics.md#embedding). Node type attributes are `num_elements x 0e`, and initial node embeddings are even scalar channels.

Plain MACE-style `hidden_irreps` strings treat the common multiplicity across blocks as independent `C`. For example, `"32x0e+32x1o+32x2e"` parses as base `1x0e+1x1o+1x2e` and `C=32`. This string entry point requires equal multiplicity across blocks. Explicit `ChanneledIrreps` or `(base,C)` preserves given canonical copy counts and `C`, still requiring channel matching across projections and product blocks throughout the network.

Features use flat `(m,base_copy,channel)` storage between modules with shape `(N,D_base*C)`. The contraction entry temporarily reshapes via `IrrepsReshape` to `(N,D_base,C)`. Explicit channels on standalone modules are declared at construction, and the embedding width of the full network equals the actual number of copies of hidden even scalars.

The target representation of the first interaction is determined by edge spherical harmonics. Subsequent targets construct both parities per degree if the hidden irreps contain `0o`, or use natural-parity spherical harmonic labels otherwise. Each product block maps the interaction environment to that layer's hidden representation. Single-interaction configurations output only the first canonical block of the hidden irreps; multi-interaction configurations also keep only the first block on the final layer by default, while `keep_last_layer_irreps` retains the full hidden irreps on the final layer.

The module stores `force_out.func.node_feats_segments`, recording the actual representations output by each product layer. The width of concatenated node features is the sum of these segment dimensions, with segmented layouts and single-layer final features defined separately.

## Input Dictionary and Model Ownership {#inputs}

Default fields of the full model are as follows; supported logical fields can be remapped with `key_mapping`.

| Field | Shape and Meaning |
|---|---|
| `pos` | Floating-point `(N,3)` Cartesian positions |
| `node_attrs` | `(N,S)` element scalar attributes, `S=num_elements`, typically one-hot |
| `edge_index` | INT64 `(2,E)`, `source` first, `target` second |
| `batch` | `(N,)` graph indices |
| `ptr` | `(B+1,)`, explicit graph count `B` |
| `cell` | Shared or per-graph `(3,3)` / `(B,3,3)` unit cell |
| `unit_shifts` | `(E,3)` integer periodic lattice shifts |
| `head` | Optional fixed key `(B,)` output head index, defaulting to head 0 per graph |
| `conditions` | Fixed outer dictionary required for joint condition configs, with inner keys from `condition_specs` |

Positions, unit cell, shifts, and edge ordering must jointly define the same geometry. The ordering of type channels matches `atomic_energies`, `atomic_numbers`, and condition weight tables. When using type-dependent distance transforms or ZBL, the nuclear charge table must cover all elements.

The entry point creates a shallow copy, enables gradients on the shared position tensor, and removes any pre-existing cached edge vectors. The energy submodule is uniquely registered at `model.force_out.func`, through which the derivative wrapper computes forward passes. Returned results include intermediate fields, the input mapping retains its original entries, and the position tensor's gradient attribute is shared with the input.

## From Node Types to Environment Messages {#interaction}

`LinearNodeEmbeddingBlock` maps `(N,S)` type attributes to `(N,C_embed)` even scalars via `PerIrrepLinear`. `AtomicEnergiesBlock` multiplies attributes with a fixed `(H,S)` baseline table and returns `(N,H)`, selecting baselines according to each node's graph `head`.

Edge vectors are recomputed from positions and periodic lattice shifts, with lengths `(E,1)`. `SphericalHarmonicEmbedding` produces `(E,D_SH)` with one directional copy per declared degree. `RadialEmbeddingBlock` generates `(E,K_radial)`; distance bases and envelopes are described in the next section.

`RealAgnosticResidualInteractionBlock` computes

$$
 m_i=\bar d^{-1}L\sum_{e:t(e)=i}
 \operatorname{TP}_{u1u}[L_{up}h_{s(e)},Y_e;\operatorname{MLP}(R_e)c_e],
$$

$$
 sc_i=\operatorname{PerIrrepsBilinear}(h_i,a_i).
$$

Input up-projection and post-message projection use irrep-wise linear layers, path weights are generated by `VarianceScalarMLP` with `radial_MLP` specifying hidden widths, and input radial basis width and output path weight width are filled in by the composition. `TensorProductMessage` reads from `source` and sums into `target`, sharing single-channel directional attributes across all channels. Normalization divides by the fixed `avg_num_neighbors`.

The interaction outputs `node_features` as environment messages and `node_features_sc` as the independent self-connection, passing the latter to the product block to be added. Interaction blocks update and return the same dictionary, consuming `node_attrs`, `node_features`, `edge_attrs`, `edge_embedding`, `edge_index`, and optional `edge_cutoff` by default.

## Radial Bases, Distance Transforms, and Pairwise Repulsion {#radial}

`RadialEmbeddingBlock` supports Bessel, Gaussian, and Chebyshev bases. Envelopes are computed on raw lengths, while type-dependent distance transforms act first on basis inputs. When `apply_cutoff=True`, it returns `basis*cutoff` and `None`; when disabled, it returns the basis and an independent `(E,1)` cutoff, which is multiplied at the interaction weights.

Bessel uses the direct `sin/r` expression, with zero distance lying outside its defined domain. Gaussian width is `r_max/max(num_bessel-1,1)`. Chebyshev uses actual distances and a continuous basis starting at degree one, detaching distance gradients of the basis functions as in the source while keeping the envelope differentiable.

`AgnesiTransform` uses the average covalent radius `r0` of both endpoints:

$$
 T(r)=\left[1+a\frac{(r/r_0)^q}{1+(r/r_0)^{q-p}}\right]^{-1}.
$$

`SoftTransform` determines inner and outer transition scales from the sum of endpoint radii and maps the near field smoothly via `tanh`. Both select nuclear charges via `argmax` over `node_attrs`, interpreting type inputs with this discrete policy.

`ZBLBasis` multiplies the shared screened Coulomb kernel by a polynomial envelope corresponding to the sum of covalent radii, contributing half of each directed edge to the receiving atom. It returns `(N,)` atomic repulsion energies. States of parameters, fixed radii, and source constants are stored in the respective radial modules.

## Environment Symmetric Powers and Self-Connections {#products}

`EquivariantProductBasisBlock` calls `SymmetricContraction` on the explicit `(N,D_env,C)` environment:

$$
 w_i=\sum_z a_{iz}W_z,\qquad
 h_i^{next}=L\operatorname{SC}(m_i;w_i)+sc_i.
$$

Conditional weights are stored by `ContractionWeights` partitioned by degree, output label, and output copy. Normal conditional mode requires a positive integer `num_elements`, while type-agnostic mode uses a single shared table row. `use_agnostic_product=True` uses single-row shared parameters, allowing `node_attrs=None` to be passed explicitly. Normal conditional paths linearly blend according to actual scalar attributes, supporting soft attributes and their gradients.

`correlation` can be a shared maximum degree or a per-interaction list. `use_reduced_cg=True` selects the `per_irrep` reduced basis, whereas `False` selects `recursive` path parameters. Original nonzero CG paths and polynomial reachability for identical inputs are documented separately; see [Many-Body Contractions](../primitives/irreps_product.md#basis).

`mace_trainability(plan)` generates per-segment trainability flags from source degree markers and descending parameter lists. This configuration allows original zero-basis segments to act as trainable coordinates or freezes nonzero segments, and conversion also checks actual source `requires_grad`. Mathematical basis activity and source parameter freezing policies are preserved in their respective fields.

`use_sc` controls whether `sc` is added when provided. First-layer self-connection uses the residual configuration matching the first interaction class name, while subsequent product blocks enable self-connections. Final outputs restore the flat node layout.

## Joint Conditions and Graph Baselines {#conditions}

When non-empty `condition_specs` are provided, `ScalarConditionEmbedding` encodes conditions into initial node scalars and adds them to type embeddings. When `use_embedding_readout=True`, this representation also produces an additional graph baseline accumulated into `e0`. Node baseline `node_e0` retains the atomic energy table values, `atomic_energy` sums the node baseline, repulsion, and per-layer readouts, and the extra embedding term is added separately to the total graph energy as a graph baseline. Correspondence between total graph energy and the sum of per-atom energies must account for this term.

## Output Heads, Energy Contributions, and Scaling {#readouts}

`LinearReadoutBlock` maps hidden features to `(N,H)` scalars. `NonLinearReadoutBlock` sequentially applies two levels of irrep-wise linear layers with sample-second-moment-scaled activations, and applies a one-hot mask at the intermediate hidden block when multiple heads and per-node `head` indices are provided. Across the full network, the final head column is selected according to each node's graph.

By default each layer has a readout, with the final readout of multi-interaction networks being the specified `readout_cls`. When `use_last_readout_only` selects only a single final readout, energy uses that layer's features. Model energy consists of atomic baselines, optional repulsion, and readout sums:

$$
 E_b=E_b^0+E_b^{pair}+\sum_k\sum_{i:b(i)=b}e_i^{(k)}.
$$

`ScaleShiftMACE` first sums repulsion and per-layer readouts in the atomic domain, scales and shifts per `head`, and finally adds the unscaled baseline. Its `atomic_energy` casts both the node baseline and scaled interactions to FP64 before adding, while graph energy keeps the actual reduction precision.

## Return Keys and Physical Derivatives {#outputs}

| Returned Field | Shape |
|---|---|
| `total_energy` | `(B,)` |
| `atomic_energy` | `(N,)`, FP64 in `ScaleShiftMACE` |
| `contributions` | `(B,2+K_readout)` for standard models, `(B,2)` for scaled models |
| `interaction_energy` | `(B,)` scaled interaction sum in `ScaleShiftMACE` |
| `node_features` | Final layer `(N,D_last*C)` |
| `node_feats` | `(N,sum_k D_k*C_k)` segmented concatenation |
| `edge_vectors`, `edge_lengths` | `(E,3)`, `(E,1)` |
| `edge_attrs`, `edge_embedding` | `(E,D_SH)`, `(E,K_radial)` |
| `edge_cutoff` | `(E,1)` for independent envelope branch |
| `forces` | `(N,3)` |
| `virial`, `stress` | `(B,3,3)` on the strain route |

Each layer's `node_features_sc` is consumed by the product block and removed from the energy pipeline dictionary. Fixed internal keys include `atomic_energy`, `contributions`, `node_feats`, `head`, and `conditions`; remappable fields are passed via `key_mapping` to geometry, interaction, and derivative wrappers.

`ForceStressOutput` uses negative position gradients for forces, negative strain derivatives for virials, and absolute volume for stress, configured in MACE with `allow_unused=True` and `stress_limit=1e10`. Disabling `compute_stress` appends only forces to the output; see [Physical Readouts](../nn/physical_readout.md#strain) for training and evaluation graph policies.

## Construction Domains and Source Conversion {#domains}

Default interaction and embedding compositions use O(3). In the current implementation, `use_so3=True` cannot complete construction of this default set of modules; even-scalar counts for parity-free hidden irreps and mixed-group declarations each trigger construction errors. SO(3) primitives and standalone custom compositions remain usable according to their respective representation contracts.

When `num_interactions=1` and `use_last_readout_only=True`, constructed `readouts` are empty, energy contains only the baseline and optional repulsion, and the derivative wrapper additionally requires the target to have a [differentiable energy graph](../nn/physical_readout.md#strain). Only multi-interaction configs create the specified final nonlinear readout under this flag. The example in this documentation uses the default two-interaction O(3) route.

The atomic energy table must supply actual values: an array of length `S` for standard single-head models, or `(H,S)` for multi-head models. Distance, type, hidden, and product channels must satisfy the matching rules above; see the shared many-body page for the degree-4 filtering scope of the recursive basis.

The MACE conversion module provides `convert_atomic_data`, `model_input`, `reference_input`, `convert_weights`, and `verify_conversion`; standalone interaction and product blocks can be converted with their corresponding modules. Input preparation takes the same species, `heads`, and condition specs. Output conversion maps `total_energy`/`atomic_energy`/`virial` to `energy`/`node_energy`/`virials`, and the source layout of `node_feats` requires preconstructing a segmented `TransposeIrrepsLayout` from `node_feats_segments`.

Input preparation encodes head names according to the model's `heads`, selecting the last head for unknown names per source convention.

Weight mapping checks source paths and linear scales, real `U` bases, output copies, and freeze states. Verification scopes for energy, forces, stress, and parameter derivatives are declared per actual configuration; see [Conversion and Verification](../conversion/index.md) for the full workflow.

## MACE's Scalar and Higher-Order Gate Composition {#gated-block}

`GatedEquivariantBlock` preserves the original grouping of source scalars, gates, and gated blocks, with both inputs and outputs in canonical flat `(...,D)` form. Inside merged trivial blocks, gates precede actual scalar features. The first item of its scalar activation list applies to the entire scalar segment, and the first item of the gate activation list applies to all gates with second-moment scaling. Source block order is stored by `IrrepsOrderPlan`, and multiplication is executed by pure `Gate`.

Scalar output parity is inferred from each block's activation declaration. With mixed even/odd scalars, sharing the first activation can conflict with the declared output parity of some blocks; such configurations must verify both numerical behavior and declared inversion action. Gate values remain restricted to even scalars or SO(3) scalars.

## Minimal Construction and Data Matching {#example}

```python
import torch
from equitorch.nn.models.mace import MACE

model = MACE(
    r_max=4.0, num_bessel=3, num_polynomial_cutoff=6, max_ell=1,
    num_interactions=2, num_elements=2, hidden_irreps="2x0e+2x1o",
    MLP_irreps="2x0e", atomic_energies=[0., 0.], atomic_numbers=[1, 6],
    correlation=2, radial_MLP=[4], avg_num_neighbors=1.0,
)
data = {
    "pos": torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
    "node_attrs": torch.eye(2), "edge_index": torch.tensor([[0, 1], [1, 0]]),
    "batch": torch.zeros(2, dtype=torch.long), "ptr": torch.tensor([0, 2]),
    "cell": torch.eye(3).unsqueeze(0), "unit_shifts": torch.zeros(2, 3),
}
result = model(data)
assert result["total_energy"].shape == (1,)
assert result["forces"].shape == (2, 3)
```

## API {#api}

::: equitorch.nn.models.mace.MACE
::: equitorch.nn.models.mace.ScaleShiftMACE
::: equitorch.nn.models.mace.LinearNodeEmbeddingBlock
::: equitorch.nn.models.mace.LinearReadoutBlock
::: equitorch.nn.models.mace.NonLinearReadoutBlock
::: equitorch.nn.models.mace.GatedEquivariantBlock
::: equitorch.nn.models.mace.AtomicEnergiesBlock
::: equitorch.nn.models.mace.RadialEmbeddingBlock
::: equitorch.nn.models.mace.RealAgnosticResidualInteractionBlock
::: equitorch.nn.models.mace.EquivariantProductBasisBlock
::: equitorch.nn.models.mace.ScaleShiftBlock
::: equitorch.nn.models.mace.AgnesiTransform
::: equitorch.nn.models.mace.SoftTransform
::: equitorch.nn.models.mace.ZBLBasis
::: equitorch.nn.contraction.mace_trainability
