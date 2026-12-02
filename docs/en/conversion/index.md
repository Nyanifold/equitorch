# Conversion Inputs, Parameter Coordinates, and State Commitment

Cross-framework conversion simultaneously involves graph data, representation coordinates, learned parameters, and fixed numerical states. Input preparation determines species, edge directions, and conditions; mathematical mappings determine the canonical copies and channels where each parameter resides; state sessions organize these mappings into inspectable commits; and numerical verification checks the actual networks and their derivatives.

## Mathematical Contract and Source Objects {#contract}

Let $T$ denote input preparation, $U$ the output coordinate mapping, and $C$ the parameter mapping. The target equivalence relation is

$$
 f_{eqt}(T(x);C(\theta))=U[f_{reference}(x;\theta)].
$$

Conversion entry points inspect the representations, path instructions, normalizations, training flags, and parameter ownership of the actual source module. Full frameworks use `convert_weights(reference,target)`, and `from_reference` constructs the target according to each framework's actual configuration. Standalone modules connect to the same session via [Coordinate Mappings for Linear Layers, Tensor Products, and Fixed Bases](tensor_maps.md) and [Coupling Bases and Weight Coordinate Conversion for Symmetric Polynomials](contractions.md).

Parameter gradients are compared in source coordinates. Writing the real parameters or the real/imaginary parts of complex parameters as real coordinates `theta`, the chain rule gives

$$
 \nabla_\theta\mathcal L
 =J_C(\theta)^{\mathsf T}\nabla_{C(\theta)}\mathcal L.
$$

The report stores executable `apply` functions; parameter verification re-evaluates $C$ with the current source tensors and injects them into the target model via `functional_call`. This path preserves the true derivatives of transpositions, scalings, merges, and basis transforms.

## Connecting Data Preparation and Model Configuration {#inputs}

Species use an explicit model-level `SpeciesTable` or atomic number table, while graph domains and integer lattice shifts are defined per model entry point. Canonical `edge_cell_shift` represents Cartesian displacements, and `unit_shifts` represents lattice coordinates. The semantics of source fields sharing the same names are interpreted by that source's input converter.

Input conversion builds a new field mapping or prepares a graph while preserving AD connections for continuous positions, unit cells, and conditions according to each function's contract. Geometric caches depending on current positions are handled by the policy of that input entry point. Framework fields, spherical harmonic output ordering, and physical nuclear constants are documented in [Input Graphs, Spherical Harmonic Fields, and Source Conventions for Physical Constants](input_fields.md), and geometric operations in [Graph Processing](../data/processing.md).

| Source Family | Basis for Connecting Inputs and Outputs | Conversion Modules |
|---|---|---|
| NequIP, Allegro | Model type rows, continuous graph segments, source lattice fields, and geometry caches | `equitorch.convert.models.nequip`, `equitorch.convert.models.allegro` |
| MACE | `SpeciesTable`, explicit head names, and node/graph energy readouts | `equitorch.convert.models.mace` |
| EquiformerV2/V3, UMA, eSEN | Atomic numbers, precomputed periodic graphs, and source output structures | `equitorch.convert.models.equiformer_v2/v3`, `fairchem`, `esen` |
| GGNN | Prepared actual `edge_vec`, species rows, and edge derivative domains | `equitorch.convert.models.ggnn`, `ggnn_v2` |
| SeZM/DPA4 | `sparse`/`neighbors` input domains, fitting modes, and denoising conditions | `equitorch.convert.models.dpa4`, `dpa4_inputs`, `dpa4_model` |
| QHNet, QHFlow2 | Molecular messages, matrix pairs, orbital axes, and condition matrices | `equitorch.convert.models.qhnet`, `qhflow2` |

Names and fields of these modules are used according to the actual APIs; model construction metadata, input format preparation, and state mapping jointly determine the conversion target.

## Parameters and Constants in a Session {#state}

`ConversionSession(reference,target)` records the `state_dict` and `StateEntry` metadata on both sides. `state_dict` tensors retain their original storage references, and the session is used for one-shot planning and commitment with fixed structures and parameter roles.

| `StateEntry` Field | Meaning |
|---|---|
| `shape`, `dtype`, `device` | Tensor metadata observed when constructing the session |
| `trainable=True` | Trainable `Parameter` |
| `trainable=False` | Frozen `Parameter` |
| `trainable=None` | Buffer state in `state_dict` |
| `aliases` | All registered paths referencing the same `Parameter` object |

`state_entries` enumerates tensor entries in `state_dict`. Non-persistent buffers are supplemented via explicit `constant_buffer` or cache-state plans. Optional buffers registered as `None` describe their state through their usage interfaces, and cache conversions inspect their actual presence.

Each `StateTransform` generates one complete target tensor; `sources` explicitly lists all sources, and `apply(*source_values)` is evaluated in that order. Other fixed target states are covered via generated classifications or constant plans. Both frozen and trainable parameters participate in coverage checks and independent coordinate real-dimension checks, where one element of a complex parameter counts as two real coordinates.

Fixed buffers on the source and target sides can be directly mapped, transferred by actual values, or reconstructed according to declared mathematical plans, with the corresponding reasons recorded in the report. Empty structural buffers are registered with their empty domain during `finish`. The numerical roles of mathematical CG coefficients, statistical weights, epsilons, Gaussian constants, and inference snapshots are determined by their specific conversion plans.

## Planning, Composition, and Standard Commitment {#planning}

A typical invocation is organized in the following order:

```python
import torch
from torch import nn
from equitorch.convert.base.session import ConversionSession

reference = nn.Linear(2, 3).double()
target = nn.Linear(2, 3).double()
session = ConversionSession(reference, target)
with session.planning():
    session.common()
report = session.finish(
    source_constant=lambda name: None,
    target_constant=lambda name: None,
)
assert report.complete
x = torch.randn(4, 2, dtype=torch.float64)
torch.testing.assert_close(reference(x), target(x))
```

`common` registers identity candidates for `Parameter`s and designated fixed buffers that share the same name and shape, and verifies mathematical configurations for recognized scalar networks, normalizations, embeddings, and radial combinations. The designated fixed buffer list consists of `balance_degree_weight`, `offset`, `running_mean`, `running_var`, `num_batches_tracked`, `bessel_weights`, `_rmax_recip`, `lower`, and `upper`. Non-identity transforms register complete functions via `add`. `replace_identity` replaces an identity candidate with an explicit mathematical mapping, and `compose` composes a differentiable function on top of an existing mapping.

`source_name`/`target_name` resolve names based on the actual registered module tree, and `target_parameter` locates the registered path from a target `Parameter` object. Low-rank parameters, shared modules, and nested models use this actual ownership to wire the report.

The standard commitment sequence of `finish` is:

1. Apply source ignore rules and target generation classifications to fixed buffers; verify complete coverage, training flags, aliases, and independent parameter dimensions.
2. Evaluate all mappings, check tensor types, target shapes, and finite values, convert to the target `dtype`/`device`, and re-check finite values.
3. Evaluate non-persistent constant mappings and verify consistency between target cache flags and their values during planning.
4. Unify tensor objects for shared parameter aliases, invoke `load_state_dict` on the target with `strict=True`, and then commit non-persistent buffers and boolean cache states.

Thus, mapping evaluation and numerical checks occur before any initial copy to the target. Final loading follows the PyTorch `state_dict` loading implementation and hooks of the target module.

## Shared Parameters, Fixed Buffers, and Snapshots {#sharing}

Multiple names on the source referring to the same `Parameter` are merged into a single independent coordinate according to actual object identity. `missing_source` expands aliases for mapped source coordinates. Every registered name of a shared target parameter must have a mapping, and `resolve_parameter_aliases` binds them to the same `Tensor` object when their values match.

Coverage checks simultaneously verify source sharing relations, target sharing relations, and independent real dimensions of trainable/frozen coordinates. `mapped_parameters` re-evaluates mappings using the supplied current source parameters and required buffers, converts them to the current target `dtype`/`device`, and unifies aliases for derivative comparison in source coordinates.

`constant_buffer` requires both sides to be registered buffers with `requires_grad=False`. When both sides are persistent, standard state mapping is used; when non-persistent states are involved, a `ConstantTransform` is recorded and `detach().clone()` is called on the source value during planning to store an independent snapshot, from which `finish` evaluates. `replace=True` assigns fresh storage for non-persistent target buffers as a whole, allowing earlier forward passes referencing old snapshots to continue corresponding to their original computation graphs.

`cache_state` generates a readiness plan for a plain boolean attribute on the target from whether a registered optional source buffer is `None` at planning time, updating it during final commitment. Snapshot values and live learned parameters use their respective mappings, while differentiable source parameter coordinates enter the parameter report.

## Recognized Normalizations and Block Matrices {#mathematical-profiles}

`scalar_norm` verifies the channel/feature groups, epsilon, computation precision, affine ordering, and input-dtype restoration policy of the source scalar RMS norm, then transfers weights and the actual epsilon tensor. `spherical_norm` additionally verifies statistic scope, coefficient degree order, scalar centering, degree balancing, statistic weight persistence, and affine storage.

`so3_linear` reads the source `expand_index`, verifies that each representation block selects an independent angular degree matrix, and absorbs valid matrix row permutations into the target flattened weights. Biases are mapped according to actual trivial-representation coordinates.

`so2_blocks` concatenates source complex-linear real/imaginary matrices in target frequency order, checking input/output copies, independent channels, and bias-free policies. Detached source SO(2) snapshots use the corresponding snapshot conversion plan. Definitions of block matrices, CG paths, and coupling bases are given in [Linear Layers](../primitives/linears.md), [Tensor Products](../primitives/tensor_product.md), and [Coupling Plans](../irreps/coupling.md).

Specific mappings for scalar scales, expert matrices, low-rank factors, and source snapshots are detailed in [Parameter States for Scalars, Experts, Low-Rank Factors, and Snapshots](parameter_state.md).

Spherical and frame grids connect actual source synthesis/analysis matrices and channel networks to the target coefficient layout; see [Fixed-Basis Conversion for Spherical and Frame Grids](grid_fields.md). Attention queries, softmax parameters, activation slots, and stochastic mask positions are checked against the operation tree; see [Semantic Conversion of Attention and Stochastic Compositions](stochastic.md).

When these shared mappings compose a complete spherical network, local input columns, output rows, and radial producers must also connect to the same source copy coordinates. The call chain from standalone matrices and attention/FFN to full source models and physical verification is described in [Spherical Model Conversion](spherical_models.md).

When radial local convolutions further connect to named physical heads, the entire target can be constructed from the actual source configuration, with output schemas and parameter objectives organized on the same explicit graph. [Radial Convolution and Multi-Head Model Conversion](esen_models.md) describes how standalone components, full model factories, and various readouts attach.

Conditioned and expert networks additionally bring backend state, graph segmentation, and dataset output domains into conversion configuration. [Conditioned Backbone and Dataset Readout Conversion](uma_models.md) connects live/snapshot backbones to named physical models and organizes gradient observations with separate energy and parameter objective callbacks.

Orbital matrix tasks further require matching two-orbital bases, external weight heads, and message/pair endpoints. [Orbital Matrix Conversion](orbital_models.md) connects paths and expansion plans to full source models and specifies joint differentiation objectives over time and matrix conditions.

When descriptors connect to conditioned property heads, local nodes, image atoms, and force-scattering domains must be separated before connecting invariant fittings and physical statistics. [Descriptor and Conditioned Fitting Conversion](conditioned_models.md) illustrates these boundaries using actual `sparse`, `neighbors`, conservative, and denoising calls, and separately declares derivative endpoints for geometry and conditions.

## Reports, Failures, and Check Scope {#reports}

`ConversionReport.complete` checks coverage of registered states, training/sharing relations, `unsupported`, `failures`, and parameter dimensions. `missing_source`/`missing_target` pinpoint missing items on the source and target respectively, while `ignored_source`/`generated_target` store classification reasons for fixed states.

`planning` appends representation, architectural, and metadata errors to `unsupported` on the current report while retaining the first failure. `RuntimeError` raised during planning is recorded as an execution failure. Tensor mapping execution, shape, or finiteness failures surface the current report through `ConversionError`. After correcting the source, configuration, or mapping, start subsequent conversions with a new session.

`report.to_dict` exports state metadata, executability flags of mappings, and diagnostic information. `apply` functions are held by the report object. `validate_modules` checks current state names, shapes, training flags, aliases, and declared constant structures, using the target `dtype`/`device` to re-evaluate mappings.

`VerificationReport` records the actually completed numerical scope: `passed` corresponds to non-empty successful comparisons, and `fully_verified` additionally requires forward, input gradients, input HVP, parameter gradients, and mixed derivatives in `scope` with `not_checked` empty. The number of source-coordinate parameter HVPs and extra checks are declared by the specific verification entry point. Output schemas, comparison budgets, and usage of higher-order observations are detailed in [Numerical Equivalence, Source Parameter Gradients, and Higher-Order Observations](verification.md), and transformation laws in [Conversion Mathematical Definitions](../math/conversion.md).

## API {#api}

::: equitorch.convert.base.session.ConversionSession
::: equitorch.convert.base.report.StateEntry
::: equitorch.convert.base.report.StateTransform
::: equitorch.convert.base.report.ConstantTransform
::: equitorch.convert.base.report.CacheStateTransform
::: equitorch.convert.base.report.ConversionReport
::: equitorch.convert.base.report.ConversionError
::: equitorch.convert.base.report.state_entries
