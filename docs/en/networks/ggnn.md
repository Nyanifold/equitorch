# GGNN's EquFlash Messages and Edge Derivatives

EquFlash and EquFlashV2 consist of atom-type embeddings, direction-conditioned messages, node nonlinearities, and atomic energy readouts. Both consume precomputed edge displacements and differentiate with respect to those displacements to obtain forces and stress. Shared tensor products handle directional and copy coupling, while graph compositions handle edge reads, node reductions, and residual placement.

EquFlash corresponds to the model and network components in the [EquFlash source code](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash). EquFlashV2 corresponds to the equflash/nequip interaction branches and feed-forward modules in the [EquFlashV2 source code](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2).

## Graph Data and Species Indexing {#inputs}

The energy entry points of both models share the same set of fields.

| Field | Shape and Meaning |
|---|---|
| `atom_types` | `(N,)`, integer index into the model's global species table |
| `edge_index` | `(2,E)`, row 0 receiving center, row 1 sending neighbor |
| `edge_vec` | `(E,3)`, sender minus receiver plus actual periodic lattice shifts |
| `batch` | Optional `(N,)` graph index |
| `natoms` | Optional `(B,)` graph node counts, whose length determines explicit graph count |

Messages are sent along row 1 to row 0, with geometry defined as

$$
 v_e=r_{edge[1,e]}-r_{edge[0,e]}+\mathrm{shift}_e.
$$

The models consume `edge_vec` directly. After updating positions, the data preparer must synchronously update edge geometry and graph connectivity. When `batch` is provided, `AtomicReduce` prefers the length of `natoms` to preserve empty graphs; otherwise it infers the graph count from a non-empty `batch`. Without `batch`, a scalar energy for a single graph is output.

Prior to construction, an explicit `type_map` fixes the bijection from atomic numbers to zero-based type rows, and structures share the same `SpeciesTable`. `OneHotNodeEmbedding` reads `atom_types`, generates one-hot vectors using the model parameters' `dtype`/`device`, and writes node field `x` via a block linear layer. Initially only reachable even scalar outputs are nonzero; other representations are built up by directional messages.

Requesting either forces or stress invokes the full `ForceStressOutputFromEdge`, which additionally requires `batch`, `natoms`, and `cell` `(B,3,3)`. Before the energy forward pass, the full model enables gradients on `edge_vec` in place, enabling the required differentiation even inside an outer `no_grad` context. Standalone `forward_energy(graph)` runs in the caller's gradient context and returns the working dictionary.

## Representations and Channel Construction {#representations}

Each node field uses canonical flat `(N,dim_irreps)`. Plain `irreps` in the configuration include the actual multiplicity; independent `C` for convolutions is declared by `channels`, and the number of canonical copies is `actual multiplicity / C`. This divisibility is validated at construction time, and forward passes follow the fixed layout.

Automatic `generate_irreps` starts from `channel` invariant scalars, enumerates CG-reachable labels per layer within the maximum degree, fixes the final output to the same scalar representation, and filters backward for intermediate labels that can reach the readout. Manual `irreps_manual` directly declares per-layer node representations, with `len(list) - 1` equal to the number of interaction layers.

`is_parity=True` uses O(3) representations, where edge spherical harmonics have parity $(-1)^l$ and scalar gates use `0e`. `is_parity=False` uses parity-free SO(3) representations, where edge spherical harmonics and hidden features are declared by angular degree and scalar gates use `0`. When converting this configuration, all-even labels from the source are mapped by angular degree to target SO(3) labels, and weights are transferred according to actual copy order and coupling coefficients. Gate values in both configurations are shared across all $m$ components of the same higher-order copy.

In EquFlash, `convolution_channels` defaults to `channel` in automatic mode and `1` for manual irreps. `contraction_channels` independently declares `C` for many-body contractions and can be an integer shared across layers or a per-layer list. In EquFlashV2, `conv_kwargs.channels` follows the same automatic/manual default rule, with explicit values taking precedence.

V2 additionally stores the original per-layer block order and duplicates in `declaration_orders`, while `irreps_manual` stores the merged canonical representations. Nonlinear `irreps_scale` computes `int(mul*scale)` for each original term before merging identical labels, so pre-scaling original copy declarations participate in the mathematical configuration.

## Edge Embeddings and Distance Support {#embedding}

`EdgeEmbedding` reads `edge_vec` and writes the following fields.

| Field | Shape |
|---|---|
| `edge_length` | `(E,)` |
| `edge_embedding` | `(E,K)`, radial basis multiplied by envelope |
| `edge_attr` | `(E,(L+1)^2)`, single-copy spherical harmonics |

The radial basis is defined as

$$
 B_n(r)=\frac{2}{r_c}\frac{\sin(\omega_nr)}r,
 \qquad \omega_n^{init}=n\pi/r_c,
 \qquad R_n(r)=B_n(r)c(r).
$$

Frequencies are trainable by default, and stored as persistent buffers when `radial_basis.trainable_coeff=False`. This wrapper uses the direct quotient undefined at `r=0`, so graph preparation should exclude zero-length edges. Frequencies and the message denominator start in FP32, and subsequent `dtype`/`device` changes are controlled by standard `Module.to`.

`cutoff_function_name` supports `poly_cut` and `XPLOR`. Both GGNN wrappers retain the polynomial continuation outside the cutoff radius, while actual edge support is controlled by the input neighbor graph. `XPLOR` also reads `cutoff_on`, which must be smaller than `cutoff`. See [Radial Functions](../primitives/radials.md) for exact formulas and scalar kernels.

`SphericalEncoding` uses `cartesian_order=(2,0,1)` to connect physical XYZ to the reference e3nn coefficient basis. `normalize_sph=True` keeps only direction, while `False` uses homogeneous spherical harmonic polynomials. Model configs default to `True`, whereas standalone `EdgeEmbedding` defaults to `False`.

## Two Output Copy Modes in Weighted Convolution {#convolution}

`IntegratedConv` and V2 `FullConv` retain an independent output copy for every allowed CG path:

$$
 m_i=d^{-1}\sum_{e:edge[0,e]=i}
 \operatorname{TP}_{u1u}\!\left(x_{edge[1,e]},Y_e;
 \operatorname{MLP}(R_e)\right).
$$

Both use `TensorProductMessage` and `VarianceScalarMLP`. Spherical harmonics remain single-channel, while path and channel weights are produced by the radial network. The constructor argument `irreps_out` specifies retained labels in these two convolutions; actual output multiplicity is determined by independent paths, and a subsequent `Linear` mixes them to the desired width.

`EfficientConv` directly declares target output representations and keeps only paths whose input canonical copy index equals the output canonical copy index. Actual multiplicity at both ends of a path must match, and multiple valid angular couplings merge onto the declared output copy. It uses the same weighted message primitive and an explicit copy plan.

Convolutions uniformly divide by a scalar `denominator` after aggregation. The denominator is stored as a `Parameter`, with `train_denominator` controlling its trainability; its value must be valid for division. V1's `conv_type=e3nn/cueq/flashtp` is saved as a source config, while native execution runs on shared primitives. The communication forward path with `use_lammps_mliap=True` raises `NotImplementedError`; standalone models use the standard prepared-graph entry point.

## EquFlash Interactions and Feed-Forward {#v1}

Each V1 layer first builds a linear self-connection, then runs convolution and nonlinearity:

$$
 u=\mathcal A\!\left[L_2\operatorname{Conv}(L_1x)+L_{sc}x\right].
$$

`self_connection` uses `linear`. The `gate` branch first generates higher-order gate slots; `EquivariantGate` applies second-moment-normalized activations to scalars and gates separately, and scales higher-order components via the shared `Gate`. Gate slots belong to the trivial representation of the convolution output and are consumed after the nonlinearity.

When `symmetric_contraction=True`, the nonlinearity uses `SymmetricPolynomial` with `storage=flat` and `basis_mode=recursive`; `C` is explicitly given by `contraction_channels`, and canonical multiplicity can vary across irrep blocks. See [Many-Body Contractions](../primitives/irreps_product.md) for degrees, parameter coordinates, and reachability.

When `feed_forward=True`, it is followed by

$$
 y=u+L_{ff,2}\operatorname{Gate}(L_{ff,1}u).
$$

This feed-forward layer preserves the input/output node representations. Layers read `x`, `edge_index`, `edge_embedding`, and `edge_attr` from the same dictionary and overwrite only `x`. `key_mapping` on standalone compositions acts on their directly accessed fields.

## Residual Placement and Nonlinearities in EquFlashV2 {#v2}

`interaction_type=equflash` uses pre-RMS normalization and post-residuals:

$$
 u=L_2\operatorname{Conv}\!\left[L_1\operatorname{Norm}(x)\right],
 \qquad y=L_3\mathcal A(u)+\operatorname{skip}(x).
$$

`interaction_type=nequip` uses

$$
 y=\mathcal A\!\left[L_2\operatorname{Conv}(L_1x)+\operatorname{skip}(x)\right].
$$

The full V2 constructor requires the actual nonlinear output of that branch to match the declared layer output. `sc_type` selects fixed `IrrepsRoute` or learnable `Linear`, with fixed routing operating on full representation copies. `after_nonlinear` in `equflash` can be `linear`, or `identity` when representations match exactly.

`nonlinear_type` supports `gate`, `bilinear_gate`, and `symmetric_contraction`, reusing `IrrepsGatedActivation`, `BilinearGatedProduct`, and `SymmetricPolynomial` respectively. The latter requires all original terms to share a uniform actual multiplicity used as `C`, with one canonical copy per original term (allowing multiple canonical copies after merging repeated labels). When `irreps_scale` is present in nonlinear options, per-original-term scaling is used; otherwise explicit irreps or the layer output declaration is used.

When `feedforward_type=feedforward`, each interaction is followed by

$$
 y=L_{ff,2}\mathcal A\!\left[L_{ff,1}\operatorname{Norm}(x)\right]
 +\operatorname{skip}(x).
$$

`identity` passes features through directly. See [Normalization](../primitives/normalization.md) and [Interactions](../nn/interactions.md) for shared statistics and nonlinearities.

## Block Linear, Atomic Energy, and Graph Reduction {#readout}

GGNN `Linear` mixes same-label copies via `PerIrrepLinear`, then places them into the full output via `IrrepsRoute`. Output blocks without input paths receive zero linear contribution, while trivial representations can still hold independent biases. Biases for matched blocks are held by the block linear layer, and scalar biases missing input paths are held by `unmatched_bias`.

`AtomicReduce` performs a two-layer even-scalar linear readout on nodes followed by a per-species affine transform:

$$
 e_i=s_{z_i}L_2L_1x_i+b_{z_i},\qquad E_b=\sum_{i:b(i)=b}e_i.
$$

The intermediate scalar width is determined by integer division by two of the dimension of the first block in the canonical input. Standard final layers connect to this readout with at least two copies of `0e`. A direct linear composition is used between the two layers.

Scalar configs for `SpeciesWiseRescale` use Python `float`; per-species lists are indexed by atomic number and ordered into model rows via `type_map`. `scale`/`shift` are independent frozen or trainable `Parameter` tensors initialized in FP32. See [Scalar Scaling](../nn/scalar_scaling.md) for lookup and affine details.

`atomic_energy` has shape `(N,1)`; `total_energy` is `(B,)` with `batch` and a zero-dimensional scalar without `batch`. Full `forward` creates a new output dictionary, renames `total_energy` to `energy`, and returns physical quantities as configured. Internal `forward_energy` writes feature and energy fields in place.

## Edge Derivatives, Stress, and Return Shapes {#derivatives}

Let $g_e=\partial E/\partial v_e$; the edge readout uses

$$
 F_i=\sum_{e:edge[0,e]=i}g_e-\sum_{e:edge[1,e]=i}g_e,
 \qquad S_b=\sum_{e\in b}v_e\otimes g_e.
$$

Reduction defaults to sending nodes and per-graph summation. V1 stress is $S_b/\det(cell_b)$, whereas V2 takes the symmetric part of S first. Volume uses the signed determinant, and the caller must provide finite nonzero volumes. Standalone readouts with `per_graph=False` take a global sum over all nodes and broadcast against the provided unit cells.

| Full `forward` Output | Shape |
|---|---|
| `energy` | `(B,)` in batch mode, scalar in unbatched energy-only mode |
| `atomic_energy` | `(N,1)` |
| `forces` | `(N,3)` when `regress_forces=True` |
| `stress` | `(B,9)` when `regress_stress=True`, flattened in Cartesian row-major order |

During training, the derivative graph is retained for subsequent energy, force, and stress losses. Evaluation readouts use `create_graph=False` and `retain_graph=False`; further backward passes must be arranged according to the actual graph state. When energy is disconnected from edge tensors, the native readout returns canonical zeros whereas the source readout raises an error; conversion verification checks according to the actual source connectivity scope.

```python
import torch
from equitorch.nn.models.ggnn import EquFlash

model = EquFlash({
    "type_map": {1: 0, 6: 1}, "channel": 2, "lmax": 1,
    "num_convolution_layer": 2, "scale": 1., "shift": 0.,
    "cutoff_function": {"cutoff_function_name": "poly_cut"},
    "radial_basis": {"radial_basis_name": "bessel", "bessel_basis_num": 3},
    "weight_nn_hidden_neurons": [4],
    "act_scalar": {"e": "silu", "o": "tanh"},
    "act_gate": {"e": "silu", "o": "tanh"},
})
graph = {
    "atom_types": torch.tensor([0, 1]),
    "edge_index": torch.tensor([[0, 1], [1, 0]]),
    "edge_vec": torch.tensor([[1., 0., 0.], [-1., 0., 0.]]),
    "batch": torch.zeros(2, dtype=torch.long), "natoms": torch.tensor([2]),
    "cell": torch.eye(3).unsqueeze(0),
}
result = model(graph)
assert result["energy"].shape == (1,)
assert result["stress"].shape == (1, 9)
```

V2 places radial hidden widths inside `conv_kwargs` of the interaction. Below, a copy-aligned convolution is constructed on the same prepared graph, while actual representations remain governed by per-layer declarations.

```python
from equitorch.nn.models.ggnn import EquFlashV2

model_v2 = EquFlashV2({
    "type_map": {1: 0, 6: 1}, "channel": 2, "lmax": 1,
    "num_convolution_layer": 2,
    "cutoff_function": {"cutoff_function_name": "poly_cut"},
    "radial_basis": {"radial_basis_name": "bessel", "bessel_basis_num": 3},
    "interaction_kwargs": {
        "conv_type": "efficient", "conv_kwargs": {"weight_nn_layers": [4]},
    },
    "feedforward_type": "identity",
})
result_v2 = model_v2(graph)
assert result_v2["energy"].shape == (1,)
assert result_v2["stress"].shape == (1, 9)
```

## Source Conversion and State {#conversion}

`equitorch.convert.models.ggnn.convert_atomic_data` takes a complete source graph containing `atomic_numbers`, `pos`, `edge_vec`, `edge_index`, `batch`, `natoms`, and `cell`, and writes `atom_types` using the model's `SpeciesTable`. It returns a new dictionary preserving tensor storage and AD connections, using the actual `edge_vec` already prepared by the source backend. Periodic shift sign conventions of the source graph generator follow its backend definition, and input conversion consumes its full geometric output.

`convert_weights` organizes species rows, original block orders, actual TP paths and normalizations, gate copy order, and contraction projections into `ConversionSession` mappings. V1 projected contractions preserve redundant source parameter coordinates, while V2 joint parameterizations use their corresponding plans. Fixed `SkipId` checks full `m` components and target copy coefficients. Target state is committed once all mappings and coverage checks succeed, with failures recorded in the report.

Conversion also verifies stress symmetrization, per-graph/global reduction, and parameter trainability flags. Numerical capabilities of the complete source are constrained by its dtype, backend, and higher-order autodiff implementation; verification scopes are declared via `VerificationReport`. See [Conversion and Verification](../conversion/index.md) for interfaces.

## API {#api}

::: equitorch.nn.models.ggnn.EquFlash
::: equitorch.nn.models.ggnn.EquFlashV2
::: equitorch.nn.models.ggnn.generate_irreps
::: equitorch.nn.models.ggnn.OneHotNodeEmbedding
::: equitorch.nn.models.ggnn.EdgeEmbedding
::: equitorch.nn.models.ggnn.BesselBasis
::: equitorch.nn.models.ggnn.PolynomialCutoff
::: equitorch.nn.models.ggnn.XPLORCutoff
::: equitorch.nn.models.ggnn.SphericalEncoding
::: equitorch.nn.models.ggnn.IntegratedConv
::: equitorch.nn.models.ggnn.Linear
::: equitorch.nn.models.ggnn.EquivariantGate
::: equitorch.nn.models.ggnn.InteractionBlock
::: equitorch.nn.models.ggnn.FeedForward
::: equitorch.nn.models.ggnn.v2.FullConv
::: equitorch.nn.models.ggnn.v2.EfficientConv
::: equitorch.nn.models.ggnn.v2.nonlinearity
::: equitorch.nn.models.ggnn.v2.InteractionBlockV2
::: equitorch.nn.models.ggnn.v2.FeedForwardBlockV2
::: equitorch.nn.models.ggnn.AtomicReduce
::: equitorch.nn.models.ggnn.SpeciesWiseRescale
::: equitorch.nn.models.ggnn.ForceStressOutputFromEdge
