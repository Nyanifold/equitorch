# SeZM's Spherical Descriptor, Conservative Energy, and Denoising Branch

SeZM encodes types and local geometry into spherical node states, alternates updates between edge-aligned `SO(2)` messages and global equivariant feed-forward layers, and finally extracts scalar descriptors. Scalar fitting, edge energy derivatives, and direct vector readout connect conservative potentials and denoising tasks, respectively.

The implementation follows [DescrptSeZM](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/descriptor/sezm.py) 1.1, as well as [SeZMModel](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/model/sezm_model.py), `SeZMAtomicModel`, and the [sezm_nn modules](https://github.com/deepmodeling/deepmd-kit/tree/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/descriptor/sezm_nn) from the same repository. `equitorch.nn.models.dpa4` organizes the full descriptor and dual-branch model, reusing shared compositions for linear layers, gates, grids, normalization, messages, initialization, and readout.

## Graph Domain, Types, and Representation Axes {#inputs}

| Field | Shape and Meaning |
|---|---|
| `pos`, `atom_types` | `(N,3)`, `(N,)`, positions and model-global type indices |
| `edge_index`, `edge_vectors` | `(2,E)`, `(E,3)`, sender/receiver endpoints and canonical receiver-minus-sender displacements |
| `edge_mask` | `(E,)`, retained-edge flag |
| `batch`, `ptr` | `(N,)`, `(B+1,)`, node membership and explicit graph boundaries |
| `conditions` | when charge/spin are enabled, internal `charge`/`spin` are each integer `(B,)` |
| `node_seed_features` | optional `(N,D_initial,1,C)`, strictly matching the full initial representation shape |

Type embedding tables are declared by the model, and input conversion accepts `0..ntypes`, where `ntypes` is the index of the learnable padding row. `condition_specs` converts raw charge/spin values into canonical classes, and `default_condition` supplies default indices according to the declared table.

Each angular degree `l` has one canonical copy and `C` independent channels, with nodes stored as `(N,(L_node+1)^2,1,C)`. Local messages use the truncated frequency layout and an explicit [feature-group axis](../irreps/layout.md#feature-groups), where local frequency `m` has `L_message-m+1` angular-degree copies. `node_degrees` and each message layout fix the representation chain at construction time, and each block reads state and history by the corresponding degree prefix.

`SeZMDescriptor` returns a shallow copy of the input with `descriptor` `(N,C)` and `node_features` appended. Normal interaction paths yield `node_features` of shape `(N,D_final,1,C)`; in `neighbors` mode with zero edges, interaction is skipped, retaining the initial hidden representation while the final scalar readout still slices according to `output.layout`.

## Two Explicit Input Modes {#input-modes}

`input_mode=sparse` interfaces with the source `forward_with_edges` and preserves masked edge slots in the input. `convert_inputs` accepts uniform-frame `extended_coord` `(B,N_b,3)` or `(B,3*N_b)`, `extended_atype` `(B,N_b)`, and a flattened edge list to build a canonical graph. Source `edge_vec` points from receiver to sender, so conversion negates it, and `edge_cell_shift` stores the Cartesian offset relative to the position difference.

`input_mode=neighbors` interfaces with padded neighbor tables and an optional extended-to-owned mapping. `convert_neighbor_inputs` removes padding, excluded types, and edges mapped outside the owned domain, while valid slots beyond the cutoff are retained as in the source. Periodic image generation and cross-process owner/ghost exchange are handled by graph preparation.

The two modes preserve their respective numerical definitions. `sparse` still executes interactions even when `E=0`, whereas `neighbors` skips environment, geometric initialization, and interactions when `E=0`. The sparse mode also applies `inner_clamp` and `source_freeze`, and the precision conversion order of radial values and type terms is determined by each mode.

```python
import torch
from deepmd.pt.model.descriptor.sezm import DescrptSeZM
from equitorch.convert.models.dpa4 import from_reference, convert_inputs
from equitorch.convert.base.verification import compare_tensor

source = DescrptSeZM(
    ntypes=2,sel=4,channels=3,lmax=1,n_blocks=1,so2_layers=1,
    ffn_neurons=4,s2_activation=[False,False],n_radial=4,radial_mlp=[4],
    use_amp=False,random_gamma=False,precision="float64",
).cpu()
model, conversion = from_reference(source,input_mode="sparse")
pos = torch.tensor([[[0.,0.,0.],[.8,.2,.1],[-.2,.9,.3]]],dtype=torch.float64)
types = torch.tensor([[0,1,0]])
edges = torch.tensor([[1,2,0,2,0,1],[0,0,1,1,2,2]])
flat = pos.reshape(-1,3)
source_inputs = dict(
    extended_coord=pos,extended_atype=types,edge_index=edges,
    edge_vec=flat[edges[0]]-flat[edges[1]],edge_mask=torch.ones(6,dtype=torch.bool),
)
graph = convert_inputs(source,**source_inputs)
result = model(graph)
reference_descriptor, _ = source.forward_with_edges(**source_inputs)
metric = compare_tensor(
    reference_descriptor.reshape(3,3),result["descriptor"],
    representation_axes=(),atol=1e-9,rtol=1e-8,
)
assert conversion.complete
assert result["node_features"].shape == (3,4,1,3)
```

This example requires the actual `deepmd` reference package. Continuous edge vectors on the canonical graph preserve their AD connections; re-prepare geometry-dependent fields after positions change.

## Smooth Frames and Radial Initialization {#geometry}

The descriptor reads the negated canonical displacements. Masked edges have their direction set to `+Z`, lengths are evaluated with a stabilized norm, and the sparse mode may subsequently apply inner distance clamping:

$$
 \widetilde v_e=-M_ev_e+(1-M_e)\hat z,\qquad
 r_e=\sqrt{\|\widetilde v_e\|^2+\epsilon^2},\qquad
 \eta_i=\left(\sum_{e:t(e)=i}c_e^2+d_0\right)^{-1/2}.
$$

`c_e` is the envelope already multiplied by the edge mask, and `d_0=degree_floor`. `smooth_edge_quaternion` uses the actual smoothed length, and during training with `random_gamma=True` adds a random local Z rotation. Wigner inputs generate full rotation matrices according to fixed conjugation and the SeZM real basis, with `RotationBlockPlan` handling per-degree packing; extra initial degrees use an independent `extra_rotation`.

The radial network produces `(E,L_initial+1,C)` and multiplies by the envelope. The sum of endpoint type embeddings serves as a broadcast term of the same shape. `EnvironmentSeed` uses Gram invariants of directions and scalar environments to generate FiLM scale/shift, and `GeometricSeed` inverse-rotates, gates, and node-reduces non-scalar `m=0` coefficients, adding them to the type scalars and higher-degree initial states, respectively.

`GeometricSeed` takes `(E,(L+1)^2-1)` non-scalar global coefficients, `(E,L,C)` radial gates, the edge index, and `(N,1,1)` `inverse_degree`, outputting `(N,(L+1)^2,C)` with degree 0 exact zero. `EnvironmentSeed` consumes vectors, radial basis, envelope, types, edge index, and the same normalization, returning `(N,2*C)` FiLM features. `ChargeSpinCondition` maps the canonical class dictionary to `(B,C)`, and graph-to-node broadcasting is performed by the descriptor. Source initialization coefficients, fixed constants, and precisions follow the construction configuration and state conversion; class preparation is described in [condition encoding](../nn/scalar_conditions.md), and geometric inputs in [coordinate frames](../nn/edge_frames.md).

## Messages, Feed-Forward, and Depth States {#interactions}

### Grouping, Per-Group Computation, and Fusion {#message-feature-groups}

The [water model example](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/examples/water/dpa4/input.json#L10-L43) uses 32 node channels and 2 message blocks, each with 3 layers of local `SO(2)` linear maps. `n_focus=2` declares two groups, and `focus_dim=0` keeps each group at the node channel width of 32, making the message hidden width 64. In this configuration, the global coefficient axis has $(L+1)^2=16$ positions; after edge alignment only $|m|\le 1$ is retained, giving $1+3+3+3=10$ positions on the local coefficient axis. Each message block executes the following steps in order.

1. **Expansion.** The per-degree input linear projects `(N,16,32)` to `(N,16,64)`. All 32 channels of each group can read all input channels. After gathering from senders, rotating to the edge frame, and truncating, the 64 hidden channels are split into two groups to form `(E,10,2,32)`.
2. **Per-group updates.** Each local `SO(2)` linear layer stores separate parameters for the two groups. Gating and normalization (when enabled) are also computed within each group. Residual additions at each layer preserve the group axis so that per-group local updates propagate along the stack.
3. **Competition and aggregation.** On each edge, the two groups score using their own invariant scalars and perform [inter-group softmax](../nn/interactions.md#competition) along the group axis. Each group scales its own values by the resulting weights before inverse-aligning back to global coefficients. The example uses one neighbor attention head per group, aggregating separately over incoming edges at each receiver. Enabled message-by-node grid products also pair by corresponding group.
4. **Fusion.** Merging the last two axes of the aggregated `(N,16,2,32)` into 64 channels, the per-degree output linear reads values from both groups and projects back to 32 channels. The interaction block inserts a length-1 group axis to obtain a `(N,16,1,32)` message increment that can be added back to the node state. The next message block takes the single-group node state as input and generates its own two groups.

While the group axis is preserved, this configuration has one inter-group **weight dependency**, namely the inter-group softmax, which places the first group's score into the second group's normalization denominator. At the end, there is one **feature fusion**, where the output linear simultaneously consumes values from both groups. This fusion can be viewed as projecting each group's node messages separately and summing the projected results. Radial kernels can read shared radial conditions while still computing independently across value channels when acting on message values.

The optional `atten_f_mix=True` mixes group channels early inside edge attention. The optional `so2_attn_res` reads scalars from all groups to compute a shared set of history weights for each group. The locations where both options act are detailed in [local message stacks](../nn/interactions.md#message).

### Connecting with Global Feed-Forward and History States {#message-history}

When the node angular degree exceeds the message angular degree, the interaction composition zero-pads the higher-degree parts before connecting to the global feed-forward block.

`SphericalInteraction` connects messages with the global `EquivariantFeedForward`, organizing pre/post RMS normalization, residuals, and `LayerScale`. Unit scales have shape `(F,C_focus)` and global feed-forward scales have shape `(C,)`, with independent parameters, frozen states, and operating sites.

`history=None` uses a plain residual chain; `unit` collects each message and FFN unit state, while `block` collects block summaries. `final_depth` uses the history prefix of the same terminal representation, weighted by invariant degree-0 keys and fixed or input-dependent queries. The terminal descriptor is

$$
 d_i=\left[x_i+\operatorname{OutputFFN}(x_i)\right]_{l=0,F=0}.
$$

Multi-input matching for global FFNs, attention, and residuals is described in [interaction compositions](../nn/interactions.md). `S²`/`SO(3)` grid selection uses [grid networks](../primitives/grid.md), and the symmetry scope of finite sampling is declared by the quadrature and nonlinearity used.

## Scalar Fitting and Energy Statistics {#energy}

`SeZMModel` registers the `sparse` descriptor, scalar fitting, type biases, atom mask, and an optional analytic pair potential. Fitting reads `descriptor`, `types`, `batch`, explicit graph count, and optional `frame_parameters` `(B,K_f)` and `atomic_parameters` `(N,K_a)`.

Shared/per-type networks and `case-FiLM` are determined by the actual fitting configuration. Auxiliary inputs use their respective `avg`/`inv_std`, and `case-FiLM` modulates descriptor columns. The source `case-FiLM` path globally consumes network 0, while other registered networks retain their true parameter ownership; exact routing is described in [property fitting](../nn/scalar_conditions.md#property).

Energy statistics and reduction are

$$
 e_i=M_i\,[f(d_i,Z_i,c)+b_{Z_i}]+e_i^{pair},\qquad
 E_b=\sum_{i:batch(i)=b}e_i.
$$

`ener` uses `out_bias`. The atom mask multiplies the learned contribution first, and the analytic pair energy is added afterward. Outputs include `atomic_energy` `(N,1)`, `total_energy` `(B,)`, `atom_mask` `(N,)`, `atomic_features` `(N,H)`, and mask-reduced `structural_features` `(B,H)`, along with `descriptor` and hidden states.

## Conservative Forces and Periodic Output Nodes {#derivatives}

`forward(derivatives=True)` turns `edge_vectors` into an independent differentiable leaf tensor and computes energy and edge gradients in a grad-enabled context. Message `edge_index` indexes owned nodes, while `edge_scatter_index` and `scatter_batch` can separately point to `N_scatter` force output slots including periodic images.

$$
 g_e=\partial E/\partial v_e,\qquad
 F_i=\sum_{e:s(e)=i}g_e-\sum_{e:t(e)=i}g_e,\qquad
 \mathcal V=-\sum_e g_e\otimes v_e.
$$

Outputs are `forces` `(N_scatter,3)`, `atomic_virial` `(N_scatter,3,3)`, and `virial` `(B,3,3)`. Half of each edge's virial is assigned to each endpoint, and `coordinate_correction` can add the outer product of `F_i` with corrected coordinates. Force components sit on the leading matrix axis, and the virial and its graph reduction are explained in [conservative edge readout](../nn/physical_readout.md#conservative-edges).

`energy(graph)` directly returns the pure energy result preserving input edge connections, allowing callers to differentiate with respect to coordinates using differentiable `edge_vectors` built from positions. A normal `derivatives=True` forward connects energy to its internal edge leaf tensor. `derivatives=False` evaluates energy while preserving incoming geometric connections.

For conservative results, atomic energies, forces, and per-atom virials are restored to the input position dtype, graph energies and graph virials use `output_energy_dtype`, and internal reductions use `reduction_dtype`. `create_graph` is determined by `model.training`.

## Denoising Force Conditioning and Dual Vector Heads {#denoising}

`active_mode=dens` requires registered `denoising`, `type_std`, and `force_scale`. `denoise` copies the working dictionary and detaches `pos`, `edge_vectors`, and any present `edge_cell_shift` as geometric inputs, while preserving continuous connections to auxiliary conditions and `force_input`. `force_input` `(N,3)` defaults to zero, and `noise_mask` `(N,)` defaults to `False`.

`ForceEmbedding` maps the magnitude and spherical harmonics of physical forces to full `node_seed_features`, applying the mask after the source-specified projection. `DenoisingFitting` shares scalar fitting and uses independent `clean`/`denoising` vector heads. The public `forces` is always the `clean` physical force, while `normalized_forces` selects the training branch according to the mask:

$$
 f_i^{train}=M_i f_i^{denoise}+(1-M_i)f_i^{clean}.
$$

`DenoisingReadout` applies per-type energy standard deviation/bias and global force RMSD, returning `normalized_atomic_energy`, `normalized_total_energy`, `normalized_forces`, `normalized_clean_forces`, and `normalized_denoising_forces`. The global standard deviation of the `normalize_energy` label uses type 0; the semantics of each quantity are given in [denoising readout](../nn/physical_readout.md#denoising). Analytic pair bridging raises `NotImplementedError` on the `dens` path.

In `dens`, `atomic_energy`, `forces`, and `atom_mask` are cast back to the position dtype when the input position dtype differs from `edge_dtype`, in which case `atom_mask` is a floating-point tensor. `total_energy` uses `output_energy_dtype`, while normalized training fields retain their respective compute/reduction precisions.

Full-model conversion aligns `ForceEmbedding` and the vector heads to the descriptor Wigner basis. The relationship between the source's `(-y,z,-x)` vector basis and the backbone's `(y,z,-x)` basis is handled via a pre-spherical-harmonic reflection on inputs and a fixed transform on outputs, while native public forces use physical XYZ. When comparing against the actual reference full model, `to_reference_denoising_inputs` and `from_reference_denoising_outputs` are applied at the respective endpoints.

Source `ForceEmbedding` uses `integral`, Condon–Shortley Legendre spherical harmonics, and epsilon clamping. The angular continuation has derivative singularities at zero force / the poles, and exhibits a rotational defect when the force magnitude falls below epsilon. Shared recurrences preserve input derivatives in regular directions, whereas AD limitations on the source's in-place Legendre writes for force inputs are recorded separately in the verification report.

## Precision, Recomputation, and Compiled Entry Points {#execution}

`compute_dtype` controls geometry and initialization, `parameter_dtype` controls the backbone, and `output_dtype` controls the descriptor. Training the CUDA backbone can enable BF16 AMP, while auxiliary branches evaluate according to their declared precisions. The model temporarily sets `training_precision`/`eval_precision` during CUDA calls and restores prior matmul settings afterward.

Interaction checkpointing policies execute in the shared `checkpoint_call`, explicitly passing the current radial, rotation, envelope, and other geometric tensors, with RNG states replayed according to their execution contract. `compile_force_readout` compiles pure energy and `torch.func` edge-gradient assembly, while `compile_denoising` compiles denoising tensor computation; data preparation sits outside these compiled entry points.

Compiled execution caches are independent of `state_dict`; `dtype`/`device` migration and `clear_execution_cache` invalidate them, while serialization preserves mathematical state. Distributed communication is provided by independent execution utilities.

## State Conversion and Numerical Scope {#conversion}

[Descriptor and conditioned property conversion](../conversion/conditioned_models.md) presents actual source `sparse`/`neighbors` descriptors, standalone fitting, and full conservative and denoising calls, bridging the three data domains, fixed vector conventions, and respective derivative targets.

`from_reference` constructs descriptors, full `ener`/`dens` models, or standalone mathematical modules according to the source configuration, and `convert_weights` plans and commits all states within the same `ConversionSession`. Type tables, independent feature groups, constrained biases, complex linear maps, fixed Wigner/grid constants, LoRA, and freeze flags are handled in their actual coordinates.

The full conservative model uses `convert_model_inputs` to interface with `lower` data, and `dens` uses `convert_denoising_inputs`. Input preparation builds native graphs from supplied neighbor slots, extended nodes, and `mapping`, while spatial search, periodic image generation, and cross-process exchange are provided by the caller.

`verify_conversion` requires explicit source/target calls, an output schema, and actual differentiable endpoints. Energy edge leaves and denoising detached geometry with auxiliary conditions define separate input AD scopes, while parameter targets and valid source higher-order observations are written to `VerificationReport`. Methodology is described in [numerical verification](../conversion/verification.md), and parameters, snapshots, and low-rank coordinates in [conversion sessions](../conversion/index.md).

## SeZM's Feature-Group Gating {#focus-spherical-gate}

`FocusSphericalGate` consumes `(...,D,F,C)` per independent feature group and requires one copy per angular degree in the spherical plan. It generates per-group, per-degree, per-channel gates from the first `l=0` component and outputs features of the same shape. The grouped linear weights for gate generation are initialized from a normal distribution with standard deviation 0.01, and the sigmoid-activated gates are shared across all retained `m` components of the same source degree.

The default scalar output is $\phi(x^{(0)})$. When a same-shaped `gate` tensor is passed, only its first scalar slice is consumed to generate the gate, and the scalar output becomes $x^{(0)}\phi(g^{(0)})$. All other representation components are taken from `values`. This composition is used for gating and GLU branches in SeZM feature groups. Low-precision gradient reduction over gate indices uses the [input strategy](../primitives/activations.md#implementation). Feature groups and attention heads are defined in [representation layout](../irreps/layout.md#feature-groups).

## API {#api}

::: equitorch.nn.FocusSphericalGate

::: equitorch.nn.SeZMDescriptor
::: equitorch.nn.SeZMModel
::: equitorch.nn.GeometricSeed
::: equitorch.nn.EnvironmentSeed
::: equitorch.nn.ChargeSpinCondition
::: equitorch.nn.RadialDegreeMixing
::: equitorch.nn.SphericalInteraction
::: equitorch.nn.ForceEmbedding
::: equitorch.nn.SphericalVectorHead
::: equitorch.nn.DenoisingFitting
