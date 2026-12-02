# Energy, Force, Virial, and Stress Readouts

Physical readouts connect model predictions with concrete observables. Energy derivatives, conservative edge gradients, and direct vector or tensor predictions adopt their respective graph connectivity, signs, reductions, and units. When constructing a task, declare whether energy is a sum or mean, the orientation of edge vectors, and whether stress includes volume and symmetrization before selecting a shared readout composition.

## Transformations and Shapes of Physical Quantities {#observables}

Under rotations, invariant energy, Cartesian forces, and rank-2 stress transform as

$$
 E'=E,\qquad \mathbf F'_i=R\mathbf F_i,\qquad
 \sigma'_b=R\sigma_bR^{\mathsf T}.
$$

Translation-invariant energy yields translation-invariant forces and physical stress, and node permutations reorder per-atom outputs accordingly. Virial is likewise a Cartesian rank-2 tensor. The interfaces below use `(N,3)` forces and full `(B,3,3)` or row-major `(B,9)` tensors. Six-component Voigt notation requires explicit conversion according to the data definition.

For total energy $E$, symmetric strain $\epsilon_b$, and volume $V_b$, the shared strain readout is defined as

$$
 \mathbf F_i=-\frac{\partial\sum_bE_b}{\partial\mathbf r_i},\qquad
 \mathcal V_b=-\frac{\partial\sum_bE_b}{\partial\epsilon_b},\qquad
 \sigma_b=-\mathcal V_b/V_b.
$$

Specific volume, edge orientation, and output layout details are given in the composition contracts below. The transformations of gradients and Hessians are determined by the dual representations of each differentiated input; see [Negative Gradient Readout](gradient_output.md) for general field derivatives.

## Strain Readout Wrapping Energy Forward {#strain}

`ForceStressOutput(func,...)` registers an energy model `func` whose input and output are both dictionaries. When `do_derivatives=True`, it invokes the model inside a gradient-enabled context and then computes physical derivatives, restoring the caller's gradient mode afterward. `do_derivatives=False` calls the energy model directly while inheriting the caller's context.

### Dictionary Consumption and Branch Selection

Default keys can be remapped via `key_mapping`, while internal `_displacement` is a fixed key.

| Branch | Reads | Writes and Returns |
|---|---|---|
| Precomputed edge vectors present | `edge_vectors` and energy model inputs; `total_energy` from model result | Appends `edge_forces=+dE/d(edge_vectors)` |
| Position forces, `compute_stress=False` | `pos` and energy model inputs; result `total_energy` | Appends `forces=-dE/dpos` |
| Position and strain | `pos`, optional `cell`, `ptr` when `batch` is present, remaining energy model fields | Appends `forces`, `virial`, `stress`; removes temporary `_displacement`; restores returned `pos` and `cell` |

The edge branch takes precedence over the position branch and uses the positive edge-gradient interface originating from LAMMPS. It sets `create_graph=False` and retains the energy graph. Graph-network entry points that differentiate with respect to positions can remove cached edge vectors during geometry preparation and recompute geometry from current positions.

The derivative path first makes a shallow copy of the input dictionary; the energy model consumes that copy and returns a result dictionary. Shared input tensors retain their storage and graph connections. Direct energy mode passes the original dictionary to `func`, with any side effects declared by that model.

Position or edge variables must already have `requires_grad=True` before the energy forward pass runs, and the wrapper checks this condition. Only tensors with gradients pre-enabled and actually connected to the target receive corresponding derivatives.

### Strain, Batches, and Volume

Position inputs have shape `(N,3)`. When `batch` is absent, computation treats the input as one graph; when `batch (N,)` is present, the number of graphs is determined by the length of explicit `ptr (B+1,)`, preserving trailing empty graphs.

The wrapper introduces a zero-valued displacement matrix $d_b$, takes its symmetric part $\epsilon_b=(d_b+d_b^{\mathsf T})/2$, and applies the same strain to positions and unit cells:

$$
 \mathbf r'_i=\mathbf r_i+\mathbf r_i\epsilon_{b(i)},\qquad
 C'_b=C_b+C_b\epsilon_b.
$$

Here position and unit cell row vectors are stored row-wise. The energy model must consume the deformed geometry fields, and precomputed periodic Cartesian shifts must also follow the same physical definition.

Unit cells can be shared `(3,3)`, single-row batched `(1,3,3)`, or per-graph `(B,3,3)`; shared unit cells are expanded internally to all graphs. Volume is $|\det C_b|$, which must be finite and strictly positive. When unit cells are absent, strain virial is still computed, while `stress` returns a persistent `_empty` buffer of shape `(0,)`. `compute_stress=False` skips strain and volume calculations and allows zero-volume unit cells.

`forces` has shape `(N,3)`, and `virial` as well as `stress` (when unit cells are present) have shape `(B,3,3)`. Positions in the returned dictionary are restored to the original tensor, and unit cells are likewise restored to the original object when present.

### Unconnected Inputs and Stress Guarding

By default, `allow_unused=False` requires geometric inputs to be connected to a differentiable energy. When enabled, unused position or strain derivatives return zero forces and zero virials matching the input. When strain is unused, zero stress is returned and autograd connections through unit-cell volume division are avoided. Differentiation remains impossible if the energy itself has no autograd graph.

`stress_limit` is an optional finite positive number that zeros out stress components whose absolute value meets or exceeds the threshold, leaving forces and virials unchanged. This operation is a component-wise guard; rotational behavior and higher-order derivatives around its threshold boundary must be checked according to the specific configuration. MACE compositions use `stress_limit=1e10,allow_unused=True`, whereas general NequIP/Allegro compositions default to strict differentiation.

The position branch uses `create_graph=self.training,retain_graph=True`. Derivative computation in eval mode does not create a new derivative graph, though explicit operations such as volume can still retain unit-cell connections. Training mode retains the graph for differentiable derivative operations, and subsequent differentiation of constant or structurally zero derivatives must be handled according to actual connectivity.


```python
import torch
from torch import nn
from equitorch.nn.readouts.gradient import ForceStressOutput

class PairEnergy(nn.Module):
    def forward(self, data):
        vector = data["pos"][1] - data["pos"][0]
        return dict(data, total_energy=0.5 * vector.square().sum().reshape(1))

model = ForceStressOutput(PairEnergy())
pos = torch.tensor([[0., 0., 0.], [1., 0., 0.]], requires_grad=True)
output = model({"pos": pos, "cell": torch.eye(3)})
assert output["forces"].shape == (2, 3)
assert output["stress"].shape == (1, 3, 3)
```

## Conservative Assembly of Canonical Edge Gradients {#conservative-edges}

`ConservativeEdgeReadout` uses edge vectors

$$
 \mathbf v_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}+\mathrm{shift}_e
$$

as differentiation coordinates. The conservative interpretation as position forces assumes that all position dependence of the energy enters through these edge vectors and that periodic lattice shifts are fixed during this position differentiation. Let $g_e=\partial\sum E/\partial\mathbf v_e$, and let the keep mask be $k_e\in\{0,1\}$. Actual assembly uses $\widetilde g_e=k_eg_e$ and computes

$$
 \mathbf F_i=\sum_{e:s(e)=i}\widetilde g_e-\sum_{e:t(e)=i}\widetilde g_e,\qquad
 \mathcal V_e=-\widetilde g_e\otimes\mathbf v_e.
$$

`forward` computes edge gradients once with respect to energy, while `assemble` directly consumes precomputed gradients. Both return a `(forces,atomic_virial,virial)` tensor tuple without writing to a data dictionary.

| Input | Shape and Alignment |
|---|---|
| `energy` | Differentiable energy tensor; all elements summed |
| `vectors`, `gradient` | `(E,3)`, in the same edge order |
| `scatter_edges` | `(2,E)`, sender first, receiver second |
| `node_batch` | `(N_scatter,)`, defines the scatter node domain |
| `keep` | `(E,)` boolean keep mask |
| `num_graphs` | Explicit graph count B |
| `coordinate_correction` | Optional `(N_scatter,3)` |

The mask first zeros gradients on unkept edges. Each edge's virial is split equally to both endpoints to yield `(N_scatter,3,3)` atomic virials. If coordinate correction is provided, $\mathbf F_i\otimes\Delta\mathbf r_i$ is also added to each atom. Graph virials are cast to `reduction_dtype` and aggregated by `node_batch` into `(B,3,3)`. Forces retain the computation precision of the actual gradients, and the graph count can include empty graphs.

Under the energy-dependence conditions above, when the scatter endpoints correspond to the position dependencies of the edge vectors and discarded edges have zero gradient with respect to the reported energy, the chain rule guarantees that these forces equal the negative position gradient of that energy. For example, those edges can be masked simultaneously during energy construction. If the energy has additional position dependencies, the corresponding gradient terms must also be assembled. If filtering removes edges that still have non-zero energy gradients, the assembled values can differ from the derivatives of the reported energy. Using an extended node domain and coordinate corrections must also follow the physical mapping declared by the task.

This composition is used for SeZM's conservative edge readout, with `create_graph` explicitly chosen by the caller. Stress volume and additional symmetrization are declared at the upper task layer.

## Orientations and Reductions of Source Readouts {#source-conventions}

Source networks can use different observable conventions on top of shared automatic differentiation. Each network entry point must also match its [Edge Frames](edge_frames.md) declaration.

| Source Route | Definition and Shape |
|---|---|
| NequIP/Allegro, MACE strain route | Negative position-gradient forces, negative strain-derivative virials; stress is negative virial divided by absolute volume, full `(B,3,3)` |
| Equiformer V3 energy-derivative route | Similar symmetric strain definition; periodic lattice shifts deform with current unit cell or explicit shifts |
| UMA energy-derivative route | Negative position-gradient forces; symmetric sum of position and unit-cell terms divided by absolute volume, row-major `(B,9)` |
| GGNN V1 edge route | `[receiver,sender]`; vector is sender minus receiver; add edge gradient to receiver and subtract from sender; outer product has vector first and gradient second; divided by signed volume |
| GGNN V2 edge route | Same edge orientation; outer product aggregated by node and graph, symmetrized, then divided by signed volume, row-major `(B,9)` |
| SeZM conservative edge route | Uses canonical orientation above; virial is negative gradient outer vector, split equally to both ends with coordinate correction support |

GGNN's `per_graph=True` preserves the graph domain by `natoms` lengths; when disabled, it sums over all nodes and broadcasts to the given unit cell. Its signed determinant flips sign when lattice row labels are fixed and only Cartesian coordinates are reflected, attaching an orientation sign to stress. O(3) physical stress verification must simultaneously declare the orientation handling of lattice bases and integer shifts.

UMA's returned energy can be a mean, whereas physical derivatives use `energy_part` without dividing by atom count:

$$
 E_{part,b}=\sum_{i:b(i)=b}e_i,\qquad E_{mean,b}=E_{part,b}/N_b.
$$

Node energies are aggregated in FP64, while the underlying model computation precision remains determined by the network. Stress from position and unit-cell terms uses

$$
 W_r=\sum_i(\partial E/\partial\mathbf r_i)\otimes\mathbf r_i,\qquad
 W_C=C^{\mathsf T}(\partial E/\partial C),\qquad
 \sigma=\operatorname{sym}(W_r+W_C)/|\det C|.
$$

Directly predicted forces and symmetric stresses are produced by corresponding representation heads and tensor readouts, with scaling and graph aggregation declared by the model. Their mathematical definitions follow the representation actions of the prediction heads; see [Tensor Readout](tensor_readout.md) for related interfaces.

## Statistical Readout for Denoising and Direct Forces {#denoising}

`DenoisingReadout` accepts explicit tensors without reading an input dictionary and returns a new dictionary with fixed output keys. In the SeZM composition, it restores normalized atomic energies, clean forces, and denoising vectors to physical outputs and training targets.

The constructor stores `type_std (T,1)` and scalar `force_scale` as persistent buffers, while graph accumulation precision is declared by `reduction_dtype`. Call inputs are energy `(N,1)`, clean and denoising vectors `(N,3)`, types and graph indices `(N,)`, boolean noise mask `(N,)`, `type_bias (T,1)`, and `type_keep (T,)`. Non-negative type values must lie within the table domain; negative types safely read row zero and are masked out by the atom mask. `type_keep` is converted to INT32 during computation and uses booleans or 0/1 when serving as a keep table.

Define safe type indices $\bar z_i=\max(z_i,0)$ and the valid atom mask $a_i=\mathbf1_{z_i\ge0}\,\operatorname{int32}(\mathrm{type\_keep}_{\bar z_i})$. Then

$$
 \widetilde e_i=a_ie_i,\qquad
 e_i^{phys}=\widetilde e_i\,[a_i\sigma_{\bar z_i}]+a_i\mu_{\bar z_i},\qquad
 \mathbf F_i^{phys}=s_Fa_i\widetilde{\mathbf F}_{i,clean}.
$$

The noise mask selects between clean and denoising branches only in the normalized force target, while physical `forces` uses the clean branch.

| Returned Key | Shape and Meaning |
|---|---|
| `atomic_energy`, `normalized_atomic_energy` | `(N,1)` physical and masked normalized energy |
| `total_energy`, `normalized_total_energy` | `(B,)`, each summed at its declared precision |
| `forces` | `(N,3)`, clean forces restored to physical scale |
| `normalized_forces` | `(N,3)`, normalized target selected by noise mask |
| `normalized_clean_forces`, `normalized_denoising_forces` | `(N,3)`, respective masked branches |
| `atom_mask` | `(N,)` INT32 valid atom mask |

`normalize_energy` and `denormalize_energy` process `(B,)` graph targets using the per-graph sum of atomic biases and the type-zero standard deviation. Force target methods divide or multiply by the global `force_scale`, respectively. Positivity and units of these statistics are guaranteed by the caller.

## Screened Pairwise Nuclear Potential {#pair-energy}

`ScreenedPairEnergy` combines nuclear charge lookup, screened Coulomb scalars, and receiver-node aggregation. Inputs are vectors `(E,3)`, canonical edges `(2,E)`, types `(N,)`, and `keep (E,)`, returning an `(N,1)` atomic energy tensor.

Each directed edge contributes half of the pairwise energy to its receiver node; see [Radial Physics Kernels](../primitives/radials.md#composition) for the pairwise formula. Distances take their norm in FP64 with a lower bound of `distance_floor`, and results are restored to vector precision. `real_type_count` distinguishes ordinary and extended types: table lookup first clamps negative types to zero, then subtracts the upper bound once from indices greater than or equal to that bound. All mapped indices must lie within the nuclear charge table domain, and lookup occurs before edge masking.

`keep` must be a boolean mask; only kept edges whose both endpoint original types are less than the upper bound contribute energy. Negative types satisfy this comparison, so if such an edge is kept it can still contribute type-zero energy; atom validity is declared by an upper-layer mask.

The module directly uses the passed mask, while cutoffs and extra atom validity are prepared by the upper layer. The nuclear charge table is a persistent buffer, and screening coefficients and physical constants are declared by constructor arguments.

## Interface Boundaries for Derivative Verification {#verification}

Physical losses may require third- or fourth-order derivatives of the energy. Verification should separately check outputs, geometric gradients, parameter gradients, and Hessian actions using the same energy reduction and unit-cell connections. Numerical consistency of evaluated outputs covers that output domain.

Autograd graphs and compilation policies are also subject to the support scope of specific execution backends. When higher-order derivatives are needed, the autograd execution policy of shared primitives can be explicitly selected. `None` gradients on structurally unconnected parameters versus materialized zero gradients under compilation may behave differently with optimizers and should be recorded according to actual parameter connectivity.

When source higher-order AD has limitations, the verification interface can apply convergent directional finite differences to actual source first-order gradients, fixing random numbers and preserving source parameters, states, and computation precision. Reference finite-difference precision and native analytical computation precision are declared separately; see [Conversion and Verification](../conversion/index.md) for specific configurations and reports.

## API {#api}

::: equitorch.nn.readouts.gradient.ForceStressOutput
::: equitorch.nn.readouts.physical_readout.ConservativeEdgeReadout
::: equitorch.nn.readouts.physical_readout.DenoisingReadout
::: equitorch.nn.readouts.physical_readout.ScreenedPairEnergy