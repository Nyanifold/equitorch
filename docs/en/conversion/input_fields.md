# Input Graphs, Spherical Harmonic Fields, and Source Conventions for Physical Constants

Rows and columns of model parameters carry well-defined meanings only after input species, graph domains, and coefficient orderings are fixed. Shared input utilities first concatenate geometry and discrete labels, source interfaces then interpret periodic fields and output coordinates, and checks on spherical harmonics and physical pair potentials connect these data conventions to the actual operators.

## Building Geometric Batches from Structure Frames {#geometry}

`atomic_geometries` accepts a `dict` or a sequence of structure frames. Each frame contains a non-empty floating-point `pos` `(N_b,3)` and a 1D integer `atomic_numbers`, and may optionally provide `cell` and `pbc`. `r_max` uses the same length unit as positions, and `neighborlist` provides the frame's local directed edges and periodic lattice shifts in lattice coordinates via

```python
edge_index, unit_shifts = neighborlist(pos, r_max, cell=cell, pbc=pbc)
```

The public `ase_neighborlist` satisfies this interface; the relationship between discrete graph preparation and continuous geometry is described in [Graph Processing](../data/processing.md#displacements).

The callback receives prepared `pos (N_b,3)`, `cell (3,3)`, and `pbc (3,)`. Positions and unit cells share the same device and geometry `dtype`, and `pbc` is a boolean tensor on that device. A single periodic flag in a frame input is expanded into three axis flags before invoking the callback.

The position device is determined by the first frame, and positions across all frames must reside on the same device. Geometry can be cast to the target `dtype`, while atomic numbers are moved to the position device, validated as positive integers within the covalent radius table range, and output as `int64`. `pbc` accepts a single flag or three axis flags. Periodic frames require `cell`; non-periodic frames use the identity unit cell when `cell` is omitted or has zero determinant.

Per-frame edge indices are offset by cumulative node counts, positions, atomic numbers, and graph memberships are concatenated, and geometry is evaluated as

$$
 v_e=r_{edge[1,e]}-r_{edge[0,e]}+s_eA_{batch(edge[0,e])},\qquad d_e=\|v_e\|_2
$$

The output is a new dictionary containing the following fixed keys:

| Field | Batch Shape |
|---|---|
| `pos`, `atomic_numbers` | `(N,3)`, `(N,)` |
| `cell`, `pbc` | `(B,3,3)`, `(B,3)` |
| `batch`, `ptr`, `natoms` | `(N,)`, `(B+1,)`, `(B,)` |
| `edge_index`, `unit_shifts` | `(2,E)` integer indices, `(E,3)` floating-point lattice shifts in geometry `dtype` |
| `edge_cell_shift`, `edge_vectors` | `(E,3)`, `(E,3)` |
| `edge_lengths`, `nedges` | `(E,1)`, `(B,)` |

Each frame itself must be non-empty, though a single frame may have zero neighbor edges. PyTorch `pos`/`cell` conversions and concatenations preserve actual AD connections, while the neighbor callback determines the discrete topology. The identity unit cell is the non-periodic geometry choice of this preparation entry point, and volume-dependent outputs are interpreted accordingly.

## Model Species Tables and Condition Fields {#typed}

`atomic_graphs` encodes `atom_types (N,)` on the batch above using an explicit `SpeciesTable`, and generates `node_attrs (N,T)` as one-hot encodings where `T` is the number of model species. Species ordering is declared globally by the model, and position-invariant type rows are interpreted by the same table.

`condition_specs` lists additional node/graph conditions. Each frame reads `spec.source_key or spec.name`; graph conditions are stacked across frames, node conditions are concatenated across nodes, and `prepare_conditions` is then invoked to write under the fixed outer key `conditions`, whose inner keys are model condition names. Continuous values adopt the geometry `dtype`/`device`, while categorical values are prepared according to their discrete ranges and offset rules.

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.processing import ase_neighborlist
from equitorch.convert.base.graphs import atomic_graphs

frames = [
    {"pos": torch.tensor([[0.,0.,0.],[.8,0.,0.]]), "atomic_numbers": torch.tensor([8,1])},
    {"pos": torch.tensor([[0.,0.,0.]]), "atomic_numbers": torch.tensor([1])},
]
data = atomic_graphs(
    frames, r_max=2., species=SpeciesTable((8,1)), neighborlist=ase_neighborlist,
)
assert data["ptr"].tolist() == [0,2,3]
assert data["atom_types"].tolist() == [0,1,1]
assert data["edge_vectors"].shape == (2,3)
```

Models that look up tables directly by atomic numbers use `atomic_geometries`, while type-indexed models use `atomic_graphs`. Preparation entry points generate only declared geometry, species, and condition fields; supervision targets are organized by dataset interfaces. Condition rules are documented in [Species and Conditions](../data/index.md).

## Source Periodic Fields and Current Geometry {#source-schema}

`reference_input` for NequIP/Allegro generates source `num_atoms` by taking differences of `ptr` when provided, and checks integer dtype, device, bounds, and actual graph counts of `batch`. Explicit `ptr` is required when `batch` is present; when both are absent, a single-graph count is generated from the number of position nodes. Existing `edge_vectors`/`edge_lengths` caches are removed from the source working dictionary so the source re-evaluates them from current positions. When `cell` is present, source `edge_cell_shift` uses lattice coordinates from canonical `unit_shifts`.

Precomputed graph sources in OCP/Fairchem use `cell_offsets=-unit_shifts`, `natoms` from differences of `ptr`, and `neighbors` counted by the graph membership of the first endpoint of message edges. Input preparation constructs the corresponding PyG `Data` while preserving continuous `pos`/`cell` tensors.

These names are interpreted according to their actual semantics in each framework. Canonical `edge_cell_shift` is a Cartesian offset; OCP position-derivative reconstruction additionally computes the lattice product in FP32 following source conventions before casting to position precision. Public model entry points connect to this format through `convert_atomic_data`, `reference_input`, or `to_reference_data`; see [Conversion Inputs, Parameter Coordinates, and State Commitment](index.md#inputs) for details.

## Spherical Harmonic Representations and Output Order {#harmonics}

`check_spherical_embedding` accepts an actual e3nn `SphericalHarmonics` or shared `SphericalHarmonicEmbedding` and returns an `IrrepsOrderPlan` mapping raw outputs to canonical storage. Checks include degree/multiplicity, normalization, input unit normalization, evaluation mode, and real-basis phase.

Shared sources additionally require `input_parity` and `cartesian_order` to match. e3nn sources adopt the target `cartesian_order=(2,0,1)` basis convention and verify actual `_ls_list` against raw output term ordering. An `SO(3)` target projects source parity labels to parity-free declarations, while degree, copies, and storage order still correspond item by item.

This function checks metadata and returns the layout plan. Input vectors, output coefficients, and corresponding space-group actions are defined in [Spherical Harmonics Interface](../primitives/spherical_harmonics.md).

## Scalar Weight Columns in Allegro {#tensor-embedding}

After checking SH and fixed output `dtype`, `map_tensor_embedding_order` verifies the output channel count, per-irrep weighting option, and weight column count of the actual `edge_weighter`. With per-irrep weighting enabled, source scalar projections are ordered as `(channel,raw_irrep_copy)`, and the target canonical `(channel,canonical_copy)` correspondence is absorbed into the trailing column axis of the first layer of `env_embed_linear`.

When per-irrep weighting is enabled and the column permutation is non-identity, this permutation is registered via `session.replace_identity`, while verifying matrix dimensions and the bias-free structure of the target. It connects separately to raw scalar fields and tensor channel counts at graph runtime; data field declarations are given in [Dictionary Contracts](../data/dictionary_contracts.md).

## Actual Nuclear Charges and Unit Constants in ZBL {#pair-potential}

`map_zbl` verifies `cutoff.p`, `model_dtype`, `per_atom_energy_field`, and the nuclear charge table length of the source ZBL module, then registers `atomic_numbers` and `_qqr2exesquare` separately.

$$
 \Delta e_i=\tfrac12\sum_{e:edge[0,e]=i}c(r_e/r_{c,e})V_{screened}(Z_s,Z_t,r_e).
$$

The nuclear charge table and actual Coulomb constant are transferred from source state, while the half directed-edge pair-potential contribution and energy field are defined by the composition. Input atom-type ordering, normalized distances, and existing atomic energies must satisfy the model graph contract; concrete arithmetic is given in [NequIP Pair Potential](../networks/nequip.md#readout).

## API {#api}

::: equitorch.convert.base.graphs.atomic_geometries
::: equitorch.convert.base.graphs.atomic_graphs
::: equitorch.convert.modules.spherical_harmonics.check_spherical_embedding
::: equitorch.convert.modules.spherical_harmonics.map_tensor_embedding_order
::: equitorch.convert.modules.pair_potential.map_zbl
