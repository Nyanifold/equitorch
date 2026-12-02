# Fairchem eSCN

`equitorch` reproduces the eSCN backbone, system energy, and direct force readout from a pinned Fairchem commit. Both the full network and named Hydra heads share the spherical backbone. The official reference entry point is the [eSCN model definition](https://github.com/FAIR-Chem/fairchem/blob/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/escn/escn.py).

## Graph Domain and Inputs

The native entry point uses explicit graphs. Row 0 of the edge list is the sending node, and row 1 is the receiving node.

| Field | Shape and Purpose |
|---|---|
| `atomic_numbers`, `edge_index` | `(N,)` atomic numbers, `(2,E)` directed edge list |
| `edge_vectors`, `edge_lengths` | optional `(E,3)` canonical edge displacements and `(E,)` or `(E,1)` edge lengths |
| `pos`, `edge_cell_shift` | reads `(N,3)` positions and optional Cartesian periodic shifts when precomputed displacements are absent; `unit_shifts` and `cell` may also be used |
| `batch`, `natoms` | `(N,)` node membership and `(B,)` graph counts used by energy heads |

Canonical displacements are receiver minus sender plus periodic shifts. The backbone uses the negated source direction when computing edge frames. Input conversion generates the edge list, edge lengths, and displacements via the source graph-building policy before passing them to the explicit graph entry point.

## Two-Endpoint Messages and Spherical Updates

Each edge first concatenates its two endpoints along the channel index. Letting $X_s,X_t$ denote the global coefficients of the sending and receiving endpoints, $R_e$ the edge's Wigner-D rotation, and $P_M$ the projection selecting locally retained frequencies, shared alignment computes

$$
 P_M R_e [X_s\mid X_t]
 = [P_M R_e X_s\mid P_M R_e X_t].
$$

The aligned endpoint features consume their respective radial gates and `SO(2)` weights. For positive frequencies, the real and imaginary bottlenecks each perform down-projection, radial gating, and up-projection before forming the complex linear result. After summing the two endpoint messages, `SiLU` is applied on the spherical grid of each resolution, followed by inverse alignment and summation onto receiving nodes.

Node states and aggregated messages are projected onto a common spherical grid, concatenated along channels at sampling points, passed through a three-layer scalar network, and projected back to each resolution's coefficients. The first block initializes node states with the result, and subsequent blocks perform residual addition. Multiple resolutions may declare separate angular momentum and local frequency upper bounds. Forward and inverse rotations reuse shared coordinate frames, and both inverse rotations and local grids use the source truncation scaling.

## Fixed Spherical Sampling and Task Heads

Final node coefficients are evaluated at $P$ fixed spherical points, and resolutions are concatenated along channels into `sphere_values (N,P,C_total)`. The backbone simultaneously returns global node coefficients and `sphere_points (P,3)`. Sampling vectors preserve the source density weights.

The energy head produces scalars per point and first averages over points per atom. Both the full-network head and Hydra's `sum` head sum atomic values per graph and multiply by $0.001$. Hydra's `mean` head directly takes the atomic mean. The direct force head outputs a scalar per point, multiplies by the corresponding sampling vector, and averages over sampling points to return `forces (N,3)`.

## Conversion and End-to-End Verification

Invoke the following entry points in a process that can import the pinned Fairchem source, where `reference` is a weight-loaded source model and `data` is the same source graph.

```python
from equitorch.convert.models.escn import convert_atomic_data, from_reference, verify_conversion

model, report = from_reference(reference)
native_data = convert_atomic_data(data, reference=reference)
outputs = model(native_data)
verification = verify_conversion(reference, model, data, conversion=report)
```

Weight conversion preserves parameters for both endpoints and both real/imaginary paths, reordering matrices according to each frequency's actual resolution-copy order. Fixed sampling vectors and spherical harmonic evaluation coefficients are migrated from source state. Verification fixes random numbers for the edge frames on both sides and compares reference vs. native outputs, position gradients, and HVPs. When the conversion report is passed, it also compares parameter gradients, mixed derivatives, and parameter HVPs in source parameter coordinates.

## API

::: equitorch.nn.models.escn.ESCN
::: equitorch.nn.models.escn.ESCNBackbone
::: equitorch.nn.models.escn.ESCNHydra
::: equitorch.nn.models.escn.ESCNEnergyHead
::: equitorch.nn.models.escn.ESCNForceHead
::: equitorch.convert.models.escn.from_reference
::: equitorch.convert.models.escn.convert_weights
::: equitorch.convert.models.escn.convert_atomic_data
::: equitorch.convert.models.escn.verify_conversion
