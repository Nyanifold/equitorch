# Graph Domain Preparation and Differentiable Geometry

Discrete connectivity and continuous geometry in graph networks have distinct lifecycles: graph construction determines the discrete edge domain, and once topology is fixed, differentiable geometry is computed along current coordinates; matrix tasks also declare orbital pair domains and their reverse relations. Depending on periodic boundary conditions, `equitorch.processing` distinguishes two graph-domain preparation paths:

- **Non-periodic systems (isolated molecules, clusters, etc.)**: Neither a unit cell `cell` nor periodic lattice shifts `unit_shifts` are needed (`pbc = (False, False, False)`). Construct `edge_index` directly via `molecular_radius_graph` or radius search; after fixing edges, compute differentiable edge vectors and lengths from position differences $\mathbf{r}_{t(e)} - \mathbf{r}_{s(e)}$, with gradients flowing only to atomic positions `pos`.
- **Periodic systems (3D crystals, 2D slabs/sheets, 1D chains)**: Search cross-lattice image edges `(edge_index, unit_shifts)` using `pbc` (3D: `(True, True, True)`; 2D/1D: `True` only along periodic axes and `False` along non-periodic axes) and unit cell matrix `cell` (via `prepare_edge_domain` / `ase_neighborlist`); once the graph and image indices are fixed, compute geometric quantities differentiable with respect to `pos`, `cell`, and strain via `edge_displacements`, `edge_geometry`, and `apply_graph_strain`.

## Directed Displacements and Periodic Images {#displacements}

Canonical edges are `edge_index=[src,dst]` (source node $s(e)$, target node $t(e)$). Depending on periodic boundary conditions, directed edge vectors $\mathbf{r}_e$ take the following forms (where $A_b = [\mathbf{a}_{1,b};\, \mathbf{a}_{2,b};\, \mathbf{a}_{3,b}] \in \mathbb{R}^{3\times 3}$ is the row-major unit cell matrix of graph $b$):

- **Non-periodic systems** (0D isolated molecules/clusters, `pbc = (False, False, False)`):
  $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)}$$
- **3D periodic systems** (3D crystals, `pbc = (True, True, True)`, $\mathbf{n}_e \in \mathbb{Z}^3$):
  $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + \mathbf{n}_e^{\mathsf T} A_{b(s(e))} = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + \sum_{k=1}^3 n_{e,k}\,\mathbf{a}_{k,b(s(e))}$$
- **2D / 1D mixed periodic systems** (integer images taken only along axes with `pbc[k] = True`, and $n_{e,k}=0$ along non-periodic axes):
  - **2D systems** (e.g. `pbc = (True, True, False)`):
    $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + n_{e,1}\,\mathbf{a}_{1,b(s(e))} + n_{e,2}\,\mathbf{a}_{2,b(s(e))}$$
  - **1D systems** (e.g. `pbc = (True, False, False)`):
    $$\mathbf{r}_e = \mathbf{r}_{t(e)} - \mathbf{r}_{s(e)} + n_{e,1}\,\mathbf{a}_{1,b(s(e))}$$

`pos` holds `(N,3)` Euclidean positions, `cell` stores lattice vectors as rows, and `unit_shifts` holds `(E,3)` lattice coordinates. `batch` gives each node's graph index, and both endpoints belong to the same graph. A reverse edge simultaneously swaps endpoints and negates the shift to represent the same image pair.

`edge_displacements` accepts one shift specification. Passing `cartesian_shifts` directly adds `(E,3)` Cartesian shifts; passing `unit_shifts` requires providing `cell` as well; omitting shifts returns position differences. Cartesian shifts are mutually exclusive with lattice shifts and unit cells, while lattice shifts and unit cells are provided as a pair. When selecting a non-default matrix execution mode or `lattice_dtype`, also supply lattice inputs. A single unit cell may be `(3,3)`, and batched unit cells `(B,3,3)`. `batch=None` declares a shared single unit cell, whereas multiple cells require explicit node memberships.

| Input | Storage Requirement | Output Matching |
|---|---|---|
| `pos` | Float `(N,3)` | Determines node domain and position-difference dtype |
| `edge_index` | `int64` `(2,E)` on same device as `pos` | Row 1 minus Row 0 |
| `cartesian_shifts` | Float `(E,3)` on same device | One actual shift per edge |
| `unit_shifts` | `(E,3)` on same device, `int32`/`int64` or supported float dtype | Multiplied by each edge's unit cell |
| `cell` | Float `(3,3)` or `(B,3,3)` on same device | Dispatched by shared declaration or source node's graph membership |
| `batch` | `int64` `(N,)` on same device as `pos` | Cell row index per node |

Floating-point lattice coordinates preserve their own dtype and gradients, whereas integer coordinates are cast to the cell's dtype during lattice multiplication. `lattice_dtype` casts per-edge unit cells and lattice coordinates to the specified floating-point dtype while keeping position differences in their own dtype. `einsum`, `sum`, and `matmul` express the same lattice action: `einsum` and `matmul` require matching dtypes for lattice multiplication operands, whereas `sum` uses elementwise multiplication promotion rules. Floating-point summation order follows the selected operation. `baddbmm` fuses position differences and lattice multiplication and requires all three operands to share the same dtype.

```python
import torch
from equitorch.processing import edge_displacements

pos = torch.tensor([[0.,0.,0.], [.8,.2,.1]], requires_grad=True)
edges = torch.tensor([[0,1],[1,0]])
cell = torch.eye(3, requires_grad=True)
shifts = torch.tensor([[1,0,0],[-1,0,0]])
vectors = edge_displacements(pos, edges, unit_shifts=shifts, cell=cell)
assert vectors.shape == (2,3)
```

`edge_geometry` computes `torch.linalg.vector_norm` over the same displacement interface, returning `(E,3)` vectors and `(E,)` lengths. It requires an explicit `batch` and casts `unit_shifts` to the device and dtype of `pos` before calling the displacement function. Higher-order derivatives at zero length are checked per operator contract. See [Edge Coordinate Frames](../nn/edge_frames.md) and [Spherical Harmonics](../primitives/spherical_harmonics.md) for edge frames and spherical harmonics entry points.

When a caller only needs periodic Cartesian shifts, `edge_periodic_shifts(edge_index,unit_shifts,cell,batch)` returns `(E,3)`, preserves derivatives with respect to floating-point lattice shifts and unit cells, and shares the lattice multiplication implementation with `edge_displacements`. Equiformer V3 uses it to maintain periodic offsets separately from current position differences. Stress computation can apply symmetric strain to both positions and unit cells of the same graph via `apply_graph_strain` before evaluating geometry along fixed edges.

## Constructing Neighbor Graphs {#neighbor-search}

`ase_neighborlist` processes a single structure using ASE's periodic image search. Input positions have shape `(N,3)`, with optional `(3,3)` `cell` and three `pbc` flags. Return values reside on the device of `pos`, containing `int64` `(2,E)` edges and integer-valued `(E,3)` lattice shifts. The shift tensor adopts the dtype of `pos` while representing integer lattice coefficients. Empty structures return empty edges and empty shifts.

Search executes on discrete CPU structures. Positions and unit cells are converted to detached NumPy values at the search boundary, and the resulting indices are then used on the original floating-point tensors for geometric computation. Hence neighbor changes are determined by discrete search, while derivatives with respect to positions and unit cells on fixed edges are preserved by `edge_displacements`.

`radius_graph` invokes single-structure search per structure according to explicit graph memberships and restores global node indices. It supports interleaved node orders and explicit empty graphs, with each graph independently using its own unit cell and periodicity flags.

```python
from equitorch.processing import radius_graph

batch = torch.tensor([0,0])
graph = radius_graph(pos, batch, num_graphs=2, cutoff=1.5)
assert graph["nedges"].shape == (2,)
assert graph["cell"].shape == (2,3,3)
```

| Interface | Required Inputs | Optional Inputs | Returned Dictionary |
|---|---|---|---|
| `radius_graph` | `pos`, `batch`, explicit non-negative graph count `B`, `cutoff` | `cell`, `pbc` | `edge_index`, `unit_shifts`, `nedges`, `cell`, `pbc` |

Output `nedges` is `int64` `(B,)` on the device of `pos`, `cell` is `(B,3,3)` with matching device and dtype, and `pbc` is `bool` `(B,3)` on the same device. Empty batches `N=B=0` are valid. Output edges are ordered by graph, preserving input node numbering within each graph. The function performs a radius query, while neighbor caps and other source search orders are declared by the corresponding network input preparation. When `cell` is omitted, `(B,3,3)` zero matrices are returned and periodicity flags default to `False`; periodic search requires an explicit unit cell. If a readout requires non-zero volume, supply a valid unit cell per that readout's interface.

Neighbor search uses ASE graph dependencies, whereas compiled forward execution uses the prepared discrete topology. Contiguous per-graph expert segments must also satisfy the ordering and count contracts of [GraphPartition](index.md#routes-and-partitions).

## Message Edges and Orbital Pairs {#matrix-pairs}

Local messages are governed by a cutoff neighbor graph, whereas off-diagonal matrix blocks are defined over a directed pair domain. Both domains are declared and prepared through the unified entry point `prepare_edge_domain`: it returns a shallow copy of the input preserving autograd connections to positions and unit cells, and validates and populates `atomic_numbers`, `batch`/`ptr`, `edge_index_key` (e.g. `edge_index` / `pair_index`), `shifts_key` (e.g. `unit_shifts` / `pair_shifts`), and optional `reverse_key` (e.g. `pair_reverse`).

| Field | Reading and Output |
|---|---|
| `pos`, `atomic_numbers` | Required (optionally accepts `atoms`), `(N,3)` float and same-device `int64` `(N,)` |
| `batch`, `ptr` | Optional node membership and contiguous molecule boundaries; defaults to a single graph |
| `edge_index_key`, `shifts_key` | Consumes precomputed indices if present; otherwise prepared via `complete` (`molecular_pairs`) or cutoff radius (`radius_graph` / `molecular_radius_graph`) |
| `cell`, `pbc` | Optional periodic geometry; `cell` is required whenever any periodic axis is `True` or non-zero shifts exist |
| `reverse_key` | Writes same-device `int64` reverse indices, overwriting any existing field of the same name |

When `complete=False`, periodic or uncapped neighbor graph construction uniformly uses `radius_graph`; when `complete=True`, `molecular_pairs(batch)` is called per non-periodic molecule to generate complete directed off-diagonal atom pairs (with optional `self_loops=True`). Periodic tasks may retain cross-cell image shifts where each triple `(src,dst,shift)` is unique and `(dst,src,-shift)` exists.

## Molecular Pairs and Independent Routing {#molecular-pairs}

`contiguous_batch` validates or populates `batch/ptr` for contiguous molecular segments. `molecular_radius_graph` invokes `torch_cluster` on CPU with the given radius, neighbor cap, and direction, preserving backend edge ordering. Use `molecular_pairs` when enumerating complete non-periodic pairs by endpoints, ordered by sender then receiver. Pre-existing indices can be independently verified for endpoints, graph membership, and periodic images using `validate_edge_domain`.

`reverse_edge_rows` finds the reverse of each row in a given edge table. `match_edge_rows` matches query edges against another index table: without shifts it matches $(s,t)$, and with shifts it distinguishes periodic images by $(s,t,\mathbf n)$. Enabling reverse matching changes the query key to $(t,s,-\mathbf n)$; identities in the reference table must be unique, and missing matches raise an error directly. QHFlow2 uses this operation to map matrix pairs to reverse message edges.

## Variable-Length Block Tensor Packing and Unpacking {#qhnet-matrix-plan}

`block_tensor_indices`, `pack_block_tensor`, and `unpack_block_tensor` provide bidirectional mapping between `packed` and `padded` views for general `[B, ...]` uniformly shaped padded tensors, supporting prefix lengths, outer-product per-axis masks, and full-dimension uniform masks; under full-width contiguous uniform shapes, `layout="packed"` takes a zero-copy `reshape(-1)` path.

For independent diagonal blocks `onsite (N, d, d)` and loop-free edge blocks `offsite (E, d, d)`, `pair_matrix_indices`, `pack_pair_matrix`, and `unpack_pair_matrix` further support slicing by per-node valid slots (or `node_mask` / `prefix_lengths`) and assembling into uniform-dimension batches `stack (G, D, D)`, heterogeneous variable-length full-graph `flat`, zero-padded `padded`, or block-wise `packed` views, as well as unpacking from compact labels back to sparse blocks and masks.

For a common block side length $D$, the linear source index of a single element is

$$
j=\mathrm{block\_id}\,D^2+\mathrm{row\_slot}\,D+\mathrm{column\_slot}.
$$

For a pair, $s$ is the column node and $t$ is the row node; in the QHNet setting, light elements ($Z\le 2$) pass slots `[0,1,3,4,5]` while other elements pass `0..13`, with common width `block_width=14`.

## Unified Graph-Domain Entry Point `prepare_edge_domain` {#prepare-edge-domain}

`prepare_edge_domain(data, cutoff=None, ...)` consolidates graph metadata standardization, neighbor graph construction, boundary validation, and reverse-edge indexing into a single entry point: it accepts a dictionary or graph object containing `pos`, `atomic_numbers` (with optional `atoms` alias), optional `batch`/`ptr`, `cell`/`pbc`, and precomputed edge fields, and returns a shallow-copied `dict` preserving autograd connections to the original tensors. If the input does not yet provide edge indices, it selects the graph-construction path based on `complete`—when `complete=True`, it calls `molecular_pairs` to generate non-periodic fully connected pairs (with optional `self_loops=True`); when `complete=False`, it builds the graph using a positive finite `cutoff` (`radius_graph` for periodic or uncapped neighbors, `molecular_radius_graph` for non-periodic finite neighbors). It then calls `validate_edge_domain` to verify endpoint and periodic-image consistency (optionally `contiguous=True` to populate `ptr` and `require_complete=True` to check full off-diagonal coverage), and writes `edge_index_key`, `shifts_key`, `reverse_key` (computed via `reverse_edge_rows`), and `nedges_key` as declared, allowing message-passing edges and matrix pair domains to share a single canonical preparation flow.

## API {#api}

::: equitorch.processing.ase_neighborlist

::: equitorch.processing.radius_graph

::: equitorch.processing.edge_displacements

::: equitorch.processing.edge_geometry

::: equitorch.processing.prepare_edge_domain

::: equitorch.processing.edge_periodic_shifts

::: equitorch.processing.symmetric_strain

::: equitorch.processing.apply_graph_strain

::: equitorch.processing.contiguous_batch

::: equitorch.processing.molecular_radius_graph

::: equitorch.processing.molecular_pairs

::: equitorch.processing.validate_edge_domain

::: equitorch.processing.match_edge_rows

::: equitorch.processing.reverse_edge_rows

::: equitorch.processing.block_tensor_indices

::: equitorch.processing.pack_block_tensor

::: equitorch.processing.unpack_block_tensor

::: equitorch.processing.pair_matrix_indices

::: equitorch.processing.pack_pair_matrix

::: equitorch.processing.unpack_pair_matrix

::: equitorch.processing.spin_matrix_to_irreps

::: equitorch.processing.irreps_to_spin_matrix
