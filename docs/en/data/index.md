# Graph Data, Species, and Conditions

Equivariant networks simultaneously consume spatial quantities, discrete labels, and graph memberships. Representation types determine the transformation laws of spatial quantities, discrete labels index rows of parameter tables, and graph memberships determine scopes for aggregation and condition dispatching. Data preparation should establish these three categories of objects before constructing geometry and features. `equitorch.data` provides key names, species tables, condition specifications, and graph partitions, while floating-point geometry and neighbor search interfaces live in `equitorch.processing`.

## Fields and Row Domains {#fields}

`AtomicDataDict` refers to a Python dictionary following these conventions. Each model declares through its interface which fields it reads, writes, and returns. `equitorch.data.keys` provides shared key constants, and `key_mapping` in constructors determines which actual keys are used by modules that support remapping.

| Field | Common Shape | Transformation and Purpose |
|---|---|---|
| `pos` | `(N,3)` | Euclidean positions; transforms under rotation, translation, and node permutation |
| `atomic_numbers` | `(N,)` | Positive integer atomic numbers; used as element IDs for direct table lookup |
| `atom_types` | `(N,)` | Zero-based row indices into the model's global species table |
| `edge_index` | `(2,E)` | Row 0 is `src`, row 1 is `dst` |
| `batch` | `(N,)` | Graph index to which each node belongs |
| `ptr` | `(B+1,)` | Segment boundaries for nodes arranged contiguously by graph |
| `cell`, `pbc` | `(B,3,3)`, `(B,3)` | Row-vector unit cells and periodicity flags |
| `unit_shifts` | `(E,3)` | Integer periodic lattice shifts bound to directed edges |
| `edge_vectors` | `(E,3)` | Directed Euclidean displacements including periodic shifts |
| `edge_lengths` | `(E,1)` | Scalar edge length convention in dictionaries |
| `node_features` | Declared by irreps and layout | Node representation coefficients |
| `edge_attrs`, `edge_embedding` | Declared by module | Equivariant edge attributes and invariant radial features |

Here $N$, $E$, and $B$ are the numbers of nodes, edges, and graphs respectively. Tensor functions and dictionary fields may use different explicit shapes—for example, `edge_geometry` returns `(E,)` edge lengths, while modules writing dictionary fields declare their storage format. When graph count is explicitly supplied, trailing empty graphs can be preserved.

Node types, edge indices, graph memberships, and integer periodic lattice shifts are discrete data. Positions, unit cells, and continuous conditions are floating-point quantities, and preparation and model calls preserve automatic differentiation connections according to their contracts. Rules for returning the original dictionary, shallow copies, or independent results are covered in [Dictionary Contracts](dictionary_contracts.md).

## Species Determine Parameter Tables {#species}

Atomic numbers denote chemical elements, whereas model types denote rows in parameter tables. A model fixes its species ordering at construction time, and the same ordering applies across all batches and training.

$$
\tau(Z_k)=k,\qquad 0\le k<T.
$$

`SpeciesTable` builds the model table in declared order using unique positive atomic numbers within the element table's supported range. `from_names` accepts element symbols, and `from_type_map` accepts a bijection from atomic numbers to types covering `0,…,T-1` contiguously. `encode` converts `(N,)` atomic numbers into `int64` type row indices on the same device during data preparation and verifies that every element is in the table. Empty node tensors yield empty encodings, while the table itself must declare at least one species.

```python
import torch
from equitorch.data import SpeciesTable, edge_type_pairs

table = SpeciesTable.from_names(["H", "C", "O"])
numbers = torch.tensor([8, 1, 1])
types = table.encode(numbers)                 # [2,0,0]
edges = torch.tensor([[1, 2], [0, 0]])
endpoint_types = edge_type_pairs(types, edges, num_types=3)
assert endpoint_types.shape == (2, 2)
```

`validate_atomic_numbers` validates positive atomic numbers and an exclusive upper bound for embedding tables. `validate_type_indices` validates model row indices in `[0,T)`, supports declared integer row shapes, and returns an `int64` tensor. Their device-side range assertions can enter compiled and exported computation graphs.

`edge_type_pairs` accepts `(N,)` or `(N,1)` node types on the same device as `edge_index` and returns `(2,E)` ordered along the two rows of `edge_index`. When an authoritative `provided` endpoint-type tensor is passed, only that tensor is consumed and validated for type range, with output on its device, and the other two arguments may be `None`. The row ordering of endpoint types and the definition of subsequent pairwise table indexing together form the parameter matching contract.

## Condition Scopes and Encoding {#conditions}

External field strengths, temperatures, charge classes, and dataset labels require declaring both their row domain and encoding method. `ConditionSpec` distinguishes node vs. graph scope via `scope`, categorical vs. continuous features via `kind`, and identifies the model-consumed condition key via `name`.

| Specification | Raw Shape | Prepared Shape | Data Type |
|---|---|---|---|
| Node categorical | `(N,)` or `(N,1)` | `(N,)` | `int64` |
| Graph categorical | `(B,)` or `(B,1)` | `(B,)` | `int64` |
| Node continuous | `(N,K)`, also `(N,)` when `K=1` | `(N,K)` | Declared float dtype |
| Graph continuous | `(B,K)`, also `(B,)` when `K=1` | `(B,K)` | Declared float dtype |

Each component of a continuous condition is treated as a spatial invariant. Directional conditions should enter embeddings with declared vector or higher-order irreps before coupling with network features. Graph-level conditions are dispatched to nodes via `batch` inside the model, while node-level conditions align directly with node rows.

`prepare_conditions` reads `values[spec.source_key or spec.name]` and returns a new dictionary keyed by `spec.name`. Each spec gives a unique model key, and node and graph counts are provided explicitly as separate arguments. `input_dim` is the prepared continuous feature width, and `embedding_dim` is the subsequent embedding width. Empty specs and zero-row domains are valid, and returned tensors reside on the target device.

```python
from equitorch.data import ConditionSpec, prepare_conditions

specs = [ConditionSpec(
    name="temperature", kind="continuous", scope="graph",
    input_dim=1, embedding_dim=16, source_key="T",
)]
conditions = prepare_conditions(
    {"T": torch.tensor([300., 450.])}, specs,
    num_nodes=5, num_graphs=2, device="cpu", dtype=torch.float32,
)
assert conditions["temperature"].shape == (2, 1)
```

Category offsets and integer truncation follow an explicit order: `offset_first` computes `trunc(q+offset)`, and `truncate_first` computes `trunc(q)+offset`, followed by zero-based table bounds validation. Continuous features preserve their tensor gradient connections across device and dtype conversions. See [Scalar Conditions](../nn/scalar_conditions.md) for condition embeddings and aliased parameter tables.

## Named Tables and Graph Partitions {#routes-and-partitions}

When multiple input labels share parameter tables, `prepare_label_route` builds a `LabelRoute` from a declared name mapping. It stores an immutable tuple of active table names together with `int64` `indices` selecting rows of that tuple per graph. The mapping applies one `mapping[label]` lookup, and mapped values must appear in the key set. Active tables include the targets selected in the current batch, ordered by declaration order of the mapping keys. Direct `LabelRoute` construction accepts `int32` or `int64` indices; the constructor validates structure, while consuming modules validate range, actual table names, and active status.

Graph experts and segmented readouts further require contiguous node and edge row domains. `prepare_graph_partition` reads `batch` and `edge_index` already ordered by graph, requires positive $B\ge 1$, and expects `batch` and `edge_index` as `int64` tensors on the same device. It stores node counts, edge counts, and membership tensors per graph, supporting fully empty batches with $N=E=0$.

$$
n_b=\sum_i\mathbf1_{b(i)=b},\qquad
E_b=\sum_e\mathbf1_{b(s(e))=b}.
$$

Node and edge counts on `GraphPartition` use immutable tuples, and memberships use `int64` tensors on the same device. Nodes are contiguous by graph, edges are contiguous by graph, and both endpoints belong to the same graph. Explicit empty graphs retain zero counts. `validate_nodes` checks the node domain, and `validate` additionally checks edge counts and per-edge graph membership, while intra-graph endpoint connectivity is given by the input `edge_index`. When edges are rewired within the same graphs while keeping node memberships, per-graph edge counts, and edge row memberships unchanged, the row-domain plan can be reused. If memberships, counts, row order, or device change, re-prepare the plan. Node-only readouts can use `prepare_node_partition`, which declares the same node domain and an empty edge domain.

```python
from equitorch.data import prepare_graph_partition

batch = torch.tensor([0, 0, 2])
edges = torch.tensor([[0, 1], [1, 0]])
partition = prepare_graph_partition(batch, edges, num_graphs=3)
assert partition.node_sizes == (2, 0, 1)
assert partition.edge_sizes == (2, 0, 0)
partition.validate(batch, edges)
```

These plans declare discrete row domains. Router coefficients and model features participate as floating-point tensors during forward execution, with gradients preserved by the corresponding composition modules. See [Scalar Conditions](../nn/scalar_conditions.md) for graph/node condition encoding and parameter table selection, and [Test Data and Fixtures](testing.md) for offline test loaders `load_mp`, `load_qm9`, and `load_all`.

## API {#api}

::: equitorch.data.SpeciesTable

::: equitorch.data.validate_atomic_numbers

::: equitorch.data.validate_type_indices

::: equitorch.data.edge_type_pairs

::: equitorch.data.ConditionSpec

::: equitorch.data.prepare_conditions

::: equitorch.data.LabelRoute

::: equitorch.data.prepare_label_route

::: equitorch.data.GraphPartition

::: equitorch.data.prepare_graph_partition

::: equitorch.data.prepare_node_partition
