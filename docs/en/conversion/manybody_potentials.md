# Converting Many-Body Bases, Species, and Physical Outputs for MACE and GGNN

Parameters in many-body networks depend simultaneously on type rows, representation copies, CG paths, and symmetric coupling bases. Conversion reads these coordinates from actual source modules, links message producers, nonlinearities, and subsequent linears to the same parameter plan, and then verifies physical quantities according to each model's geometry and energy readout.

The MACE sources are models, blocks, and symmetric_contraction in [MACE Network Components](https://github.com/ACEsuit/mace/tree/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules). The GGNN sources are [EquFlash Source](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash) and [EquFlashV2 Source](https://github.com/SamsungDS/GGNN/tree/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2). The conversion entries are equitorch.convert.models.mace, equitorch.convert.models.ggnn, and equitorch.convert.models.ggnn_v2.

## MACE Graphs, Conditions, and Output Heads {#mace-input}

MACE's convert_atomic_data prepares geometry and one-hot node_attrs with an explicit SpeciesTable, writing additional conditions into conditions according to ConditionSpec. condition_specs_from_mace converts source embedding_specs—including atom/graph, continuous/categorical, width, offset, use_bias, and original field names—into an ordered schema.

heads is a model-level sequence of unique names. Raw per-frame head is a string defaulting to Default; unknown names select the last head per source rules, and canonical head is an integer tensor `(B,)`. Species and head orderings are prepared as declared by the source model.

build_neighborlist performs ASE search with FP64 geometry, using actual auxiliary search cells along non-periodic directions and removing true self-loops on the same node with zero periodic shift. Output edges are `[sender,receiver]`, and continuous model displacements are

$$
 v_e=r_{receiver(e)}-r_{sender(e)}+s_eA_{batch(sender(e))}.
$$

model_input selects pos, node_attrs, cell, pbc, batch, edge_index, unit_shifts, edge_cell_shift, head, ptr, and conditions to construct a new working dictionary.

reference_input maps pos to positions, computes Cartesian shifts from the current cell, and simultaneously passes source unit_shifts. Graph count is taken from the leading axis of cell, and ptr is regenerated from node counts via batch bincount. Categorical conditions subtract offset, graph-level continuous single scalars are restored from `(B,1)` to `(B,)`, and continuous tensors preserve their actual graph connections.

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.convert.models.mace import condition_specs_from_mace,convert_atomic_data,reference_input

specs = condition_specs_from_mace({
    "temperature":{"type":"continuous","per":"graph","emb_dim":2,"in_dim":1},
})
data = convert_atomic_data([
    {"pos":torch.tensor([[0.,0.,0.],[.8,.2,.1]]),
     "atomic_numbers":torch.tensor([1,6]),"temperature":300.,"head":"mol"},
    {"pos":torch.tensor([[0.,0.,0.]]),
     "atomic_numbers":torch.tensor([1]),"temperature":600.,"head":"unlisted"},
],r_max=2.,species=SpeciesTable((6,1)),condition_specs=specs,heads=["mol","bulk"])
source_input = reference_input(data,condition_specs=specs)
assert data["head"].tolist() == [0,1]
assert data["atom_types"].tolist() == [1,0,1]
assert source_input["temperature"].shape == (2,)
assert source_input["shifts"].shape == (2,3)
```

## MACE Interaction Paths and Matrix Coordinates {#mace-interaction}

convert_interaction matches an actual RealAgnosticResidualInteractionBlock, checks average neighbor normalization, and registers linear_up, linear, skip_tp, and radial networks. ChannelwiseTPConversionPlan defines convolution paths and output copies; the output columns of the final radial layer absorb this plan, and the input copies of the subsequent linear correspond to it.

Per-representation matrices use LinearConversionPlan, and scalar FCTP self-connections use ScalarBilinearConversionPlan. Full convert_weights targets the force_out.func energy chain and checks head order, interaction/product counts, condition/embedding readout topology, and type scaling configuration.

The MACE contract of the target physical wrapper includes stress_limit=1e10 and allow_unused=True. Actual source scale_shift buffers, atomic number tables, atomic energy baselines, radial frequencies/centers, distance transforms, and repulsion states are transferred according to their respective roles. See [MACE Network](../networks/mace.md) for construction and physical scales.

## Per-Order Weights and Exact U Bases of Symmetric Products {#product-basis}

map_product_basis checks use_agnostic_product and use_sc, registers product output linears, and then locates source symmetric contraction parameters by each output irrep and degree. The highest order uses weights_max and the rest are read from corresponding weights segments, converted by MaceContractionConversionPlan into target contraction_weights.segments.

Let the coupling bases of the source and target be U_s and U_t respectively; the parameter transformation ensures consistency of the corresponding polynomial coefficients:

$$
 U_t\theta_t=U_s\theta_s.
$$

The actual plan organizes each segment according to source U values, orders, input coordinates, target normalization, and parameter null spaces, while parameter dtypes and frozen states are preserved by the session. convert_product_basis commits the same mathematical mapping for standalone product blocks; see [Many-Body Parameter Bases](contractions.md) for detailed basis definitions.

convert_joint_embedding matches source GenericJointEmbedding and ScalarConditionEmbedding, checking the ordered schema, output width, and actual submodule structure. Invalid singleton paths where a source graph-level continuous vector condition has dimension greater than 1 raise ConversionError in this check. Full models also check source applicability domains according to active embedding readout/head selections.

## GGNN Consumes Pre-Built Source Graphs {#ggnn-input}

GGNN convert_atomic_data requires atomic_numbers, pos, edge_index, edge_vec, batch, natoms, and cell to already exist. edge_vec contains the actual periodic geometry from the source backend; conversion creates an outer shallow copy, writes atom_types using an explicit SpeciesTable, and preserves other tensors and graph counts.

Row 0 of the edge table is the receiver and row 1 is the sender, with displacements equal to sender minus receiver plus the source's actual periodic shift. Full edge_vec provides its explicit geometric meaning, while standalone cell_offsets on backends are used per their own conventions.

```python
import torch
from equitorch.data import SpeciesTable
from equitorch.convert.models.ggnn import convert_atomic_data

pos = torch.tensor([[.1,.2,.3],[.8,-.2,.5]],requires_grad=True)
edges = torch.tensor([[0,1],[1,0]])
prepared = dict(
    pos=pos,atomic_numbers=torch.tensor([1,6]),edge_index=edges,
    edge_vec=pos[edges[1]]-pos[edges[0]],batch=torch.zeros(2,dtype=torch.long),
    natoms=torch.tensor([2]),cell=torch.eye(3).unsqueeze(0),
)
data = convert_atomic_data(prepared,species=SpeciesTable((6,1)))
assert data["atom_types"].tolist() == [1,0]
assert data["edge_vec"] is prepared["edge_vec"]
```

species_row_order looks up the declared target species rows from source atomic numbers, verifying that the element sets match and form a bijection. This row permutation is used for node one-hot input linears as well as atomic energy shift/scale tables. GGNN supports explicit target type ordering, and all graphs are encoded according to the same table.

## Concrete Parameter Plans for Both EquFlash Architectures {#ggnn-weights}

equitorch.convert.models.ggnn.convert_weights dispatches a full session according to the actual EquFlash/EquFlashV2 type of the target, while ggnn_v2.convert_weights is the direct entry for V2. V1 requires unsymmetrized source stresses whereas V2 requires symmetrized stresses, and both verify the source per-graph/global reduction strategy.

V1 convolutions read e3nn TP instructions or cueq polynomials depending on the source execution structure. The explicit uvu metadata branch checks channels, single-copy angular inputs, and path bijections, and applicable flashtp sources also require the actual backend to be available. The final radial layer maps to core path weights, and the copy order of the subsequent self_interaction_2 is registered synchronously.

map_linear maps matrices and independent scalar biases according to actual source linear instructions, with input/output copy_order provided by nonlinearity or message plans. Gate value slots correspond on producer parameter columns, and output blocks correspond on subsequent consumer parameter columns.

V1 projected contractions map source weight and projection via ProjectedContractionConversionPlan, preserving redundant parameter coordinates. V2 uses the corresponding SymmetricPolynomial or cueq polynomial plan to connect many-body/bilinear branches; see [Symmetric and Projected Bases](contractions.md) for the underlying mathematics.

V2 also checks radial parameters, envelopes, spherical harmonic normalization, interaction/FFN counts, and actual architecture. RMS epsilon, centering, equilibrium statistics, and affine presence are matched item-by-item, with fixed statistic coefficients and per-copy affine parameters transferred in actual component order. SkipId up/down projections check full m components and target copy routing, while actual linear ParameterLists are concatenated per source instructions and converted.

## Output Dictionaries and Two Physical Readouts {#output}

| Source Output | MACE Connection | GGNN Connection |
|---|---|---|
| Graph energy | total_energy → energy, `(B,)` | energy, `(B,)` in batch mode |
| Atomic energy | atomic_energy → node_energy, `(N,)` | atomic_energy, `(N,1)` |
| Forces | forces, `(N,3)` | forces, `(N,3)` |
| Stress | stress, `(B,3,3)` | stress, row-major `(B,9)` |
| Virial | virial → virials, `(B,3,3)` | Per model output configuration |

MACE convert_output creates a new dictionary and checks for rename conflicts, with optional node_feats_layout converting mul_ir/ir_mul ordering across hidden segments. When node_feats needs to be compared, verify_conversion requires a pre-constructed segment layout moved to the output device. GGNN convert_output directly returns the passed mapping object.

MACE differentiates with respect to positions/strain and computes stress using absolute volume. GGNN differentiates with respect to edge_vec, assembles forces under sender-minus-receiver geometry, and normalizes the edge-vector/gradient outer product for stress by the signed unit-cell determinant, with V2 taking the symmetric part first. See [Physical Readout](../nn/physical_readout.md#source-conventions) for fields, signs, and graph lifetimes.

## Verification Endpoints and Parameter Objectives {#verification}

Graph/atomic energies are invariants, positions, edge displacements, and forces are polar vectors, and stress/virial carry two Cartesian axes. GGNN's flattened 9-component axis covers the full Cartesian matrix, so its L2 norm equals the Frobenius norm of that matrix. Input gradients/HVPs are interpreted along the dual axes of each actual independent endpoint.

MACE verify_conversion requires energy, node_energy, and all target-enabled derivatives by default, including the two representation axes of stress/virials. Each position probe clears geometry caches and invokes the model through the target's registered field namespace, while the source sets compute_force/compute_stress/compute_virials according to required fields. Pure energy callbacks are used separately for position gradients and single-direction HVPs.

The independent variable of GGNN verify_conversion is edge_vec. By default it requires energy, atomic_energy, and target-enabled forces/stress, and the pure energy callback reconstructs the energy function from node embeddings, edge embeddings, interactions, V2 FFN, and atomic reduction.

Node one-hot vectors in the local GGNN V1 source are explicitly cast to FP32, so actual source verification must match this input precision and its linear weight precision. V2 casts one-hot vectors to the dtype of the input linear weights, allowing FP64 depending on source parameter configuration. Numerical comparisons for both sources record their respective actual effective precisions.

When conversion is passed to either, automatic checks inspect parameter gradients of source energy and input-parameter mixed derivatives, with the default number of parameter HVP directions set to zero; custom objectives use parameter_check, and the two are mutually exclusive. See [Verification Reports](verification.md) for detailed scopes and handling of actual failures.

## API {#api}

::: equitorch.convert.models.mace.build_neighborlist
::: equitorch.convert.models.mace.condition_specs_from_mace
::: equitorch.convert.models.mace.convert_atomic_data
::: equitorch.convert.models.mace.model_input
::: equitorch.convert.models.mace.reference_input
::: equitorch.convert.models.mace.convert_joint_embedding
::: equitorch.convert.models.mace.map_product_basis
::: equitorch.convert.models.mace.convert_product_basis
::: equitorch.convert.models.mace.convert_interaction
::: equitorch.convert.models.mace.convert_weights
::: equitorch.convert.models.mace.convert_output
::: equitorch.convert.models.mace.verify_conversion
::: equitorch.convert.models.ggnn.convert_atomic_data
::: equitorch.convert.models.ggnn.convert_output
::: equitorch.convert.models.ggnn.species_row_order
::: equitorch.convert.models.ggnn.map_linear
::: equitorch.convert.models.ggnn.convert_weights
::: equitorch.convert.models.ggnn.verify_conversion
::: equitorch.convert.models.ggnn_v2.convert_weights
