# Converting Conditioned Backbones, Snapshots, and Dataset Physical Readouts

UMA conversion first determines the backbone's parameter state, then prepares graph and condition routing, and finally connects the required physical readouts. Live matrices, prepared snapshots, and expert coefficients have different parameter and derivative connections, so target construction must match the actual source object. Each layer's state can be registered in the same `ConversionSession`, while the full session and numerical observables record their respective scopes.

The source comes from the backbone, embeddings, experts, and output heads in the [FAIR-Chem UMA source](https://github.com/FAIR-Chem/fairchem/tree/125140562d1a4e1ec90e159729515145c7ed0871/src/fairchem/core/models/uma). The examples below run from the repository root in an independent Python process with that tree's `src` directory added to the search path. Fixed source configurations and model factories for eSEN are covered in [Converting Radial and Multi-Head Models](esen_models.md).

## Determining Actual Parameter States First {#state}

Backbone nodes have shape `(N,D,C)`, with $D=(L+1)^2$, one SO(3) canonical copy per degree, and even `C`. Local messages have shape `(E,D_M,C_{\rm local})`, with $D_M=\sum_l[2\min(l,M)+1]$. Source and target layers, channels, nonlinearities, and physical configurations are constructed by the caller under the same mathematical model.

`convert_weights` converts a UMA backbone or standalone `SO3_Linear` according to the actual target type. Larger compositions register the backbone via `map_backbone` and then connect readouts in the outer session. The source backend determines the target state policy.

| Source Backend | Source Preparation and Target Configuration |
|---|---|
| `ExecutionBackend` | Uses live matrices; target `so2_weight_state=live`, radial execution `serial` or `batched` |
| `UMASFastPytorchBackend` | Source has run `prepare_for_inference` and holds `_unified_radial_mlp`; target `radial_execution=snapshot`, `so2_weight_state=snapshot` |
| `UMASFastGPUBackend` | Snapshot conditions above, plus `target.aligned_execution=triton_l2` and `L=M=2` |

Live parameters participate in the current forward computation. `snapshot` consumes the actual radial and SO(2) values saved by the source; input gradients continue propagating through the saved matrices, while connections to the original `fc` parameters are defined by that branch. Original parameters, cached values, and `ready` states are registered separately during conversion. Buffers and refresh rules are covered in [Parameterization and Snapshots](parameter_state.md#scalar-snapshot), and fused aligned device/precision/channel domains in [Execution Notes](../nn/execution.md#aligned).

Plain scalar matrices use actual `(O,I)` parameters. The copy count for frequency `m` is `L-m+1`, and positive-frequency complex matrices are stored as `(2*mu_m*C_out,mu_m*C_in)` by real/imaginary output blocks, while the session organizes target flat weights by frequency. Expert matrices store `(P,O,I)`, where `P` is the number of experts. Their parameter identities and fixed states are verified alongside the report.

## Graphs, Physical Conditions, and Discrete Routing {#inputs}

`convert_atomic_data` returns an outer shallow copy of the source mapping, keeping continuous tensors as their original references. It negates `cell_offsets` into `unit_shifts`, generates single-graph membership if `batch` is missing, and counts `natoms` or `nedges` from existing node/edge membership when omitted. Caller-supplied `natoms` declares the total number of graphs, including empty graphs that must be preserved.

| Input or Prepared Result | Shape and Consumption |
|---|---|
| `pos`, `atomic_numbers` | `(N,3)` and `(N,)`, positions and atomic numbers within the model's table domain |
| `batch`, `natoms`, `nedges` | `(N,)`, `(B,)`, `(B,)`, graph row domain and node/edge counts |
| `edge_index`, `cell_offsets` | `(2,E)` and `(E,3)`, source edges and their lattice image coefficients |
| `cell`, `pbc` | `(B,3,3)` and `(B,3)`, lattice row vectors and periodic axes |
| `charge`, `spin` | Each `(B,)`, preserving actual physical conditions |
| `conditions` | Condition dictionary prepared per `condition_specs`, with category rows matching the encoding tables |
| `dataset_embedding_route` | `LabelRoute` declared by `dataset_mapping` |
| `graph_partition` | Contiguous node/edge row-domain plan prepared when `prepare_partition=True` |

When `otf_graph=True` and edges are absent, the shared `radius_graph` is used to build the graph. When matching source-specific neighbor caps or distance tie-breaking policies, inputs use that source's actual edge list. General graph preparation, species, and condition semantics are covered in [Data](../data/index.md) and [Input Fields](input_fields.md).

`to_reference_data` builds a mapping supporting the source's `get(key,default=...)`, writing `cell_offsets=-unit_shifts` when edges are present. Source message directions are the negative of canonical displacements, and both sides evaluate along their declared directions and representation bases.

When source dataset heads also read fields via attributes, this mapping can be organized using the actual `AtomicData.from_dict`. That source type requires fields such as `pbc`, `fixed`, and `tags`, and requires `pos`, `cell`, and `cell_offsets` to share the same FP32 or FP64 geometry dtype. The dataset example below uses this actual input object.

## From Live Backbone to Full Input Observables {#backbone}

The example below constructs a genuine source `eSCNMDBackbone` and matching target, converts parameters on the same precomputed graph, and checks node coefficients. Native nodes use the canonical real basis, and coordinate relations of source nodes are connected through a fixed basis plan.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem/src").resolve()))
from fairchem.core.models.uma.escn_md import eSCNMDBackbone as SourceBackbone
from equitorch.nn.models.fairchem import eSCNMDBackbone
from equitorch.convert.models.fairchem import convert_atomic_data,convert_weights,verify_conversion

configuration = dict(
    max_num_elements=10,sphere_channels=4,hidden_channels=5,lmax=2,mmax=2,
    cutoff=5.,edge_channels=3,num_distance_basis=4,num_layers=1,
    use_dataset_embedding=False,otf_graph=False,ff_type="spectral",
    regress_forces=False,direct_forces=False,
)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source = SourceBackbone(**configuration,radius_pbc_version=1,max_neighbors=20)
    target = eSCNMDBackbone(**configuration)
    conversion = convert_weights(source,target)
    raw = dict(
        pos=torch.tensor([[.1,-.2,.3],[.8,.2,-.1],[-.3,.9,.4]]),
        atomic_numbers=torch.tensor([1,6,8]),batch=torch.zeros(3,dtype=torch.long),
        edge_index=torch.tensor([[0,1,1,2,0,2],[1,0,2,1,2,0]]),
        cell=10*torch.eye(3)[None],cell_offsets=torch.zeros(6,3),
        natoms=torch.tensor([3]),nedges=torch.tensor([6]),
        charge=torch.tensor([0.]),spin=torch.tensor([0.]),
        pbc=torch.ones(1,3,dtype=torch.bool),fixed=torch.zeros(3,dtype=torch.long),
        tags=torch.zeros(3,dtype=torch.long),
    )
    graph = convert_atomic_data(raw,5.,condition_specs=target.condition_specs)
    verification = verify_conversion(source,target,graph,conversion=conversion)
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

`verify_conversion` compares `node_embedding` by default, with representation axis `1` and input variable `pos`. It constructs `FixedBasisRotation` for the native output and prepares source periodic fields via `to_reference_data`. The report records forward outputs, position gradients/HVPs, and—when `conversion` is provided—source parameter gradients and mixed terms.

When using `convert_output` standalone, the caller supplies `basis_change` matching the node layout. This entry point transforms coefficients only for the exact `node_embedding` field, while physical XYZ fields are returned according to each head's definition. Other embedding fields are specified via `convert_dataset_output(embedding_keys=...,basis_change=...)`, supporting both `Tensor` and single-field wrapper forms.

## Prepared Inference States {#prepared}

Continuing with `configuration` and `graph` from the previous example, the snippet below prepares the source into the fast PyTorch state and has the target snapshot consume the actually saved matrices and radial parameters.

```python
from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    prepared_source = SourceBackbone(
        **configuration,execution_mode="umas_fast_pytorch",
        radius_pbc_version=1,max_neighbors=20,
    )
    prepared_source.prepare_for_inference(
        None,InferenceSettings(
            activation_checkpointing=False,merge_mole=True,
            base_precision_dtype=torch.float64,
        ),
    )
    prepared_target = eSCNMDBackbone(
        **configuration,radial_execution="snapshot",so2_weight_state="snapshot",
    )
    prepared_conversion = convert_weights(prepared_source,prepared_target)
    prepared_verification = verify_conversion(
        prepared_source,prepared_target,graph,conversion=prepared_conversion,
    )
    assert prepared_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

Standalone SO(2) states can be converted via `convert_so2_module` re-exported by this module. Fixed saved values in snapshots and still-registered original parameters participate separately in the state report. Parameter updates, `state_dict` loading, and explicit refreshes follow their respective module lifecycles; their concrete semantics are covered in [SO(2) State Conversion](parameter_state.md#so2-snapshot).

## Dataset Aliases, Condition Tables, and Expert Heads {#datasets}

Backbone dataset embeddings and output-head routing declare their mappings separately. `map_dataset_embedding` and `convert_dataset_embedding` preserve independent `(1,C)` parameters for every source table name, including alias-key coordinates unused in the current forward pass. Labels are resolved during data preparation via `LabelRoute`, and the relation between aliases and actual parameter tables is covered in [Scalar Conditions](../nn/scalar_conditions.md).

Charge/spin encodings are checked by `check_charge_spin_embedding` for mathematical type and `rand` condition schema, while standalone commits use `convert_charge_spin_embedding`. Raw `charge`/`spin` are still consumed by physical balance constraints, and prepared category indices are placed in `conditions`. `lin` mode executes with the source's FP32 input arithmetic, so source and target parameter precision must match this branch.

Expert matrices combine via invariant coefficients

$$
 W_b=\sum_pa_{bp}W_p.
$$

In active expert backbones, `all`/`notso2` node projections are consumed segmented by source edges, and exact source conversion targets declare `node_partition=edges`. Expert counts, composition pooling, whether composition mean includes the initial zero sample, coefficient normalization, and stochastic sites are all verified against actual source policies. `composition_include_self` corresponds to that initial zero sample in the mean denominator. Shared definitions of partitions and expert parameters are covered in [Expert Modules](../nn/experts.md).

### Placing Backbone and Dataset Readouts in One Session

`convert_dataset_head` supports both shared and expert wrappers, while outer models register the backbone and head via `convert_dataset_model`. `output_domains` accurately declares whether each head field belongs to `graph` (`B` rows) or `node` (`N` rows). Source and target use unmerged coordinates, matching alias numbering, inactive expert slots, prefixes, reductions, and output wrappers together.

Continuing with `configuration`, `raw`, and the backbone imports from the first example, the snippet below builds an expert dataset readout using the source `Linear_Energy_Head`. `SourceDatasetModel` sequentially calls the original backbone and head, with inputs organized by source `AtomicData`. The native model reuses `DatasetExpertModel`.

```python
from torch import nn
from fairchem.core.datasets.atomic_data import AtomicData
from fairchem.core.common.registry import registry
from fairchem.core.models.uma.escn_md import Linear_Energy_Head as SourceEnergyHead
from fairchem.core.models.uma.escn_moe import DatasetSpecificMoEWrapper
from equitorch.nn.models.fairchem import Linear_Energy_Head,DatasetExpertHead,DatasetExpertModel
from equitorch.convert.models.fairchem import convert_dataset_model,to_reference_data

class SourceDatasetModel(nn.Module):
    def __init__(self,backbone,head):
        super().__init__()
        self.backbone,self.head = backbone,head

    def forward(self,data):
        current = AtomicData.from_dict(dict(data))
        return self.head(current,self.backbone(current))

registry.register_model("eqt_documentation_linear_energy")(SourceEnergyHead)
mapping = {"mol":"mol","mol_subset":"mol","solid":"solid"}
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_backbone = SourceBackbone(**configuration,radius_pbc_version=1,max_neighbors=20)
    target_backbone = eSCNMDBackbone(**configuration)
    source_head = DatasetSpecificMoEWrapper(
        source_backbone,"eqt_documentation_linear_energy",wrap_property=False,
        head_kwargs={"reduce":"sum"},dataset_mapping=mapping,
    )
    target_head = DatasetExpertHead(
        Linear_Energy_Head(target_backbone),
        dataset_mapping=mapping,output_domains={"energy":"graph"},wrap_property=False,
    )
    dataset_source = SourceDatasetModel(source_backbone,source_head)
    dataset_target = DatasetExpertModel(target_backbone,target_head)
    dataset_conversion = convert_dataset_model(dataset_source,dataset_target)
    dataset_graph = convert_atomic_data(
        dict(raw,dataset=["mol"]),5.,prepare_partition=True,
        condition_specs=target_backbone.condition_specs,
    )
    dataset_verification = verify_conversion(
        dataset_source,dataset_target,dataset_graph,conversion=dataset_conversion,
        outputs={name+"_energy": () for name in mapping},
        loss_key="mol_energy",energy_is_scalar=True,
    )
    assert dataset_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

`mol` and `mol_subset` can share the same parameter expert while output keys remain organized per dataset name. Shared-weight wrappers use `DatasetSharedHead` following the same output-domain contract. Full source states and merged exported parameter coordinates are declared by their respective model configurations; export rules are covered in [Expert Merging](../nn/experts.md).

## Standalone Physical Heads and Gradient Models {#physical}

`convert_energy_block` converts the scalar submodule inside the actual energy head, while graph `sum`/`mean` and full head fields are declared at the outer level. The `target` of `convert_linear_force_head` is the target `SO3_Linear` sublayer; native force-head wrappers containing `linear` pass their `linear` member when calling it. The physical XYZ readout for `l=1` is handled by that head's basis declaration.

`convert_stress_head` registers the scalar network and `l2_linear`, and the target produces `(B,9)` symmetric stress via fixed tensor reconstruction. Source heads and the meaning of reconstruction are covered in [Physical Outputs](../networks/fairchem.md).

### Preserving the Energy Graph and Physical Parameter Objectives

`convert_gradient_model` accepts a source composite exposing `backbone`/`head` and a matching `FairchemGradientModel`. The source `head` is an `MLP_EFS_Head` without `prefix` and with `wrap_property=False`. Each side's `head` and `backbone` share the same `regress_config` object, with matching `reduce`, regression flags, and actual scalar layer structure.

`MLP_EFS_Head`'s reported energy can be reduced by `mean`, while forces/stress come from its `energy_part` before dividing by atom count. Force evaluation in source eval mode consumes the energy graph, so differentiating further on the same graph requires a standalone energy callback. Below, this energy graph is reconstructed using the original `compute_energy` and its native counterpart, while forward physical quantities still come from the original head.

The parameter objective projects the declared energy and forces. To obtain actual source parameter derivatives, the callback enables `training` on the physical head during evaluation to retain the derivative graph and restores it afterward. Source second-order parameter observables use converged finite differences, while the native side uses analytic AD. The snippet below reuses `configuration`, `raw`, and the source import environment from the first example.

```python
from fairchem.core.models.uma.escn_md import MLP_EFS_Head as SourceEFSHead
from torch import nn
from equitorch.nn.models.fairchem import FairchemGradientModel
from equitorch.convert.models.fairchem import convert_gradient_model,to_reference_data

class SourcePhysicalModel(nn.Module):
    def __init__(self,backbone,head):
        super().__init__()
        self.backbone,self.head = backbone,head

    def forward(self,data):
        result = dict(self.head(data,self.backbone(data)))
        result["total_energy"] = result.pop("energy")
        return result

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    physical_configuration = dict(configuration,regress_forces=True,direct_forces=False)
    physical_backbone = SourceBackbone(
        **physical_configuration,radius_pbc_version=1,max_neighbors=20,
    )
    source_physical = SourcePhysicalModel(
        physical_backbone,SourceEFSHead(physical_backbone,wrap_property=False),
    )
    target_physical = FairchemGradientModel(eSCNMDBackbone(**physical_configuration))
    physical_conversion = convert_gradient_model(source_physical,target_physical)
    physical_graph = convert_atomic_data(raw,5.)
    from equitorch.convert.base.verification import (
        clone_data,parameter_gradient_check,required_output_objective,verify_pair,
    )
    from fairchem.core.models.uma.outputs import compute_energy as source_energy
    from equitorch.nn.models.fairchem.outputs import compute_energy as native_energy

    schema = {"total_energy": (), "forces": (-1,)}

    def prepare(positions,native):
        current = clone_data(physical_graph)
        current["pos"] = positions
        return current if native else to_reference_data(current)

    def energy_graph(module,positions,native):
        current = prepare(positions,native)
        embeddings = module.backbone(current)
        value = (native_energy if native else source_energy)(
            embeddings,module.head.energy_block,current["batch"],
            len(current["natoms"]),natoms=current["natoms"],reduce=module.head.reduce,
        )
        return {"total_energy":value if native else value[0]}

    def observable_objective(module,positions,native):
        previous = module.head.training
        try:
            module.head.training = True
            return required_output_objective(module(prepare(positions,native)),schema)
        finally:
            module.head.training = previous

    parameter_check = parameter_gradient_check(
        physical_conversion,source_physical,target_physical,
        variable=physical_graph["pos"],seed=819,
        reference_objective=lambda model,p: observable_objective(model,p,False),
        target_objective=lambda model,p: observable_objective(model,p,True),
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,parameter_hvp_projections=1,
    )
    physical_verification = verify_pair(
        source_physical,target_physical,variable=physical_graph["pos"],
        reference_call=lambda p: source_physical(prepare(p,False)),
        target_call=lambda p: target_physical(prepare(p,True)),
        reference_energy=lambda p: energy_graph(source_physical,p,False),
        target_energy=lambda p: energy_graph(target_physical,p,True),
        outputs=schema,loss_key="total_energy",energy_is_scalar=True,
        parameter_check=parameter_check,seed=819,
    )
    assert physical_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

This example organizes the source head's `energy` field into `total_energy` to match the native model. To compare other dataset names or embedding fields, first specify the corresponding schema and fixed basis, then plug into the generic `verify_pair`. Standalone energy callbacks, parameter objectives, and finite-difference configurations for this interface are covered in [Numerical Verification](verification.md).

## Choosing a Verification Entry Point {#verification}

Backbones use `fairchem.verify_conversion` with the default `node_embedding` observable. Physical outputs explicitly provide `outputs`, `loss_key`, and `energy_is_scalar`, and parameter checks are supplied via either `conversion` or explicit `parameter_check`. Models with standalone energy graphs, named embedding adapters, or source higher-order finite differences declare them through the generic callbacks shown above.

A complete state report describes parameter and fixed-value coverage, while a numerical report describes actual observables and derivative directions. Routing, stochastic edge frames, condition fields, and input precision during training participate in joint evaluation on both sides; further structural and row-domain definitions continue in [UMA Backbones and Multi-Task Networks](../networks/fairchem.md).

## API {#api}

::: equitorch.convert.models.fairchem.build_neighborlist
::: equitorch.convert.models.fairchem.convert_atomic_data
::: equitorch.convert.models.fairchem.to_reference_data
::: equitorch.convert.models.fairchem.convert_output
::: equitorch.convert.models.fairchem.convert_dataset_output
::: equitorch.convert.models.fairchem.convert_weights
::: equitorch.convert.models.fairchem.map_backbone
::: equitorch.convert.models.fairchem.verify_conversion
::: equitorch.convert.models.fairchem.map_dataset_embedding
::: equitorch.convert.models.fairchem.convert_dataset_embedding
::: equitorch.convert.models.fairchem.check_charge_spin_embedding
::: equitorch.convert.models.fairchem.convert_charge_spin_embedding
::: equitorch.convert.models.fairchem.convert_energy_block
::: equitorch.convert.models.fairchem.convert_dataset_head
::: equitorch.convert.models.fairchem.map_dataset_head
::: equitorch.convert.models.fairchem.convert_dataset_model
::: equitorch.convert.models.fairchem.convert_gradient_model
::: equitorch.convert.models.fairchem.convert_linear_force_head
::: equitorch.convert.models.fairchem.convert_stress_head
