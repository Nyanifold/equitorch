# Converting Conditioned Descriptors, Property Fitting, and Denoising Models

SeZM separates a single-domain equivariant descriptor, invariant property fitting, and physical readout into three boundaries. Conversion first determines the row domains of nodes and edges, then connects spherical parameter coordinates, scalar conditions, and statistics, and finally assembles either conservative or denoising readouts according to the active mode. This path also applies to networks that reuse the local message backbone and build separate scalar task heads.

The sources are [DescrptSeZM](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/descriptor/sezm.py), [SeZMEnergyFittingNet](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/task/sezm_ener.py), and [SeZMModel](https://github.com/deepmodeling/deepmd-kit/blob/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt/model/model/sezm_model.py) from DeepMD-kit. See [SeZM Network](../networks/dpa4.md) for mathematical composition, hidden representations, and initialization branches, and [Scalar Conditions](../nn/scalar_conditions.md#property) and [Physical Readout](../nn/physical_readout.md) for fitting and readout respectively. The examples here run from the project root and sequentially reuse objects from earlier sections; the source dependency must be importable in the current uv environment, and thread configuration can be set explicitly at process startup:

```bash
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
DP_INTRA_OP_PARALLELISM_THREADS=1 DP_INTER_OP_PARALLELISM_THREADS=1 \
uv run python your_conversion.py
```

## Declaring Local Node, Image, and Scatter Domains First {#domains}

Let B be the number of frames, where each frame has N_local local nodes, N_all nodes including periodic images, and N_scatter force scatter positions. The message indices of the descriptor always point to local nodes, while image coordinates determine only the displacement of that edge. A full conservative model can scatter geometric derivatives of the same message edge to another position domain.

| Entry | Source Inputs and Matching | Native Result |
|---|---|---|
| convert_inputs | extended_coord is `(B,N,3)` or `(B,3*N)`; types is `(B,N)`; edge_index is `(2,E)`, with shifts/masks aligned per edge row | Single-domain pos `(B*N,3)` and atom_types `(B*N,)`; message edges remain sender/receiver |
| convert_neighbor_inputs | nlist `(B,N_local,K)` padded with -1; extended_atype `(B,N_all)`; optional mapping `(B,N_all)` | Indices mapped to local owners; displacements use original image coordinates |
| convert_model_inputs | coord `(B,N_scatter,3)`, atype `(B,N_local)`; edge_index and edge_scatter_index are both `(2,E)` | Descriptor pos takes the first N_local rows of each frame; also writes scatter_positions, scatter_batch, and edge_scatter_index |
| convert_denoising_inputs | Extended coordinates/types and neighbor slots; optional input forces `(B,N_local,3)` or `(B,3*N_local)` | Local single-domain graph with force_input, noise_mask, and continuous conditions attached |

Source sparse displacements point from receiver to sender, and canonical displacements are their negation. For the same message edge in edge_index,

$$
 \mathbf v_e=-\mathbf r_e^{\rm source},\qquad
 \mathbf s_e=\mathbf v_e-(\mathbf x_{\rm receiver}-\mathbf x_{\rm sender}).
$$

The preparation function writes the second difference term into Cartesian edge_cell_shift to preserve periodic geometry. Single-domain preparation also writes batch, ptr, num_nodes, and edge_mask; prepared conditions are written when charges/spins are present, and node_seed_features is written when pre-generated initial force seeds are present. Types use the table rows of the entire model, so the source padding row ntypes remains a valid input; no per-frame re-indexing is performed.

The neighbor-slot descriptor removes padded slots, source-excluded type pairs, and out-of-range owner slots, and verifies that image types match their owners. It retains valid slots beyond the cutoff radius, as envelopes are computed by the descriptor. DeNS preparation additionally filters according to the source computation precision, get_sel/get_rcut, and sorting strategy, removes slots with squared distance at most 1e-10, and finally appends two placeholder edges with valid indices and mask=False. The two preparation paths therefore have their own explicit neighbor-selection semantics.

## Constructing Descriptors According to Source Execution Strategy {#descriptor}

`from_reference(source,input_mode="sparse")` corresponds to forward_with_edges; `input_mode="neighbors"` corresponds to the neighbor path. When there are no edges, sparse still passes through interactions, whereas neighbors skips environment/geometry initialization and interactions, keeping the initial schedule for hidden angular degrees. Callers must select the corresponding strategy during construction.

Let the final maximum angular degree of nodes be L_final. Hidden spherical representations have one canonical copy per angular degree and C independent channels, i.e., the direct sum `0+1+...+L_final` paired with C. The output dictionary is a shallow copy of the input, adding the invariant descriptor `(B*N_local,C)` and node_features `(B*N_local,(L_final+1)^2,1,C)`, where 1 is the global single-feature-group axis and the m axis follows the source fixed real-basis transform. The edgeless neighbor branch uses the initial angular degree declared above.

Below we directly construct a real source module. To ensure non-zero geometric derivatives are observed, the example assigns non-zero values to some terminal matrices; conversion preserves this actual state. Both source and target return identically named descriptor and latent outputs, with the full representation axis of the latter at -3. Input gradients use a common fixed covector on descriptor, while the parameter objective covers both declared outputs.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/deepmd-kit").resolve()))
from deepmd.pt.model.descriptor.sezm import DescrptSeZM
from equitorch.convert.models.dpa4 import (
    from_reference,convert_inputs,convert_neighbor_inputs,verify_conversion,
)

def make_descriptor():
    module=DescrptSeZM(
        ntypes=2,sel=4,channels=3,lmax=2,n_blocks=1,so2_layers=1,
        ffn_neurons=4,s2_activation=[False,False],n_radial=4,
        radial_mlp=[4],use_amp=False,random_gamma=False,precision="float64",
    ).cpu().eval()
    # Use non-zero terminal matrices so the example actually observes geometric gradients.
    with torch.no_grad():
        for name,parameter in module.named_parameters():
            if any(key in name for key in (
                "so3_linear_2.weight","post_focus_mix.weight","output_proj.matrix",
            )):
                parameter.normal_(std=.08)
    return module

torch.manual_seed(172)
source_descriptor=make_descriptor()
native_descriptor,conversion=from_reference(source_descriptor)
positions=torch.tensor([[0.,.1,0.],[.7,-.2,.3],[.2,.8,-.3]],dtype=torch.float64)
types=torch.tensor([[0,1,0]])
edges=torch.tensor([[1,2,0,2,0,1],[0,0,1,1,2,2]])
mask=torch.ones(6,dtype=torch.bool)

def source_call(module,x):
    descriptor,latent=module.forward_with_edges(
        extended_coord=x[None],extended_atype=types,edge_index=edges,
        edge_vec=x[edges[0]]-x[edges[1]],edge_mask=mask,
    )
    return {"descriptor":descriptor.reshape(3,3),"latent":latent}

def native_call(module,x):
    graph=convert_inputs(
        source_descriptor,extended_coord=x[None],extended_atype=types,
        edge_index=edges,edge_vec=x[edges[0]]-x[edges[1]],edge_mask=mask,
    )
    output=module(graph)
    return {"descriptor":output["descriptor"],"latent":output["node_features"]}

descriptor_verification=verify_conversion(
    source_descriptor,native_descriptor,positions,
    reference_forward=source_call,target_forward=native_call,
    outputs={"descriptor":(),"latent":(-3,)},loss_key="descriptor",
    energy_is_scalar=False,conversion=conversion,parameter_hvp_projections=1,
)
assert conversion.complete and descriptor_verification.fully_verified

# The neighbor-slot path must construct a target for its corresponding strategy and cannot mix in the empty-edge semantics of the sparse path.
native_neighbors,neighbor_conversion=from_reference(source_descriptor,input_mode="neighbors")
nlist=torch.tensor([[[1,2,-1],[0,2,-1],[0,1,-1]]])
neighbor_graph=convert_neighbor_inputs(
    source_descriptor,extended_coord=positions[None],extended_atype=types,nlist=nlist,
)
neighbor_output=native_neighbors(neighbor_graph)
assert neighbor_conversion.complete and neighbor_output["descriptor"].shape==(3,3)
```

The neighbor example demonstrates preparation, construction, and output shapes for the alternative strategy; derivative verification corresponds to the sparse source call above. Continuous coordinates and edge displacements remain connected during preparation, while discrete neighbors, types, and owners are not differentiated. If initial force seeds exist, they must simultaneously match D_initial, the single feature group, and C.

## Connecting Invariant Descriptors to Property Fitting {#fitting}

The fitting inputs are the descriptor d, graph-level fparam, and atom-level aparam, all invariant scalars. Graph conditions are broadcast by batch to local nodes, while atomic conditions correspond row-by-row to the same node. If the source defines means and inverse standard deviations, the actual network inputs include

$$
 \widetilde f=(f-\mu_f)\odot s_f^{-1},\qquad
 \widetilde a=(a-\mu_a)\odot s_a^{-1}.
$$

Conversion preserves the actually registered statistics, case conditions, default graph parameters, and type biases. Shared-type networks, per-type networks, film_first_network, atomic masking, and vacuum subtraction are checked against the source configuration. The two log-strengths of case FiLM modulation targets are stored independently, and projection matrices are transposed from source `(input,output)` to nn.Linear `(output,input)`; see [Fitting Composition](../nn/scalar_conditions.md#property) for matching auxiliary columns and descriptor slices.

The example below continues with the types from above. Source descriptor tensors are `(B,N_local,3)` and native ones are `(B*N_local,3)`; frame remains `(B,2)`, and atomic is flattened to `(B*N_local,1)` in the native interface. Since parameters and features are all scalars, the representation axes are declared empty.

```python
from deepmd.pt.model.task.sezm_ener import SeZMEnergyFittingNet

source_fitting=SeZMEnergyFittingNet(
    ntypes=2,dim_descrpt=3,neuron=[4,4],numb_fparam=2,numb_aparam=1,
    precision="float64",
).cpu().eval()
native_fitting,fitting_conversion=from_reference(source_fitting)
frame=torch.tensor([[.2,.4]],dtype=torch.float64)
atomic=torch.tensor([[[.1],[.2],[.3]]],dtype=torch.float64)
batch=torch.zeros(3,dtype=torch.long)

def source_fitting_call(module,x):
    result=module(x[None],types,fparam=frame,aparam=atomic,return_atomic_feature=True)
    return {"energy":result["energy"].reshape(3,1),
            "hidden":result["atomic_feature"].reshape(3,-1)}

def native_fitting_call(module,x):
    energy,hidden=module(x,types.flatten(),batch,1,frame=frame,atomic=atomic.reshape(3,1))
    return {"energy":energy,"hidden":hidden}

fitting_verification=verify_conversion(
    source_fitting,native_fitting,torch.randn(3,3,dtype=torch.float64),
    reference_forward=source_fitting_call,target_forward=native_fitting_call,
    outputs={"energy":(),"hidden":()},loss_key="energy",input_axes=(),
    conversion=fitting_conversion,parameter_hvp_projections=1,
)
assert fitting_conversion.complete and fitting_verification.fully_verified
```

## Physical Outputs and Derivative Endpoints of Conservative Models {#conservative}

Full conversion reads atomic_model.descriptor and fitting_net, preserving dens_fitting_net if present and the active mode. Both fitting nets share type_bias; ener adds the energy slice of the source out_bias without multiplying by out_std. DeNS additionally uses type_std and force_scale. The type mask determines actual energy contributions, while the analytical ZBL branch is handled by ScreenedPairEnergy, with constants, nuclear charges, real-type boundaries, and distance lower bounds all checked by conversion.

Let N_owned=B*N_local and N_force=B*N_scatter. The basic coordinates output by the conservative model are:

| Output | Shape and Role |
|---|---|
| atomic_energy, total_energy | `(N_owned,1)`, `(B,)`, invariants |
| atom_mask | `(N_owned,)`, valid contribution flag |
| atomic_features, structural_features | `(N_owned,H)`, `(B,H)`, invariant fitting hidden states |
| forces | `(N_force,3)`, physical XYZ vectors |
| atomic_virial, virial | `(N_force,3,3)`, `(B,3,3)`, transforms as R W R^T |

The source lower conservative entry creates an independent leaf tensor for edge displacements; native default derivatives=True shares the same edge derivative boundary. Specifying pos as the verification variable cannot recover an already-detached graph. When external geometric connections need to be inspected, native energy(graph) or derivatives=False preserves that call context, and the corresponding source endpoint should be declared separately.

Below we verify forward energies, forces, and virials, choosing the genuinely differentiable fparam as the input endpoint. Because the source eval force graph is not retained for second-order parameter differentiation, the parameter objective explicitly takes sum(total_energy); parameter gradients, mixed derivatives, and parameter HVPs all target this energy objective. fully_verified means only that all declared scopes passed.

```python
from deepmd.pt.model.model.sezm_model import SeZMModel as SourceSeZMModel
from equitorch.convert.models.dpa4 import convert_model_inputs

source_model=SourceSeZMModel(
    descriptor=make_descriptor(),fitting=source_fitting,type_map=["H","O"],
    use_compile=False,enable_tf32=False,
).cpu().eval()
native_model,model_conversion=from_reference(source_model)
model_inputs=dict(
    coord=positions[None],atype=types,edge_index=edges,
    edge_vec=positions[edges[0]]-positions[edges[1]],
    edge_scatter_index=edges,edge_mask=mask,fparam=frame,aparam=atomic,
)

def source_model_call(module,value):
    result=module.forward_lower(**dict(model_inputs,fparam=value),do_atomic_virial=True)
    return {
        "total_energy":result["energy"].reshape(-1),
        "atomic_energy":result["atom_energy"].reshape(-1,1),
        "forces":result["extended_force"].reshape(-1,3),
        "virial":result["virial"].reshape(-1,3,3),
        "atomic_virial":result["extended_virial"].reshape(-1,3,3),
    }

def native_model_call(module,value):
    result=module(convert_model_inputs(source_model,**dict(model_inputs,fparam=value)))
    return {key:result[key] for key in (
        "total_energy","atomic_energy","forces","virial","atomic_virial",
    )}

model_verification=verify_conversion(
    source_model,native_model,frame,
    reference_forward=source_model_call,target_forward=native_model_call,
    outputs={"total_energy":(),"atomic_energy":(),"forces":(-1,),
             "virial":(-2,-1),"atomic_virial":(-2,-1)},
    loss_key="total_energy",input_axes=(),conversion=model_conversion,
    reference_parameter_objective=lambda m,v:source_model_call(m,v)["total_energy"].sum(),
    target_parameter_objective=lambda m,v:native_model_call(m,v)["total_energy"].sum(),
    parameter_objective_description="sum(total_energy); source eval force graph is not retained",
    parameter_hvp_projections=1,
)
assert model_conversion.complete and model_verification.fully_verified
```

This example uses the same domain for message passing and scattering. Under periodic images, edge_index retains local row indices while edge_scatter_index points to actual force-domain positions; the e-th column of both index pairs still describes the same physical edge.

## Force Coordinates and Statistical Readouts in Denoising Mode {#denoising}

The force embedding and vector head of full SeZM connect to the backbone angular basis through a fixed Cartesian sign convention. Let S=diag(1,-1,1); the source lower input and output boundaries use

$$
 f_{\rm source}=Sf_{\rm physical},\qquad
 f_{\rm physical}=Sf_{\rm source},\qquad S^2=I.
$$

`to_reference_denoising_inputs` returns a shallow copy, reflecting only force_input when present. `from_reference_denoising_outputs` reflects only dforce, dforce_norm, clean_dforce_norm, and denoising_dforce_norm; all other values keep their original references. Both steps preserve autograd on continuous tensors. The full native model applies the same sign boundary internally, so its inputs and outputs directly use physical XYZ. Standalone head conversion defaults to the identity sign and follows its own declared coordinates.

DeNS preparation can accept fparam/aparam, writing frame_parameters and atomic_parameters respectively; noise_mask is flattened into local node boolean flags. The full model entry actively detaches positions, edge displacements, and their shifts, while keeping force_input and continuous conditions connected. In-place Legendre evaluation in the source ForceEmbedding restricts higher-order autograd on its input forces; below we verify the full chain using continuous graph conditions.

Switching the source mode creates a new head, so after switching we place the entire source on CPU again before running a new full conversion. The earlier conservative target remains an independent object from when it was constructed.

```python
from equitorch.convert.models.dpa4 import convert_denoising_inputs
from equitorch.convert.modules.denoising import (
    to_reference_denoising_inputs,from_reference_denoising_outputs,
)

source_model.set_active_mode("dens")
source_model.cpu().eval()  # Place the newly created head on the same device as well.
native_dens,dens_conversion=from_reference(source_model)
dens_inputs=dict(
    extended_coord=positions[None],extended_atype=types,nlist=nlist,
    force_input=torch.randn(1,3,3,dtype=torch.float64),
    noise_mask=torch.tensor([[True,False,True]]),fparam=frame,aparam=atomic,
)
field_pairs=(
    ("energy","atomic_energy",False),("energy_redu","total_energy",False),
    ("dforce","forces",True),("energy_norm","normalized_total_energy",False),
    ("atom_energy_norm","normalized_atomic_energy",False),
    ("dforce_norm","normalized_forces",True),
    ("clean_dforce_norm","normalized_clean_forces",True),
    ("denoising_dforce_norm","normalized_denoising_forces",True),
)

def source_dens_call(module,value):
    args=to_reference_denoising_inputs(dict(dens_inputs,fparam=value))
    raw=args["extended_coord"]
    result=module.forward_common_lower_dens(
        raw.to(module.global_pt_float_precision),args["extended_atype"],None,
        args["nlist"],args["extended_atype"][:,:3],args["fparam"],args["aparam"],
        module.reverse_precision_dict[raw.dtype],force_input=args["force_input"],
        noise_mask=args["noise_mask"],
    )
    result=from_reference_denoising_outputs(result)
    outputs={new:result[old].reshape(-1,3 if vector else 1)
             for old,new,vector in field_pairs}
    outputs["atom_mask"]=result["mask"].reshape(-1)
    return outputs

def native_dens_call(module,value):
    result=module(convert_denoising_inputs(source_model,**dict(dens_inputs,fparam=value)))
    outputs={new:result[new].reshape(-1,3 if vector else 1)
             for _,new,vector in field_pairs}
    outputs["atom_mask"]=result["atom_mask"].reshape(-1)
    return outputs

dens_schema={new:(-1,) if vector else () for _,new,vector in field_pairs}
dens_schema["atom_mask"]=()
dens_verification=verify_conversion(
    source_model,native_dens,frame,
    reference_forward=source_dens_call,target_forward=native_dens_call,
    outputs=dens_schema,loss_key="total_energy",input_axes=(),
    conversion=dens_conversion,parameter_hvp_projections=1,
)
assert dens_conversion.complete and dens_verification.fully_verified
```

forces is the physical clean branch. normalized_forces selects the clean or denoising normalized branch according to noise_mask; normalized_clean_forces and normalized_denoising_forces retain both branches simultaneously. Atomic energies are `(N_owned,1)`, graph energies are `(B,)`, and vectors are `(N_owned,3)`, with the comparison callback explicitly reshaping scalars into a common 2D layout. Configurations where DeNS and the analytical pair bridge are enabled simultaneously raise NotImplementedError.

Here the input endpoint remains fparam, and the parameter objective uses a common covector across all declared outputs. This is recorded separately from the energy-only parameter objective in the conservative example, and one cannot be inferred from the other. Errors follow [Numerical Verification](verification.md), taking the L2 norm over full representations at the worst sample/channel.

## Using Conversion Facilities at the Composition Layer {#composition}

The standard entry is from_reference, or convert_weights for an already-constructed target. When composing other models directly, build_fitting, build_model, and build_denoising only construct targets; the corresponding map functions register parameters, fixed states, and checked configurations inside the caller's ConversionSession, and finish performs unified validation and loading. This allows local messages, scalar fitting, and physical readouts to be reused within the same transaction.

Spherical parameters start from per-degree/focus linears, connect to same-frequency SO(2) linears and invariant radial kernels, and then enter message attention, FFN, and interactions. Fixed indices and inverse rotation scales read the actual source states; gate generators carry parameters, whereas pure Gate modules do not. Local weights, activations, frequency cutoffs, and optional projections must all agree—valid tensor shapes alone do not substitute for these configuration conditions.

When building custom networks from scratch, start from [Task Index](../guide.md) and select modules in the order [Local Message Composition](../nn/interactions.md), [Scalar Conditions and Fitting](../nn/scalar_conditions.md), and [Physical Readout](../nn/physical_readout.md). Data domains are first declared via [Graph Preparation](../data/processing.md), and weight coordinates are then linked by the conversion plan; the network body itself does not need to consume source fields or infer source layouts.

## API

::: equitorch.convert.models.dpa4.from_reference

::: equitorch.convert.models.dpa4.convert_weights

::: equitorch.convert.models.dpa4.convert_inputs

::: equitorch.convert.models.dpa4.convert_neighbor_inputs

::: equitorch.convert.models.dpa4.convert_model_inputs

::: equitorch.convert.models.dpa4.verify_conversion

::: equitorch.convert.models.dpa4.map_spherical_linear

::: equitorch.convert.models.dpa4.map_focus_gate

::: equitorch.convert.models.dpa4.map_local_linear

::: equitorch.convert.models.dpa4.map_radial_mixing

::: equitorch.convert.models.dpa4.map_edge_attention

::: equitorch.convert.models.dpa4.map_message_passing

::: equitorch.convert.models.dpa4.map_ffn

::: equitorch.convert.models.dpa4.map_interaction

::: equitorch.convert.models.dpa4_inputs.convert_denoising_inputs

::: equitorch.convert.modules.fitting.build_fitting

::: equitorch.convert.modules.fitting.map_fitting

::: equitorch.convert.models.dpa4_model.build_pair

::: equitorch.convert.models.dpa4_model.map_pair

::: equitorch.convert.models.dpa4_model.build_model

::: equitorch.convert.models.dpa4_model.map_model

::: equitorch.convert.modules.denoising.build_denoising

::: equitorch.convert.modules.denoising.map_denoising

::: equitorch.convert.modules.denoising.to_reference_denoising_inputs

::: equitorch.convert.modules.denoising.from_reference_denoising_outputs
