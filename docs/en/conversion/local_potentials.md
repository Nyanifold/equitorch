# Converting Full NequIP and Allegro Potentials

Full potential conversion connects species tables, periodic edges, representation layouts, and parameter coordinates to the same energy function, and then checks position derivatives from that energy. NequIP's per-node directional convolution and Allegro's edge-tensor environment share common NequIP graph fields and physical wrappers, while linear/tensor-product layers and scalar readouts are mapped according to each model's actual module structure.

The source entries are the [NequIP Model Factory](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/model/nequip_models.py), the [Allegro Model Factory](https://github.com/mir-group/allegro/blob/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f/allegro/model/allegro_models.py), and their network components. The conversion modules are equitorch.convert.models.nequip and equitorch.convert.models.allegro, with standalone strided contraction mappings located in equitorch.convert.modules.strided.

## Preparing Graphs After Fixing Model Species {#input}

Both convert_atomic_data functions accept a single frame or a sequence of frames and call atomic_graphs with an explicit SpeciesTable and r_max. Outputs contain pos `(N,3)`, atom_types `(N,)`, node_attrs `(N,T)`, batch/ptr/natoms, as well as edge_index, unit_shifts, and current geometry. The species ordering is jointly defined with the parameter tables, and global table coverage is verified frame-by-frame during preparation.

build_neighborlist uses ASE primitive_neighbor_list, excludes zero-shift self-loops, and handles unit cells via complete_cell. Periodic inputs supply actual cell/pbc and return the edge table `(2,E)` along with integer-valued periodic lattice shifts `(E,3)` matching the dtype/device of positions.

Both networks interpret edge_index[0] as receiving centers and [1] as sending neighbors, with edge vectors pointing toward neighbors:

$$
 v_e=r_{edge[1,e]}-r_{edge[0,e]}+s_eA_{batch(edge[0,e])}.
$$

Canonical unit_shifts stores lattice coordinates, while edge_cell_shift stores Cartesian offsets. NequIP can simultaneously prepare graph conditions via condition_specs, writing canonical categories into conditions; Allegro's entry generates geometry and species fields.

## Connecting the Source and equitorch via the Same Graph {#schema}

model_input builds a new dictionary over a subset of fields, preserving pos, atom_types, edge_index, cell, pbc, batch, ptr, unit_shifts, and edge_cell_shift. NequIP additionally preserves conditions. Continuous tensors enter the model along their original references, and geometry is reconstructed from current coordinates.

reference_input likewise builds a working copy, removes existing vector/length caches, and computes source num_atoms from ptr differences. Inputs with batch supply ptr; when both are omitted, the input is treated as a single graph by node count. When cell is present, unit_shifts is passed as source edge_cell_shift, and the source subsequently computes lattice products itself.

NequIP's reference_input subtracts offset from canonical categories according to condition_specs to restore identically named source fields. The relationship among source labels, canonical categories, and actual embedding rows is explicitly defined by this schema. See [Input Graphs and Source Fields](input_fields.md#source-schema) for field devices, counts, and continuous connection rules.

## NequIP Paths and Producer/Consumer Coupling {#nequip}

NequIP's convert_weights plans mappings according to the actual named_modules paths of the source and target. The full network connects via GraphModel.model → ForceStressOutput.func → sequential energy network, where identically named source/target modules provide real representations, paths, conditions, and residual metadata.

The shared session handles scalar networks and corresponding mathematical states. Conversion further checks NodeTypeEmbed category names, offset, table size, width, and encoding order, as well as active resnet branches of ConvNetLayer.

Weighted u1u messages organize path columns and normalization ratios via ChannelwiseTPConversionPlan according to source TP instructions. The plan acts on the output axis of the final weight layer of the radial edge_mlp, while also supplying input copy correspondences to the subsequent linear_2. Gate output copy permutations act on the output parameter coordinates of linear_2 and self-connection sc.

Per-representation linears use LinearConversionPlan, and self-connection scalar FCTPs use ScalarBilinearConversionPlan. Type energy scale/shift are mapped by their actual multiplicative/additive coordinates, while scalar normalization constants, fixed angular states, and parameter sharing are connected by session classification and coverage checks.

$$
 \theta_{eqt}=T(\theta_{source}),\qquad
 f_{eqt}(\mathcal G;T\theta)=f_{source}(\mathcal G_{source};\theta).
$$

See [Linear / Tensor Product Maps](tensor_maps.md) for mathematical definitions of path ratios and copy columns, and [NequIP](../networks/nequip.md) for the network representation chain.

## Allegro Edge States and Strided Parameters {#allegro}

Allegro's convert_weights reads the actual source wrapper, locates its func energy chain, and uses model.func on the target. Conversion checks whether an analytical pair module is also present; the shared session verifies scalar networks, two-body embeddings, and spherical harmonic layouts, then registers explicit path mappings for each Contracter, and finally maps type energy affines.

check_invariant_embedding checks the invariant input width and flat scalar layout of the actual ProductTypeEmbedding or TwoBodySphericalHarmonicTensorEmbed. The SH output ordering and scalar projection columns of tensor embeddings are connected via the corresponding plan; see [Spherical Harmonic Weight Columns](input_fields.md#tensor-embedding).

ContracterConversionPlan requires matching independent channel counts, per-channel path-sharing options, and normalization declarations, converting source base blocks into canonical copies. When instructions=None, valid paths are enumerated, and repeated instructions are matched by their respective occurrence positions, with every independent source parameter receiving a corresponding column.

Let π(p) be the source column read by the p-th column of the target canonical parameters, and let f_o be the number of independent mathematical paths for the core output copy; then the parameter transformation is

$$
 w_{c,p}^{eqt}=\sqrt{f_{o(p)}}\,w_{c,\pi(p)}^{source}.
$$

When channels are shared, the c axis is removed so the actual target shape is `(P,)`, and `(C,P)` otherwise. Repeated instructions retain independent parameter coordinates and merge into the corresponding mathematical paths during execution. Fixed CG tensors are classified by the declared source/core plans, and numerical comparison checks actual module outputs.

map_contracter registers this mapping into an existing ConversionSession; convert_contracter creates and commits a session for a standalone module. See [Allegro](../networks/allegro.md#tensor-track) for paths and tensor row domains.

## Graph Input and Full Verification Examples {#example}

The example below uses the actual NequIP model factory and matching equitorch builder; the source package initializes its global precision configuration through its public interface.

```python
import torch
from nequip.model import NequIPGNNModel
from nequip.utils import torch_default_dtype
from nequip.utils.global_state import set_global_state
from equitorch.data import SpeciesTable
from equitorch.nn.models.nequip import build_simple_nequip_model
from equitorch.convert.models.nequip import convert_atomic_data,convert_weights,verify_conversion

set_global_state(allow_tf32=False)
config = dict(
    num_layers=1,l_max=1,parity=False,num_features=2,type_embed_num_features=2,
    r_max=3.,type_names=["H","C"],num_bessels=3,
    radial_mlp_depth=1,radial_mlp_width=4,avg_num_neighbors=2.,
    per_type_energy_scales=1.,per_type_energy_shifts=0.,
)
with torch_default_dtype(torch.float64):
    reference = NequIPGNNModel(seed=29,model_dtype="float64",**config)
    model = build_simple_nequip_model(**config)
conversion = convert_weights(reference,model)
data = convert_atomic_data({
    "pos":torch.tensor([[.1,.2,.3],[.9,-.1,.4],[-.3,.8,-.2]],dtype=torch.float64),
    "atomic_numbers":torch.tensor([1,6,1]),
},r_max=3.,species=SpeciesTable((1,6)))
verification = verify_conversion(reference,model,data,conversion=conversion)
assert conversion.complete
assert verification.fully_verified
```

The source and target are constructed at the same precision; species and configuration are fixed first, and numerical verification runs after state conversion. Standalone contractions can be evaluated following the same workflow.

```python
import torch
from e3nn import o3
from nequip.utils import torch_default_dtype
from allegro.nn._strided._contract import Contracter as SourceContracter
from equitorch.nn.models.allegro import Contracter
from equitorch.convert.modules.strided import convert_contracter
from equitorch.convert.base.verification import compare_tensor

irreps = o3.Irreps("1x0e+1x1o")
with torch_default_dtype(torch.float64):
    source = SourceContracter(irreps,irreps,irreps,mul=2)
    target = Contracter("1x0e+1x1o","1x0e+1x1o","1x0e+1x1o",mul=2)
report = convert_contracter(source,target)
x = torch.randn(4,4,2,dtype=torch.float64)
y = torch.randn(3,4,2,dtype=torch.float64)
indices = torch.tensor([0,2,1,0])
metric = compare_tensor(
    source(x.transpose(1,2),y.transpose(1,2),indices).transpose(1,2),
    target(x,y,indices),representation_axes=(-2,),atol=1e-11,rtol=1e-10,
)
assert report.complete
```

In the contraction example, reference features have shape `(E,C,D)` and target features have shape `(E,D,C)`, with edge/node endpoints read through the same indices. Both fixed CG tensors and parameters are generated in an explicit FP64 construction context.

## Physical Outputs and Verification Targets {#verification}

Physical energy and atomic energy are invariants, positions/forces transform as polar vectors, and stress/virial carry two Cartesian axes. Position gradients and HVPs are compared along corresponding dual axes, while scalar losses and parameter coordinates are connected via the declared representations and parameter mappings. The tensor contraction example carries the declared O(3) representation on its D axis, with C as independent channels.

Both convert_output functions return shallow copies of the outer dictionary, preserving energy, atomic_energy, forces, stress, and virial along original tensor references. Intermediate representation features declare layout conversions separately according to actual block order, copies, and mul_ir/ir_mul storage.

verify_conversion requires total_energy, atomic_energy, and forces by default. Each position probe clones inputs and clears vector/length caches; required forward calls invoke the full physical model, while input gradients and single-direction HVPs invoke the pure energy chain of func with sum(total_energy) as the objective.

When conversion is passed, automatic parameter checks verify parameter gradients and parameter-position mixed derivatives of the energy objective in source parameter coordinates. The number of parameter HVP directions defaults to zero in this callback configuration. When other scalar objectives or parameter Hessian directions are needed, pass parameter_check explicitly, which is mutually exclusive with the conversion argument. Additional stress/virial terms declare their two physical representation axes via outputs; see [Numerical Verification](verification.md) for verification scopes and budgets.

## API {#api}

::: equitorch.convert.models.nequip.build_neighborlist
::: equitorch.convert.models.nequip.convert_atomic_data
::: equitorch.convert.models.nequip.model_input
::: equitorch.convert.models.nequip.reference_input
::: equitorch.convert.models.nequip.convert_weights
::: equitorch.convert.models.nequip.convert_output
::: equitorch.convert.models.nequip.verify_conversion
::: equitorch.convert.models.allegro.build_neighborlist
::: equitorch.convert.models.allegro.convert_atomic_data
::: equitorch.convert.models.allegro.model_input
::: equitorch.convert.models.allegro.reference_input
::: equitorch.convert.models.allegro.check_invariant_embedding
::: equitorch.convert.models.allegro.convert_weights
::: equitorch.convert.models.allegro.convert_output
::: equitorch.convert.models.allegro.verify_conversion
::: equitorch.convert.modules.strided.ContracterConversionPlan
::: equitorch.convert.modules.strided.map_contracter
::: equitorch.convert.modules.strided.convert_contracter
