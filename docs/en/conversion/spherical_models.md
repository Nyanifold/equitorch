# Converting Spherical Matrices, Local Attention, and Physical Models

Converting spherical networks bridges three coordinate systems. Global features are stored by angular momentum and channel, local features are stored by frequency and source angular-degree copies, and full physical models additionally declare graph directions, geometric derivatives, and output heads. Conversion starts from per-degree matrices and organizes local attention, global feed-forward blocks, and physical readouts layer by layer within the same parameter session.

The sources are the [EquiformerV2 source](https://github.com/atomicarchitects/equiformer_v2/tree/d5ad4be729b56f74012ebb7f097f77c5b00a1004/nets/equiformer_v2) and [EquiformerV3 source](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3). The full models are `EquiformerV2_OC20` and `EquiformerV3_OC`; the former uses [OCP BaseModel](https://github.com/FAIR-Chem/fairchem/blob/f83d150b5fcb940b814f25043fb00914945b8708/ocpmodels/models/base.py), and the latter uses the Fairchem graph interface from its source tree. Code runs from the repository root, with source dependencies and module search paths configured per example.

## Determining Matrix Coordinates from Spherical Representations {#matrices}

Let the full maximum angular degree `l` be `L` and the retained local frequency upper bound be `M`. Global nodes have shape `(N,D,C)`, with $D=(L+1)^2$ when there is one canonical copy per degree. Local frequency `m` collects copies from all angular degrees that contain that frequency: $\mu_m=L-m+1$ for single-resolution, and for multi-resolution

$$
 \mu_m=\sum_r\mathbf1_{m\le M_r}\max(L_r-m+1,0),\qquad
 D_M=\mu_0+2\sum_{m>0}\mu_m.
$$

Independent channels `C` are declared separately from these angular-degree copies. The relationships between source matrices and native parameters are as follows.

| Role | Source and Target Coordinates |
|---|---|
| SO(3) per-degree linear | Source `(L+1,C_out,C_in)`; `expand_index` specifies the matrix row read by each representation component; the session orders by actual degree rows and flattens into `PerIrrepLinear` |
| SO(2) zero-frequency | Real matrix `(mu_0*C_out+S,mu_0*C_in)`, where `S` is the total width of extra scalar outputs |
| SO(2) positive-frequency complex linear | Matrix `(2*mu_m*C_out,mu_m*C_in)`, storing the real matrix `A` followed by the imaginary matrix `B` along the output axis |
| SO(2) positive-frequency real linear | Matrix `(mu_m*C_out,mu_m*C_in)`, where cosine and sine share the same real matrix |

Copies and channels combine into matrix indices via `copy*C+channel`. Positive-frequency arithmetic is $\widetilde y_m=(A_m+iB_m)\widetilde x_m$, and zero-frequency may include a bias. General representation linears and external weight conditions are covered in [Per-Representation Linears](../primitives/linears.md); this page handles the state coordinates of these matrices in actual source compositions.

### Choosing a Conversion Entry Point

`convert_equiformer_module(reference,target,generation=...,kind=...)` is the shared standalone entry point. `generation` takes architecture generation `2` or `3`, `kind` takes `so3`, `so2`, `attention`, `ffn`, or `transformer`, and single positive-frequency `so2_m` uses generation `3`. Each architecture's `convert_weights` selects either a standalone linear or a full model according to the actual target type, while composite blocks use `convert_attention`, `convert_ffn`, and `convert_transformer`, respectively.

The caller first constructs a matching target, and conversion returns a `ConversionReport`. The report covers actual source parameters and fixed states and stores differentiable coordinate mappings. Sessions, standard commit rules, and shared-parameter rules are covered in [Conversion Overview](index.md#planning).

The example below loads a single positive-frequency matrix directly from the source file. The second axis of input `(E,2,mu_m*C_in)` holds cosine/sine, and the output has shape `(E,2,mu_m*C_out)`. In this example `m=1` and `L=2`, so `mu_m=2`.

```python
from pathlib import Path
import importlib.util
import torch
from equitorch.nn.models.equiformer_v3 import SO2MLinear
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.verification import compare_tensor
path = Path("references/equiformer_v3/experimental/models/equiformer_v3/so2_ops.py")
spec = importlib.util.spec_from_file_location("source_ev3_so2", path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
source = module.SO2MLinear(1, 2, 3, 2, 2).double()
target = SO2MLinear(1, 2, 3, 2).double()
conversion = convert_weights(source, target)
x = torch.randn(4, 2, 4, dtype=torch.float64)
metric = compare_tensor(source(x), target(x), representation_axes=(-2,), atol=1e-12, rtol=1e-10)
assert conversion.complete

from equitorch.convert.base.verification import verify_module_conversion
verification = verify_module_conversion(
    source,target,x,conversion=conversion,
    reference_forward=lambda module,value: {"features": module(value)},
    target_forward=lambda module,value: {"features": module(value)},
    outputs={"features": (-2,)},loss_key="features",
    energy_is_scalar=False,input_axes=(-2,),
)
assert verification.fully_verified
```

`concat_outputs=False` returns two `(E,1,mu_m*C_out)` tensors. Full `SO2Linear` uses `(E,D_M,C)`, returning a tuple of coefficients and extra scalars when `extra_m0` is declared; a zero-width extra output still has shape `(E,0)`. Canonical copies and representation axes jointly determine how input gradients are compared; the example records the maximum representation L2 across complete real frequency pairs.

## Absorbing Local Coordinate Differences into Parameter Boundaries {#coordinates}

Let the source local input be $x_s=T_{\rm in}x_n$ and the target output be $y_n=T_{\rm out}y_s$. Here $T$ denotes the fixed copy permutations and constant scales actually declared, so the corresponding linear coordinates satisfy

$$
 W_n=T_{\rm out}W_sT_{\rm in},\qquad b_n=T_{\rm out}b_s.
$$

This relation simultaneously connects the radial weights produced by the previous layer and the local values consumed by the next layer, aligning output rows and subsequent input columns under the same copy semantics.

`map_ev2_so2` reads the actual `mappingReduced.to_m` and `m_size`. The source mapping must completely select the declared coefficients, with cosine and sine copy orders paired consistently. This mapping acts on zero-frequency matrix rows/columns, positive-frequency real/complex matrices, and the output rows of the final radial layer, while extra zero-frequency slots retain their positions. Standalone SO(2) compositions support multi-resolution, whereas the full `EquiformerV2EnergyModel` uses a single-resolution node chain.

`map_ev3_frame_coordinates` reads `wigner_index_to_m_array` and `wigner_inv_rescale` from each source rotation object. Their shapes are `(D_M,D)` and `(1,D,D_M)`, respectively, and the inverse factors must be finite, nonzero, and shared within each frequency pair. Input local matrices permute their columns, while output local matrices permute their rows and absorb the source-to-native inverse factor ratio. Initial zero-frequency radial producers and non-degree-parameterized radial gates synchronize their row ordering accordingly.

Full V3 model conversion composes these boundary mappings in the outer session. Standalone local matrix conversion evaluates in its own input coordinates, and representation matrices prepared by the caller must still match that local layout. The mathematical relations for matrix generation, truncation, and lifting back are covered in [Edge Coordinate Frames](../nn/edge_frames.md).

## Connecting Matrices to Attention and Feed-Forward Blocks {#blocks}

Between the two SO(2) mappings of local attention lie scoring, scalar gates, or grid nonlinearities, followed after the second mapping by inverse rotation, target reduction/aggregation, and per-degree projection. Conversion places the radial network, both local matrices, and the output projection into the same session, and verifies how extra zero-frequency slots are consumed by the scoring and gate branches.

| Standalone Composition | Multi-Input Alignment for Native Forward |
|---|---|
| V2 attention | `x` `(N,D,C_in)`, atomic numbers `(N,)`, radial `(E,I)`, edges `(2,E)`, matrices `(E,D_M,D)` and `(E,D,D_M)` |
| V3 attention | Endpoint atomic numbers each `(E,)`, in the same edge order as radial and geometry; other spherical inputs as above, with optional envelope `(E,1)` |
| Transformer | Corresponding attention inputs, plus node `batch` `(N,)`, explicit graph count, and residual configuration |
| Global FFN | `(N,D,C_in)` to `(N,D,C_out)`, using the selected nonlinearity between two per-degree matrices |

Spherical submodules in the V2 source hold coefficients via `SO3_Embedding`, whereas native modules accept tensors directly. V3 FFN consumes spherical tensors directly. Standalone module comparison requires organizing objects according to the source entry point and connecting both forward passes along the same matrices and edge rows.

`convert_ffn` verifies valid scalar/grid branches and maps both per-degree linears. The example below uses the gated branch, where source and native share the `(N,4,C)` spherical layout.

```python
import torch
from references.equiformer_v3.experimental.models.equiformer_v3.transformer_block import FeedForwardNetwork as SourceFFN
from equitorch.nn.models.equiformer_v3 import FeedForwardNetwork
from equitorch.convert.models.equiformer_v3 import convert_ffn
from equitorch.convert.base.verification import verify_module_conversion

configuration = dict(
    num_in_channels=2, num_hidden_channels=3, num_out_channels=2,
    lmax=1, mmax=1, grid_resolution_list=None,
    activation="gate", use_grid_mlp=False, dropout=0.,
)
source_ffn = SourceFFN(**configuration).double()
target_ffn = FeedForwardNetwork(**configuration).double()
conversion = convert_ffn(source_ffn, target_ffn)
verification = verify_module_conversion(
    source_ffn, target_ffn, torch.randn(3,4,2,dtype=torch.float64),
    reference_forward=lambda module,x: {"features": module(x)},
    target_forward=lambda module,x: {"features": module(x)},
    outputs={"features": (-2,)}, loss_key="features", conversion=conversion,
    energy_is_scalar=False, input_axes=(-2,),
)
assert conversion.complete and verification.fully_verified
```

`convert_transformer` connects residual shortcuts and dropout outside these subblocks. Probabilities, actual call sites, cosine/sine sharing, and scalar slots are defined in [Stochastic Composition Checks](stochastic.md), and numerical comparisons under training replay the same random paths. Fixed grid matrices and sampling normalization reuse [Grid Mapping](grid_fields.md).

The non-grid `sep_s2` FFN branch in the V3 source has an actual reshape bug when hidden channels exceed 1, and conversion checks against that valid domain. Both sources' SwiGLU `memory` activation is also rejected when invoked from a non-grid parent, matching the actual source behavior. Valid `grid_mlp` memory configurations are verified by their mathematical activation and scalar subtrees. Supported source configuration scopes and numerical reports are recorded separately.

## Graphs, Directions, and Continuous Geometry {#geometry}

Full models use the same canonical graph. `convert_atomic_data` first passes structure frames to shared atomic-graph preparation and then constructs continuous displacements using actual OCP FP32 lattice multiplication.

| Canonical Field | Shape and Meaning |
|---|---|
| `pos`, `atomic_numbers` | `(N,3)` and `(N,)`; global atomic numbers must lie within the model's lookup domain |
| `batch`, `ptr` | `(N,)` and `(B+1,)`, graph membership and explicit graph boundaries |
| `cell`, `pbc` | `(B,3,3)` and `(B,3)`, lattice row vectors and periodic axes |
| `edge_index`, `unit_shifts` | `[source,target]` of shape `(2,E)`, and `(E,3)` integer-valued periodic lattice shifts |
| `edge_cell_shift`, `edge_vectors`, `edge_lengths` | `(E,3)` Cartesian shifts, `(E,3)` canonical displacements, and `(E,1)` distances |

The canonical displacement is

$$
 \mathbf v_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}
       +\mathbf n_e A_{b(s(e))}.
$$

Positions may use FP64 precision, while the lattice product in the source definition is still evaluated in FP32 and then cast to the position precision. Position probes recompute these continuous fields from the current variable on each call. Frame concatenation, unit cell, and periodic input rules are covered in [Input Graph Preparation](input_fields.md#geometry).

`to_reference_data` builds a PyG `Data` object for the actual source. `pos`, `atomic_numbers`, `batch`, `ptr`, `edge_index`, and `cell` reference the canonical tensors, with `natoms=diff(ptr)`, `cell_offsets=-unit_shifts`, and `neighbors` counted by the graph of the first endpoint. The source OCP graph interface returns the negated canonical displacement, and the native source-frame policy handles this orientation inside the model.

The full V2 source uses `random_detached`. The V3 direct-output source uses `random_detached`, while the gradient source uses `random_masked`, matching `lattice_dtype=torch.float32`. Both sides must be constructed with matching maximum degree, retained frequencies, layer counts, average node count, and initial degree scaling. V2 also reads the actual fixed Gaussian width coefficients and output count from the source, and the target can declare the corresponding radial module via `distance_expansion_factory`.

## Full Source Models and Physical Outputs {#models}

The two examples below construct the actual full source classes and matching native models. The V2 example sets the search path of `ocpmodels.models` to the source `models` directory and then loads the actual `BaseModel`, graph builder, and network via standard imports. The V3 example adds its source Fairchem `src` directory to the module search path. Each example is suited to run in an independent Python process.

### Energy and Direct Forces

The full V2 source model returns energy or an `(energy, forces)` tuple, which `run_reference_model` organizes into canonical outputs. Source Wigner allocation uses Torch's default dtype, so FP64 comparisons run in a construction and evaluation context with matching default precision.

```python
import importlib
from functools import partial
from pathlib import Path
import sys
import types
import torch
from equitorch.nn import GaussianSmearing
from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel
from equitorch.convert.models.equiformer_v2 import (
    convert_atomic_data, convert_weights, run_reference_model, verify_conversion,
)

ocp_root = Path("references/ocp").resolve()
sys.path.insert(0, str(ocp_root))
model_package = types.ModuleType("ocpmodels.models")
model_package.__path__ = [str(ocp_root / "ocpmodels/models")]
sys.modules.setdefault("ocpmodels.models", model_package)
source_module = importlib.import_module(
    "references.equiformer_v2.nets.equiformer_v2.equiformer_v2_oc20"
)
configuration = dict(
    num_layers=1, sphere_channels=3, attn_hidden_channels=4, num_heads=1,
    attn_alpha_channels=2, attn_value_channels=2, ffn_hidden_channels=4,
    max_num_elements=10, edge_channels=3, use_gate_act=True,
    alpha_drop=0., drop_path_rate=0., proj_drop=0.,
)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_model = source_module.EquiformerV2_OC20(
        None,None,1,**configuration,lmax_list=[2],mmax_list=[1],
        max_radius=2.5,use_pbc=True,otf_graph=False,
    )
    native_configuration = {k:v for k,v in configuration.items() if k!="alpha_drop"}
    target_model = EquiformerV2EnergyModel(
        **native_configuration,lmax=2,mmax=1,cutoff=2.5,num_distance_basis=600,
        avg_num_nodes=source_module._AVG_NUM_NODES,
        avg_degree=source_module._AVG_DEGREE,
        s2_grid_scale=1,frame_policy="random_detached",
        distance_expansion_factory=partial(GaussianSmearing,0.,2.5,600,2.),
    )
    conversion = convert_weights(source_model,target_model)
    graph = convert_atomic_data({
        "pos":torch.tensor([[0.,0.,0.],[.8,.1,.2],[.1,.9,-.2]]),
        "atomic_numbers":torch.tensor([1,6,8]),
        "cell":4*torch.eye(3),"pbc":True,
    },2.5,torch.float64)
    verification = verify_conversion(
        source_model,target_model,graph,conversion=conversion,
        reference_forward=run_reference_model,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

V2's `convert_output(data,regress_forces=True)` returns `(total_energy,forces)`, while `False` returns the energy tensor, with elements referencing the native results. The default verification schema requires energy and forces; energy-only sources explicitly declare `outputs={"total_energy": ()}`.

### Position Derivatives of Energy

V3 direct prediction uses `EquiformerV3EnergyModel`, while sources declaring position-gradient prediction use `EquiformerV3GradientModel`. The latter holds the energy chain via `force_out.func`, and conversion verifies the derivative switches, stress branch, and readout configuration. Source `regress_stress` corresponds to target `compute_stress`, and the full-source gradient configuration uses `stress_limit=None` and `allow_unused=False`.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/equiformer_v3/src").resolve()))
from references.equiformer_v3.experimental.models.equiformer_v3.equiformer_v3 import EquiformerV3_OC
from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel
from equitorch.convert.models.equiformer_v3 import (
    convert_atomic_data, convert_weights, run_reference_model,
    run_reference_energy, verify_conversion,
)

configuration = dict(
    lmax=2,mmax=1,num_channels=3,attn_hidden_channels=4,num_heads=1,
    attn_alpha_channels=2,attn_value_channels=2,ffn_hidden_channels=4,
    num_layers=1,max_num_elements=10,num_radial_basis=4,edge_channels=3,
    attn_activation="gate",ffn_activation="gate",use_grid_mlp=False,
    norm_type="sep_layer_norm",alpha_drop=0.,attn_mask_rate=0.,
    attn_weights_drop=0.,value_drop=0.,drop_path_rate=0.,proj_drop=0.,
    ffn_drop=0.,avg_num_nodes=1.,avg_degree=1.,regress_stress=False,
)
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_model = EquiformerV3_OC(
        **configuration,max_radius=2.5,otf_graph=False,use_pbc=True,
        direct_prediction=False,
    )
    target_model = EquiformerV3GradientModel(
        **configuration,cutoff=2.5,otf_graph=False,frame_policy="random_masked",
    )
    conversion = convert_weights(source_model,target_model)
    graph = convert_atomic_data({
        "pos":torch.tensor([[0.,0.,0.],[.8,.1,.2],[.1,.9,-.2]]),
        "atomic_numbers":torch.tensor([1,6,8]),
        "cell":4*torch.eye(3),"pbc":True,
    },2.5,torch.float64)
    verification = verify_conversion(
        source_model,target_model,graph,conversion=conversion,
        reference_forward=run_reference_model,
        reference_energy=run_reference_energy,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

`run_reference_energy` sets the source root's `training` flag to `True` during the call to preserve its energy derivative graph and restores the root flag upon completion, while submodules use the stochastic mode declared by the caller. It provides the actual source energy graph for position gradients/HVPs and parameter objectives, while forward comparisons of physical outputs remain organized by `run_reference_model`.

| Output or Adaptation | Shape and Object |
|---|---|
| V3 `convert_output` | Returns an outer shallow copy, renaming `total_energy` to `energy` while preserving other fields and tensor references |
| Direct physical head | Energy `(B,)`, with forces `(N,3)` and flattened stress `(B,9)` depending on configuration |
| Gradient physical head | Energy `(B,)` and forces `(N,3)`, with stress and virial `(B,3,3)` when the strain branch is enabled |
| Source gradient stress adapter | `stress` restores two Cartesian axes, and `virial` is generated as `-stress*abs(det(cell))` |

Standalone stress heads use `convert_stress_head`. In addition to attention or FFN parameters, this entry point converts the source `zero_padded_change_matrix`. The `cyclic` coefficient basis preserves the actual source table, while the `native` coefficient basis applies the corresponding fixed change of basis to that table. Its output is a `(B,9)` symmetric tensor, and the actual `epsilon`, `dropout`, and activation values constructed by the source are also verified. Reconstruction math is covered in [Tensor Readouts](../nn/tensor_readout.md#symmetric).

## Interpreting Verification Report Scope {#verification}

The precomputed-graph entry points for full sources use `otf_graph=False` and explicitly pass `reference_forward=run_reference_model` to `verify_conversion`. The V3 default schema is inferred from the native direct/gradient configuration, while other target types are declared via `outputs`. Output representation axes compare forces as 3D vectors and stress either as full 9D vectors or along two Cartesian axes, recording the maximum sample/channel representation L2 error.

When `conversion` is provided, verification automatically checks gradients and mixed input–parameter derivatives in the source parameter coordinates. For V3, if `reference_energy` is provided, the parameter scalar objective is `sum(total_energy)`; otherwise all declared outputs are projected. Position derivatives use the energy objective declared in the report, and the scope of extra unit-cell directions and parameter HVPs is recorded by the specific check configuration. Detailed objectives, training states, and RNG management are covered in [Numerical Verification](verification.md).

Full-model conversions and the verification above cover their respective declared configurations. Additional module compositions, grids, and stochastic behaviors can be constructed following the input, local action, and physical head specifications in [V2 Networks](../networks/equiformer_v2.md) and [V3 Networks](../networks/equiformer_v3.md), and then connected to the same session.

## API {#api}

::: equitorch.convert.models.equiformer.angular_constant
::: equitorch.convert.models.equiformer.convert_equiformer_stress
::: equitorch.convert.models.equiformer.convert_equiformer_module
::: equitorch.convert.models.equiformer.convert_equiformer
::: equitorch.convert.models.equiformer_so2.map_ev3_frame_coordinates
::: equitorch.convert.models.equiformer_so2.map_ev2_so2
::: equitorch.convert.models.equiformer_v2.build_neighborlist
::: equitorch.convert.models.equiformer_v2.convert_atomic_data
::: equitorch.convert.models.equiformer_v2.convert_output
::: equitorch.convert.models.equiformer_v2.to_reference_data
::: equitorch.convert.models.equiformer_v2.run_reference_model
::: equitorch.convert.models.equiformer_v2.convert_weights
::: equitorch.convert.models.equiformer_v2.verify_conversion
::: equitorch.convert.models.equiformer_v2.convert_attention
::: equitorch.convert.models.equiformer_v2.convert_ffn
::: equitorch.convert.models.equiformer_v2.convert_transformer
::: equitorch.convert.models.equiformer_v3.build_neighborlist
::: equitorch.convert.models.equiformer_v3.convert_atomic_data
::: equitorch.convert.models.equiformer_v3.convert_output
::: equitorch.convert.models.equiformer_v3.to_reference_data
::: equitorch.convert.models.equiformer_v3.run_reference_model
::: equitorch.convert.models.equiformer_v3.run_reference_energy
::: equitorch.convert.models.equiformer_v3.convert_stress_head
::: equitorch.convert.models.equiformer_v3.convert_weights
::: equitorch.convert.models.equiformer_v3.verify_conversion
::: equitorch.convert.models.equiformer_v3.convert_attention
::: equitorch.convert.models.equiformer_v3.convert_ffn
::: equitorch.convert.models.equiformer_v3.convert_transformer
