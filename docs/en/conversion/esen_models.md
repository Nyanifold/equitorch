# Converting Radial Local Convolutions and Multi-Head Physical Models

eSEN state conversion builds targets from actual backbone and output-head configurations, then connects them to the same explicit graph, spherical coefficient basis, and physical outputs. Standalone entries for the radial basis and local convolutions can be reused within the same session, while the full model factory organizes the upper-layer energy, direct force, gradient readout, and named multi-head compositions.

The source for this page is the [FAIR-Chem eSEN Source](https://github.com/FAIR-Chem/fairchem/tree/977a80328f2be44649b414a9907a1d6ef2f81e95/src/fairchem/core/models/esen) at a pinned commit. Reference comparisons use the src directory of that tree in an isolated Python process. The UMA source also uses the fairchem namespace, and each source environment is loaded separately according to its corresponding directory. Code runs from the project root.

## Source Graphs and Spherical Coordinates {#inputs}

`convert_atomic_data(source,reference=...)` accepts a source Mapping or PyG Data object and returns an outer shallow copy. Precomputed graphs preserve edge row order and connect canonical lattice coefficients via `unit_shifts=-cell_offsets`. Continuous pos and cell participate in computation along their original tensor references.

| Source Field | Shape and Consumption |
|---|---|
| pos, atomic_numbers | `(N,3)` and `(N,)`, floating-point coordinates and atomic numbers within the model table domain |
| batch, natoms | `(N,)` and `(B,)`, graph assignment and explicit node counts |
| edge_index, cell_offsets | `(2,E)` and `(E,3)`, source endpoints and row-aligned periodic image coefficients |
| cell, nedges | `(B,3,3)` and `(B,)`, unit cells and source graph edge counts |
| atomic_numbers_full, batch_full | Element and graph-assignment fields used by the source graph interface, preserved in source node order |

When otf_graph is enabled on the source, the reference argument causes input preparation to invoke its actual generate_graph and update edge_index, cell_offsets, atomic_numbers_full, and batch_full. Graph counts and other task fields are prepared from source inputs, and the native backbone consumes the resulting explicit graph; neighbor caps and distance tie-breaking policies are determined by the source graph builder.

Global backbone features have shape `(N,D,C)` with $D=(L+1)^2$ and one canonical copy per angular degree. Local values have shape `(E,D_M,C)` with $D_M=\sum_l[2\min(l,M)+1]$. The actual source message direction is the negation of the canonical displacement, and both backbones use sampled_cartesian frames. Direct forces use the detached gradient mode, whereas conservative gradients use the masked gradient mode.

The full native backbone adopts the global basis declared at construction. Let B be the target coefficient_basis; then source coefficients are compared via

$$
 x_{\rm source}=B x_{\rm native}
$$

where B acts on canonical copies and channels as declared. `convert_output` on standalone backbones applies this node-coefficient change of basis. Physical XYZ readouts are formed in their corresponding heads, and source schema organization is handled by the output entry. See [eSEN Network](../networks/esen.md) for geometry, global bases, and derivative strategies.

## Parameter Coordinates of Radial Frequencies and Local Matrices {#components}

The enveloped Bessel basis uses positive distances r, physical cutoff r_c, and current dimensionless frequency parameters omega:

$$
 R_n(r)=f_{\rm envelope}(r)\sqrt{2/r_c^3}
        \frac{\sin(\omega_n r/r_c)}{r/r_c}.
$$

`map_bessel_basis` checks inv_cutoff, fixed amplitude, p=5, and frequency shapes, and registers the current frequencies. `convert_bessel_basis` provides a standalone commit entry for the same mapping. Below we compare forward values, input derivatives, and source parameter derivatives between the actual source and native components.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem1/src").resolve()))
from fairchem.core.models.esen.nn.radial import EnvelopedBesselBasis as SourceBasis
from equitorch.nn.models.esen import EnvelopedBesselBasis
from equitorch.convert.models.esen import convert_bessel_basis
from equitorch.convert.base.verification import verify_module_conversion

source_basis = SourceBasis(4,5.).double()
target_basis = EnvelopedBesselBasis(4,5.).double()
conversion = convert_bessel_basis(source_basis,target_basis)
distance = torch.tensor([.3,.8,1.2],dtype=torch.float64)
verification = verify_module_conversion(
    source_basis,target_basis,distance,conversion=conversion,
    reference_forward=lambda module,r: {"features": module(r)},
    target_forward=lambda module,r: {"features": module(r)},
    outputs={"features": ()},loss_key="features",
    energy_is_scalar=False,input_axes=(),
)
assert conversion.complete and verification.fully_verified
```

Source frequencies are initialized in FP32, and subsequent dtype conversions preserve their actual values. The factory inherits the source dtype and training flag separately for frequencies. The Gaussian branch preserves exponential coefficients at source Python precision, while fixed centers, angular tables, and grid matrices are checked by their respective roles; construction-time rounding is part of the actual numerical state.

### From Frequency Matrices to Dual-Residual Blocks

`map_so2_convolution` accepts an actual source SO2_Convolution and native ESENSO2Convolution. It checks L/M, C_in/C_out, internal_weights, extra zero-frequency width, and radial layer widths. Source mappingReduced must match the declared `l_major→m_block` permutation and copy counts per frequency.

| Component Input or Output | Shape and Matching |
|---|---|
| Local features | `(E,D_M,C_in)`, source in retained domain l_major, native in m_block, with L-m+1 angular degree copies per positive frequency |
| Radial or edge-count input | `(E,I)`, external-radial mode consumes its values; source internal-weights mode also uses its leading axis for E |
| Convolution coefficient output | `(E,D_M,C_out)`, cosine/sine form complete real frequency pairs |
| Extra zero-frequency output | Optionally returns `(E,S)` per config, where S is the actual total scalar width |

Zero-frequency matrices, positive-frequency real/imaginary weights, and radial producers are registered in the same session. Using `convert_so2_convolution` standalone commits the full component state; see [Per-Frequency Linear](../primitives/o2_ops.md#linear) for copy/channel semantics of parameter matrices.

Standalone forward uses source `mappingReduced.to_m` as the permutation matrix P in the retained domain, with shape `(D_M,D_M)`. Local inputs and coefficient outputs on both sides are related by

$$
 x_{\rm native}^{\rm local}=P x_{\rm source}^{\rm local},\qquad
 y_{\rm source}^{\rm local}=P^{\mathsf T}y_{\rm native}^{\rm local}
$$

while extra zero-frequency outputs keep their own slots. Source forward also takes edge count from x_edge, so internal-weights mode still passes a tensor with leading axis E; below a zero-width tensor supplies this metadata. Native internal-weights mode can omit this input.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem1/src").resolve()))
from equitorch.convert.base.verification import verify_module_conversion
from fairchem.core.models.esen.common.so3 import CoefficientMapping
from fairchem.core.models.esen.nn.so2_layers import SO2_Convolution as SourceConvolution
from equitorch.nn.models.esen import ESENSO2Convolution
from equitorch.convert.models.esen import convert_so2_convolution

mapping = CoefficientMapping(2,1).double()
source_conv = SourceConvolution(
    2,3,2,1,mapping,internal_weights=True,extra_m0_output_channels=1,
).double()
target_conv = ESENSO2Convolution(
    2,3,2,1,internal_weights=True,extra_m0_output_channels=1,
).double()
local_conversion = convert_so2_convolution(source_conv,target_conv)
permutation = mapping.to_m
local_input = torch.randn(3,7,2,dtype=torch.float64)
edge_count_input = local_input.new_empty(3,0)

def source_call(module,value):
    features,extra = module(value,edge_count_input)
    return {"features":features,"extra":extra}

def target_call(module,value):
    local = torch.einsum("ab,nbc->nac",permutation,value)
    features,extra = module(local)
    return {
        "features":torch.einsum("ba,nbc->nac",permutation,features),
        "extra":extra,
    }

local_verification = verify_module_conversion(
    source_conv,target_conv,local_input,conversion=local_conversion,
    reference_forward=source_call,target_forward=target_call,
    outputs={"features": (-2,), "extra": ()},loss_key="features",
    energy_is_scalar=False,input_axes=(-2,),
)
assert local_conversion.complete and local_verification.fully_verified
```

`map_block` further connects pre-normalization, two local convolutions, gate or S² activation, envelope, and global feedforward. Local and global grids transfer actual matrices according to the source integral specification, and the global grid also connects to the fixed coefficient basis declared by the target. Standalone `convert_block` returns the block's ConversionReport, while forward nodes, edges, radial features, and matrices are still prepared according to the representation and graph-domain contracts on both sides. See [Grid Field Mapping](grid_fields.md) and [Edge Frames](../nn/edge_frames.md) for grid and stochastic geometry details.

## Constructing Full Targets from Actual Configurations {#factory}

`from_reference(reference)` returns `(target,conversion)`. The factory reads source backbone construction fields, the DeNS branch, and all output heads, constructs the target using the dtype/device of the first source parameter, and inherits the frozen flag of each parameter as well as the training state of relevant heads. Source local matrices, radial layers, and readouts reuse the mappings described above.

| Source Structure | Native Construction Result |
|---|---|
| Standalone backbone or DeNS backbone | ESENBackbone or ESENDeNSBackbone |
| Single energy chain, optionally with direct forces | ESENModel or ESENDeNSModel, preserving corresponding reduction and physical mode |
| Multi-energy, force-only, rank-2, or standalone-head mode | ESENHydraModel, preserving named heads and their order |
| Head training differs from parent model | Named Hydra composition preserves its independent head mode |

When the target has already been constructed from the actual configuration, `convert_weights(source,target)` performs full state mapping. Larger outer compositions use `map_backbone` or `map_model` to register into the same session, with the commit boundary held by the caller. Fixed Jd on the source backbone is checked separately against its mathematical definition, and scalar head layer structures, normalization, reduction, and DeNS topology also participate in validation.

### Energy and Direct Forces

The source Hydra below has one mean energy head and one direct force head. The factory organizes them into a simple physical model and records the source head schema. The example also shows how native outputs are restored to the source's named structure.

```python
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path("references/fairchem1/src").resolve()))
from fairchem.core.models.esen.esen import eSEN_Backbone
from fairchem.core.models.base import HydraModel
from torch_geometric.data import Data
from equitorch.convert.models.esen import (
    from_reference,convert_atomic_data,convert_output,verify_conversion,
)

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    source_model = HydraModel(
        backbone=dict(
            model="esen_backbone",max_num_elements=10,sphere_channels=3,
            hidden_channels=4,lmax=2,mmax=1,edge_channels=3,
            num_distance_basis=4,num_layers=1,grid_resolution=12,
            norm_type="rms_norm_sh",act_type="gate",mlp_type="spectral",
            use_envelope=True,regress_stress=False,otf_graph=False,
        ),
        heads={
            "e":{"module":"esen_mlp_energy_head","reduce":"mean"},
            "f":{"module":"esen_linear_force_head"},
        },
        pass_through_head_outputs=False,
    ).double()
    target_model,conversion = from_reference(source_model)
    raw = dict(
        pos=torch.tensor([[.1,.2,.3],[.8,-.1,.4],[-.2,.8,-.3]],requires_grad=True),
        atomic_numbers=torch.tensor([1,6,8]),atomic_numbers_full=torch.tensor([1,6,8]),
        batch=torch.zeros(3,dtype=torch.long),batch_full=torch.zeros(3,dtype=torch.long),
        natoms=torch.tensor([3]),nedges=torch.tensor([6]),
        edge_index=torch.tensor([[0,1,1,2,0,2],[1,0,2,1,2,0]]),
        cell=2.8*torch.eye(3)[None],
        cell_offsets=torch.tensor([[1,0,0],[-1,0,0],[0,0,0],[0,0,0],[0,0,0],[0,0,0]]),
    )
    prepared = convert_atomic_data(raw,reference=source_model)
    torch.manual_seed(172)
    native_result = target_model(prepared)
    source_schema = convert_output(native_result,target_model)
    assert set(source_schema)=={"e","f"}
    verification = verify_conversion(
        source_model,target_model,Data(**raw),conversion=conversion,
        parameter_hvp_projections=1,seed=172,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

The native energy key of the simple physical model is total_energy; `convert_output` organizes it as source energy and returns a new result according to the recorded head names or flattened form. Output schema metadata is recorded on the constructed target instance.

### Connecting One Backbone to Multiple Named Heads

Multiple independent readouts share a single backbone evaluation via ESENHydraModel. Continuing with the inputs and imports from the previous example, the snippet below retains both mean and sum energy heads.

```python
previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    multi_source = HydraModel(
        backbone=dict(
            model="esen_backbone",max_num_elements=10,sphere_channels=3,
            hidden_channels=4,lmax=2,mmax=1,edge_channels=3,
            num_distance_basis=4,num_layers=1,grid_resolution=12,
            norm_type="rms_norm_sh",act_type="gate",mlp_type="spectral",
            use_envelope=True,regress_stress=False,otf_graph=False,
        ),
        heads={
            "mean":{"module":"esen_mlp_energy_head","reduce":"mean"},
            "sum":{"module":"esen_mlp_energy_head","reduce":"sum"},
        },
        pass_through_head_outputs=False,
    ).double()
    multi_target,multi_conversion = from_reference(multi_source)
    result = multi_target(convert_atomic_data(raw,reference=multi_source))
    assert set(result)=={"mean","sum"}
    assert convert_output(result,multi_target) is result
    multi_verification = verify_conversion(
        multi_source,multi_target,Data(**raw),conversion=multi_conversion,
        parameter_hvp_projections=1,seed=172,
    )
    assert multi_verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

This target already outputs the source schema, so `convert_output` returns the result object directly. Head names, order, and pass_through_head_outputs jointly define the outer field structure, while node or graph row domains are determined by each head's action. See [eSEN Readout](../networks/esen.md) for the mathematical structure of multi-head models.

## Gradients, DeNS, and Rank-2 Tensor Heads {#heads}

Source MLP_EFS_Head declares generating forces and stresses from energy. In simple models the gradient chain is held by the corresponding physical wrapper, while multi-head compositions retain an independent readout for each named head. Physical outputs and reductions are formed according to the actual source configuration; see [Physical Readout](../nn/physical_readout.md) for dependencies on input positions, unit cells, and strain.

eSEN_DeNS_Backbone and corresponding heads are recognized by this module's factory and map_model; noise mode flags, force conditioning, and clean/denoising outputs follow the source definitions. SeZM denoising components are organized by its descriptor conversion workflow; see [SeZM Denoising](../networks/dpa4.md#denoising) for mathematical inputs and physical statistics.

Standalone Rank2SymmetricTensorHead uses `convert_rank2_head`, while outer multi-head models use `map_rank2_head`. Conversion matches decompose, endpoint embeddings, edge-level MLP, extensive, and avg_num_nodes, registering the corresponding scalar and five-component or nine-component networks.

| Rank-2 Source Branch | Actual Output Layout |
|---|---|
| decompose=True | isotropic as `(B,1)` scalars, anisotropic as `(B,5)` five-component coefficients, composite tensor as `(B,9)` |
| decompose=False | Preserves source `(3*B,3)` structure; can be reshaped into full matrices during verification |

Component-wise nonlinearities and angular computational graphs are defined by this head's implementation. Source numerical equivalence and rotational transformation laws are each checked under their own contracts; see [Rank-2 Outputs](../networks/esen.md#rank2) for representation reconstruction and specific properties of this head.

## Selecting Observations and Interpreting Derivative Scopes {#verification}

`verify_conversion` generates the required output schema for a standalone backbone, simple physical model, or named heads. Node coefficients are compared along representation axes after source-basis adaptation, energies are compared as invariants, and forces and rank-2 quantities are compared along their corresponding Cartesian axes. Multi-head reports organize comparisons per head and merge common scopes and unchecked reasons.

When conversion is provided, parameter checks are executed in actual source parameter coordinates, with parameter_hvp_projections defaulting to 3. The examples explicitly choose one parameter direction. Position gradients/HVPs use the declared output target; second-order parameter observations required by source gradient heads are formed by converged finite differences of actual first-order results, while remaining branches use analytical AD.

Random edge frames share a common seed, and module training states are saved and restored during evaluation. Reports describe specific forward, input, and parameter scopes; see [Numerical Verification](verification.md) for verification methods, covectors, and error budgets. Training/inference state, head configuration, and actual parameter precision are all interpreted according to the corresponding source instance.

## API {#api}

::: equitorch.convert.models.esen.convert_rank2_head
::: equitorch.convert.models.esen.map_rank2_head
::: equitorch.convert.models.esen.map_backbone
::: equitorch.convert.models.esen.convert_weights
::: equitorch.convert.models.esen.map_model
::: equitorch.convert.models.esen.from_reference
::: equitorch.convert.models.esen.convert_atomic_data
::: equitorch.convert.models.esen.convert_output
::: equitorch.convert.models.esen.verify_conversion
::: equitorch.convert.models.esen.map_bessel_basis
::: equitorch.convert.models.esen.convert_bessel_basis
::: equitorch.convert.models.esen.map_block
::: equitorch.convert.models.esen.convert_block
::: equitorch.convert.models.esen.map_so2_convolution
::: equitorch.convert.models.esen.convert_so2_convolution
