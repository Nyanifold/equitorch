# Converting Orbital Matrices, Tensor-Product Weight Heads, and Continuous Conditioning

Converting orbital models bridges hidden representations, dual orbital axes, and external weight producers simultaneously. Parameter columns of message tensor products must align with the final radial layer, matrix coordinates of orbital expansions must align with shell copies, and matrix conditioning produces invariant scalars under the same orbital representation. Full-network conversion organizes these boundaries within a single session, while input and output preparation connects source graphs and matrix fields.

The sources are the [original QHNet implementation](https://github.com/divelab/AIRS/blob/594e8bad8cd0b24a207c818e09b39ccc0aebcd4d/OpenDFT/QHNet/models/QHNet.py), the [original QHFlow2 implementation](https://github.com/seongsukim-ml/QHFlow2/blob/67af4bfe499459039cd2a9b4b3cd7ff3dbc04bd5/src/models/QHFlow2_equivariant.py), and the [official DeePTB repository](https://github.com/deepmodeling/DeePTB) (commit `597a0361d1111f4a6dce66996b366fd43442816c`). The entry points are `QHNet`, `QHFlow2_order_fixed` / `QHFlow2_O3`, and DeePTB-E3 `NNENV` (`embedding.method in {"slem", "lem"}`, `prediction.method == "e3tb"`, `overlap=False`). Examples on this page run from the repository root; native representations, orbitals, and pair definitions are documented in [QHNet](../networks/qhnet.md), [QHFlow2](../networks/qhflow2.md), and [DeePTB-E3](../networks/deeptb_e3.md).

## Determining Output Coordinates from Dual-Orbital Representations {#orbitals}

The fixed orbital template is `3x0+2x1+1x2`, with total dimension 14. Under a joint rotation, an orbital matrix transforms as

$$
 H_{ij}\longmapsto D_i(R)H_{ij}D_j(R)^{\mathsf T}
$$

Atom types select the active orbital slots; block storage preserves the 14×14 template, while the full matrix is assembled according to the actual orbital indices of each molecule. Message edges, full directed pairs, and matrix row/column domains are determined by the data-preparation plan.

| Data or Result | Shape and Alignment |
|---|---|
| `pos`, `atoms`, or `atomic_numbers` | `(N,3)` and per-node atomic numbers; source `atoms` is typically `(N,1)` |
| `batch`, `ptr` | `(N,)` and `(B+1,)`, contiguous node segments per molecule |
| Diagonal Hamiltonian blocks | `(N,14,14)`, in node row order |
| Off-diagonal Hamiltonian blocks | `(P,14,14)`, in full directed pair row order |
| Full QHNet matrix | `(B,O,O)`, where `O` is the actual orbital count per molecule |
| Current `H` and enabled `H_init`/`S` in QHFlow2 | Each `(N,14,14)`, in node order |
| Time `t` in QHFlow2 | Declared per node `(N,)` or per graph `(B,)` |

QHNet molecules with varying orbital counts within a batch use block outputs. The angular degree `l`, canonical copies, and independent channels of global SO(3) features are declared by network construction, and the source's raw block order is connected through the layout plan. Fixed factorization and reconstruction of orbital factors are covered in [Orbital Readouts](../nn/tensor_readout.md#orbitals).

## Connecting Tensor-Product Paths to Weight Producers {#tp-weights}

`QHNetTPConversionPlan` reads the actual source e3nn instructions. Native `u1u` corresponds to source `uvu`, and `uuu` corresponds to source `uuu`. In this entry point, each source instruction contains one canonical copy path and `C` independent channel parameters, with unique angular-degree triples and finite nonzero path weights.

Let `pi` denote the source-to-target path/channel column selection and `s` denote the ratio of source `path_weight` to target `wigner3j_scale`; then

$$
 w^{\rm native}_{c,\alpha}=s_{\alpha,c}\,
          w^{\rm source}_{\pi(\alpha,c)}.
$$

`flat(value,scale=True)` expresses path-major coordinates along the last axis `P*C`, directly invoking the plan to split it into `P`/`C` and transpose to `(...,C,P)`. The full network absorbs this mapping into the final layer of the corresponding weight head. When two scalar branches are multiplied, one branch uses the full scale and the other uses the same column permutation with `scale=False`, so the CG scale of each path is absorbed once.

QHNet connects native hidden representations by SO(3) angular degree `l` and verifies the unique parity label per degree and the actual allowed instructions in the source. Definitions of canonical copy paths, channel modes, and normalization are given in [Tensor Products](../primitives/tensor_product.md).

## Effective Parameters for Orbital Expansion and Matrix Conditioning {#matrix-weights}

Source `wuv` coordinates of `Expansion` are ordered by input channel, left shell copy, and right shell copy. `OrbitalExpansionConversionPlan` maps them to per-degree matrices with output channel 1, scaled as

$$
 W^{\rm native}_{L}=\operatorname{reorder}(w^{\rm source}_{L})
       /\!\left(C_{\rm in}\sqrt{2L+1}\right),\qquad
 b^{\rm native}_{0}=\operatorname{reorder}(b^{\rm source}_{0})/C_{\rm in}.
$$

The `weight` and `bias` methods operate on their respective last axis, directly invoking the plan on 1D internal combined parameters. Producers of external weight/bias heads and expansion consumers share the same plan. The final layer of a standard `nn.Linear` has parameters `(O,I)`; its output-column mapping is applied to the transposed matrix before restoring the original matrix axes.

### Continuous Matrix Conditioning

QHFlow2's `MatrixCondition` couples the two orbital axes into 14 degree-0 coordinates `q(H)`, with native effective parameters defined as

$$
 z_c(H)=\sum_{a=1}^{14}W_{ca}q_a(H)+\sum_{\ell=0}^{2}b_{c\ell}.
$$

The conversion reads the actual source CG projection and establishes its relation to the canonical scalar subspace over the 196 matrix coordinates. Let this relation be `A` and the actual positive finite source normalization be `n_path`; then

$$
 W_{\rm native}=W_{\rm source,concat}A/n_{\rm path},\qquad
 b_{\rm native}=\operatorname{reshape}(b_{\rm source})^{\mathsf T}/n_{\rm path}.
$$

`path_counts` is read from the actual source state, which is 14 for this template. Native `W` and `b` already include this scale, so the forward pass directly computes `z` above. Enabled `H_init` and `S` each have independent parameters. QHFlow2 also transfers the actual source TP and orbital-reconstruction CG values, while source Gaussian, Bernstein, and per-parameter dtypes are handled according to their actual states.

## Full QHNet Source and Position Observables {#qhnet}

`from_reference` constructs the target from the source's hidden/bottleneck widths, number of layers, spherical-harmonic cutoff degree, radius, and radial width, and inherits training and frozen roles. An already-matching target uses `convert_weights` to commit state.

`convert_atomic_data` flips both endpoint rows of source `edge_index`, flips `full_edge_index` to write canonical `pair_index`, and prepares reverse and matrix-assembly indices via `prepare_edge_domain` and `pair_matrix_indices`, while continuous `pos` preserves its input connection.

The example below constructs the network from the original source class and explicitly declares block targets for parameter observation. Construction and evaluation run in a matching default FP64 context, with `source.set("cpu")` setting its execution device.

```python
from types import SimpleNamespace
import torch
from references.QHNet.upstream.models.QHNet import QHNet as SourceQHNet
from equitorch.convert.models.qhnet import from_reference,convert_atomic_data,verify_conversion
from equitorch.convert.base.verification import parameter_gradient_check,required_output_objective

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(172)
    source = SourceQHNet(
        hidden_size=2,bottle_hidden_size=2,num_gnn_layers=4,radius_embed_dim=3,
    )
    source.set("cpu")
    target,conversion = from_reference(source)
    raw = dict(
        pos=torch.tensor([[0.,.1,0.],[.7,-.2,.3],[.2,.8,-.3]]),
        atoms=torch.tensor([[1],[8],[1]]),
        batch=torch.zeros(3,dtype=torch.long),ptr=torch.tensor([0,3]),
    )
    prepared = convert_atomic_data(raw,cutoff=target.max_radius)

    def block_objective(module,positions,native):
        inputs = dict(prepared,pos=positions) if native else SimpleNamespace(**dict(raw,pos=positions))
        result = module(inputs,keep_blocks=True)
        blocks = torch.cat((
            result["hamiltonian_diagonal_blocks"],
            result["hamiltonian_non_diagonal_blocks"],
        ),dim=0)
        return required_output_objective({"blocks":blocks},{"blocks":(-2,-1)})

    parameter_check = parameter_gradient_check(
        conversion,source,target,variable=raw["pos"],parameter_hvp_projections=1,
        reference_objective=lambda model,p: block_objective(model,p,False),
        target_objective=lambda model,p: block_objective(model,p,True),
    )
    verification = verify_conversion(
        source,target,raw,keep_blocks=True,parameter_check=parameter_check,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

QHNet's `verify_conversion` rebuilds both source and native graphs from positions and atomic numbers; explicitly supplied indices are handled by the standalone input-preparation entry point. `keep_blocks=True` compares both block types and their concatenation, with the input-derivative objective using a fixed covector on the concatenated blocks. `False` compares the full Hamiltonian. Parameter observables are plugged in via `parameter_check`, with concrete directions and objectives declared by that callback.

### Inspecting Parameter Plans Standalone

Continuing with `source`, `target`, and the imports from the previous example, the snippet below directly inspects the parameter coordinates of the same message tensor product and orbital expansion. `plan.flat` can attach to an external weight producer, while the combined-parameter call targets the internal 1D state.

```python
from equitorch.convert.models.qhnet import QHNetTPConversionPlan,OrbitalExpansionConversionPlan

source_tp = source.e3_gnn_layer[0].conv.tp_node
native_tp = target.e3_gnn_layer[0].messages.tensor_product
tp_plan = QHNetTPConversionPlan(source_tp,native_tp)
source_weights = torch.ones(source_tp.weight_numel,dtype=torch.float64)
native_weights = tp_plan(source_weights)
assert native_weights.shape == (native_tp.C,len(native_tp.plan.copy_paths))

source_expansion = source.expand_ii["hamiltonian"]
native_expansion = target.readout.onsite
expansion_plan = OrbitalExpansionConversionPlan(source_expansion,native_expansion)
mapped_parameters = expansion_plan(source_expansion.weights)
assert torch.equal(mapped_parameters,native_expansion.weights)
```

QHNet's `convert_output` returns the original result object with physical fields already using the corresponding names. For batches of molecules with different sizes, block outputs and full-matrix assembly select according to the orbital domains described above.

## Explicit Pairs and Joint Continuous Endpoints in QHFlow2 {#qhflow2}

The QHFlow2 native target is constructed from the actual source configuration, supporting `L=M=4`, `def2-svp`, explicit graphs, spectral feed-forward, and gated backbones. The O(3) configuration additionally verifies `ao_parity`. Running the source depends on `fairchem-core 2.6`, which can be prepared in an isolated directory and provided via `EQT_QHFLOW2_FAIRCHEM_PATH`.

```bash
uv pip install --target /tmp/eqt-qhflow2-deps --no-deps fairchem-core==2.6.0
EQT_QHFLOW2_FAIRCHEM_PATH=/tmp/eqt-qhflow2-deps uv run python your_conversion.py
```

The native network uses the current `equitorch` runtime. The source search paths in the example only organize the actual dependencies for the standalone source process.

`convert_atomic_data` preserves source message `edge_index`, flips `full_edge_index` to write canonical `pair_index`, and then calls `target.prepare` to generate reverse indices and `pair_message_index`. Message readouts on canonical pairs are linked to the corresponding reverse message edges to connect the same geometric displacement.

`convert_output` returns a new dictionary writing `pair_index.flip(0)` as `full_edge_index` and `pair_vectors` as `full_edge_distance_vec`. In the SO(3) branch, `node_attr`, `fii`, and `fij` are restored to the source `mul_ir` layout, while `node_attr_init` is returned unchanged. The computation graphs of matrices and geometry are preserved across these operations.

```python
from pathlib import Path
import os
import sys
import torch
from torch_geometric.data import Data
sys.path.insert(0,str(Path("references/QHFlow2/QHFlow2/src").resolve()))
sys.path.insert(0,str(Path(os.environ["EQT_QHFLOW2_FAIRCHEM_PATH"]).resolve()))
from models.QHFlow2_equivariant import QHFlow2_order_fixed
from equitorch.convert.models.qhflow2 import (
    from_reference,convert_atomic_data,convert_output,verify_conversion,
)

previous_dtype = torch.get_default_dtype()
try:
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(42)
    source = QHFlow2_order_fixed(
        hidden_size=4,bottle_hidden_size=2,num_gnn_layers=2,
        num_ham_gnn_layers=2,radius_embed_dim=6,
        use_block_H=True,use_block_S=True,
    ).double().eval()
    target,conversion = from_reference(source)
    count = 3
    matrix = torch.randn(count,14,14)*.2
    hamiltonian = (matrix+matrix.mT)/2
    raw = Data(
        pos=torch.tensor([[.1,.2,.3],[1.,.3,.5],[.3,1.2,-.2]]),
        atoms=torch.tensor([[6],[1],[8]]),
        batch=torch.zeros(count,dtype=torch.long),ptr=torch.tensor([0,count]),
        natoms=torch.tensor([count]),cell=torch.zeros(1,3,3),t=torch.tensor([.13]),
        diagonal_init_ham=hamiltonian.clone(),diagonal_overlap=torch.eye(14).repeat(count,1,1),
    )
    prepared = convert_atomic_data(raw,target=target)
    output = convert_output(target(prepared,hamiltonian),target)
    assert output["hamiltonian_diagonal_blocks"].shape==(count,14,14)
    verification = verify_conversion(
        source,target,raw,hamiltonian,conversion=conversion,
        seed=711,parameter_hvp_projections=1,
    )
    assert conversion.complete and verification.fully_verified
finally:
    torch.set_default_dtype(previous_dtype)
```

When selecting `QHFlow2_O3` as the source class, the target factory constructs the corresponding inversion projections and orbital parities accordingly, while matrix outputs and input preparation follow the same interface. The SO(3) source also returns public intermediate features, whereas observables for the O(3) model are declared according to its actual exposed fields.

## DeePTB-E3 (SLEM / LEM) Local $SO(2)$ and Upper-Triangular Orbital Pairs {#deeptb-e3}

`equitorch.convert.models.deeptb_e3` covers complete parameter and input-graph conversion for upstream `NNENV` (SLEM / LEM backbones with `e3tb` readout, `overlap=False`, and `s/p/d/f/g` orbitals up to $L_{\max}=8$):

1. **Edge-local `SO2_Linear` mapping (`DeePTBSO2LinearConversionPlan`)**:
   - Upstream `SO2_Linear` orders positive-frequency pairs as `(-m, +m)` (`sin/cos`), whereas `equitorch`'s `SO2Linear(mixing="complex")` uses `(+m, -m)` (`cos/sin`). The plan preserves the real block $W_u^{(m)} = W_r^{(m)}$ and negates the imaginary block $W_v^{(m)} = -W_i^{(m)}$.
   - Upstream `e3nn.o3.Irreps` places `o < e` (or retains unsorted input order), whereas `equitorch.Irreps` enforces canonical `e < o` ordering. The plan explicitly permutes all per-frequency copies as well as trailing `0e` gate copies in `DeePTBGate` (including `fc_m0` and `front=False` radial outputs).
2. **Upper-triangular coupled RME and scale/shift mapping (`DeePTBOrbitalRMEPlan`)**:
   - Losslessly permutes between upstream `mul_ir` upper-triangular `orbpair_irreps` RME vectors and canonical `equitorch` `ir_mul` layout, while mapping per-copy `E3PerSpeciesScaleShift` and `E3PerEdgeSpeciesScaleShift` tables.
   - When `factorize=True`, unpacked upper-triangular orbital block coordinates match upstream `E3Hamiltonian` entry-for-entry without post-processing.
3. **Edge-direction and periodic-shift alignment (`convert_deeptb_e3_inputs`)**:
   - Upstream edges use `[center, neighbor]` with displacement $\mathbf{r}_{\mathrm{neighbor}} - \mathbf{r}_{\mathrm{center}} + \mathbf{s}^{\mathrm{ref}}_e\mathbf{C}$. `convert_deeptb_e3_inputs` maps them to `edge_index = src_edge_index.flip(0)` (`[src=neighbor, dst=center]`) and `unit_shifts = -edge_cell_shift`, preserving both forward geometry and higher-order derivatives with respect to `pos` and `cell`.
4. **Numerical and higher-order AD verification (`verify_deeptb_e3_equivalence`)**:
   - Verifies forward parity on `node_features` / `edge_features`, multi-direction coordinate directional derivatives and coordinate HVPs, and full trainable-parameter analytic gradients, multi-direction analytic parameter HVPs, and cross second derivatives $\partial_\theta(\nabla_{\mathbf{r}} L \cdot \mathbf{v})$ via `ConversionSession`.
   - Because upstream `references/DeePTB/dptb/nn/tensor_product.py` mutates an `einsum`-saved view in-place at the end of `SO2_Linear.forward`, PyTorch autograd raises a version-counter error on the unmodified reference when `pos.requires_grad=True`. `verify_deeptb_e3_equivalence` never patches the reference: it checks unmodified reference position directional derivatives and cross second derivatives via convergent 6th-order central finite differences, while `equitorch`'s `DeePTBE3` is fully out-of-place and supports analytic arbitrary-order coordinate and parameter AD.

```python
from equitorch.convert.models.deeptb_e3 import (
    convert_deeptb_e3_inputs,
    convert_deeptb_e3_model,
    verify_deeptb_e3_equivalence,
)

# ref is an upstream dptb.nn.deeptb.NNENV instance; src_data is an upstream input dict
target, report = convert_deeptb_e3_model(ref)
assert report.complete
native_inputs = convert_deeptb_e3_inputs(src_data, orbital_spec=target.orbital_spec)
native_out = target(native_inputs)

verification = verify_deeptb_e3_equivalence(
    ref,
    target,
    src_data,
    check_parameters=True,
    input_hvp_projections=3,
    parameter_hvp_projections=3,
)
assert verification.fully_verified
```

## Input and Parameter Objectives in Reports {#verification}

QHNet's ready-made verification entry point takes positions as the independent variable and checks one direction for input HVP. The QHFlow2 entry point concatenates `pos`, `t`, enabled `H_init`/`S`, and `H` in their original shapes into a single continuous variable. The native callback reuses the already-prepared graph, whereas the source forward pass rebuilds the graph using its actual geometry routine. Each AD pass differentiates continuous quantities along the topology selected for that run, so actual adjacency and row ordering must match during comparison. The former accepts `parameter_check` explicitly, while the latter automatically builds the source parameter check from the required `conversion`.

QHFlow2 compares both types of Hamiltonian blocks and `full_edge_distance_vec`, and the SO(3) branch additionally checks `node_attr`, `node_attr_init`, `fii`, and `fij`. The scalar objective for the joint input is the sum of all diagonal block elements, while the parameter objective projects all declared floating-point outputs with fixed covectors. The default number of parameter HVP directions is 3; the example explicitly selects 1. The semantics of discrete `full_edge_index` are defined by input/output preparation.

These observables are compared along the dual-orbital matrix axes, vector axes, and declared coefficient axes, recording the maximum sample/channel representation L2 error. The relation between directional observables and full Jacobians/Hessians is documented by the check configuration, with details in [Numerical Verification](verification.md). Time and matrix-conditioning encodings, native physical representations, and group actions are defined in [QHFlow2 Networks](../networks/qhflow2.md).

## API {#api}

::: equitorch.convert.models.qhnet.QHNetTPConversionPlan
::: equitorch.convert.models.qhnet.OrbitalExpansionConversionPlan
::: equitorch.convert.models.qhnet.convert_weights
::: equitorch.convert.models.qhnet.from_reference
::: equitorch.convert.models.qhnet.convert_atomic_data
::: equitorch.convert.models.qhnet.convert_output
::: equitorch.convert.models.qhnet.verify_conversion
::: equitorch.convert.models.qhflow2.convert_weights
::: equitorch.convert.models.qhflow2.from_reference
::: equitorch.convert.models.qhflow2.convert_atomic_data
::: equitorch.convert.models.qhflow2.convert_output
::: equitorch.convert.models.qhflow2.verify_conversion
::: equitorch.convert.models.deeptb_e3.DeePTBSO2LinearConversionPlan
::: equitorch.convert.models.deeptb_e3.DeePTBOrbitalRMEPlan
::: equitorch.convert.models.deeptb_e3.build_deeptb_e3_from_source
::: equitorch.convert.models.deeptb_e3.convert_deeptb_e3_model
::: equitorch.convert.models.deeptb_e3.convert_deeptb_e3_inputs
::: equitorch.convert.models.deeptb_e3.verify_deeptb_e3_equivalence
