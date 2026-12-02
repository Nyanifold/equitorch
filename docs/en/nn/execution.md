# Mathematical Plans, Indexed Execution, and Autograd

Equivariant operators define their mathematical mappings via representations and coupling plans, while executors handle concrete devices, dtypes, and derivative calls. When constructing a network, first connect canonical copies, channels, and graph row domains according to the [representation layout](../irreps/layout.md), then choose primitives and the required execution domain. Here we describe the indexing, matrix actions, and polynomial execution shared by these primitives, as well as how they preserve gradients with respect to inputs and parameters.

## Fixed Plans and Continuous Inputs {#plans}

Representation labels, paths, copy routing, adjacency, and discrete indices remain fixed during a continuous differentiation pass. Features, geometry, radial values, and external weights participate in differentiation along their actual computation graphs. Mathematical coefficients declared by plans, fixed numerical values from source checkpoints, learnable parameters, and device execution caches each play distinct state roles.

`RebuildableExecution` stores execution policies and rebuilds backend submodules using the current device and dtype anchor. `configure_execution` configures executors on an existing module tree while preserving that module's parameter coordinates. Deep copying handles parameters and plans according to the module's copy semantics and constructs execution submodules on the copied anchor. Derived execution buffers are non-persistent state, while whether source-fixed numerical state is persistent is declared by the owning module.

### Clearing Execution Caches {#cache-clearing}

`equitorch.core.clear_execution_caches(module)` traverses a module tree and invokes `clear_execution_cache()` provided by each submodule. Execution policy configuration, low-rank merging, and expert export share this entry point. When each cache is rebuilt is declared by its owning module.

::: equitorch.core.clear_execution_caches

## Adjoints of Selection, Duplication, and Zero-Padding {#indexing}

Fixed indices $i_j$ define a selection matrix $G$ such that $y_j=x_{i_j}$. Indices may repeat, and backpropagation sums contributions from all reads of the same input location:

$$
 y=Gx,\qquad \delta y=G\delta x,\qquad
 \bar x=G^{\mathsf T}\bar y,\qquad
 \bar x_k=\sum_{j:i_j=k}\bar y_j.
$$

Overbars denote adjoints of the output loss. Fixed selection itself is a linear map whose second derivative is zero, though downstream losses and geometric connections can still produce a nonzero Hessian. When an indexing operator itself is declared as an equivariant map for a given group, the plan must satisfy $G\rho_{\rm in}(g)=\rho_{\rm out}(g)G$. Truncation of $|m|$ under a fixed local axis preserves the corresponding SO(2) action, whereas global SO(3) properties are judged jointly from geometric alignment, local operations, and lifting back. Nodewise gathering, full-copy routing, and basis permutations are likewise interpreted according to their respective input and output actions.

Internally, `gather_axis(value,index,dim=...)` explicitly specifies the gather axis. Inputs may have any nonzero rank; indices are 1D `INT32` or `INT64` on the same device, and the output only changes the length of the selected axis to the number of indices. Empty indices yield a result with length zero along that axis. `wrap_negative=True` adds the axis length once to negative indices, with valid negative indices spanning Python's standard negative index range for that axis.

### Practical Reductions in Low Precision

| accumulation | Read and Backward Route for FP16/BF16 |
|---|---|
| wide | `torch.gather`, with backward following its `scatter_add` rule |
| input | `index_select` and `index_add`, with explicit linear JVP/VJP |
| advanced | Advanced indexing and its `index_put` backward reduction |

All other floating-point types use the shared `gather` route. Policy names correspond to actual expressions, and accumulation precision is determined by the chosen operator. The addition order of duplicate indices can alter low-precision rounding, so while policies share mathematical coordinates, bitwise numerical results should be compared against the actual execution.

### Overwriting Unique Positions

`overwrite_axis(value,index,updates,dim=...)` overwrites positions along an axis at fixed unique indices while keeping all other positions unchanged. Other axes, device, and dtype of `updates` must match `value`, the selected axis length must equal the number of indices, and index uniqueness is guaranteed by the caller's plan. If $S$ embeds `updates` into the selected positions and $Q=SS^{\mathsf T}$, then

$$
 z=(I-Q)x+Su,\qquad
 \bar x=(I-Q)\bar z,\qquad \bar u=S^{\mathsf T}\bar z.
$$

Alignment modules start from a zero tensor and use this overwrite operation to embed per-copy truncated coefficients into the unified retained space, followed by the declared inverse matrix action. See [rotation and lifting](../primitives/o2_alignment.md#aligned) for the exact layout.

## Parameter Reduction of Shared Gates {#gates}

Let $k$ index stored components and $q(k)$ denote the gate group read by its copy. For invariant gate sources, a pure real gate computes $y_{kc}=x_{kc}\phi(g_{q(k),c})$, so

$$
 \bar g_{rc}
 =\phi'(g_{rc})\sum_{k:q(k)=r}\bar y_{kc}x_{kc}.
$$

When multiple copies share the same gate group, they sum into the same gate value. When channels are shared, reduction also occurs across the corresponding channels. `_gating.gate_copy_groups` prepares complete contiguous group indices, and `multiply_by_copy` reuses fixed indexing to broadcast gate values. Public `Gate` or real-mode `SO2RealGate` validates leading axes, channels, and representation layouts, with gate activations also executed at the public layer.

All components of a representation copy share a gate so that the gate action commutes with the group action. See [scalar gates](../primitives/activations.md) for gate-source invariance, complex-mode real 2D multiplication, and broadcast shapes. The adjoint sum above explains the connection between gate sharing and low-precision index reduction.

## Derivatives Jointly Involving Matrices and Features {#matrix-ad}

Representation matrices are generated by geometry modules, and feature action modules consume their current values. Taking $y=Dx$ as an example, when both sides vary simultaneously,

$$
 \delta y=(\delta D)x+D\delta x.
$$

Although this map is linear in either input individually, the mixed second derivative between matrix and feature can still be nonzero. If $D=D(r)$, the geometric Hessian also depends on the first and second derivatives of matrix generation. The executor's differentiability rules propagate along the established matrix dependencies; see [edge frames](edge_frames.md) for how upstream geometry policies control these dependencies.

### Fused Endpoint Gathering and Per-Edge Lifting {#aligned}

Both endpoints in a local operation must use the same coordinate frame. Let $G_e x=[x_{s(e)}\oplus x_{t(e)}]$ denote channel concatenation and $P$ denote the fixed permutation from `l_major` to `m_block`; fused gathering and lifting respectively express

$$
 y_e=P D_eG_ex,\qquad z_e=A_eP^{\mathsf T}u_e.
$$

$A_e$ is the inverse operator passed by the caller and may already include edge envelopes or inverse rescaling. $z_e$ remains a per-edge global feature, subsequently reduced onto target nodes by a shared scatter.

The general `torch` route uses alignment plans and shared indexing. The `triton_l2` route fuses gathering, matrix multiplication, and permutation over the fixed $l=0,1,2$ blocks:

| Input or Output | `triton_l2` Shape and Meaning |
|---|---|
| nodes, edge_index | `(N,9,C)`, `(2,E)`, full angular-momentum node order and two endpoints |
| forward matrices | `(E,9,9)`, consuming 1×1, 3×3, and 5×5 diagonal blocks |
| local endpoint result | `(E,9,2*C)`, first C channels for source, last C channels for target |
| inverse local values, inverse matrices | `(E,9,C_out)`, `(E,9,9)` |
| inverse global result | `(E,9,C_out)`, retained along the edge row domain |

This route requires one canonical copy per degree, `L=M=2`, explicit channels, dense matrices, and local `m_block`. Features and matrices must reside on the same CUDA device, match in FP32 or FP64, and have relevant channel counts that are positive powers of two. The wrapper checks endpoint bounds and arranges contiguous storage, while the full domain is determined jointly by construction and runtime guards.

### Forward Auxiliary Values and Derivative Graphs

`_aligned_execution` dispatches the same alignment plan to the two routes above. Triton forward also returns auxiliary tensors before rotation or after rearrangement for reading during ordinary eager first-order backward passes. Auxiliary outputs are explicitly marked non-differentiable.

| Derivative Call | Computation Path Used |
|---|---|
| Ordinary eager backward without derivative graph | Fused first-order kernel with forward auxiliary values; endpoint contributions reduced to nodes |
| Recorded derivative graph or compiled backward | Recomputes differentiable block actions and adjoints from saved raw features and matrices |
| Forward AD | Simultaneously computes contributions from both feature tangents and matrix tangents |

`_triton_wigner.differentiable` provides these rules for forward endpoint gathering and inverse lifting. Matrix adjoints form outer products of features and upstream adjoints per degree block, with structural zeros outside the blocks. `kernels` and `custom_ops` organize fused kernels and native operator registrations, using constant indices and a dedicated operator namespace maintained by that package.

The kernels originate from the local Fairchem UMA implementation, with the MIT license and provenance records preserved alongside the execution package. This note describes the actual execution and AD paths, while exact device, dtype, and compiled-nesting coverage are determined by the corresponding verification records. See [UMA execution selection](../networks/fairchem.md#aligned-execution) for model configuration entry points.

## Copy Grouping and Many-Body Tensor Programs {#polynomial}

Input copy connections and channel matching in weighted tensor products are declared independently by the mathematical plan. `GroupedWeightedTP` organizes Cartesian products, three-way aligned connections, and connections where two axes' product maps to a third axis by relationship, then merges basic coupling blocks sharing the same pattern into segmented polynomials. Reduced results are accumulated into canonical coefficients by output index.

Public TP weights have shape `(C,P)` or `(N,C,P)`. Upon crossing the internal execution boundary, weights are flattened path-first with channels innermost, and features are flattened according to the declared layout. Grouped execution stores weight column selections and path scale ratios so that in-group tensorization and public parameter coordinates are linked by the same plan. See [tensor products](../primitives/tensor_product.md#execution) for mathematical paths and environment variable switches.

### Degree-wise Contraction in a Fixed Basis

`BasisContractionProgram` consumes the normalized fixed basis from `ContractionPlan`. For correlation order $\nu$, output copy $k$, and basis path $\alpha$, it computes

$$
 y^{(k,\nu)}_{nmc}
 =\sum_{\alpha,a_1,\ldots,a_\nu}
 U^{k,\nu}_{a_1\cdots a_\nu,m,\alpha}
 w_{n,k,\nu,\alpha,c}\prod_{j=1}^{\nu}x_{na_jc}.
$$

For each active order and output copy, a tensor contraction program is generated at construction time taking logical weights `(N,W)` and basis-ordered features `(N,D*C)`, producing copy-first `(N,D_out*C)` outputs. Higher-level modules handle public layouts, leading-axis broadcasting, and logical weight assembly. Programs execute in FP32 or FP64 math precision, with outputs cast back to the weight dtype.

The fixed basis is a non-persistent execution buffer. Programs generate contraction graphs via shape placeholders and greedy path planning, evaluating directly in the forward pass. Unreachable outputs preserve the full output layout and retain structural-zero second-order connections for declared inputs and weights. See [symmetric contraction](../primitives/irreps_product.md#contraction) for fixed many-body bases, redundant coordinates, and reachable subspaces.

### Backend Dispatch and Fixed Coordinates

`configure_execution(module,policy="autograd")` selects the standard tensor polynomial path on CPU and CUDA. `auto` selects an executor based on device and operator support domains. Fused execution for weighted TP is organized per selected device backend, and the `uniform_1d` forward path of symmetric contraction additionally requires eligible shapes, backward gradient mode disabled, and forward AD inactive. `eval()` modifies the module's training flag, while executors dispatch according to these independent conditions.

`FixedParameter` represents fixed coordinates within logical weights while preserving the checkpoint role of a `Parameter`; `requires_grad_` calls continue to preserve its frozen flag. Its stored value can be updated via loading or explicit assignment, keeping training attributes and numerical state separately managed.

```python
import torch
from equitorch import ChanneledIrreps, Irreps, SymmetricContraction
from equitorch.core import configure_execution

spec = ChanneledIrreps(Irreps("1x0e+1x1o"), 2)
module = SymmetricContraction(spec, spec, correlation=2).double()
configure_execution(module, policy="autograd")
features = torch.randn(3, 4, 2, dtype=torch.float64, requires_grad=True)
output = module(features)
loss = output.square().sum()
gradient = torch.autograd.grad(loss, features, create_graph=True)[0]
direction = torch.randn_like(features)
hvp = torch.autograd.grad((gradient * direction).sum(), features)[0]
assert output.shape == gradient.shape == hvp.shape == features.shape
```

Both input and output carry the same O(3) direct sum with independent channels, and the squared-norm loss is invariant. Gradients reside in the dual representation of the input, and when the direction vector transforms jointly under the input representation, the HVP exhibits the same dual action. This example connects the loss and second-order directional derivatives through the public constructor and forward entry point.

### Independent Verification of Source Recursive CG Bases {#reference-basis}

`_mace_cg.U_matrix_real` is an independent constructor for source recursive bases derived from local MACE's `tools/cg.py`. A single call fixes one correlation order $\nu$, recursively composes real Wigner-3j couplings, and returns an alternating list `[irrep,U,...]` keyed by output label. Common non-scalar shapes of basis tensors are `(d_out,D,...,D,P)` with the input axis repeated $\nu$ times and singleton axes removed by the actual squeeze rule.

Component mode multiplies by $\sqrt{d_{\rm out}}$ at each coupling, whereas norm mode multiplies by $\sqrt{d_{\rm left}d_{\rm right}}$. At order 4, intermediate filtering is fixed to the natural-parity set with `l<12`. The function preserves recursive path coordinates. When recursive candidates exist but none match the target label, it returns a source placeholder string and a zero tensor. When the entire recursive candidate set is empty, reading the first record raises `IndexError`. Standard many-body primitives use bases selected by `ContractionPlan`, while source basis comparison and parameter mapping establish coordinate relationships via [many-body basis conversion](../conversion/contractions.md).

## Continuous Derivatives of Scalar Normalization {#scalar-normalization}

`ScalarLayerNorm` normalizes along the declared trailing axes of invariant scalars via `_layer_norm.scalar_layer_norm`. Let $\langle\cdot\rangle$ denote the reduction mean, $v=\langle(x-\langle x\rangle)^2\rangle$, $s=(v+\epsilon)^{-1/2}$, and $u=s(x-\langle x\rangle)$; then

$$
 \delta u=s\left[\delta x-\langle\delta x\rangle-u\langle u\delta x\rangle\right],
 \qquad \delta y=\gamma\delta u+u\delta\gamma+\delta\beta.
$$

The forward pass calls native `F.layer_norm`. Ordinary eager first-order backward uses the native kernel's statistics and reductions, whereas recorded derivative graphs, compiled backward passes, and JVP reconstruct differentiable statistics from the saved raw inputs, preserving mixed terms between inputs and affine parameters. For FP16/BF16, this path computes statistics in FP32 and casts the result back to the forward dtype.

`normalized_shape` and `epsilon` are fixed metadata, while input shapes and affine compatibility follow the native `LayerNorm` contract. Statistical scopes and group actions for higher-degree representations are declared by [equivariant normalization](../primitives/normalization.md). See [stochastic regularization and recomputation](regularization.md#execution) for RNG replay, checkpointing, and execution configuration timing.
