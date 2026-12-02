# Stochastic Regularization and Recomputed Execution

Stochastic regularization of equivariant features requires declaring the group action and sharing scope of masks. Graph-level path masks are shared across an entire graph, while representation-copy masks are shared across all components of the same irrep. Checkpointing and execution policies schedule the declared mathematical operations while preserving their parameters, input connections, and stochastic decisions.

## Invariant Masks and Fixed-Path Equivariance {#symmetry}

On representation components $m$, a scaling mask $a$ acts as an invariant scalar:

$$
 y_{imc}=a_{ic}x_{imc}.
$$

Thus all $m$ within the same canonical copy use the same value, and SO(2) cosine and sine pairs also share values. O(3) odd scalar features can be preserved, while stochastic masks apply an even-scalar action.

After fixing one sample, rotation checks should reuse the same mask. Under node, graph, or feature-group permutations, the corresponding masks are reordered synchronously. Two independent samples during training belong to different stochastic paths, and numerical comparisons require explicitly controlling the actual masks. A pointwise mask on a finite grid is a direction-dependent random field whose rotational behavior for a fixed sample also depends on how the field transforms.

## Per-Graph Path Drop {#graph}

`GraphDropPath(p)` samples one Bernoulli variable per graph:

$$
 y_i=\frac{M_{b(i)}}{1-p}x_i,\qquad M_b\sim\operatorname{Bernoulli}(1-p),\quad0\le p<1.
$$

Input is floating-point `(N,...)` with same-shape output; all features, irreps, feature groups, and channels share the graph mask. `batch (N,)` must be INT64 graph indices on the same device as input, and `num_graphs=B` must explicitly specify a non-negative graph count, allowing trailing empty graphs.

`sample_mask(x,B)` returns `(B,1,...)`, with the number of singleton axes matching the feature rank. Training sampling uses the operation order `floor((1-p)+rand)/(1-p)`. `forward(x,batch,B,mask=...)` can replay an already scaled mask, broadcasting to samples by graph index.

Eval mode and $p=0$ return the original input object while preserving RNG state, and still validate the sample axis, batch, and graph count. The constructor rejects $p=1$; an entire path can be disabled by explicitly supplying a zero mask in an active training configuration.

## Representation Copy and Feature Group Masks {#representation}

`EquivariantDropout` fixes the irreps, sampling domain, mask slots, and feature-group axes at construction. Inputs are floating-point features with non-empty irreps: `(N,*focus,D)` for plain irreps and `(N,*focus,D,C)` for explicit channels, where `*focus` must match `focus_shape` exactly.

SO(3)/O(3) can use a plain irreps object or string. SO(2) uses a typed `SO2RealIrreps` or a `ChanneledIrreps` wrapping it. The constructor selects the gate kernel for the corresponding group based on the irreps object.

`mask_groups` assigns a stochastic slot to each canonical copy, with duplicate indices sharing the same sample. Group indices may skip slots. `num_masks` specifies the total slot count, defaulting to the maximum group index plus one; it must cover all indices, and unused slots remain in the sampled shape.

| Configuration | Mask Leading Axis and Feature-Group Axes |
|---|---|
| `sampling="node"` | Leading axis is N; call does not consume batch or num_graphs |
| `sampling="graph"` | Leading axis is B; requires same-device INT64 batch and explicit num_graphs |
| `share_focus=False` | Feature-group axes are `focus_shape`, sampled independently per position |
| `share_focus=True` | Each feature-group axis has length 1, broadcast to declared group shape |

The trailing shape of the mask is `(num_masks,)`, or `(num_masks,C)` for explicit-channel inputs. `component_order` can declare an SO(2) coefficient storage permutation while masks continue routing by canonical copy. `component_mask_indices` gives the mask slot actually read by each stored component.

`sample_mask` calls PyTorch dropout on an all-ones tensor and returns pre-scaled multipliers. In training with $p<1$, kept entries are $1/(1-p)$; at $p=1$, sampling defaults to zero. Forward expands to components via plain Gate or SO2RealGate, preserving input gradient connections.

```python
import torch
from equitorch import ChanneledIrreps, Irreps
from equitorch.nn import EquivariantDropout, GraphDropPath

features = torch.randn(6, 9, 4)
drop = EquivariantDropout(
    ChanneledIrreps(Irreps("1x0+1x1+1x2"), 4), probability=0.2,
)
mask = drop.sample_mask(features)  # (6,3,4), scaled
output = drop(features, mask=mask)
assert output.shape == features.shape

path = GraphDropPath(0.1)
batch = torch.tensor([0, 0, 0, 1, 1, 1])
path_mask = path.sample_mask(features, 2)  # (2,1,1)
output = path(features, batch, num_graphs=2, mask=path_mask)
```

## Explicit Masks and Inactive Branches {#replay}

For both modules, `mask` must match the sampling plan shape exactly, share the input's device and dtype, and not require gradients. Active training branches directly use the supplied multipliers, with the caller responsible for their values and scaling conventions. An explicit mask overrides default sampling, including default zero sampling at $p=1$.

Eval mode and $p=0$ validate layout and required graph metadata on entry and then return the input directly, ignoring any passed mask. `sample_mask` returns an all-ones mask in these modes without consuming random numbers.

Graph sampling takes the explicit B as slot count; a non-zero graph count can still be declared and sampled per graph even with zero nodes. Consumption of empty nodes, empty groups, and RNG state is determined by the chosen sampling domain. Random generation order in compiled versus eager execution is determined by each executor; value-for-value comparison can inject the same actual mask.

Neither stochastic module has learnable parameters; layout mask indices are non-persistent state, and sampled masks are either returned to the caller or used in the current forward pass. See [Scalar Scaling](scalar_scaling.md) for parameters and broadcasting contracts of learnable residual scaling.

## Generating Sharing Rules from Spherical Layouts {#spherical}

`spherical_dropout(layout,C,p,sharing=...)` converts spherical degree and frequency metadata into mask routing.

| `sharing` | Shared Index |
|---|---|
| `all` | All copies share one slot; channels remain independent |
| `degree` | Same source angular degree `l` shares a slot |
| `degree_offset` | Shares slot by `l-|m|`; requires local SO(2) storage |

A full `l_major` layout uses an SO(3) gate, while other layouts use real SO(2) gates while preserving storage permutations. `degree` and `degree_offset` allocate $L+1$ stochastic slots, including potentially unused slots. The factory expands routing according to per-degree multiplicity and uniform M; per-copy non-uniformly truncated layouts can construct `EquivariantDropout` directly with explicit mask groups.

`degree_offset` can use different slots for different local frequencies of the same source `l`, following local SO(2) sharing rules. Fixed-mask checks for full SO(3) irreps require sharing the same value across all `m` in that irrep.

Equiformer V2's projection dropout uses channel masks shared across irreps, whereas V3's projections can sample per angular degree and channel. Graph path drop is applied before residual branches enter addition. Attention weights, exponentiated terms in normalization denominators, gate branches, and grid fields each have separate stochastic operation sites, declared respectively by [Attention](../primitives/scatter.md), [Scalar Gates](../primitives/activations.md), and [Grid Compositions](../primitives/grid.md).

## Checkpointing and Stochastic Decisions {#checkpoint}

`checkpoint_call(function,*args,**kwargs)` uses non-reentrant checkpointing; tensors and metadata are passed as explicit inputs, and the function's original outputs are returned. Geometry, radial values, matrices, and current batches must preserve their corresponding graph connections through call arguments.

$$
 \operatorname{Checkpoint}(f,x)=f(x),\qquad
 D_x\operatorname{Checkpoint}(f,x)=D_xf(x).
$$

Eager execution uses `preserve_rng_state=True`, replaying RNG state across PyTorch checkpoint's preserved scope, which covers CPU and one inferred device type. Other device types, custom Generators, and Python/NumPy RNG states must be managed by the caller. Compiled execution also uses selective context to save immutable operator outputs tagged with random seeds while preferring recomputation for remaining operations. Actual saved tensors may include dropout outputs or masks, with memory and speed gains depending on the specific computation graph.

Callers must ensure that functions, parameters, inputs, and external mutable state satisfy consistency requirements during recomputation. Mathematical keyword arguments configuring checkpointing are forwarded directly to the wrapped function. The recomputation scope of local grids, FFNs, or entire blocks is declared by their compositions, and operation order and stochastic branch sharing remain part of that composition's mathematical definition.

## Polynomial Execution Policies and Caching {#execution}

`configure_execution(module,policy=...)` traverses rebuildable executors in the module tree, rebuilds the selected backends, clears execution caches provided by modules, and returns the number of configured executors.

| `policy` | Execution Choice |
|---|---|
| `auto` | Selects executor based on device and operator support; optimized CUDA forward for symmetric contraction is used on calls where neither backward nor forward AD is active |
| `autograd` | Uses plain PyTorch polynomial execution path, suitable for computations requiring corresponding higher-order derivatives |

Configuration executes outside compiled tensor computations. Mathematical paths, parameter objects, and checkpoint values are preserved by the same module and plan, while the actual floating-point contraction order may vary across executors. Device/dtype moves and deepcopy prepare execution submodules according to the current policy, and their derived buffers are not written to checkpoints as learned state.

For weighted tensor products, `EQT_WEIGHTED_TP_GROUPING` selects path grouping at construction time and is enabled by default. Enabled values are `1/true/on` and disabled values are `0/false/off` (case-insensitive, surrounding whitespace ignored); other values raise an error. This environment variable controls the corresponding construction branch; see [Tensor Product](../primitives/tensor_product.md) for parameter coordinates and path semantics.

Fixed indices together with their adjoint sums, mixed derivatives of matrices and features, fused alignment, and degree-wise tensor programs jointly determine the execution path for continuous derivatives; see [Execution and Autograd](execution.md) for exact mathematics and shapes.

Source conversion must also verify probabilities, slot counts, routing, sampling domains, operation sites, and sharing relationships. An identical parameter dictionary alone cannot uniquely determine stochastic behavior; see [Conversion and Verification](../conversion/index.md) for conversion configurations and reports.

## API {#api}

::: equitorch.nn.GraphDropPath
::: equitorch.nn.EquivariantDropout
::: equitorch.nn.spherical_dropout
::: equitorch.nn.execution.checkpoint_call
::: equitorch.core.configure_execution