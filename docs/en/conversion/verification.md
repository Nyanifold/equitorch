# Numerical Equivalence, Source Parameter Gradients, and Higher-Order Observations

Numerical verification first declares inputs, outputs, differentiation objectives, and representation axes, then compares source and target in identical physical coordinates. State reports provide executable parameter mappings, while `VerificationReport` records the actually completed scope across forward passes, input derivatives, and source-coordinate parameter derivatives.

## Output Schema and Representation L2 {#comparison}

`outputs` maps required output names to `representation_axes`. Vectors can use `(-1,)`, matrices `(-2,-1)`, and an empty tuple treats each element as an independent scalar. All other axes together act as sample/channel axes. `compare_outputs` calls `compare_tensor` for every required key, while extra fields are selected by the caller's schema.

`compare_tensor` requires matching shapes and `dtype`s on both sides, non-empty required tensors, and all-finite values; the target may be moved to the source device for comparison. Integer and boolean values additionally require elementwise exact equality. Floating-point/complex diagnostics accumulate in FP64/`complex128`, flattening the representation axes of each sample and channel into a vector.

For the $j$-th representation vector, the error and reference scale are

$$
 e_j=\|y_j^{target}-y_j^{reference}\|_2,\qquad
 s_j=\|y_j^{reference}\|_2.
$$

All vectors must satisfy $e_j\le atol+rtol\,s_j$, while also checking the L2 norm of the mean difference vector averaged over non-representation axes. `TensorComparison` stores:

| Field | Actual Definition |
|---|---|
| `worst_l2` | $\max_j e_j$ |
| `mean_l2` | $\|J^{-1}\sum_j(y_j^{target}-y_j^{reference})\|_2$ |
| `relative_l2` | $\max_j e_j/\max(1,s_j)$ |
| `reference_norm` | $\max_j s_j$ |
| `shape`, `atol`, `rtol` | Shared shape and budget for that comparison |

The relative budget scale used for `mean_l2` is $J^{-1}\sum_js_j$. Maximum vector error and mean diagnostics are recorded separately; the two-axis L2 of a matrix is the Frobenius norm.

## Input Derivative Objectives and Report Scope {#input-derivatives}

`verify_pair` takes source/target callbacks and an independent `variable`. `energy_is_scalar=True` sums all elements of `loss_key`; otherwise a fixed covector projection in the same coefficient basis is used:

$$
 L=\operatorname{Re}\langle A,y\rangle,\qquad
 g_x=\nabla_xL,\qquad h_x=\nabla_x\langle v,g_x\rangle.
$$

Both sides use the same $A$ and $v$ at the same point. Under general group actions, transformation laws of inputs, outputs, covectors, and Hessian tangent vectors are declared by the caller. Parameters serve as scalar model coordinates whose comparison coordinates are determined by the conversion function.

Forward and derivative-reconstruction callbacks use the same local random seed, managing RNG on CPU and on the CUDA device where `variable` resides. Explicit `parameter_check` uses its own RNG policy, while built-in `parameter_gradient_check` manages same-seed evaluation internally. Both models and all their submodules are temporarily placed in `eval` mode, restoring each module's original `training` flag upon exit. The independent `variable` is copied with `detach().clone()` before enabling gradients, while other objects consumed by callbacks are handled according to each callback's own preparation and side-effect definitions.

`reference_energy`/`target_energy` return a `Mapping` containing `loss_key` to reconstruct the energy graph needed for differentiation; the tensor under that key is first checked for numerical consistency against the corresponding forward output. The target must connect to the declared variable, and the Hessian of a constant first derivative is represented as zero.

| Verification Layer | `scope`/State |
|---|---|
| `compare_outputs` | `forward` |
| Variable derivatives in `verify_pair` | `input_gradients`, `input_hvp` |
| Source parameter callbacks | `parameter_gradients`, `input_parameter_mixed`, and `parameter_hvp` when provided |
| Missing parameter mappings or mixed checks | `not_checked` records corresponding reasons |

`passed` indicates the presence of successful comparisons. `fully_verified` additionally requires `forward`, `input_gradients`, `input_hvp`, `parameter_gradients`, and `input_parameter_mixed` all to appear in `scope`, with `not_checked` empty. The number of parameter HVP directions is configured by the entry point.

## Parameter and Mixed Derivatives in Source Coordinates {#parameter-derivatives}

`parameter_gradient_check` maps current source parameters to target parameters according to `ConversionReport.mapped_parameters` and evaluates the target loss via `functional_call`. All names of a shared parameter are bound to the same `Tensor` object, and the full chain rule executes through automatic differentiation:

$$
 g_\theta=\nabla_\theta L(x,C(\theta)),\qquad
 m_\theta=\nabla_\theta\langle v,\nabla_xL\rangle.
$$

When `parameter_hvp_projections>0`, reproducible parameter directions $q$ are additionally used to compute

$$
 h_\theta=\nabla_\theta\langle q,g_\theta\rangle.
$$

Each trainable source `Parameter` is compared as a complete invariant coordinate vector using the Frobenius/L2 norm over all its axes. Frozen parameters enter state mapping and sharing checks, while derivative metrics enumerate current trainable source coordinates. Disconnected parameters record zero derivatives, and empty parameters store zero metrics of the corresponding empty shape.

When there are no trainable parameters, the callback returns an explicit `(1,)` zero metric under `parameter_gradient/no_trainable_parameters`. When custom callbacks are supplied, parameter gradients must cover all trainable source parameters, and mixed groups, when present, must also be complete. Parameter HVPs use directions numbered consecutively from `0`, with each direction covering the same complete parameter set.

## Module-Level Entry and Scalar Objectives {#module-entry}

`verify_module_conversion` accepts actual callbacks of the form `(module,variable)`, an output schema, `loss_key`, and optional `conversion`. When `conversion` is provided, source-coordinate parameter checking is automatically constructed, with the default parameter objective projecting all declared outputs via `required_output_objective`.

This brings independent vector heads and other public outputs into the parameter objective as well. Input derivatives use the declared `loss_key` objective, while parameter derivatives use its independently recorded common covector objective. Custom parameter objectives must provide scalar callbacks on both sides together with `parameter_objective_description`. Another interface is explicit `parameter_check`, with each configured through its respective arguments.

```python
import torch
from torch import nn
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import verify_module_conversion

reference = nn.Sequential(nn.Linear(2,3), nn.SiLU(), nn.Linear(3,1)).double()
target = nn.Sequential(nn.Linear(2,3), nn.SiLU(), nn.Linear(3,1)).double()
session = ConversionSession(reference, target)
with session.planning():
    session.common()
conversion = session.finish(
    source_constant=lambda name: None,
    target_constant=lambda name: None,
)
report = verify_module_conversion(
    reference, target, torch.randn(4,2,dtype=torch.float64),
    reference_forward=lambda module,x: {"features": module(x)},
    target_forward=lambda module,x: {"features": module(x)},
    outputs={"features": ()}, loss_key="features",
    conversion=conversion, energy_is_scalar=False, input_axes=(),
)
assert report.fully_verified
assert "parameter_hvp" in report.scope
```

## Practical Budgets Across Orders {#budgets}

Double-precision budgets are selected when input precision is FP64/`complex128`, while other variable precisions use the other set of defaults.

| Item | `atol` / `rtol` for FP32-class Variables | `atol` / `rtol` for FP64-class Variables |
|---|---|---|
| `verify_pair` default for forward and input gradients | `1e-5` / `1e-4` | `1e-10` / `1e-8` |
| `verify_pair` input HVP | `1e-4` / `1e-3` | `1e-8` / `1e-6` |
| `parameter_gradient_check` parameter gradients | `1e-5` / `1e-4` | `1e-10` / `1e-8` |
| Parameter mixed derivatives and parameter HVP | `1e-4` / `1e-3` | `1e-8` / `1e-6` |

The `atol`/`rtol` arguments of `verify_pair` override budgets for forward passes, reconstructed objectives, and input gradients, while input HVP uses its own fixed budget. Parameter-check callbacks select budgets from the table above based on `variable` precision. Full framework entry points may append their actually executed scopes to the report.

## Finite Differences from Actual Observables {#finite-difference}

Higher-order source observations can be constructed from converged finite differences of actual forward passes or actual first-order derivatives. Over a declared smooth input domain, the sixth-order central stencil is

$$
 D_hf=\frac{45[f(h)-f(-h)]-9[f(2h)-f(-2h)]+f(3h)-f(-3h)}{60h}.
$$

`finite_difference_jvp` displaces inputs along all declared directions simultaneously. The initial step is `step/max(1,max_k ||direction_k||_2)` and is halved successively, comparing consecutive results via the full-output Frobenius norm. Sample points retain each input's `requires_grad` flag, and the returned result matches the output shape/`dtype`/`device` while being detached from the computation graph.

`finite_difference_hessian` samples actual forces across every coordinate of single-graph `(N,3)` positions to form

$$
 \mathsf H_{ab}=-\frac{\partial F_a}{\partial x_b},\qquad
 F=-\nabla E\ \Longrightarrow\ \mathsf H=\nabla^2E.
$$

The result has shape `(1,3N,3N)`, directly stores each difference column, and preserves the computation graph actually returned by the selected force samples. Subsequent source parameter derivatives require `force_function` to return force samples with corresponding valid parameter connections. Halving convergence is likewise required before returning, and the raw difference matrix participates directly in comparison.

`parameter_gradient_check` with `reference_second_order=finite_difference` takes finite differences of actual source parameter gradients to produce mixed derivatives and parameter HVPs, while the target side uses analytic AD. `reference_fd_dtype` specifies the evaluation precision of the finite-differenced source, and `reference_dtype` specifies the evaluation precision of the source scalar objective and its first-order derivatives. Functional substitution reuses actual stored values and shared aliases, and budgets remain determined by the original `variable` precision.

```python
import torch
from equitorch.convert.base.verification import finite_difference_jvp, finite_difference_hessian

x = torch.tensor([[.2,-.1,.3]], dtype=torch.float64, requires_grad=True)
direction = torch.ones_like(x)
jvp = finite_difference_jvp(lambda value: value.square(), (x,), (direction,))
torch.testing.assert_close(jvp, 2*x)
hessian = finite_difference_hessian(lambda value: -3*value, x)
torch.testing.assert_close(hessian, 3*torch.eye(3,dtype=torch.float64)[None])
```

## Graph Helpers and Dictionary Side Effects {#graph-helpers}

`clone_data` calls `detach().clone()` on `Tensor`s, shallow-copies dictionaries and recurses per value, constructs recursive results for `list`/`tuple` using their types, and uses `deepcopy` for other objects. Tensors obtained from this function each have independent storage.

`position_geometry` first runs `clone_data`, then places the supplied `pos` into the result and recomputes `edge_vectors (E,3)` and `edge_lengths (E,1)`. When `unit_shifts` and `cell` are present, lattice-coordinate shifts are used; otherwise optional Cartesian `edge_cell_shift` is consumed, in both cases directed from the first endpoint to the second. Other fields retain their copied data state, and position derivatives connect through the actual `pos` passed in.

`canonical_graph_call` invokes `model(values)` directly when `keys=None`. When a `canonical→native` field mapping is provided, it first builds a new input dictionary sharing value references, runs the model, and generates a new dictionary for `Mapping` outputs by applying the reverse name mapping. The mapping checks for duplicate target names and input alias conflicts, while specific models still handle fields and tensors according to their own interfaces.

## API {#api}

::: equitorch.convert.base.verification.TensorComparison
::: equitorch.convert.base.verification.VerificationReport
::: equitorch.convert.base.verification.VerificationError
::: equitorch.convert.base.verification.compare_tensor
::: equitorch.convert.base.verification.compare_outputs
::: equitorch.convert.base.verification.verify_pair
::: equitorch.convert.base.verification.verify_module_conversion
::: equitorch.convert.base.verification.parameter_gradient_check
::: equitorch.convert.base.verification.required_output_objective
::: equitorch.convert.base.verification.finite_difference_jvp
::: equitorch.convert.base.verification.finite_difference_hessian
::: equitorch.convert.base.verification.clone_data
::: equitorch.convert.base.verification.position_geometry
::: equitorch.convert.base.verification.canonical_graph_call
