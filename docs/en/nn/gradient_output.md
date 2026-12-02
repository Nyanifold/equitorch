# Negative-Gradient Readout on Named Fields

`GradientOutput` computes the negative gradient of a scalar target already present in a dictionary and writes the results into declared keys. It is suited for exposing derivatives with respect to an input at the end of an existing differentiable computation chain. When wrapping an energy forward pass, applying strain, or organizing volume normalization, use the compositions in [physical derivative readouts](physical_readout.md).

## Mathematical Action and Transformation Laws {#definition}

Let $s$ be the scalar field in the dictionary and $x_k$ be the fields to differentiate with respect to; the output is

$$
 g_k=-\frac{\partial\sum s}{\partial x_k}.
$$

All elements of the target tensor are summed together, and each derivative has the same shape as its corresponding input. If the target is invariant under a group action and inputs transform as $x'_k=T_kx_k$, then the derivatives transform under the dual action:

$$
 g'_k=T_k^{-\mathsf T}g_k.
$$

In the orthogonal real basis of SO(3)/O(3), the dual can be expressed by the same representation matrix. The negative gradient with respect to positions is a Cartesian vector; a translation-invariant target yields translation-invariant gradients, and node permutations synchronously reorder node derivatives. The representation of higher-order derivatives is determined jointly by the dual actions on each differentiated axis.

## Inputs, Outputs, and Keys {#dictionary}

The constructor declares the dictionary contract via `scalar_key`, `keys`, `prefix`, and `suffix`.

| Item | Actual Behavior |
|---|---|
| Target read | Reads `data[scalar_key]` (default `total_energy`) when at least one input to differentiate exists |
| Variable read | Consumes existing input fields in the order of `keys`, skipping missing fields |
| Field written | Writes `prefix+k+suffix` (e.g., default `grad_pos`) for non-`None` derivatives |
| Returned object | Shallow copy of the input dictionary; original entries remain, written outputs overwrite matching keys |
| Shared-tensor side effect | Calls `requires_grad_(True)` on actual variables shared with the input dictionary |

When `keys=None` or an empty list, the target is not read and a shallow copy is returned directly. The derivative of an unconnected input is `None`, leaving any existing value under its output key untouched. If explicit zero tensors are needed for unconnected inputs, the caller should declare that output policy.

The target can be a `(...)` tensor, and variables can take any tensor shape supporting autograd. The module differentiates along the inputs' actual graph connections, while representations, physical quantities, and units are defined by the fields.

## Autograd Connectivity and Execution Modes {#autograd}

Variables to differentiate must already have gradients enabled when the computation producing the target occurs, and the target graph must actually connect to those tensors. Calling `requires_grad_(True)` during forward only acts on the existing variable state, whereas dependencies of an existing target are determined by prior computation. Variables must also satisfy PyTorch's requirements for in-place `requires_grad` setting.

The target must be a differentiable tensor. `allow_unused=True` permits a differentiable target not to depend on some variable, returning `None` for its gradient. Differentiating a scalar target without an autograd graph raises an error. Calls must occur in a gradient-enabled context, and the module executes under the current context.

`self.training` determines `create_graph`. Training mode sets `create_graph=True` to build a computation graph for differentiable derivative operations. The gradient of a linear target may be a constant without `grad_fn`, which requires handling if differentiated further. Eval mode uses `create_graph=False`. Both modes use `retain_graph=True`, preserving the target graph for subsequent differentiation.

```python
import torch
from equitorch import GradientOutput

pos = torch.tensor([[1., 2., 3.]], requires_grad=True)
energy = 0.5 * pos.square().sum().reshape(1)
readout = GradientOutput(keys=["pos"])
result = readout({"pos": pos, "total_energy": energy})
assert torch.equal(result["grad_pos"], -pos)  # (1,3)
```

## Shared VJP Interface {#vjp}

`scalar_gradients` provides an explicit interface for the same autograd call. By default, it computes the gradient of `scalar.sum()` with respect to a sequence of variables, returning values in the same order as the variables. When `grad_outputs` is passed, it executes a VJP with the specified seed:

$$
 g_k=\left(\frac{\partial s}{\partial x_k}\right)^{\mathsf T}v.
$$

`grad_outputs` must match the shape of the target tensor. When a general equivariant target transforms as $s'=Ss$, the seed must transform as $v'=S^{-\mathsf T}v$ for the VJP to follow the dual action of the inputs. When using a fixed seed, verify whether that contraction is invariant.

The caller explicitly specifies `create_graph`, `retain_graph`, and `allow_unused`. This function returns direct gradients, while sign negation, strain, forces, stress, and graph reductions are defined by the corresponding readout compositions. Inputs, target, and seed must preserve consistent graph connectivity for that physical task.

## API {#api}

::: equitorch.GradientOutput
    options:
      heading_level: 3

::: equitorch.nn.readouts.physical_readout.scalar_gradients
    options:
      heading_level: 3
