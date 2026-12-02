# Weight-Side Low-Rank Parameterization and Merging

Low-rank adaptation adds learned increments in the parameter coordinates of an existing equivariant linear layer. The shared composition first synthesizes the effective matrix, which is then consumed by the original per-irrep or SO(2) linear layer; representation transformations, feature layouts, and message aggregation remain declared by those operators.

## Factors, Output Groups, and Sharing {#definition}

`LowRankWeight` defines

$$
 W_{eff}=W_{base}+sBA,
$$

where the input width is $I$, the rank parameter is $r$, the output group shape is `output_shape`, and $O=\prod\mathrm{output\_shape}$. The full shapes of the parameters are

| Object | Shape |
|---|---|
| Base and effective matrix | `(*batch_shape,*output_shape,I)` |
| Input basis A | `(*batch_shape,r,I)` |
| Output factor B | `(*batch_shape,O,r)` |

All dimensions must be positive integers, and `output_shape` must be non-empty. The batch axes form independent parameter domains, and output groups share the input basis A within the same batch entry. For example, a per-angular-degree, per-feature-group linear layer uses `batch_shape=(L+1,)` and `output_shape=(F,O_channel)`, where groups of the same angular degree `l` share A. The real and imaginary outputs of an SO(2) frequency can also be placed in the same output group to share the corresponding input basis.

A is initialized from a normal distribution with standard deviation $r^{-1/2}$, and B is initialized to zero, so the initial effective matrix equals the base matrix. `scale` is a finite Python real number, which may be zero or negative. The initial first-order gradient of the increment with respect to A is zero, while the gradient with respect to B is determined by the actual loss.

`delta()` returns $sBA$ with the same shape as the base matrix, and `forward(base)` validates the base shape before summing. `contraction="output_first"` contracts B and A in that order, while `"input_first"` contracts A and B with reversed output axes and then transposes. Both expressions synthesize the matrix on the weight side, and their floating-point execution order can affect rounding.

## Installing onto Existing Linear Layers {#install}

`parametrize_low_rank(module,name,...)` registers the adapter on an existing public Parameter. The base tensor shape must match the declaration exactly, and the parameter must not already be parametrized. The device and dtype of the adapter follow the base weight.

The return value is the registered `LowRankWeight`, and the effective parameter is still accessed via `getattr(module,name)`. The PyTorch parameter paths are

| Path | Stored Content |
|---|---|
| `parametrizations.<name>.original` | Base weight |
| `parametrizations.<name>.0.A` | Input factor |
| `parametrizations.<name>.0.B` | Output factor |

By default, `freeze_base=True` freezes the base matrix. Setting it to False preserves its existing training flag. A and B are constructed as trainable Parameters, while other parameters keep their original training flags; subsequent fine-tuning scope is set by the caller.

```python
import torch
from equitorch.irreps import SphericalLayout
from equitorch.nn import DegreeChannelLinear, parametrize_low_rank, merge_low_rank

layout = SphericalLayout(2, 2)
linear = DegreeChannelLinear(layout, 3, 4, num_focus=2)
adapter = parametrize_low_rank(
    linear, "weight", input_size=3, output_shape=(2, 4),
    batch_shape=(3,), rank=2, scale=1.5,
)
features = torch.randn(5, layout.dim, 2, 3)
output = linear(features)  # (5,9,2,4)
plain = merge_low_rank(linear)
assert torch.equal(plain(features), output)
```

`low_rank_adapter(module,name)` resolves a single registered adapter. It returns None if not parametrized, and raises an error if other parametrizations or stacked parametrizations are present. This interface can also read numeric member names of a ParameterList.

The adapter stores the factor parameters, while shape, rank, scaling, and contraction mode belong to the construction configuration. When loading a state_dict, the parametrization topology must first be constructed with the same configuration. Existing compiled artifacts need to be re-prepared according to parameter topology changes; models with explicit cache hooks can call the shared [clear_execution_caches](execution.md#cache-clearing) to clean up.

## Explicit Merging and Trainability {#merge}

`merge_low_rank(module,inplace=False,trainable=None)` exports the current effective matrix as a plain Parameter and removes the A/B parametrization.

$$
 W_{merged}\leftarrow W_{base}+sBA.
$$

By default, it first deep-copies the module tree and returns the merged copy. `inplace=True` modifies the passed tree. `trainable=None` preserves the training flag of each base matrix, an explicit bool sets the flag on the merged matrices, and the flags of remaining parameters keep their original values. When the original base is frozen, the merged matrix is also frozen by default.

Merging requires every encountered parametrization to be a single `LowRankWeight`. Before removing parametrizations, all effective weights are collected and checked for finiteness. Invalid inplace/trainable types, other parametrizations, or non-finite effective weights are rejected before modifying the target parametrizations.

Merging changes the parameter coordinates while preserving the current effective linear map. To continue training, an optimizer should be constructed for the new parameter set, and parameter conversion reports created prior to merging must also be rebuilt against the new coordinates.

## Shared Parameters and Caches {#sharing}

Merging uses the object identities of base, A, and B together with shape, rank, scaling, and contraction configuration to determine the merged coordinates.

- When base, factors, and configuration are all shared, the merged result continues to share a single Parameter.
- Layers that only share the base while using different factors or configurations generate separate merged parameters.
- Plain layers that do not install an adapter but reference the same base preserve the original base value and training flag.
- Independent parameters with equal numerical values retain independent coordinates.

The utility first saves snapshots of each effective matrix, then restores the original base and installs the merged parameter. For dynamic parametrization classes shared across deepcopy, it isolates the class object before removing parametrization attributes, preserving the usability of the original model and other copies.

After merging completes, it calls any `clear_execution_cache` hooks actually provided in the module tree. Merge cache clearing and [polynomial execution policies](regularization.md#execution) are declared separately; fixed mathematical plans and rebuildable backends remain managed by their owning modules.

## Equivariant Networks and Source Conversion {#conversion}

When the base linear layer shares its matrix across all representation components of each irrep, the weight-side low-rank increment preserves the same connectivity structure. The partitioning of canonical copies, channels, and feature groups is determined by the layer's weight shape, and the sharing scope of the input basis is determined by the shape contract on this page.

SeZM's SO(3)/SO(2) adapted linear layers, grid FFNs, and attention projections can connect to shared operators through this parametrization. Conversion maps according to the actual base, A, B, scaling, factor axes, and training flags, preserving the independence of source parameters. Python scaling used in source forward passes and checkpoint-folded buffers may represent different floating-point computation paths; conversion and explicit merging should match the declared target behavior.

Equivalence of values and input derivatives, A/B parameter gradients, and the merged parameter space are verified separately. See [Conversion and Verification](../conversion/index.md) for conversion configurations and reports.

## API {#api}

::: equitorch.nn.LowRankWeight
::: equitorch.nn.parametrize_low_rank
::: equitorch.nn.low_rank_adapter
::: equitorch.nn.merge_low_rank