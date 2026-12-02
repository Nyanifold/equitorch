# Scalar Functions, Irreps Gating, and Spherical Nonlinearities

Choose an operator based on the inputs and where the nonlinearity takes place.

| Input and Goal | Entry Point |
|---|---|
| Elementwise activation of scalar features, or paired channel products | [Scalar Functions](#scalar) |
| Modulate irreducible representation (`irreps`) copies with invariant coefficients, or update scalar blocks inside them | [Irreps Gating](#irreps-gates) |
| Apply pointwise nonlinearities on spherical sample values and recover irrep coefficients | [Spherical Nonlinearity](#spherical-nonlinearity) |

## Scalar Functions {#scalar}

`ScalarActivation(activation,scale=s)` computes $s\phi(x)$ while preserving the input shape. It consumes scalar tensors directly; when using O(3) odd scalars, the caller must also ensure that the parity of the activation matches the declared output parity.

`SwiGLU` splits the last axis evenly into $x_A,x_B$ and computes

$$
 y=[s\operatorname{SiLU}(x_A)]\odot x_B,
 \qquad\operatorname{SiLU}(u)=u\sigma(u).
$$

`PairProduct` computes $x_A\odot x_B$. Both require nonzero rank and an even last axis, transforming shape `(...,2C)` to `(...,C)`. Compositions `LinearSwiGLU` and `LinearPairProduct` that generate the two halves via a preceding linear layer are documented in [Gating Network Compositions](../nn/gating.md#scalar).

A fixed `scale` explicitly specifies the required normalization constant. For activation normalization based on second moments or variances, see [Scalar Networks](../nn/scalar_networks.md).

### Scalar Function API

::: equitorch.ScalarActivation
    options:
      heading_level: 4

::: equitorch.SwiGLU
    options:
      heading_level: 4

::: equitorch.PairProduct
    options:
      heading_level: 4

## Gated Irreps Functions {#irreps-gates}

### Invariant Scalar Gates for SO(3)/O(3) {#contract}

`Gate` requires the gate slot inputs to be final invariants (O(3) even scalars or SO(3) scalars); odd scalar features themselves can serve as gated features, preserving their own parity after multiplication by an even gate. If the raw source is an O(3) odd scalar $s$, you must first take $|s|$, $s^2$, or form a bilinear product $st$ with another odd scalar $t$ (parity $(-1)(-1)=+1$) externally before passing the resulting even scalar into the gate slot. `Gate` accepts raw gate tensors and does not numerically validate parity; the caller must guarantee in the branch declaration that the weights after gate activation remain invariant.

For canonical copy $a$, irrep component $m$, and channel $c$,

$$
 y_{amc}=x_{amc}\,\phi(g_{q(a),c}).
$$

$q(a)$ maps each canonical copy to its gate-sharing group. When `act_gates=None`, $\phi$ is the identity function. Invariance of the gates themselves is guaranteed by the generating branch.

| Feature Declaration | Feature Shape | Gate Shape |
|---|---|---|
| Plain `Irreps` | `(...,D)` | `(...,G)` |
| Explicit channeled `Irreps` | `(...,D,C)` | `(...,G,C)` |
| `Gate(channel_shared=True)` | `(...,D,C)` | `(...,G,1)` |

The output has the same shape as the features. Leading axes must match strictly, and the gate and channel axes match according to the table. By default, $G$ is the total number of canonical copies, and all irrep components share the gate of their owning copy. `gate_groups` can assign a sharing group to each canonical copy, with indices completely covering consecutive $0,\ldots,G-1$. `channel_shared=True` requires an explicit channeled declaration and shares each group's scalar across all channels.

```python
import torch
from equitorch import ChanneledIrreps, Gate, Irreps

activation = Gate(None, ChanneledIrreps(Irreps("2x0e+1x1o"), 4))
features = torch.randn(5, 5, 4)
gates = torch.randn(5, 3, 4)
result = activation(features, gates)  # (5,5,4)
```

For the O(2)/SO(2) gating primitive `GateO2` (alias `SO2RealGate`), see [O(2) / SO(2) Real and Complex Gates](o2_ops.md#gate).

### Value-Gate Packing and Per-Degree Spherical Gating Compositions {#compositions}

`IrrepsGatedActivation` and `GlobalGatedLinear`, which append gate slots to the end of the same tensor, as well as `SphericalGate` and `spherical_tensor_gate`, which split and route along `(lmax, mmax, order)` spherical layouts, belong to shared network compositions; see [Scalar Activations and Per-Degree Gating](../nn/gating.md).

### Execution Options for Shared Gates {#implementation}

The `accumulation` option on `Gate` and real-mode `SO2RealGate` controls the backward reduction for repeated gate indices. `wide` uses shared-index extraction with the `scatter_add` path, whereas `input` preserves input-precision rounding of `index_select/index_add` under FP16/BF16 and uses the shared path under FP32/FP64. Sharing relationships and mathematical parameter coordinates are determined by the same construction plan.

Gate indices are non-persistent buffers. Compositions such as radial modulation, per-degree scaling, and attention head gates can directly generate invariant scalars of the required shape and reuse the pure gate's copy-expansion rules. Their parameters, residual placement, and gate-generating networks are declared by their respective compositions.

### Gating API {#api}

::: equitorch.Gate
    options:
      heading_level: 4

## Spherical Nonlinear Functions {#spherical-nonlinearity}

Compositions `SphericalGridActivation` and `GatedSphericalGridActivation`, which apply pointwise nonlinearities at spherical sample points and analyze back to coefficient space, are documented in [Grid Nonlinearity and Polynomial Networks](../nn/grid.md#activation); for [quadrature range, aliasing, and equivariance error](grid.md#quadrature) on finite grids, see the grid primitives page.
