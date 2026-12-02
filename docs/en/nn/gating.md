# Scalar Functions, Value-Gate Packing, and Degree-wise Gating

Building upon the core [invariant scalar gates and scalar primitives](../primitives/activations.md), the modules on this page handle linear generation of scalar gates, same-tensor value-gate packing, and combinations of spherical-layout splitting with degree-wise gating.

## Linear Scalar Activation Compositions {#scalar}

`LinearSwiGLU` and `LinearPairProduct` first use a standard `nn.Linear` to generate two scalar halves, then execute `SwiGLU` or `PairProduct` respectively; inputs `(...,in_features)` map to outputs `(...,out_features)`, with parameters held by the linear layer.

::: equitorch.nn.LinearSwiGLU
    options:
      heading_level: 3

::: equitorch.nn.LinearPairProduct
    options:
      heading_level: 3

## Input Packing of Values and Gates {#compositions}

`IrrepsGatedActivation` organizes scalar activations and higher-degree gates for arbitrary output `irreps`. Each higher-degree canonical copy requires one even scalar or SO(3) scalar gate; the input representation appends these gates inside the canonical trivial scalar block, with actual scalar features placed before the gates. Flat inputs are `(...,D_in)` and explicit-channel inputs are `(...,D_in,C)`, while outputs use the declared `D_out` and the same layout.

`scalar_activations` selects degree-0 activations by parity label, and `gate_activation` processes the independent gates. The output representation follows the constructor declaration, and the parity of odd scalar activations must be guaranteed by the caller.

`GlobalGatedLinear` composes `PerIrrepLinear` with this activation, consuming flat SO(3) features `(...,D)` containing scalars, generating values and gates, and restoring the same-shaped output. The scalar branch uses SiLU and the gate branch uses Sigmoid; this composition suits flat SO(3) features that need to jointly learn value projections and gate generation.

## Scalar Activation and Degree-wise Gating {#spherical}

`SphericalGate(L,M,C,order=...)` requires one copy per degree and accepts coefficients `(...,D,C)` together with an independent gate source `(...,L,C)`, connecting the two branches via the following split:

- `inputs[..., :1, :]` is the global $l=0$ slot, which independently applies the scalar activation $\phi_0$ (defaulting to SiLU).
- `inputs[..., 1:, :]` holds all retained coefficients from global $l>0$ (including copies in local $m=0$ originating from $l>0$).
- `scalars[..., l-1, c]` is the separately passed gate for degree $l$ and channel $c$, which after $\phi_g$ (defaulting to Sigmoid) is broadcast by source degree $l$ to the retained components of that degree:

$$
 y^{(0)}=\phi_0(x^{(0)}),\qquad
 y^{(l)}_{mc}=x^{(l)}_{mc}\phi_g(g_{lc}),\quad l>0.
$$

Full `l_major` coefficients use the core [Gate](../primitives/activations.md#contract), while local or truncated coefficients use real-mode [SO2RealGate](../primitives/o2_ops.md#gate), concatenated back along the coefficient axis at the end. Note the distinction between this two-input split and `IrrepsGatedActivation`, which appends gate slots to the end of the trivial representation block in the same tensor. `GateActivation` in the EquiformerV2 source corresponds to this combination of scalar activation and degree-wise gating (whereas the Separable $S^2$ Activation in its paper corresponds to an independent scalar branch replacing the degree-0 slot of spherical grid projection).

```python
import torch
from equitorch.nn import SphericalGate

activation = SphericalGate(3, 1, 8, order="m_block")
features = torch.randn(2, 10, 8)
gates = torch.randn(2, 3, 8)
assert activation(features, gates).shape == features.shape
```

`spherical_tensor_gate` is the shared factory for constructing the pure gate above, declaring $L,M,C$, component ordering, and optional sharing groups. `include_scalar` determines whether global degree 0 is also included among gated features.

## API {#api}

::: equitorch.nn.IrrepsGatedActivation
    options:
      heading_level: 3

::: equitorch.nn.gating.GlobalGatedLinear
    options:
      heading_level: 3

::: equitorch.nn.SphericalGate
    options:
      heading_level: 3

::: equitorch.nn.gating.spherical_tensor_gate
    options:
      heading_level: 3
