# O(2) / SO(2) Linear, Tensor Product, Gating, and Normalization

This page summarizes the core computational primitives on the two-dimensional orthogonal group $O(2)$ and the two-dimensional rotation group $SO(2)$ (using **`*O2`** as the canonical primary names, with `SO2*` retained as exact aliases). All primitives consume [IrrepsO2](../irreps/o2.md), and mixing $SO(2)$ and $O(2)$ representations is strictly prohibited.

## O(2) / SO(2) Frequency Linear {#linear}

`LinearO2` (alias `SO2Linear`) applies an independent linear map within each canonical block. Zero frequency is a scalar linear map, while positive frequencies are computed in `cos/sin` order:

$$
 \begin{pmatrix}y_c^{(m)}\\y_s^{(m)}\end{pmatrix}
 =\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}
  \begin{pmatrix}x_c^{(m)}\\x_s^{(m)}\end{pmatrix},\qquad
 y^{(0e)}=A_{0e}x^{(0e)}+b_{0e},\qquad y^{(0o)}=A_{0o}x^{(0o)}.
$$

- **$SO(2)$ mode**: Defaults to `mixing="complex"` (allowing $B_m\ne 0$), and bias is allowed at `m=0`.
- **$O(2)$ mode**: Defaults to and **enforces `mixing="real"`** (i.e., $B_m=0$; passing `mixing="complex"` explicitly raises an error); `0e` and `0o` are mapped independently, and **bias is prohibited for `0o`**.

Plain `IrrepsO2` uses `(...,D)`, while explicit channeled representations use `(...,D,C)`. `weight_shapes` / `weight_offsets` are keyed by integer frequency `m` in $SO(2)$ mode, and by strings `"0e"` / `"0o"` / `"1"` in $O(2)$ mode. `forward(x, weight=None, bias=None)` supports passing external weights and biases.

```python
from equitorch import ChanneledIrreps, LinearO2

linear = LinearO2(
    ChanneledIrreps("o2:2x0e+1x0o+3x1", 4),
    ChanneledIrreps("o2:3x0e+1x0o+2x1", 5),
)
# In O(2) mode, mixing="real" is automatically used, and bias acts only on 3x0e (bias.shape=(15,))
```

## O(2) / SO(2) Frequency and Parity Tensor Product {#tensor-product}

`TensorProductO2` and `FullTensorProductO2` (aliases `SO2TensorProduct`, `SO2FullTensorProduct`) perform bilinear coupling based on [TensorProductPlanO2](../irreps/coupling.md).

| Input representations | Branch | $SO(2)$ output | $O(2)$ output |
|---|---|---|---|
| `0`, `0` / `0e/o`, `0e/o` | `product` | `0` | `0e` (same parity) or `0o` (opposite parity) |
| `0` / `0e`, `m` | `product` | `m` | `m` |
| `0o`, `m` | `pseudoproduct` | — | `m` (left multiplication by $J$: $(-s, c)$) |
| `m`, `n` ($m\ne n > 0$) | `difference`, `sum` | `abs(m-n)`, `m+n` | `abs(m-n)`, `m+n` |
| `m`, `m` ($m>0$) | `dot`, `cross`, `sum` | `0`, `0`, `2m` | `0e`, `0o`, `2m` |

For positive-frequency inputs $(a,b)$ and $(c,d)$ (in `cos/sin` order), the bilinear branches are

$$
\begin{aligned}
\operatorname{sum}_{m+n}&=(ac-bd,\, ad+bc),\qquad
\operatorname{difference}_{|m-n|}=(ac+bd,\, \operatorname{sgn}(m-n)(bc-ad)),\\
\operatorname{dot}&=ac+bd,\qquad \operatorname{cross}=ad-bc,\qquad
\operatorname{pseudoproduct}(s, (c,d))=s(-d,\, c).
\end{aligned}
$$

## O(2) / SO(2) Real and Complex Gates {#gate}

As a core primitive, `GateO2` (alias `SO2RealGate`) **uniformly applies the same gating multiplication rule** $y_{a\alpha c}=\phi(g_{ac})x_{a\alpha c}$ to all representation blocks (`0e`, `0o`, and $m>0$); in $O(2)$ mode, it **enforces `mode="real"`** (`mode="complex"` is prohibited, and the caller is responsible for ensuring gate scalars $g_{ac}$ are $0^+$ true scalars). `SO(2)` mode supports `mode="complex"` complex-multiplication gating as well as `gate_groups` / `component_order` / `accumulation`.

## O(2) / SO(2) Equivariant Normalization {#norm}

`NormO2` (alias `SO2RealNorm`) performs unified norm normalization across all blocks of `IrrepsO2` based on a shared statistics kernel. In $O(2)$ mode, **`center=True` is prohibited** when `0o` blocks are present, and optional biases are allowed only on the trivial representation `0e`.

## API {#api}

::: equitorch.LinearO2
    options:
      heading_level: 3

::: equitorch.SO2Linear
    options:
      heading_level: 3

::: equitorch.core.TensorProductO2
    options:
      heading_level: 3

::: equitorch.core.FullTensorProductO2
    options:
      heading_level: 3

::: equitorch.core.SO2TensorProduct
    options:
      heading_level: 3

::: equitorch.core.SO2FullTensorProduct
    options:
      heading_level: 3

::: equitorch.GateO2
    options:
      heading_level: 3

::: equitorch.SO2RealGate
    options:
      heading_level: 3

::: equitorch.NormO2
    options:
      heading_level: 3

::: equitorch.SO2RealNorm
    options:
      heading_level: 3
