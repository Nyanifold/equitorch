# O(2) / SO(2) 线性、张量积、门控与归一化

本页汇总二维正交群 $O(2)$ 与二维旋转群 $SO(2)$ 上的核心运算原语（采用 **`*O2`** 规范主名，保留 `SO2*` 精确别名）。所有原语均消费 [IrrepsO2](../irreps/o2.md)，严格禁止混用 $SO(2)$ 与 $O(2)$ 表示。

## O(2) / SO(2) 频率线性 {#linear}

`LinearO2`（别名 `SO2Linear`）在各规范块内应用独立线性映射。零频为标量线性，正频按 `cos/sin` 顺序计算：

$$
 \begin{pmatrix}y_c^{(m)}\\y_s^{(m)}\end{pmatrix}
 =\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}
  \begin{pmatrix}x_c^{(m)}\\x_s^{(m)}\end{pmatrix},\qquad
 y^{(0e)}=A_{0e}x^{(0e)}+b_{0e},\qquad y^{(0o)}=A_{0o}x^{(0o)}.
$$

- **$SO(2)$ 模式**：默认 `mixing="complex"`（允许 $B_m\ne 0$），`m=0` 允许偏置。
- **$O(2)$ 模式**：默认且**强制 `mixing="real"`**（即 $B_m=0$，显式传入 `mixing="complex"` 时报错）；`0e` 与 `0o` 各自独立映射，且 **`0o` 禁止偏置**。

普通 `IrrepsO2` 使用 `(...,D)`，显式带通道表示使用 `(...,D,C)`。`weight_shapes` / `weight_offsets` 在 $SO(2)$ 模式下以整数频率 `m` 为键，在 $O(2)$ 模式下以字符串 `"0e"` / `"0o"` / `"1"` 为键。`forward(x, weight=None, bias=None)` 支持传入外部权重与偏置。

```python
from equitorch import ChanneledIrreps, LinearO2

linear = LinearO2(
    ChanneledIrreps("o2:2x0e+1x0o+3x1", 4),
    ChanneledIrreps("o2:3x0e+1x0o+2x1", 5),
)
# O(2) 模式下自动使用 mixing="real"，bias 仅作用于 3x0e (bias.shape=(15,))
```

## O(2) / SO(2) 频率与宇称张量积 {#tensor-product}

`TensorProductO2` 与 `FullTensorProductO2`（别名 `SO2TensorProduct`、`SO2FullTensorProduct`）基于 [TensorProductPlanO2](../irreps/coupling.md) 执行双线性耦合。

| 输入表示 | 分支 | $SO(2)$ 输出 | $O(2)$ 输出 |
|---|---|---|---|
| `0`、`0` / `0e/o`、`0e/o` | `product` | `0` | `0e`（同宇称）或 `0o`（异宇称） |
| `0` / `0e`、`m` | `product` | `m` | `m` |
| `0o`、`m` | `pseudoproduct` | — | `m`（左乘 $J$：$(-s, c)$） |
| `m`、`n`（$m\ne n > 0$） | `difference`、`sum` | `abs(m-n)`、`m+n` | `abs(m-n)`、`m+n` |
| `m`、`m`（$m>0$） | `dot`、`cross`、`sum` | `0`、`0`、`2m` | `0e`、`0o`、`2m` |

对正频输入 $(a,b)$、$(c,d)$（`cos/sin` 顺序），双线性分支为

$$
\begin{aligned}
\operatorname{sum}_{m+n}&=(ac-bd,\, ad+bc),\qquad
\operatorname{difference}_{|m-n|}=(ac+bd,\, \operatorname{sgn}(m-n)(bc-ad)),\\
\operatorname{dot}&=ac+bd,\qquad \operatorname{cross}=ad-bc,\qquad
\operatorname{pseudoproduct}(s, (c,d))=s(-d,\, c).
\end{aligned}
$$

## O(2) / SO(2) 实门与复门 {#gate}

`GateO2`（别名 `SO2RealGate`）作为核心原语，对所有表示块（`0e`、`0o` 与 $m>0$）**一律使用统一的门控乘法规则** $y_{a\alpha c}=\phi(g_{ac})x_{a\alpha c}$；在 $O(2)$ 模式下**强制 `mode="real"`**（禁止 `mode="complex"`，由上层保证门标量 $g_{ac}$ 为 $0^+$ 真标量）。`SO(2)` 模式支持 `mode="complex"` 复乘门控与 `gate_groups` / `component_order` / `accumulation`。

## O(2) / SO(2) 等变归一化 {#norm}

`NormO2`（别名 `SO2RealNorm`）基于共享统计内核对 `IrrepsO2` 各块执行统一的范数归一化。在 $O(2)$ 模式下，含 `0o` 块时**禁止 `center=True`**，可选偏置仅允许作用于平凡表示 `0e`。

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
