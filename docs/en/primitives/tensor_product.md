# Tensor Products, Inner Products, and Weighted Messages

Tensor products couple information from two representations into allowed output representations. When selecting an operator, one must separately specify representation paths, canonical copy connections, and channel matching. Weighted tensor products learn coefficients over these connections, full tensor products retain independent outputs for every pair of input copies, and inner products contract corresponding components into invariants.

## Representation Paths and Copy Connections {#paths}

For SO(3), input degrees $l_1,l_2$ can couple to $|l_1-l_2|\le l_3\le l_1+l_2$. O(3) additionally requires the output parity to equal the product of the input parities. `TensorProductPlan` establishes the paths, output copies, and fixed layouts according to these rules.

`paths=[(i,j,k), ...]` selects canonical representation blocks, whereas `copy_paths=[(I,J,K), ...]` selects canonical global copies. They express zero-based connections between canonical block indices and between global copy indices of the respective representation sequences. Consider the following example:

| Endpoint | Representation | Specified block and its canonical global copy indices |
|---|---|---|
| First input | `2x0e+3x1o` | Block `1` is `3x1o`, with global copies `2, 3, 4` |
| Second input | `0e+1o` | Block `1` is `1o`, with global copy `1` |
| Output | `0e+2x1o+2e` | Block `2` is `2e`, with global copy `3` |

`paths=[(1,1,2)]` retains the single block triplet $1o\otimes 1o\to 2e$, which by default expands into the three copy paths `(2,1,3)`, `(3,1,3)`, and `(4,1,3)`; `copy_paths=[(3,1,3)]` selects only the middle connection. `weight_paths` gives the actual ordering of parameter columns, and `weight_numel` of a weighted operator is the total parameter count including channels; external weight generation should follow the copy column ordering in `weight_paths`.

Let $\alpha$ label a copy path and $c$ an independent channel; weighted `uuu` coupling is given by

$$
y^{l_3,K}_{n,m_3,c}=
\sum_{\alpha:(I,J,K)} w_{n,c,\alpha}
\sum_{m_1,m_2} C^{\alpha}_{m_1m_2m_3}
 x^{l_1,I}_{n,m_1,c}z^{l_2,J}_{n,m_2,c}.
$$

The fixed coefficients $C^\alpha$ incorporate CG component normalization and incoming-path normalization per output copy. Base multiplicities may differ across degrees, while the role of independent channels is uniformly declared by the mode.

The CG map satisfies the intertwining relation $C^\alpha(\rho_1(g)\otimes\rho_2(g))=\rho_3(g)C^\alpha$. When both inputs transform together and path weights remain invariant, the pathwise weighted sum therefore satisfies

$$
 \operatorname{TP}(\rho_1(g)x,\rho_2(g)z;w)
 =\rho_3(g)\operatorname{TP}(x,z;w).
$$

Each coordinate of external weights carries the trivial representation—an even scalar under O(3), or an invariant scalar under SO(3) or SO(2). If weights are generated from inputs, they must also satisfy $w(\rho_1(g)x,\rho_2(g)z)=w(x,z)$. Using distinct weights per sample or per channel is compatible with this requirement.

## Channel Modes and Shapes {#channel-modes}

`ChanneledIrreps` separates base multiplicity from the independent `C` axis. SO(3)/O(3) tensor products always preserve an explicit `C` axis on the first input, and both inputs share the leading dimension `N`.

| Mode | First input | Second input | Channel behavior |
|---|---|---|---|
| `uuu` | `(N,D1,C)` | `(N,D2,C)` | One-to-one channel correspondence across all three endpoints |
| `u1u` | `(N,D1,C)` | `(N,D2)` or `(N,D2,1)` | Single-channel second input shared across all `C` |
| `uu1` | `(N,D1,C)` | `(N,D2,C)` | Paired input channels reduced to a single output channel |

The second input shape in `u1u` is determined by a plain or explicit single-channel declaration. Outputs for `uuu`/`u1u` have shape `(N,D3,C)`, while `uu1` outputs use `(N,D3)` or `(N,D3,1)` according to the plain or channeled declaration. Each `D` is the dimension of the corresponding base irreps, including base multiplicity.

One-to-one channel correspondence is independent of canonical copy connections. Default weighted connections enumerate the Cartesian product of copies between valid blocks, whereas custom `copy_paths` can express three-way alignment, pairing two copy axes to a third axis, and similar patterns. This preserves the desired couplings while accurately organizing weights by parameter columns.

!!! note "Mapping to e3nn instructions"
    When expanding a canonical copy in equitorch into a repeated block on the e3nn side with multiplicity equal to the number of independent channels $C$, the correspondence is as follows (note the distinction between "axis length equal to 1" and "index equal to 1"):

    | equitorch mode | e3nn connection mode and constraint | Parameter shape for one concrete copy connection |
    |---|---|---|
    | `uuu` | `uuu`, multiplicity axes of all three endpoints paired one-to-one by channel | `(C,)` |
    | `u1u` | `uvu`, multiplicity axis $v$ of the second input has length `1` | `(C, 1)` |
    | `uu1` | `uuw`, output multiplicity axis $w$ has length `1`, and shared input channels are reduced | `(C, 1)` |

    This correspondence describes only channel connection semantics and does not determine path normalization, path ordering, or flat weight storage order.

## Weighted and Full Tensor Products {#weighted-and-full}

`TensorProduct` declares the output representation explicitly. Internal parameters have shape `(C,P)`, and shared `(C,P)` or per-sample `(N,C,P)` weights may also be supplied at forward time. `internal_weights=False` declares external weights. The number of paths `P` comes from actual copy connections and is independent of the input row count `N`.

```python
import torch
from equitorch.irreps import Irreps, ChanneledIrreps
from equitorch.core import TensorProduct

spec = ChanneledIrreps(Irreps("1x0+1x1"), 4)
product = TensorProduct(spec, spec, spec, mode="uuu")
x = torch.randn(2,4,4)
z = torch.randn(2,4,4)
y = product(x,z)
assert y.shape == (2,4,4)
```

`FullTensorProduct` generates the complete coupled output for every pair of input copies, selecting retained representations via `irreps_out_filter`. Distinct output copies retain independent coordinates and can subsequently be mixed with per-irrep linear layers. `uuu` and `u1u` preserve `C`, while `uu1` reduces over the shared channels with the corresponding $\frac{1}{\sqrt C}$ normalization.

When downstream layers consume only designated output copies and weights must participate in that coupling, express the mapping directly using weighted paths. Full tensor products are suited for preserving independent product information for subsequent selection or mixing. Parameter spaces and output copy meanings are determined separately by these two constructors. For O(2)/SO(2) frequency and parity coupling (`TensorProductO2`, `FullTensorProductO2`), see [O(2) / SO(2) Tensor Products](o2_ops.md#tensor-product).

## Inner Products of Corresponding Copies {#inner-products}

`TensorDot(x,z)` accepts two inputs with the same representation and storage declarations, contracting representation components within corresponding copies and corresponding channels:

$$
d_{a,c}(x,z)=\sum_mx_{a,m,c}z_{a,m,c}.
$$

The output is an invariant for each copy and each channel. Plain layout outputs `(...,K)` and channeled layout outputs `(...,K,C)`, where `K` is the total number of canonical input copies. Leading axes broadcast according to PyTorch rules. When cross-copy or cross-channel Gram information is needed, organize the inputs according to the target pairings.

`TensorNorm(x)` is the normalized squared contraction, defined as

$$
n_{a,c}(x)=\frac{\sum_mx_{a,m,c}^2}{\sqrt{2l_a+1}}.
$$

Square roots and zero-norm derivative conventions for norm gates are declared by the corresponding compositions; normalized squared contractions can be consumed directly as invariants.

## From Bilinear Maps to Messages {#messages}

When combining sender-node reads, weighted `u1u` coupling, and receiver-side aggregation over the graph domain, use the shared module [TensorProductMessage](../nn/interactions.md#messages).

For higher-order directional messages using parity-free SO(3) representations and `u1u` paths with single-channel edge-direction spherical harmonics up to $l_{\max}\le 8$, prefer the equivalent local SO(2)-aligned execution operator [AlignedSO3Convolution](aligned_convolution.md).

For symmetric powers and higher-order contractions within the same environment, see [Symmetric Contraction](irreps_product.md); for representation actions on local pair features persisted across message layers, see [Local Coordinate Frames](../nn/edge_frames.md).

## Path Execution and Parameter Coordinates {#execution}

The path plan fixes connections and parameter columns at construction time. Depending on the actual connections, the implementation selects either a grouped segmented-polynomial backend or a general backend, holding the mathematical plan and the device execution object separately. Structured Cartesian-product, aligned, and two-axis product patterns can execute in batches, while sparse connections retain their declared paths.

`EQT_WEIGHTED_TP_GROUPING` is read at construction time, defaults to enabled, and accepts `1/0`, `true/false`, or `on/off`. Toggling execution grouping leaves parameter columns and normalization governed by the same plan. Device and precision transfers, deep copies, and execution policies follow the shared execution lifecycle, and parameter gradient checks use the actual parameter coordinates.

## API {#api}

::: equitorch.core.TensorProduct

::: equitorch.core.FullTensorProduct

::: equitorch.core.TensorDot

::: equitorch.core.TensorNorm

See [Coupling Plans](../irreps/coupling.md) for the complete interface to path construction, logging, and execution grouping.
