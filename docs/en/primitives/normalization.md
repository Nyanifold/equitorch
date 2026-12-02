# Irrep Statistics and Equivariant Normalization

Normalization first determines which axes jointly form the statistics, and then determines whether scaling is shared across all components of an irreducible representation. `EquivariantNorm` and `SO2RealNorm` provide general block-statistics primitives for arbitrary direct sums; for single-copy spherical-layout `SphericalNorm`, weighted preset `IrrepsRMSNorm`, and scalar normalizations, see [Spherical Normalization Presets and Scalar Normalization](../nn/normalization.md).

## Group Action, Centering, and Parameters {#principle}

Let a feature block be $x_{mac}$, where $m$ denotes the irrep component, $a$ the canonical copy, and $c$ the channel. The group action mixes only $m$. When the same group element $g$ acts jointly within a single mean pool, averaging along copies, channels, or samples yields $\mu'=\rho(g)\mu$, which can therefore be subtracted component-wise. Statistics used as divisors, however, must be invariants—such as sums of squares over complete irrep components.

The general form is

$$
 \widetilde x=x-\mu,\qquad
 y_{mac}=\frac{\gamma_{ac}\widetilde x_{mac}}{\sqrt{v+\epsilon}}
            +\mathbf1_{\rm trivial}\beta_{ac}.
$$

Scaling is shared across all $m$ within the same copy. Biases apply only to O(3) even scalars, SO(3) scalars, or SO(2) zero-frequency components. All modules declare their statistical scope via constructor arguments and use the data of the current call, computing with the same statistical rules during both training and evaluation.

## General SO(3)/O(3) and SO(2) Block Statistics {#representation}

`EquivariantNorm` and `SO2RealNorm` fix their respective representation systems. They require non-empty `Irreps`, with `(...,D)` for plain inputs/outputs and `(...,D,C)` for explicit channeled declarations. Canonical multiplicities may differ per block, and each canonical block is interpreted as `(...,d,mu,C)`.

| `kind` | Sample Scope of Statistics | Default Channel Pooling |
|---|---|---|
| `layer_rms`, `layer` | Independent per leading position | Enabled |
| `batch_rms`, `batch` | Reduced over the leading axis specified by `batch_axis` | Disabled |

`pool_channels` can override the default. `batch_axis` must be a non-negative index into explicit leading axes, while other leading feature-group axes are preserved independently. `center` is disabled by default; it may be enabled for `layer` or `batch`, and must be disabled for RMS types.

When centering is enabled, the mean is computed over canonical copies, optional channels, and (in batch mode) the specified sample axis, retaining each irrep component. Then each block computes the mean square over all irrep components and copies, and further averages over channels and samples as configured to obtain $v_b$.

`kind="batch", center=True` preserves equivariance under a joint group action within the pool. If different graphs or samples are rotated independently, the mean of non-trivial irreps across samples generally does not transform under their individual rotations; therefore, pools must be scoped to shared-action domains or cross-sample centering must be disabled. Per-position `layer` centering averages within each position. Uncentered `batch_rms` contracts complete irrep components first before sharing second moments, so its statistics allow independent rotations per sample.

`aggregation` determines how block second moments are combined. Letting block component count be $D_b=d_b\mu_b$ and block count be $K$,

$$
 v_b^{\rm per\_irrep}=v_b,\qquad
 v^{\rm avg\_blocks}=\frac{1}{K}\sum_bv_b,\qquad
 v^{\rm global}=\frac{\sum_bD_bv_b}{\sum_bD_b}.
$$

The latter two give all blocks the same denominator. When block widths differ, equal-weight block averaging and equal-weight coefficient averaging produce different statistics. The denominator uniformly uses $\frac{1}{\sqrt{v+\epsilon}}$.

`affine_sharing="block"` creates one scale per block and channel, and `"copy"` creates one scale per canonical copy and channel. Parameters have `weight_shape=(K_affine,C)`; bias indices are generated only when `center=True`, in which case `bias_shape=(S,C)` covers the corresponding blocks or copies of trivial irreps (`bias_shape=(0,C)` when `center=False`). Internal scales are registered only when `affine=True`, and internal biases additionally require `center=True` and the presence of trivial irreps. Scales are initialized to 1 and biases to 0.

`forward(x,scale=None,bias=None)` can override internal affine parameters with external tensors. Trailing shapes must strictly match the exposed `weight_shape` and `bias_shape`, while leading axes may broadcast to existing sample or feature-group axes and must preserve those input axis sizes. Passing a non-None external `bias` when `center=False` is forbidden (and raises `ValueError`).

External scales and biases must also carry the trivial representation. If generated from the input, their generator must output invariant coefficients under the group actions permitted by the statistical scope above. Component sharing, trivial bias slots, and this generation condition together guarantee equivariance of conditioned normalization.

```python
import torch
from equitorch import ChanneledIrreps, EquivariantNorm, Irreps

norm = EquivariantNorm(
    ChanneledIrreps(Irreps("2x0e+3x1o"), 8),
    kind="layer_rms", aggregation="global", affine_sharing="copy",
)
features = torch.randn(4, 11, 8)
assert norm(features).shape == features.shape
```

## Spherical Presets, Weighted RMS, and Scalar Normalization {#presets}

The single-copy spherical-layout preset `SphericalNorm` (including `NormalizationPolicy`), the weighted RMS preset `IrrepsRMSNorm`, and invariant scalar normalizations `ScalarNorm` and `ScalarLayerNorm` are documented in [Spherical Normalization Presets and Scalar Normalization](../nn/normalization.md).

## Shared Statistics Kernels {#kernels}

Custom statistical compositions can directly reuse `equitorch.core.normalization_kernels`. `center_components(x,axes)` subtracts the mean along explicit axes while preserving axis lengths; component centering should be organized along copy, channel, or sample axes while maintaining a joint group action within each mean pool.

`second_moment` performs `mean`, `sum`, or `weighted` over the coefficient axis of `(...,D,C)`, where `weighted` accepts `(D,1)` weights. `pool_channels=True` further averages over channels and returns `(...,1,1)`, while `False` returns `(...,1,C)`. `channels_first` selects the floating-point reduction order that averages channels first.

`weighted_second_moment` accepts full `(D,C)` weights and sums jointly in one step, assuming weights already incorporate the declared statistical scales. `fused_second_moment` uses `(D,1)` weights with channel normalization included, accumulating the first global scalar and remaining coefficients separately, and requires at least one coefficient. Rotational invariance of each weighted statistic is guaranteed by sharing weights across irrep components.

`inverse_rms(moment,epsilon,method=...)` computes $\frac{1}{\sqrt{\mathrm{moment}+\epsilon}}$, defaulting to `rsqrt` and also supporting `power` and `reciprocal_sqrt`. The numerical domains of inputs and parameters are declared by the caller, and the function preserves the corresponding floating-point expression.

## API {#api}

::: equitorch.EquivariantNorm
::: equitorch.core.normalization_kernels

For the O(2)/SO(2) normalization primitive `NormO2` (alias `SO2RealNorm`), see [O(2) / SO(2) Equivariant Normalization](o2_ops.md#norm).
