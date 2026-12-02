# Grouped Aggregation and Scalar Attention

Graph messages need to be aggregated from the edge domain to receiving nodes, and attention additionally requires competition within the same receiving group. `ScatterSum` handles linear reduction, while `ScatterSoftmax` handles in-group normalization of invariant scalars. Reductions on representation coefficients use scalar weights shared across all components so that their transformation laws are preserved.

## Grouping, Axes, and Broadcasting {#groups}

Both modules select the reduction axis of length $E$ via an explicit `dim`. Indices can be `(E,)` group IDs or a canonical `[src,dst]` matrix of shape `(2,E)`, where the matrix interface reads the second row. Indices are INT32 or INT64 on the same device as the values. `num_nodes=N` specifies the full number of groups; when omitted, it is inferred as the maximum group ID plus one, or zero for empty indices.

| Operation | Input | Output |
|---|---|---|
| `ScatterSum` | `(...,E,...)` | Replaces that axis with `N` |
| `ScatterSoftmax` | `(...,E,...)` | Preserves input shape |

An explicit $N$ preserves nodes without incoming edges as well as trailing empty groups. Weights must be tensors and can be a 0D global scalar, `(E,)`, `(E,1)`, or any tensor directly broadcastable with the input. The two per-edge shapes first align the edge axis to `dim`; other shapes are matched according to PyTorch broadcasting rules.

`ScatterSoftmax` also accepts `ptr`, with exactly one of index or `ptr` provided. `ptr` is an INT32 or INT64 tensor of length $N+1$ on the same device as values, grouping contiguous edge segments where adjacent pointers may be equal to declare empty groups. Callers must provide valid pointers starting at zero, monotonic, and ending at $E$. An explicit `num_nodes` must match the number of segments.

## Summation and Degree Normalization {#sum}

Let $t(e)$ be the group ID of edge $e$, with default $w_e=1$. `ScatterSum` computes

$$
 y_i=\sum_{e:t(e)=i}w_ex_e.
$$

Optional normalization divides the numerator sum by $d_i^\alpha$ (or $d_{ia}^\alpha$ per remaining coordinate). The configurations are:

| `normalize` | $d_i$ | $\alpha$ |
|---|---|---|
| `None` | $1$ | — |
| `avg_neighbors` | $\#\{e:t(e)=i\}$ | $1$ |
| `sqrt_degree` | $\#\{e:t(e)=i\}$ | $\frac{1}{2}$ |
| `weighted_avg` | $\sum_{e:t(e)=i}w_{ea}$ | $1$ |
| `weighted_sqrt` | $\sum_{e:t(e)=i}w_{ea}$ | $\frac{1}{2}$ |

Here $a$ denotes the remaining coordinates other than the edge axis, and $w_{ea}$ is `weights` after broadcasting to the value tensor as declared: a global scalar $w$ gives $w\cdot\#\{e:t(e)=i\}$, per-edge weights yield one sum per target node, and per-edge per-channel weights yield an independent sum per channel. $d_i$ is first clamped via `clamp_min(degree_floor)`, which defaults to one. Weighted normalization requires explicit weights; when `degree_floor=0`, positive weight sums yield standard weighted average or square-root normalization, while groups with non-positive degree output zero. Empty groups output zero.

Coefficients of arbitrary `irreps` can be summed linearly. When weights are used, preserving equivariance requires all $m$ components of each irreducible representation copy to use the same invariant scalar. Independent channels, feature groups, and attention heads may use different weights.

```python
import torch
from equitorch import ScatterSum

values = torch.tensor([[1., 2.], [3., 4.], [5., 6.]])
destination = torch.tensor([0, 1, 0])
result = ScatterSum()(values, destination, num_nodes=3)
# result is [[6.,8.],[3.,4.],[0.,0.]]
```

## Stable In-Group Scalar Normalization {#softmax}

The input $z_e$ to `ScatterSoftmax` consists of invariant scalar logits. An optional `softcap=s` first computes $\widetilde z_e=s\tanh(\frac{z_e}{s})$, with default $\widetilde z_e=z_e$. Independent channel subscripts are omitted below for brevity.

Let $m_i$ be the in-group maximum and $D_e$ the exponential dropout multiplier, defining

$$
 q_e=D_ew_e\exp(\widetilde z_e-m_{t(e)}),\qquad
 h_i=\sum_{f:t(f)=i}q_f+b_i\exp(-m_i).
$$

Here `denominator_bias` is a non-negative bias $b_i$ in the original exponential coordinates, broadcast to the group shape `(N,...)` obtained after moving the reduction axis to the front. `maximum="all"` computes the maximum over all terms, while `positive` considers only positive-weight terms. Groups with no candidates set the maximum to zero.

The denominator policy is defined in the above max-shifted coordinates:

$$
 a_e=\frac{q_e}{\rho(h_{t(e)})},\qquad
 \rho(h)=
 \begin{cases}
 h+\epsilon,&\text{add},\\
 \max(h,\epsilon),&\text{clamp},\\
 h,&\text{none}.
 \end{cases}
$$

The default is `epsilon=1e-10, epsilon_mode="clamp"`. A zero denominator returns zero. Internally, exponentials may be shifted further to prevent overflow from non-negative biases, scaling the bias and epsilon by the same factor to preserve the definition above. Non-negativity of `weights` and biases is a caller domain requirement; the module uses the provided values directly.

`detach_max=True` stops gradients through the maximum. With positive epsilon, the output depends on the chosen shift coordinates, so stopping gradients here is part of the autograd contract. `detach_max=False` allows the maximum to participate in differentiation. Source comparisons must use the same setting.

`exp_dropout=p` applies dropout to the weighted exponential terms in training mode, multiplying retained terms by $\frac{1}{1-p}$, with the same term entering both numerator and denominator. When `p=1`, all exponential terms are zeroed out. Providing `dropout_mask` during training replays a retention mask broadcastable to the input shape, while eval mode uses all exponential terms. `compute_dtype` specifies the computation precision, and `restore_input_dtype` controls whether the input precision is restored.

Fully masked or fully dropped groups output zero. Under extreme finite logits, exponential branches of zero-weight terms avoid `0*inf`, and boundary derivatives outside floating-point range use finite clamping. An explicit fixed mask can be used to compare eager and compiled derivatives.

## Attention, Depth Residuals, and Freeze Composition {#attention}

Built on these primitives, edge attention `EnvelopeAttentionWeights`, multi-head value aggregation with or without feature groups `AttentionValueAggregation` and `MultiHeadAttentionAggregation`, depth residual `DepthAttentionResidual`, and source freeze gate `SourceFreezeGate` are documented in [Edge Attention and Multi-Head Aggregation](../nn/attention.md).

## Low-Level Scalar Reduction Kernels {#scalar-reductions}

The low-level `segment_sum` accumulates `(E,...)` into `(N,...)` by index, preserving empty axes and gradient connectivity for non-contiguous inputs. `segment_extrema` performs `amax` or `amin` over invariant scalar channels, with explicit values for empty groups defaulting to negative infinity or positive infinity, respectively. Taking componentwise extrema on representation coefficients generally violates rotational equivariance, so scalar extensions using this operation must declare even scalars or SO(3) scalars.

## API {#api}

::: equitorch.ScatterSum
::: equitorch.ScatterSoftmax
::: equitorch.core.segment
