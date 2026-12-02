# Semantic Conversion of Attention and Stochastic Compositions

Parameter shapes can verify matrices and state coverage, whereas attention normalizations, gate slots, stochastic masks, and operation positions must also be determined from the actual module structure. Conversion checks inspect these configurations prior to state commitment and connect actual values of queries, normalizations, and activations to shared compositions.

## Queries and Keys in Depth Attention {#depth}

`map_depth_attention` maps a source SeZM `DepthAttnRes` to `DepthAttentionResidual`. Both sides first match `channels`, `input_dependent`, and key-normalization `epsilon`, and then register the actual scalar RMS state via `session.scalar_norm`.

$$
 \alpha_{ik}=\operatorname{softmax}_k\!\left(q_i^{\mathsf T}\operatorname{Norm}(s(x_i^{(k)}))\right),
 \qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}.
$$

Input-dependent queries transpose source `query_proj.weight` from `(I,O)` to `(O,I)` for the target standard linear layer, matching bias presence on both sides. Fixed queries map `adamw_pseudo_query` to `pseudo_query`. `convert_depth_attention` orchestrates coverage and commitment, while input history states and `scalar_extractor` are supplied by the runtime interface; see [Depth Attention](../primitives/scatter.md#attention).

```python
import torch
from deepmd.pt.model.descriptor.sezm_nn.attn_res import DepthAttnRes
from equitorch.nn.attention import DepthAttentionResidual
from equitorch.convert.modules.attention import convert_depth_attention
from equitorch.convert.base.verification import compare_tensor

source = DepthAttnRes(
    channels=3,input_dependent=False,dtype=torch.float64,trainable=True,
).cpu()
with torch.no_grad():
    source.adamw_pseudo_query.copy_(torch.tensor([.2,-.4,.7]))
target = DepthAttentionResidual(3,input_dependent=False,dtype=torch.float64)
conversion = convert_depth_attention(source,target)
history = [torch.randn(4,4,3,dtype=torch.float64) for _ in range(3)]
scalar = lambda value: value[:,0,:]
metric = compare_tensor(
    source(sources=history,scalar_extractor=scalar),
    target(history,scalar_extractor=scalar),
    representation_axes=(-2,),atol=1e-12,rtol=1e-10,
)
assert conversion.complete
```

The four components in the example are ordered as `l=0` and `l=1`; degree-0 extraction provides invariant queries and keys, and the three channels are independent of the representation axis. The reference package and target tensors are evaluated on the same device.

## Structure and Stochastic Positions in Scalar Branches {#scalar}

`check_scalar_dropout` inspects PyTorch dropout layers with non-zero `p` inside the branch, comparing submodule relative names, types, probabilities, and `inplace`. `check_scalar_feed_forward` requires both sides to form a two-affine network consisting of `linear_1`, `act`, `dropout`, and `linear_2`.

`check_scalar_gated_product` checks the actual member sequence for source `GatedSwiGLUGridMLP` or shared `ScalarGatedProduct`:

$$
 y=W_2\operatorname{Dropout}\!\left[(W_Lx)\odot\sigma(W_gc+b_g)\odot(W_Rx)\right].
$$

The checker recursively compares scalar `LayerNorm` configurations, expert matrix execution modes, SwiGLU/PairProduct, and actual sub-branch structures, then checks corresponding dropout positions. Mathematical positions are represented by `slot`, which converters select according to the parent module's operation structure.

These functions register or check mathematical states, while per-sample equivalence for stochastic samples is verified through actual forward passes with identical RNG states. Runtime masks and symmetry behaviors are documented in [Stochastic Regularization](../nn/regularization.md).

## Effective Nonlinear Branches in EquiformerV2 {#ev2}

`check_ev2_activation_policy` checks `attention` or `ffn` according to actual branch precedence. When `use_grid_mlp` is enabled in FFN, a grid MLP is used; otherwise `use_gate_act` selects gating, followed by `use_sep_s2_act` determining the composition of the grid with independent scalars.

| Effective Branch | Checked Contents |
|---|---|
| `grid_mlp` | Grid scalar network; also checks `scalar_mlp` when separable scalars are enabled |
| `gate` | Scalar/gate activations and degree routing corresponding to `expand_index` |
| `grid`/`separable_grid` | Pointwise activation and `scalar_mode`, with separable scalars using `replace` |
| Additional `attention` checks | `use_s2_act_attn`, `alpha_norm`, and slope/scale of `SmoothLeakyReLU` |

Checks are based on the branch actually consumed. Gate indices are expanded by degree and compared item by item against source tensors, while fixed grid matrices are registered by the corresponding grid mapping.

## Activations and Softmax in EquiformerV3 {#ev3}

`check_ev3_activation_policy` verifies pure spherical gates, gated grid products, or spherical grid activations according to the target composition. For the grid branch, `scalar_mode` is determined by `slot` as `None`, `replace`, or `add`, while also verifying the scalar/grid execution order corresponding to `scalar_first`.

`check_ev3_attention_stochastic` additionally compares attention `epsilon`, `exp_dropout`, `softcap`, scalar activations, and three dropout sites. Target softmax requires `epsilon_mode=add`, `detach_max=True`, and `maximum=all`.

| Mathematical Position | Actual Source Field |
|---|---|
| Scalar features before dot product | `alpha_dropout` |
| Exponentials before grouped summation | `attn_softmax.dropout` |
| Attention weights after softmax | `attn_weights_dropout` |

These positions determine stochastic actions and denominators during training, and parameter states are checked jointly with the operation tree. Normalization formulas and epsilon coordinates are detailed in [Grouped Softmax](../primitives/scatter.md).

## Graph Drop-Path and Equivariant Component Masks {#masks}

`check_regularization` first compares source `drop_prob` and target `probability`; `None` branches are treated as zero probability, and if either side is empty the check returns once probabilities match. When both sides exist, remaining checks for `path` verify the target `GraphDropPath` type, whereas `all`/`degree` proceed to equivariant mask configuration checks.

| `kind` | Target and Mask Structure |
|---|---|
| `path` | Graph-shared path mask of `GraphDropPath` |
| `all` | One mask slot covering all components; `drop_graph` determines `graph` or `node` sampling |
| `degree` | One slot per degree, node sampling; source `expand_index` matches target `component_mask_indices` |

Configurations with both sides present for `all`/`degree` require no extra feature-group axis on the target, and verify sampling domains, slot counts, and component indices from the table. `convert_regularization` orchestrates a full session for regularization modules with empty actual parameters, classifying source `expand_index` as fixed state after routing verification. Model `train`/`eval` modes and transformation laws of realized masks are applied at runtime per module contract.

## Numerical Scope and Reporting {#verification}

These checkers use actual source configurations and module structures, with `ConversionError` carrying its owning session report. Parameter conversion and stochastic semantic checks form the same planning process, while overall numerical scope is recorded by `VerificationReport`. Shared module implementations and replayable masks are documented in [Regularization Interface](../nn/regularization.md#replay), and the conversion workflow in [Conversion Inputs, Parameter Coordinates, and State Commitment](index.md#planning).

## API {#api}

::: equitorch.convert.modules.attention.map_depth_attention
::: equitorch.convert.modules.attention.convert_depth_attention
::: equitorch.convert.modules.regularization.check_scalar_dropout
::: equitorch.convert.modules.regularization.check_scalar_gated_product
::: equitorch.convert.modules.regularization.check_scalar_feed_forward
::: equitorch.convert.modules.regularization.check_ev2_activation_policy
::: equitorch.convert.modules.regularization.check_ev3_activation_policy
::: equitorch.convert.modules.regularization.check_ev3_attention_stochastic
::: equitorch.convert.modules.regularization.check_regularization
::: equitorch.convert.modules.regularization.convert_regularization
