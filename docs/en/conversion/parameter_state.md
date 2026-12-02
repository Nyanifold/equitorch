# Parameter States for Scalars, Experts, Low-Rank Factors, and Snapshots

The same linear forward pass may arise from a base matrix, fixed scales, a mixture of experts, or low-rank factors, or consume saved inference snapshots. Conversion must simultaneously determine the arithmetic of the effective matrix, the registered coordinates of the raw parameters, and snapshot states before connecting them to shared input and output contracts.

## Actual Arithmetic of Scalar Matrices {#scalar}

`convert_scalar_network` orchestrates a full session supporting source NequIP scalar layers/MLPs, e3nn `FullyConnectedNet`, EV3 scalar readout/gating compositions, and corresponding shared modules. `Session.common` first registers mappings for parameters of identical name and shape, `check_scalar_mlp` verifies layer widths, layer counts, biases, nonlinear structures, and actual activations, and `map_scalar_layer` handles specific arithmetic and fixed numerical states.

| Source Configuration | Target Execution Definition |
|---|---|
| NequIP `alpha` layer | `(N,I)` and `(I,O)` weights, multiplied by actual `alpha` first, then `mm`/`addmm`, optionally with bias |
| Deep linear weight chain | Retains each matrix parameter and transfers actual `alpha`/`scale` buffers |
| e3nn variance layer | Divides weights by input variance scale, recovering by source activation second moment and output variance |
| Shared `ScaledScalarLinear` | Checks input/output widths, `scale_operation`, `matrix_input`, `output_scale`, and actual scales |

Target weights for NequIP `alpha` layers, e3nn variance layers, and shared `ScaledScalarLinear` branches use `(I,O)` and right-multiply row vectors. EV3's `ScalarFeedForward` and `ScalarGatedProduct` preserve `(O,I)` parameters on each member `nn.Linear`, executing `x @ W.T + b`. The session registers parameter coordinates per actual member.

e3nn layers with activation use

$$
 y=\sqrt{v_{out}}\,\widehat\phi\!\left(xW/\sqrt{I v_{in}}\right),
$$

while layers without activation use the weight divisor $\sqrt{I v_{in}/v_{out}}$. NequIP's actual `alpha` buffers are transferred via `constant_buffer`, retaining rounding from construction and `dtype` casts in their values.

Check scope is determined by the specific branch. Shared-layer branches cover matrices and scaling execution metadata, while full activation effects are additionally verified through explicit module configuration and numerical verification. Source configurations for scalar readouts and conditioned quadratic products are handled by their respective composition checkers. Runtime mathematics and shapes are detailed in [Scalar Networks](../nn/scalar_networks.md).

```python
import torch
from e3nn.nn import FullyConnectedNet
from equitorch.nn import VarianceScalarMLP
from equitorch.convert.modules.scalar_network import convert_scalar_network
from equitorch.convert.base.verification import verify_module_conversion

activation = torch.nn.functional.silu
source = FullyConnectedNet([2,3,1],act=activation).double()
target = VarianceScalarMLP([2,3,1],activation).double()
conversion = convert_scalar_network(source,target)
verified = verify_module_conversion(
    source,target,torch.randn(4,2,dtype=torch.float64),conversion=conversion,
    reference_forward=lambda module,x: {"features": module(x)},
    target_forward=lambda module,x: {"features": module(x)},
    outputs={"features": ()},loss_key="features",energy_is_scalar=False,input_axes=(),
)
assert conversion.complete and verified.fully_verified
```

## Independent Coefficients for Typed Affine Layers {#scaling}

`map_atomwise_affine` reads `field`, `out_field`, `type_names`, `out_dtype`, and sharing or lookup modes of `scales`/`shifts` from source NequIP/Allegro modules. Target `AtomwiseAffine` uses `affine`, `fused=True`, and the same computation precision, registering scales and shifts with their actual shapes.

$$
 y_i=s_{z_i}x_i+b_{z_i}.
$$

Zero scale is a valid affine coordinate; scales and shifts are mapped as independent parameter coordinates, while frozen flags and parameter/buffer identities are verified by the full report. Coefficient gradients are compared through the numerical verification interface. `SpeciesWiseRescale` and MACE's `ScaleShiftBlock` correspond to shared `ScalarScaleShift`, using indexed lookup, separate multiply-add, and input computation precision.

`convert_scaling` selects among the above branches based on target composition and checks complete state coverage. Type rows and physical units are determined by each model's preparation interface, and coefficient lookup shapes are documented in [Scalar Scaling](../nn/scalar_scaling.md).

## Expert Matrices and Runtime Routing {#experts}

`map_expert_linear` reads the expert count, input/output widths, and shared bias of actual UMA `MOLE`/`MOLEDGL` modules. Weight coordinates are `(P,O,I)` in all cases, with `MOLE` corresponding to target `linear` execution policy and `MOLEDGL` to `matmul`.

$$
 W_b=\sum_pa_{bp}W_p,\qquad y=W_bx+b.
$$

Expert weights and shared biases enter state mapping, while coefficients `a`, system segments, and intra-block start positions serve as runtime inputs. `from_reference` constructs the target with the source matrix `dtype`/`device` and inherits the training mode and each parameter's `requires_grad` flag.

`map_expert_so2` handles bias-free expert `fc` inside source `SO2_m_Conv`. The copy count at frequency $m$ is $L-m+1$; input/output independent channels are declared separately, and target `ExpertSO2Linear` uses single-frequency, complex-mixing, and explicit-channel layout.

Source real/imaginary weights have shape `(P,2*(L-m+1)*C_out,(L-m+1)*C_in)` and are reshaped to target `expert_weights` shape. Full frequency/copy layouts, biases, and channels on both sides are verified when constructing the mapping. `convert_expert_weights` orchestrates state commitment; runtime coefficient normalization and `SegmentPartition` are described in [Expert Parameters](../nn/experts.md).

## Low-Rank Topology, Base Parameters, and Shared Input Bases {#low-rank}

Low-rank effective matrices are formed as

$$
 W_{eff}=W_{base}+sBA
$$

`attach_source_low_rank` installs shared `LowRankWeight` parameterizations during construction of a new target based on actual `LoRASO3`/`LoRASO2` metadata, after which a `ConversionSession` is established.

For $SO(3)$, the parameter batch axis is `(L+1,)` and output groups are `(F,C_out)`, with $F$ feature groups within each angular degree sharing the same input basis $A$. $SO(2)$ installs per frequency section with output groups containing $F$ and actual real/imaginary output rows, preserving the shared structure of the source input basis.

`original_parameter_member` returns either the plain base member name or the public `parametrizations.<name>.original`. Surrounding representation mappings handle transposition/reshaping of base matrices, while `map_source_low_rank` separately registers actual `A`/`B` source parameters to adapter parameters and checks `rank`, `scale`, `batch_shape`, `output_shape`, and contraction order.

$SO(3)$ uses `output_first` and $SO(2)$ uses `input_first`. The Python `scaling` used by the source forward pass matches the adapter configuration exactly, and the `lora_scaling` checkpoint buffer is registered in its fixed metadata role. Trainable and frozen coordinates continue to be checked by the unified report.

Weight conversion for an existing target uses its already-installed topology. Explicit merging produces new base matrices and parameter coordinates, and subsequent reports are built against the new structure. Installation, export, and sharing rules are documented in [Low-Rank Parameterization](../nn/low_rank.md).

## Scalar Inference Snapshots {#scalar-snapshot}

`map_scalar_snapshot` maps persistent buffers of an actual source `UnifiedRadialMLP` to `ScalarMLPSnapshot`. Source `num_layers` denotes the number of parallel radial networks, corresponding to target `num_networks`, where each network consists of three linear layers, two `LayerNorm`s, and SiLU.

| Source Buffer | Target Buffer |
|---|---|
| `W1_cat`, `b1_cat` | `first_weight`, `first_bias` |
| `ln1_weight`, `ln1_bias` | `norm1_weight`, `norm1_bias` |
| `fc2_weight`, `fc2_bias` | `hidden_weight`, `hidden_bias` |
| `ln2_weight`, `ln2_bias` | `norm2_weight`, `norm2_bias` |
| `fc3_weight`, `fc3_bias` | `output_weight`, `output_bias` |

The mapping verifies parallel network count, hidden width, `epsilon`, and actual shapes of all ten tensors, then registers them via `constant_buffer`. Target snapshots are held by buffers, while parameter updates on the original network and snapshot reconstruction have separate state procedures. Input AD continues to propagate along saved linear maps and nonlinearities; exact output tuples and shapes are detailed in [Scalar Snapshots](../nn/scalar_networks.md#snapshot).

## SO(2) Live Weights and Detached Snapshots {#so2-snapshot}

`map_so2_module` determines consumption policy from the actual source type and target `weight_state`, `radial_input`, and `internal_weights`.

| Source Type | `weight_state` | Radial Input |
|---|---|---|
| `SO2_m_Conv` | `live` | Independent positive-frequency matrices |
| `SO2_m_Conv_Block` | `snapshot` | Independent cached positive-frequency matrices |
| `SO2_Convolution` | `live` | `raw`; internal/external weights determined by source config |
| `SO2_Conv1_WithRadialBlock` | `snapshot` | `precomputed`, external weights |
| `SO2_Conv2_InternalBlock` | `snapshot` | `raw`, internal weights |

$SO(2)$ snapshot blocks simultaneously map raw `fc` parameters and actual caches. Source `_w_block=None` corresponds to the unready state; when non-`None`, its full complex matrix

$$
 \begin{pmatrix}U&-V\\V&U\end{pmatrix}
$$

is verified as a consistent complex block and compressed into concatenated `(U;V)` for target `cached_weights`. `cache_state` records the `ready` flag, and `constant_buffer(replace=True)` allocates new cache storage at commitment time.

Raw parameters retain their registration and training roles, while snapshot forward passes consume detached saved values. Input gradients and parameter connections follow this actual graph, leaving parameter gradients of the original `fc` as `None` along this branch. Standard eager execution performs first-time preparation on unready snapshots, whereas compilation/export entry points use explicitly prepared states. A `ready` snapshot takes values from the actual source cache or explicit `refresh_cache`, and forward passes after parameter updates or `state_dict` loads continue consuming those saved values. Operator-derived execution cache policies are documented in [Execution Configuration](../nn/regularization.md#execution).

## Connecting State Conversion and Numerical Checks {#verification}

The full `convert` entry points above return a `ConversionReport`, while `map`/`check` helpers are reused by framework sessions. Among them, `map_scalar_layer` handles arithmetic and fixed coefficients, while identically named parameter mappings are handled by enclosing registration procedures such as `Session.common`. Input domains, effective matrices, and raw parameter coordinates each participate in [Numerical Equivalence, Source Parameter Gradients, and Higher-Order Observations](verification.md).

## API {#api}

::: equitorch.convert.modules.scalar_network.check_scalar_mlp
::: equitorch.convert.modules.scalar_network.map_scalar_layer
::: equitorch.convert.modules.scalar_network.convert_scalar_network
::: equitorch.convert.modules.scaling.map_atomwise_affine
::: equitorch.convert.modules.scaling.convert_scaling
::: equitorch.convert.modules.experts.map_expert_linear
::: equitorch.convert.modules.experts.map_expert_so2
::: equitorch.convert.modules.experts.convert_expert_weights
::: equitorch.convert.modules.experts.from_reference
::: equitorch.convert.modules.low_rank.attach_source_low_rank
::: equitorch.convert.modules.low_rank.original_parameter_member
::: equitorch.convert.modules.low_rank.map_source_low_rank
::: equitorch.convert.modules.scalar_snapshot.map_scalar_snapshot
::: equitorch.convert.modules.so2_snapshot.map_so2_snapshot
::: equitorch.convert.modules.so2_snapshot.map_so2_module
::: equitorch.convert.modules.so2_snapshot.convert_so2_module
