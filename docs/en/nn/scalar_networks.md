# Scalar Networks and Parameterized Compositions

Invariant features can use plain scalar networks to generate radial weights, gates, attention, or property readouts. Shared compositions separately declare matrix orientation, initialization, fixed scaling, activation, and parameter sharing before connecting to tensor products or task outputs. See [Scalar Conditions](scalar_conditions.md) for how conditions propagate across graph domains, type domains, and feature groups.

## Scalar Linear and Affine {#linear}

`ScalarAffine` stores `(C_out,C_in)` weights in standard `nn.Linear` orientation, computing on `(...,C_in)`:

$$
 y=\tau\phi(Wx+b)+\mathcal R(x).
$$

By default, Identity is used when no activation is set. `residual="none"` has zero residual, `"add"` requires equal output width and adds the input, and `"double"` requires output width to be twice the input width and adds the concatenated `(x,x)`. `timestep=True` registers a per-output learnable multiplier $\tau$ initialized to one, applied after the activation.

`compute_dtype` can cast the input first while parameters retain their construction precision, and matrix operations must satisfy operator dtype requirements. Residuals use the cast input, and `restore_input_dtype` controls whether to restore the original input dtype at the end. `matrix_execution="linear"` uses `F.linear`, while `"matmul"` multiplies the matrix and adds bias out-of-place, preserving the respective autocast and rounding behaviors.

`GroupedScalarLinear` stores `(F,C_out,C_in)` matrices and optional `(F,C_out)` biases for an explicit group axis. Input `(...,F,C_in)` produces `(...,F,C_out)` independently across groups, internally reusing `PerIrrepLinear` with trivial irreps. Matrices default to uniform initialization on $[-1/\sqrt{C_{in}},1/\sqrt{C_{in}}]$, biases to zero, and parameter trainability can be declared.

## Matrix Layers with Explicit Variance Scaling {#scaled}

`ScaledScalarLinear` stores weight in `(C_in,C_out)` orientation, computing

$$
 y=s_o\phi(x\widetilde W+b),\qquad
 \widetilde W=s_wW\ \text{or}\ W/s_w.
$$

`scale_operation` specifies multiply or divide, and `output_scale` is a finite non-negative multiplier after activation. Raw weights are initialized from a normal distribution with standard deviation one or $U(-\sqrt3,\sqrt3)$, and biases are initialized to zero.

`matrix_input=False` uses `matmul` and supports arbitrary leading axes. When True, input must be `(N,C_in)` and uses `mm` or biased `addmm`. Widths can be non-negative integers, with empty matrices preserving declared input/output dimensions.

Fixed scales can be zero-dimensional Tensors or Python numbers. Tensors are registered as persistent buffers, must be fixed and finite, and preserve source construction rounding. Python numbers keep their scalar precision, with divide allowing an infinite divisor. Division by zero is allowed only when the matrix is empty, and multiplicative scales must be finite. Module migration converts already saved constants, and forward evaluates with the actual parameters and scales.

## Standard Normal Moments and Activation Scales {#moments}

`standard_normal_moments` samples $z\sim N(0,1)$ using an independent CPU generator and returns

$$
 m_1=\langle f(z)\rangle,\qquad m_2=\langle f(z)^2\rangle.
$$

Default sample count is one million and seed is zero, leaving global RNG state unchanged. Activations must handle CPU FP64 inputs. `sampled_second_moment_scale` returns a Python multiplier $m_2^{-1/2}$, requiring it to be finite and positive. Known functions and ScriptFunctions can reuse construction-time caches, while other callables compute each time.

`NormalizedActivation` estimates the scale using an explicit constant or declared sample count, computing elementwise:

$$
 \widehat f(x)=f(x)/c,\qquad
 c=\sqrt{m_2}\ \text{or}\sqrt{\max(m_2-m_1^2,10^{-12})}.
$$

Its default sample count is one hundred thousand, and `mode="second_moment"` or `"variance"` selects the second moment or standard deviation, respectively. An explicit `c` is saved directly, with the caller responsible for its validity. Variance mode divides only by the standard deviation, while the activation mean is determined by $f$. The constant `_c` is a persistent buffer stored at construction precision; forward casts the constant to input dtype, with device compatibility governed by the actual division operation.

Built-in classes NormalizedSiLU, Softplus, ShiftedSoftplus, GeLU, Mish, Sigmoid, and Tanh use precomputed standard normal integral constants to avoid sampling at construction. Their arguments follow the normalization modes above, and input and output shapes are identical. Sampled constants versus precomputed constants used by sources are stored separately according to actual model configuration.

`ShiftedSoftplus` is $\operatorname{softplus}(x)-\log2$. `SmoothLeakyReLU` computes

$$
 f(x)=s\left[\frac{1+\alpha}{2}x+\frac{1-\alpha}{2}x(2\sigma(x)-1)\right].
$$

`TanhLimitedSiLU` uses SiLU below threshold `t` and $\tanh[a(x-t)]+b$ above it. By default, `a` and `b` match the derivative and value at the junction so it is C1 continuous; explicit values must satisfy the same condition. Each module preserves input shape and declared fixed scales. See [Scalar Gates and Nonlinearities](../primitives/activations.md#scalar) for paired activations and linear-fused SwiGLU.

## Continuous MLPs and Matrix Chains {#mlp}

`VarianceScalarMLP(widths,activation,...)` composes ScaledScalarLinear layers. Let the input width and variance budget be $d_k,v_k$; layers with activation use

$$
 h_{k+1}=\sqrt{v_{k+1}}\widehat\phi\!\left(
 \frac{h_kW_k}{\sqrt{d_kv_k}}\right),
$$

while purely linear layers use $h_kW_k\sqrt{v_{k+1}/(d_kv_k)}$. Hidden layer budgets are one, initial and final budgets are specified by `variance_in` and `variance_out`, and whether the final layer has an activation is determined by `out_activation`. Activations use sampled second-moment scaling, taking one when the multiplier is within $10^{-4}$ of one.

Input and output are `(...,C_in)` and `(...,C_out)`, with parameters organized under names like `layer0`. Widths can be non-negative integers; linear terms of empty matrices are zero, while activations may produce non-zero values. Zero input variance requires the first matrix to be empty, and zero output variance requires a final-layer activation. Budgets determine parameterization scales, while actual output statistics also depend on input distributions and correlations.

`ScalarMLPFunction` expresses NequIP's 2D scalar MLP. Input is `(N,C_in)`, output is `(N,C_out)`, hidden layers are built according to declared depth and width, and the final layer remains linear. Fixed scaling is

$$
 \alpha_k=\operatorname{gain}_k/\sqrt{\operatorname{norm\_dim}_k}.
$$

Forward initialization normalizes by input width with gain one for the first layer and $\sqrt2$ for other layers with a declared activation. Backward initialization normalizes by output width with gain one for the final layer and $\sqrt2$ for other layers with a declared activation. The selected `norm_dim` must be positive.

`nonlinearity=None` omits activation, `"identity"` builds an explicit Identity and selects gain as having an activation, and others support SiLU, Mish, GeLU, shifted-softplus, Tanh, Sigmoid, and Softplus. Plain branches can declare `weight_norm`, `spectral_norm`, or `orthogonal` parametrizations, preserving their actual states.

Branches without activation, without bias, and with at least two matrices use `DeepLinearProduct`. It copies effective matrices from constructed layers as independent free parameters, first synthesizes the matrix chain via `multi_dot`, and then acts on `(N,C_in)`, with fixed scale equal to the product of each layer's scale and `output_scale`.

```python
import torch
from equitorch.nn import VarianceScalarMLP
from equitorch.nn.mlp import ScalarMLPFunction

variance_mlp = VarianceScalarMLP(
    [8, 16, 4], torch.nn.functional.silu,
    variance_in=0.7, variance_out=2.3,
)
nequip_mlp = ScalarMLPFunction(
    8, 4, hidden_layers_depth=2, hidden_layers_width=16, nonlinearity="silu",
)
assert variance_mlp(torch.randn(3, 8)).shape == (3, 4)
assert nequip_mlp(torch.randn(3, 8)).shape == (3, 4)
```

NequIP's initialization and parameterization are declared by ScalarMLPFunction, while MACE/GGNN's variance networks use VarianceScalarMLP. They both consume scalar matrices and functions, with source scales and parameter coordinates stored by their concrete compositions.

## Plain Feed-Forward and Conditioned Quadratic Products {#feedforward}

`ScalarFeedForward` applies hidden Linear, activation, Dropout, and output Linear sequentially on `(...,C_in)`, returning `(...,C_out)`. Default activation is SiLU, and dropout follows activation. This composition is used for Equiformer V3's scalar energy head.

`ScalarGatedProduct` receives values `(...,G,H)` and conditions `(...,1,I)` with strictly identical leading axes, broadcasting the condition only along `G`. Values are first split into left/right via bias-free projection, conditions pass through biased projection and Sigmoid, computing

$$
 y=W_2\operatorname{Dropout}\!\left[(left\odot\sigma(W_gc+b_g))\odot right\right].
$$

The final projection is bias-free, and output has the same shape as value. Multiplication strictly follows `(left*gate)*right` order and supports an empty `G` axis. This composition can connect to Equiformer V3's conditioned grid MLP; see [Grids](../primitives/grid.md) and [Execution Policies](regularization.md) for outer projections and recomputation.

## Radial Networks and Batched Evaluation on Shared Inputs {#batch}

`radial_mlp(channels)` constructs plain Linear → LayerNorm → SiLU hidden layers ending with Linear, returning a Sequential with stable numeric submodule names. Widths are positive integers including input and output, preserving leading axes. Expanding declared angular degrees or edge weights is handled by outer compositions.

`batched_scalar_mlps(inputs,networks)` concatenates the plain Linear first-layer weights of multiple networks sharing an input, splits outputs by each network's output width after a single contraction, and then calls each original tail sequentially. Input is floating-point `(...,I)`, returning a tuple of network outputs, or an empty tuple for an empty network sequence.

Each network must be a plain `nn.Sequential` whose first layer is a plain `nn.Linear` with identical input width, while output widths and biases may differ. Forward/backward hooks on networks and first layers are rejected, and tail modules are still invoked in original order. Tensors split to tails use independent storage, supporting in-place operations.

The original networks hold the parameters; concatenation draws from actual differentiable weights at call time, preserving shared parameter identities. Actual values are used after weight updates, moves, and reloads. Systems with dynamic expert weights or piecewise condition domains are declared by their dedicated compositions.

```python
import torch
from equitorch.nn import batched_scalar_mlps
from equitorch.nn.mlp import radial_mlp

networks = [radial_mlp([4, 6, 5]), radial_mlp([4, 6, 7])]
values = batched_scalar_mlps(torch.randn(3, 4), networks)
assert [x.shape for x in values] == [(3, 5), (3, 7)]
```

## Standalone Inference Snapshots and State {#snapshot}

`ScalarMLPSnapshot(networks)` stores independent persistent buffers for a non-empty sequence of identically structured networks. Networks must be exact Linear → LayerNorm → SiLU → Linear → LayerNorm → SiLU → Linear with identical hidden widths, biases in all linear layers, and elementwise affine LayerNorm on the trailing axis.

Snapshot inputs are floating-point `(E,I)`, returning a per-network tuple of `(E,O)`. It stores ten weight and bias tensors, and all normalizations use the epsilon of the first network's first LayerNorm. Snapshot forward connects to inputs, and after original network parameters are updated, the snapshot must be reconstructed to change stored values.

Checkpoints store actual module parameters and fixed scales. Conversion must verify matrix orientation, post-initialization parametrization state, activations, scaling, variance budgets, and snapshot configurations; see [Conversion and Verification](../conversion/index.md). See [Normalization](normalization.md#scalar) for derivative rules of scalar LayerNorm.

## API {#api}

::: equitorch.nn.ScalarAffine
::: equitorch.nn.scalars.GroupedScalarLinear
::: equitorch.nn.ScaledScalarLinear
::: equitorch.nn.DeepLinearProduct
::: equitorch.nn.VarianceScalarMLP
::: equitorch.nn.mlp.ScalarMLPFunction
::: equitorch.nn.ScalarFeedForward
::: equitorch.nn.ScalarGatedProduct
::: equitorch.nn.batched_scalar_mlps
::: equitorch.nn.mlp.radial_mlp
::: equitorch.nn.ScalarMLPSnapshot
::: equitorch.nn.scalar_network.sampled_second_moment_scale
::: equitorch.nn.scalar_network.ShiftedSoftplus
::: equitorch.nn.scalars.SmoothLeakyReLU
::: equitorch.nn.scalars.TanhLimitedSiLU
::: equitorch.core.normalized_activation.NormalizedActivation
::: equitorch.core.normalized_activation.NormalizedSiLU
::: equitorch.core.normalized_activation.NormalizedSoftplus
::: equitorch.core.normalized_activation.NormalizedShiftedSoftplus
::: equitorch.core.normalized_activation.NormalizedGeLU
::: equitorch.core.normalized_activation.NormalizedMish
::: equitorch.core.normalized_activation.NormalizedSigmoid
::: equitorch.core.normalized_activation.NormalizedTanh
::: equitorch.core.scalar_functions