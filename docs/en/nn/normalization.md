# Spherical Normalization Presets and Scalar Normalization

On top of the general [Representation Statistics and Equivariant Normalization Primitives](../primitives/normalization.md), this page defines normalization compositions tailored for specific spherical layouts, weighted second-moment presets, and invariant scalar branches.

## Spherical Angular-Degree Statistics {#spherical}

`SphericalNorm(L,C,mmax=M,order=...)` uses a `SphericalLayout` with one canonical copy per degree, defaulting to $M=L$, with input and output shape `(...,D,C)`. Statistics are computed independently at each leading position, and $n_l=2\min(l,M)+1$ is the number of actually retained components at angular degree $l$. When `center_scalar=True`, only the global degree-zero component has its mean subtracted along channels.

| `scope` | Statistical Relationship Between Scalars and Higher Degrees |
|---|---|
| `degree` | Each $l$ is normalized independently |
| `higher` | Degree zero uses an independent scalar LayerNorm; higher degrees share RMS |
| `all` | All degrees share RMS |

`higher` requires `center_scalar=True`. Other scopes allow disabling scalar centering. Let $\mathcal L$ denote the set of angular degrees within the statistical scope, and let $\widetilde x$ be the coefficients centered as configured. The per-degree second moment in `component` mode is

$$
 v_l=\frac{1}{Cn_l}\sum_{m,c}(\widetilde x^{(l)}_{mc})^2.
$$

With `balance_degrees=True`, shared statistics weight each degree equally:

$$
 v=\frac{1}{|\mathcal L|}\sum_{l\in\mathcal L}v_l.
$$

When degree balancing is disabled, `component` mode averages over all actually retained coefficients. `normalization="norm"` sums over representation components and averages over channels, using

$$
 v=\frac{1}{C}\sum_{l\in\mathcal L,m,c}(\widetilde x^{(l)}_{mc})^2.
$$

The normalized output is uniformly written as $\frac{\gamma\,\widetilde x}{\sqrt{v+\epsilon}}+\beta$ (omitting $\beta$ when there is no bias). `degree` sets $\mathcal L$ to one degree at a time. The shared scope of `higher` is $l=1,\ldots,L$, and for `all` it is $l=0,\ldots,L$. The second moment of truncated coefficients preserves SO(2) invariance around the local axis, while global SO(3) normalization additionally requires full irreps and the corresponding statistical scope.

Affine scaling is shared across angular degree `l` and channels, with default shape `(L+1,C)`, and higher-degree weights of `(L,C)` for `higher`. `affine_batch_shape=(F,)` sets parameter shapes to `(F,L+1,C)` with trailing input layout `(...,F,D,C)`, computing statistics independently per group. The scalar LayerNorm of `higher` uses shared parameters and therefore requires `affine_batch_shape=()`.

Mapping to source models: EquiformerV2's **Separable Layer Normalization** applies LayerNorm to degree zero and shares scale across higher degrees, corresponding to `layer_norm_sh → SphericalNorm(scope="higher")`; in its factory, `layer_norm → scope="degree"` and `rms_norm_sh → scope="all"`. eSEN, UMA, and SeZM also use the corresponding spherical preset configurations.

## Weighted RMS for Arbitrary Direct Sums {#weighted}

`IrrepsRMSNorm` consumes plain or explicitly channeled SO(3)/O(3) features, allowing non-uniform multiplicities and distinct parities at the same degree. By default, only valid scalar canonical copies are centered together with channels, while odd scalars and higher-degree coefficients retain their original values. For each leading position, it computes

$$
 v=\sum_{j,c}a_{jc}\widetilde x_{jc}^2,\qquad
 y_{amc}=\frac{\gamma_{ac}\widetilde x_{amc}}{\sqrt{v+\epsilon}}+\mathbf1_{\text{trivial}}\beta_{ac}.
$$

By default, each coefficient in block $b$ uses

$$
 a_{jc}=\frac{1}{(L+1)d_b\mu_bC}.
$$

Distinct parity blocks of the same $l$ contribute separately, and missing degrees do not change the denominator $L+1$. GGNN V2 uses this statistical convention.

`coefficient_weights` can explicitly provide fixed `(D,C)` weights; the module checks shape, finiteness, and non-negativity. Preserving rotational invariance requires all $m$ within each canonical copy and channel to use the same weight. Affine weights have shape `(num_copies,C)`, and bias is registered as `(num_scalar_copies,C)` when `affine and center_scalar`.

## Normalization of Plain Invariant Scalars {#scalar}

`ScalarNorm` computes RMS solely along the last $C$ invariant scalars:

$$
 y_c=\frac{\gamma_c x_c}{\sqrt{\frac{1}{C}\sum_{c'}x_{c'}^2+\epsilon}}.
$$

Input and output are both `(...,C)`, always holding scaling parameters without bias. `affine_batch_shape` can declare independent parameter axes immediately adjacent to the channel axis.

`ScalarLayerNorm` inherits the constructor and parameter interface of `nn.LayerNorm`, computing

$$
 \mu=\langle x\rangle,\qquad
 v=\langle(x-\mu)^2\rangle,\qquad
 y=\frac{\gamma\odot(x-\mu)}{\sqrt{v+\epsilon}}+\beta.
$$

Its forward pass uses `F.layer_norm`, while higher-order graphs, compiled backward passes, and JVPs use differentiable statistic rules reconstructed from the current input.

## Numerical Execution and Checkpoints {#policy}

`NormalizationPolicy` declares the execution expressions and precision for `SphericalNorm`.

| Option | Behavior |
|---|---|
| `channels_first` | Average over channels before coefficient reduction |
| `fused_channels` | Fixed weights include $\frac{1}{C}$, jointly reducing coefficients and channels |
| `inverse` | `power`, `rsqrt`, or `reciprocal_sqrt` |
| `affine_order` | `fused` computes $x(\mathrm{inv}\,\gamma)$; `sequential` computes $(x\,\mathrm{inv})\gamma$ |
| `compute_dtype` | `None` uses input dtype, `"parameter"` follows module dtype, or a specified floating dtype |
| `restore_input_dtype` | Restore input dtype after affine transform |
| `disable_cpu_autocast` | Whether to disable CPU autocast; CUDA autocast is disabled at forward entry |
| `epsilon_tensor` | Store the actual epsilon as a persistent scalar buffer |

`fused_channels` requires `all` scope, degree balancing, and `component` mode.

## API {#api}

::: equitorch.nn.SphericalNorm
::: equitorch.nn.IrrepsRMSNorm
::: equitorch.nn.ScalarNorm
::: equitorch.nn.NormalizationPolicy
::: equitorch.nn.ScalarLayerNorm
    options:
      docstring_options:
        warn_unknown_params: false