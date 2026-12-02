# Grid Nonlinearities and Polynomial Network Compositions

Building upon the fixed [spherical and SO(3) grid projection primitives](../primitives/grid.md), the modules on this page connect feature groups, coordinate-frame channel projections, pointwise nonlinearities, and quadratic polynomial grid networks.

## Channel Maps, Feature Groups, and Coordinate Frames {#axes}

`FocusFrameProjection` connects grid matrices with the feature-group axis. Let $D$ be the spherical coefficient width; an input `(...,D,F,K*C)` projects to `(...,G,F,C)`, where $G$ is the underlying `grid_size` and may include function copies. $K=1$ for $S^2$, while $K$ for SO(3) comes from the coordinate-frame layout.

The constructor declares $F$, $C$, and optional `channel_widths`; when calling `to_grid` or `from_grid`, a declared width is explicitly selected via `channels=`. This composition only reshapes regular axes and invokes fixed matrices, keeping each feature group's computation independent. Grid compositions can use [degree-wise linears](linears.md#degree-channel) to mix coefficient channels before and after projection.

## Composing Nonlinearities from Grid Operations {#activation}

`SphericalGridActivation` composes

$$
 y=B\phi(Ax).
$$

Inputs have shape `(...,D,C_in)`; grid operations may change channels, producing outputs `(...,D,C_out)`. Typically, the same scalar channel function is applied independently at each point. An optional independent scalar branch accepts `(...,mu_0,C_scalar)`, whose activated output must match the final scalar segment and output channels, with `scalar_mode` selecting replacement or addition.

`scalar_first` specifies the execution order of the two branches, and `checkpoint` selects the `none`, `grid`, or `all` recomputation policy. `add_dropout` adds dropout on declared branches while preserving sharing relationships of shared activation modules. Non-polynomial operations on finite grids must be checked against [quadrature and symmetry boundaries](../primitives/grid.md#quadrature).

`GatedSphericalGridActivation` consumes values `(...,D,2C)` and scalars `(...,1,3C)`. Values are split into two halves to form a grid product, while the first $2C$ channels of the scalars enter SwiGLU and the last $C$ channels generate a Sigmoid gate:

$$
 u=B[(Ax_A)\odot(Ax_B)],\qquad
 y=\operatorname{Gate}(u,\sigma(g))+\operatorname{Lift}_0[\operatorname{SiLU}(s_A)\odot s_B].
$$

The output shape is `(...,D,C)`. This composition and general projected activations are used for grid branches declared in networks such as Equiformer and UMA, where gates and scalars consume only the corresponding invariant inputs.

## Quadratic Polynomial Grid Networks {#polynomial}

`PolynomialGridNetwork` requires one copy per degree from $0$ to $L$ and accepts spherical or SO(3) projections with explicit feature groups. Scalar routing reads $l=0,k=0$, while all coefficients participate simultaneously in channel linears and quadratic grid products.

| Mode | Input | Output |
|---|---|---|
| `self` | `(...,D,F,2*K*C)`, split evenly along the last axis into two operands | `(...,D,F,K*C)` |
| `cross` | Same-shaped query/context `(...,D,F,K*C)` | Same shape |
| `cross, expand_frames=True` | Same-shaped query/context `(...,D,F,C)` | Same shape, expanded internally and contracted back over frames |

`operation="product"` directly synthesizes two operands and multiplies them. `"mlp"` first generates two operands of width $2C$ via bias-free channel linears, projects and multiplies them, and linearly contracts back to $C$. For `self/mlp`, both projections consume the concatenated input together, whereas `cross/mlp` consumes `query` and `context` separately.

`operation="branch"` generates `branches` products of width $C$, uses the trivial scalars of both operands to produce softmax branch weights, computes a weighted sum in the grid domain, and then analyzes and projects to the output. For every `operation`, the coefficient result is modulated by a scalar-generated Sigmoid gate, and a scalar SwiGLU branch is added to the degree-0, frame-0 slot.

`residual_scale` accepts an initial value convertible to a single real scalar, creating an independent `(F,output_channels)` parameter multiplied across all output representation components. This network computes in the dtype of the scalar gate parameters and restores `query`'s dtype on return, expressing the polynomial function-space branch of SeZM.

## API {#api}

::: equitorch.nn.grid.FocusFrameProjection
::: equitorch.nn.SphericalGridActivation
::: equitorch.nn.grid.GatedSphericalGridActivation
::: equitorch.nn.PolynomialGridNetwork
