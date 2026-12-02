# Fixed-Basis Conversion for Spherical and Frame Grids

Grid networks are jointly defined by coefficient layouts, sampling bases, analysis weights, and scalar operations. Conversion separately registers the actual source synthesis/analysis matrices and learned parameters so that function copies, feature groups, frames, and channels connect as declared.

## Synthesis, Analysis, and Source Numerical State {#matrices}

Let coefficients be $x$ and grid values be $f$, with synthesis and analysis matrices $S$ and $A$:

$$
 f=Sx,\qquad x'=Af.
$$

`map_spherical_grid` targets the actual buffer formats of Equiformer/UMA. It checks `L`/`M`, target `normalization`, `projection_scale=e3nn`, single function copy, and scaling options for truncated back-projection. Except for the `uma_preordered` format, it also checks longitude-latitude sampling resolution.

| `storage` | Source Synthesis Buffer to Target `(G,D)` | Source Analysis Buffer to Target `(D,G)` |
|---|---|---|
| `flattened` | `to_grid_mat` used directly | `from_grid_mat` used directly |
| `coefficient_last` | Flatten first two axes of `to_grid_mat` | Flatten first two axes of `from_grid_mat`, then transpose |
| `uma_preordered` | Flatten last two axes of `to_grid_mat_m`, then transpose | Flatten first two axes of `from_grid_mat_m`, then transpose |

The order of `flattened` is determined by `source.use_m_primary`; `coefficient_last` requires `l_major`, and `uma_preordered` requires `m_block`. Source `normalization` is declared by the entry point of the owning framework; actual matrix values are transferred via `constant_buffer`, preserving rounding produced during construction or serialization.

Given a fixed orthogonal basis matrix $B$ mapping canonical coefficients to source coefficients,

$$
 S_{native}=S_{source}B,\qquad A_{native}=B^{\mathsf T}A_{source}.
$$

The fixed-basis action is absorbed into the synthesis/analysis matrices. Actual support domains and symmetry ranges of approximate quadrature on grids are documented in [Grid Primitives](../primitives/grid.md#quadrature).

## S² and SO(3) Coefficient Spaces in SeZM {#sezm}

`map_sezm_grid` reads `coefficient_layout` of the source projector. `packed` corresponds to target `l_major`, `m_major` corresponds to `m_negative`, and `L`/`M` and `n_frames` are matched item by item. $S^2$ and $SO(3)$ frames are identified by the actual `frame_set` and target `SO3FrameLayout`.

The $S^2$ branch checks equiangular or Lebedev sampling, `normalization=component`, `projection_scale=e3nn`, and `rescale_truncated` when $M<L$. The $SO(3)$ branch checks `frame_set`, target `basis=sezm`, Lebedev precision, and the number of third-angle samples.

Once actual dimensions of `to_grid_mat`/`from_grid_mat` match on both sides, the source synthesis matrix and quadrature-weighted analysis matrix are registered directly. `convert_grid_projection` orchestrates full state commitment, while target sample points, Haar/quadrature weights, and `support` are classified according to their mathematical plans.

```python
import torch
from deepmd.pt.model.descriptor.sezm_nn.projection import S2GridProjector
from equitorch import ToSphericalGrid
from equitorch.convert.modules.grid import convert_grid_projection
from equitorch.convert.base.verification import compare_tensor

source = S2GridProjector(lmax=2,mmax=1,dtype=torch.float64,grid_method="lebedev")
target = ToSphericalGrid(
    "1x0+1x1+1x2",mmax=1,grid="lebedev",grid_precision=source.lebedev_precision,
    projection_scale="e3nn",dtype=torch.float64,
)
conversion = convert_grid_projection(source,target)
x = torch.randn(3,target.coefficient_dim,2,dtype=torch.float64)
metric = compare_tensor(
    source.to_grid(x),target(x),representation_axes=(-2,),atol=1e-10,rtol=1e-8,
)
assert conversion.complete
```

This example uses an actual source SeZM projector from `deepmd`, requiring the corresponding reference package in the import environment. The dimension of truncated coefficients is declared by target `coefficient_dim`, and the channel axis is independent of the grid-point axis.

## Runtime Coordinates of Grid Networks {#runtime-layout}

Source `BaseGridNet` unifies inputs into a node/coefficient/feature-group/channel layout `ndfc`. Let $N$ be the merged number of sample rows, $D$ the number of spherical coefficients, $F$ the number of feature groups, $K$ equal `n_frames`, and $C$ the number of channels per frame. Frame order of $SO(3)$ fields is determined by the matched `frame_set` on both sides, and the trailing $K C$ is flattened as `(k,c)`.

In `self` mode, the trailing axis sequentially places the entire `K*C` block of the left operand followed by the entire `K*C` block of the right operand. Standard `cross` has `K*C` channels for both `query` and `context`, while `cross` with frame expansion enabled uses `C` channels at the input/output boundaries. Letting input width be `W` and output width be `W_out`, specifically:

| Mode | `W` | `W_out` |
|---|---:|---:|
| `self` | `2*K*C` | `K*C` |
| `cross` | `K*C` | `K*C` |
| `cross` with frame expand/contract | `C` | `C` |

The source layout changes only outer axis organization, while the target consumes `(...,D,F,W)` with the correspondence:

| Source `layout` | Source Input | Converted to Target Input | Restoring Target Output to Source Layout |
|---|---|---|---|
| `ndfc` | `(N,D,F,W)` | Used directly | Used directly |
| `nfdc` | `(N,F,D,W)` | `transpose(1,2)` | `transpose(1,2)` |
| `flat`, `cross` mode | `(N,D,F*W)` | `reshape(N,D,F,W)` | `reshape(N,D,F*W_out)` |

These transposes/reshapes preserve already matched spherical and frame coefficient orderings. After parameter conversion, full-function comparison first connects the two inputs according to the table and restores the output layout after computation, ensuring weights and runtime coordinates belong to the same network function.

## Parameter Chains of Polynomial Grid Networks {#polynomial}

`map_polynomial_grid` connects source `S2GridNet`/`SO3GridNet` to `PolynomialGridNetwork`. Source `op_type` values `glu`, `mlp`, and `branch` map to target `product`, `mlp`, and `branch` respectively, while `mode`, channel count `C`, feature groups `F`, frame expansion, scalar bias, and number of branches are checked separately.

The projector is first registered via `map_sezm_grid`. Scalar gate matrices are reshaped and permuted from source `(2*C,F*C)` to target `(F,C,2*C)`, and biases are mapped to `(F,C)`. Per-degree matrices for frame expansion/contraction and grid channel projection matrices are transposed to the target's output-first storage.

The `branch` router uses the same matrix transpose as other channel projections. When `residual_scale` is present on both source and target, its actual parameter is mapped directly, while state roles and full coverage are checked by the session.

Target input widths for `self` and `cross` are determined by the runtime coordinate table above. Axes and nonlinear formulas are documented in [Polynomial Grid Networks](../nn/grid.md#polynomial); the `cross` example below explicitly connects an actual source `nfdc` input to the target's coefficient-first input.

```python
import torch
from deepmd.pt.model.descriptor.sezm_nn.grid_net import S2GridNet
from equitorch import ToSphericalGrid
from equitorch.nn.grid_network import PolynomialGridNetwork
from equitorch.convert.modules.grid import convert_polynomial_grid
from equitorch.convert.base.verification import compare_tensor

source_net = S2GridNet(
    lmax=1,mmax=1,channels=2,n_focus=2,mode="cross",op_type="glu",
    dtype=torch.float64,layout="nfdc",grid_method="lebedev",trainable=True,
).cpu()
projection = ToSphericalGrid(
    "1x0+1x1",mmax=1,grid="lebedev",
    grid_precision=source_net.projector.lebedev_precision,
    projection_scale="e3nn",dtype=torch.float64,
)
target_net = PolynomialGridNetwork(projection,channels=2,num_focus=2,mode="cross")
conversion = convert_polynomial_grid(source_net,target_net)
query = torch.randn(3,2,4,2,dtype=torch.float64)
context = torch.randn_like(query)
source_result = source_net(query,context)
target_result = target_net(query.transpose(1,2),context.transpose(1,2)).transpose(1,2)
metric = compare_tensor(
    source_result,target_result,representation_axes=(-2,),atol=1e-10,rtol=1e-8,
)
assert conversion.complete
```

This example is an $S^2$ field with $K=1$. The same external connection for `flat` unfolds in row-major `F`/`W` order, and outputs are restored using their own `W_out`.

## Composition and Standalone Entry Points {#session}

`map_spherical_grid`, `map_sezm_grid`, and `map_polynomial_grid` allow full framework sessions to register fixed matrices and parameters. `convert_grid_projection` and `convert_polynomial_grid` construct sessions, verify coverage, and commit states.

Matrix dimensions, coefficient labels, and sampling configurations jointly determine valid mappings, and learned parameters preserve differentiable coordinates through actual reshapes/transposes. Numerical checks can separately define schemas over synthesis, analysis, and full network outputs; see [Numerical Equivalence, Source Parameter Gradients, and Higher-Order Observations](verification.md).

## API {#api}

::: equitorch.convert.modules.grid.map_spherical_grid
::: equitorch.convert.modules.grid.map_sezm_grid
::: equitorch.convert.modules.grid.map_polynomial_grid
::: equitorch.convert.modules.grid.convert_grid_projection
::: equitorch.convert.modules.grid.convert_polynomial_grid
