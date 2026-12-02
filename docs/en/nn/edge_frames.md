# Edge Directions and Local Coordinate Frames

Edge-aligned networks rotate global SO(3) features into a local coordinate frame whose axis aligns with each edge, perform SO(2) operations locally, and rotate the results back to the global frame. This process simultaneously involves directed graphs, Euclidean geometry, representation coefficients, and storage layouts. When building a network, these objects should be declared separately and then connected through shared modules.

## Deriving Geometry from Directed Graphs {#directed-geometry}

The canonical edge index is `edge_index=[src,dst]`, where messages are read from source nodes and aggregated at target nodes. Periodic edge displacements are defined as

$$
\mathbf r_e=\mathbf r_{t(e)}-\mathbf r_{s(e)}
+\mathbf n_e^{\mathsf T}\mathbf A_{b(e)}.
$$

Here $s(e)$ and $t(e)$ are the source and target nodes, $b(e)$ is the graph to which the edge belongs, $\mathbf n_e$ are the integer translation coefficients (periodic lattice shifts), and $\mathbf A_b$ is the row-vector unit cell matrix for that graph.

In the implementation, lattice vectors are stored along the rows of `cell`, and `unit_shifts` holds the integer coefficients bound to each directed edge. Therefore, the actual tensor expression is `unit_shifts @ cell`. Batched graphs select the unit cell according to the graph each edge belongs to. When swapping endpoints, the integer shifts are also negated to describe the same periodic image pair.

`edge_displacements` computes position differences and periodic lattice shifts, returning `(E,3)` Euclidean vectors while preserving autograd connections to positions and unit cells. Neighbor search is decoupled from floating-point geometry so that a fixed graph forward pass can repeatedly update positions and cells. See [graph processing](../data/processing.md) for graph fields and preparation interfaces.

```python
from equitorch.processing import edge_displacements

vectors = edge_displacements(
    data["pos"], data["edge_index"],
    unit_shifts=data["unit_shifts"],
    cell=data["cell"], batch=data["batch"],
)
```

## Coordinate Frames and Representation Matrices {#frame-contract}

`EdgeFrame` accepts Euclidean edge vectors and a `WignerD` calculator held at construction time, returning global-to-local representation matrices and their inverses. The canonical local Z-axis lies along the edge direction. The transverse orientation around this axis is jointly determined by the base reference frame and an additional roll. Inputs on the same coordinate frame should share the same rotation matrices.

Let $L$ be the maximum angular degree and $M$ be the maximum retained absolute magnetic order. In the canonical basis, $R_e$ is the active global-to-local rotation, where ideal alignment satisfies $R_e\hat{\mathbf r}_e=\mathbf e_z$. Regularization and masking policies use their respectively defined directions. Let $D_e=\bigoplus_lD^l(R_e)$, let $P_M$ select the local components with $|m|\le M$, and let $S_M$ be a blockwise scaling on the retained components; then

$$
x_{e,\mathrm{local}}=P_MD_e x_{e,\mathrm{global}},\qquad
x_{e,\mathrm{global}}'=D_e^{\mathsf T}P_M^{\mathsf T}S_Mx_{e,\mathrm{local}}'.
$$

When $M=L$, $S_M=I$, and the two steps compose into a complete rotation and its inverse. When $M<L$ and inverse rescaling is disabled, the composition is an orthogonal projection. When `inverse_rescale` is enabled, $S_M$ takes $\sqrt{(2l+1)/(2M+1)}$ on retained components with $l>M$ and $1$ on all other components, composing into a rescaled restoration map.

Geometric rotations are shared across all canonical copies and independent channels of the same `(l,p)`. If features are declared as `2x0+3x1+1x2`, their flat layout dimension is 16, whereas the geometric matrices only need to store one block for each of the three degrees. The distinction between matrix dimension and feature multiplicity dictates how shared coordinate frames are reused.

| Output Format | Forward Shape | Inverse Shape | Applicable Operations |
|---|---|---|---|
| `dense` | `(...,D_M,D)` | `(...,D,D_M)` | Dense rotation of spherical features and edge convolutions |
| `packed` | `(...,K)` | `(...,K)` | Full-frequency M=L for per-irrep application via `RepresentationAction` |

Here $D=\sum_{(l,p)}(2l+1)$, $D_M=\sum_{(l,p)}(2\min(M,l)+1)$, and $K=\sum_{(l,p)}(2l+1)(2\min(M,l)+1)$, where each sum runs over distinct `(l,p)` blocks and multiplicities are broadcast by subsequent representation actions.

## Choosing Base Frames, Roll, and Derivatives {#frame-policies}

`EdgeFrame` separately declares the base transverse reference, additional roll, autograd behavior of the base frame, and global coefficient basis. By default, it uses `reference="euler"`, `roll_mode="fixed"`, `gradient_mode="autograd"`, and the canonical global basis.

| `reference` | Transverse Reference at Zero Additional Roll |
|---|---|
| `euler` | Constructs the Euler base rotation from canonical physical $+Z/+X$ angular coordinates |
| `least_aligned` | Obtains an exact orthonormal frame via cross product with the Cartesian axis least aligned with the edge |
| `smooth` | Determined by a regularized two-chart atlas and smooth quaternion blending |
| `sampled_cartesian` | Determined by a source-defined random reference vector, constructing an intermediate $+Y$ frame first |

`roll_mode="fixed"` uses zero as the additional roll when no angles are passed. `"uniform"` samples angles from `roll_interval` (defaulting to $[0,2\pi)$) when none are passed. `"explicit"` requires angles of shape `vectors.shape[:-1]`. Explicit angles always take precedence over sampling additional angles. The random Cartesian reference still samples its base frame first and then applies the additional roll according to the same rule.

`gradient_mode="autograd"` preserves derivatives through the base frame. Euler stops angle derivatives near the polar axis, and `least_aligned` switches at partition boundaries. `"detached"` detaches the autograd connection between the base frame and edge vectors while still allowing differentiation with respect to explicit roll. `"masked"` is only used for the random Cartesian reference, preserving derivatives after clamping directions near the $Y$-pole according to source rules.

### Polar Angle, Azimuthal Angle, and Roll {#angle-origins}

**By default, equitorch measures the polar angle $\theta$ from physical $+Z$ and the azimuthal angle $\phi$ from physical $+X$, increasing toward $+Y$.** For a nonzero direction $\hat{\mathbf r}=(\hat x,\hat y,\hat z)$:

$$
 \theta=\arccos(\hat z),\qquad
 \phi=\operatorname{atan2}(\hat y,\hat x).
$$

The zero point of the polar angle is determined by the polar axis. The zero point of the azimuthal angle is determined by a reference direction perpendicular to the polar axis, defaulting to the $+X$ half-axis in the $xy$-plane. At the $\pm Z$ poles, the azimuthal angle has no unique value. This convention is used simultaneously for `EdgeFrame(reference="euler")` and spherical angular coordinates. If a reference implementation uses a different angle convention, it should be explicitly declared at the corresponding source boundary.

Angular coordinates describe the direction **before alignment**. Once the local frame is aligned, an additional roll can be applied around the local $Z$-axis. Under the default Euler reference, the active global-to-local rotation is $R_z(\mathrm{roll})R_y(-\theta)R_z(-\phi)$. The $(y,z,x)$ ordering of real degree-1 coefficients is a storage convention; the polar axis and azimuthal zero line remain defined along the physical axes.

`compute_dtype` declares the geometric computation precision, and returned matrices are cast back to the input precision. `LocalFrameMap` explicitly selects `least_aligned` and FP64 geometry. Full reference parity models each declare their required base frame and roll values at construction time to preserve source definitions.

The random Cartesian policy directly constructs an intermediate frame $R_Y$ from the edge and a random reference direction so that the edge lies along the intermediate $+Y$ axis. A fixed coordinate permutation maps the intermediate $+Y$ axis to the final local $+Z$ axis. Here $+Y$ is the alignment axis of the intermediate frame, while angle definitions still follow the default convention above.

$$
B=\begin{pmatrix}0&0&1\\1&0&0\\0&1&0\end{pmatrix},\qquad B(x,y,z)^{\mathsf T}=(z,x,y)^{\mathsf T}.
$$

The canonical policy uses $BR_Y$, whereas the cyclic policy uses $BR_YB^{\mathsf T}$. `global_basis="canonical"` organizes this as a rotation from canonical global coefficients to local coefficients; `cyclic` acts on global features in a fixed cyclic coordinate basis. The global basis always defaults to `canonical`, and `cyclic` is explicitly specified when a source requires the cyclic basis. This choice must match the actual coefficient basis of the input features. `FromEuc` and `ToEuc` convert between Euclidean vectors and $l=1$ real spherical harmonic components, while `TransposeIrrepsLayout` rearranges storage between copies and components.

For strictly SO(2)-equivariant spectral operators, changing the local roll and rotating back to global yields the same mathematical result. Nonlinearities on finite spherical grids have a discrete sampling definition, so their outputs may depend on the local frame. Consequently, grids, roll, masking, and gradient detachment should all be preserved as part of that operator's concrete contract.

## Composing with Feature Operations {#composition}

Global node features are first gathered onto edges, and then rotated and arranged into local frequencies by `SO3ToSO2Aligned`. Local linears, tensor products, gating, and attention consume this frequency representation, and `SO2AlignedToSO3` restores the results to global features. Representation and storage plans are built at construction time. Geometric matrices are computed once per graph forward pass, and all message layers consume the same set of geometry.

When different angular degree widths or persistent local pair states are needed, `LocalFrameMap` composes `EdgeFrame`, `RepresentationAction`, and SO(3)↔SO(2) rearrangements. This interface accepts non-empty, parity-free SO(3) representations and retains all frequencies. Its `to_local` and `to_global` declare feature actions and full local representation transforms, while `matrices` provides reusable packed matrices. Node and pair multiplicities may differ, provided the geometric direction and roll definitions match.

```python
import torch
from equitorch.irreps import Irreps
from equitorch.core.wigner_d import WignerD
from equitorch.nn import EdgeFrame

irreps = Irreps("2x0+3x1+1x2")
calculator = WignerD(2, irreps=irreps)
frame = EdgeFrame(
    irreps, 2, reference="least_aligned", matrix_format="packed",
    compute_dtype=torch.float64, inverse_rescale=False,
)
vectors = torch.tensor([[1., .3, -.2], [-.4, .8, .5]])
forward, inverse = frame(vectors, calculator)
assert forward.shape == inverse.shape == (2, 35)
```

## Multi-Input Matching and Derivatives {#matching-and-derivatives}

When features from both endpoints enter a local tensor product or attention together, they use the forward matrix of the same edge. The inverse rotation corresponds to the coordinate frame that produced those local features. When local pair features are persisted across layers, their coordinate frame definition is also fixed across layers; if the roll is redefined, pair features should be transformed accordingly.

Gradient connections for positions, unit cells, and continuous roll are preserved by the geometry policy. Discrete neighbor assignments, reference-axis selection, and pole masking each have their own partition-dependent definitions. Derivative verification should use the declared loss covectors and action directions, comparing 2-norms across representation dimensions. Zero-length edges leave the direction undefined, so coordinate frame interfaces require finite nonzero edge vectors.

## Low-Level Geometry Functions {#geometry-functions}

`smooth_edge_quaternion` accepts floating-point `(E,3)` vectors and optional `(E,1)` external lengths, returning `(E,4)` smooth global-to-local $+Z$ quaternions in `w/x/y/z` order. External lengths preserve the computation graph and continue through the primitive's epsilon regularization. `random_roll=True` samples local Z angles per edge on the given device and dtype, following the explicit toggle.

`random_edge_frame` accepts finite nonzero `(E,3)` vectors and returns `(E,3,3)` active global-to-local $+Y$ Cartesian matrices, sampling `rand_like(E,3)` once per call. `rotation_mask=False` returns a matrix detached from the computation graph, while `True` preserves geometric derivatives with source pole masking. The random policy of `EdgeFrame` applies the declared basis transformation after this matrix to obtain the corresponding local convention.

Both functions directly provide geometric tensors, leaving representation matrices, storage formats, and subsequent actions to be composed by the caller. When reusing declared matrix plans, `EdgeFrame` can unify the geometry and representation stages.

## API {#api}

::: equitorch.nn.EdgeFrame

::: equitorch.nn.LocalFrameMap

::: equitorch.core.RotationBlockPlan

::: equitorch.nn.geometry.smooth_edge_quaternion

::: equitorch.nn.geometry.random_edge_frame
