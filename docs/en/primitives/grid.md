# Grid Projection and Function-Space Nonlinearities

Function-space representations synthesize irreducible coefficients into sampled fields, compute in the sample domain, and analyze back to coefficients. Fixed projection layers handle bases, sampling points, and quadrature weights, while network compositions handle channel maps, scalar conditioning, and products. When choosing, first determine whether the function domain is the circle, the sphere, or SO(3), then declare the independent meanings of copies, frames, and channels.

## Common Interface for Synthesis and Analysis {#projection}

`GridProjection(A,B)` stores a synthesis matrix $A\in\mathbb R^{G\times J}$ and an analysis matrix $B\in\mathbb R^{J\times G}$. For a single function copy, let $\phi_j$ be the basis functions, $\omega_g$ be the sample points, $q_g$ be the numerical quadrature weights, and $\phi_j^*$ be the dual basis with respect to the spherical measure used (no complex conjugation is needed in a real basis); then

$$
 A_{gj}=\phi_j(\omega_g),\quad
 f_g=\sum_j A_{gj}x_j,\quad
 B_{jg}=q_g\,\phi_j^*(\omega_g),\quad
 x'_j=\sum_g B_{jg}\operatorname{act}(f_g).
$$

Under the normalized measure $\frac{d\Omega}{4\pi}$, the dual of the full `component` basis coincides with the primal basis; each column of the synthesis matrix contains the sample values of one basis function, and each row of the analysis matrix corresponds to the weighted inner product for one output coefficient. `to_grid` maps `(...,J,C)` to `(...,G,C)`, and `from_grid` performs the inverse shape mapping, preserving leading axes and channels independently. The matrices are stored as persistent buffers, and the constructor validates shapes and finiteness. `grid_shape` specifies the factorization of the sample axis whose product must equal $G$, and optional `layout.dim` must equal $J$.

Inputs and matrices must use compatible devices and floating-point precisions that can be contracted together. The generic matrix layer directly executes the provided linear map, while the recovery properties of $BA$ are determined by the specific basis, `e3nn` scaling, truncation compensation, and quadrature. If you already have a spherical scalar signal $f_g$ in the sample domain and only need to update values in the same sample domain, you can directly apply pointwise scalar activations such as `torch.nn.functional.silu(f)` (which act on scalar channels at each sample point, unlike applying elementwise activations directly to high-degree irrep components), and analyze back when returning to finite-degree coefficients is needed.

## Coefficients and Copies for Spherical Functions {#spherical-layout}

`SphericalGridLayout` accepts non-empty SO(3) base irreps without parity, allowing missing degrees and varying multiplicities. Let the highest degree be $L$ and the multiplicity at each degree be $\mu_l$, and let $P=\max_l\mu_l$; each copy index corresponds to one spherical function, with missing degrees or copy slots padded with zeros.

Coefficients follow the `l_major`, `m_block`, or `m_negative` ordering of `SphericalLayout`. `mmax=M` retains $|m|\le\min(l,M)$, giving coefficient width

$$
 J=\sum_l\mu_l[2\min(l,M)+1].
$$

For example, `3x0+2x1+1x2` has a full coefficient width of 14, corresponding to three independent functions. Grid fields flatten `(point,function_copy)` into one axis of shape `(...,G_s*P,C)`. Independent channels $C$ and function copies are declared separately.

## S² Sampling, Real Basis, and Normalization {#spherical}

`ToSphericalGrid` and `FromSphericalGrid` construct the same kind of matrix pair at initialization, with `forward` calling synthesis and analysis respectively. Both modules retain both `to_grid` and `from_grid` methods. The S² construction entry points accept an SO(3) string or `Irreps`, and the channel axis is provided separately by the actual input.

Sample `points` use physical `(x, y, z)` order, with polar angle $\theta$ measured from $+Z$ and azimuthal angle $\phi$ increasing from $+X$ toward $+Y$:

$$
 (x,y,z)=(\sin\theta\cos\phi,\sin\theta\sin\phi,\cos\theta).
$$

When `projection_scale="harmonic"`, the untruncated single-copy synthesis columns equal the values of native real spherical harmonics at these points. `normalization` uses [component, norm, or integral](spherical_harmonics.md#definition). Analysis is generated using the corresponding dual scaling and normalized quadrature weights.

`projection_scale="e3nn"` uses its grid-variance scaling: relative to the `harmonic` synthesis columns under the same `normalization`, each degree is multiplied by the following factor, and analysis uses the reciprocal factor.

| `normalization` | Synthesis Scale Relative to `harmonic` |
|---|---|
| `component` | $[(L+1)(2l+1)]^{-\frac{1}{2}}$ |
| `norm` | $\sqrt{\frac{2l+1}{L+1}}$ |
| `integral` | $1$ |

`rescale_truncated=True` is the default, multiplying both synthesis columns and analysis rows for $l>M$ by

$$
 s_l=\sqrt{\frac{2l+1}{2M+1}}.
$$

Therefore, even with exact quadrature, a linear round-trip at those degrees carries a factor of $s_l^2$, distinct from identity recovery in unscaled coordinates. Set this to `False` to use truncated projections without this extra scaling.

### Lebedev and Equiangular Sampling

For `grid="lebedev"`, `grid_precision` specifies the algebraic degree of the built-in rule. By default, the smallest rule reaching at least $3L$ is chosen, up to a maximum precision of 131. `quadrature_weights` sum to 1, and spherical integration is $4\pi\sum_gw_gf_g$. Rule data originates from `deepmd-kit`'s Lebedev data, with license and provenance records stored alongside the built-in data.

`grid="equiangular"` flattens along `(theta_index,phi_index)`, taking interval midpoints for the polar angle and uniform samples for the azimuthal angle. The default latitudinal resolution is $2(L+1)\,\mathrm{grid\_scale}$. The default longitudinal resolution is 3 when $L=0$, $2M+1$ when truncated ($M<L$), and $2L+3$ when full, multiplied by the same positive integer scale factor. `grid_precision=(lat,lon)` explicitly overrides both axes, and a single integer overrides both simultaneously.

Matrices are constructed in CPU FP64 and then cast to `dtype` (defaulting to the default floating-point type when omitted). Spherical construction depends on `e3nn`, and source sample coordinates are interpreted in the physical coordinates above via a fixed cyclic permutation. Matrices, sample points, and quadrature weights are all stored as actual state.

```python
import torch
from equitorch import ToSphericalGrid

projection = ToSphericalGrid(
    "1x0+1x1+1x2", grid="lebedev", grid_precision=7,
    rescale_truncated=False,
)
x = torch.randn(4, 9, 8)
field = projection(x)  # (4,26,8)
recovered = projection.from_grid(field)  # (4,9,8)
```

## SO(3) Frames and Haar Grids {#so3}

`SO3FrameLayout` appends a frame index $k$ on the right after the spherical coefficients $(l,a,m)$. `kmax=K_{max}` defines the order $0,-1,+1,-2,+2,\ldots$, with $K=2K_{max}+1$ frame slots. Regular storage contains all $K$ slots for every spherical coefficient, `support` marks valid slots with $|k|\le l$, and the coefficient width is $J_{SO3}=J_{S2}K$.

`SO3GridProjection` generates `sample_quaternions` from Lebedev directions and uniform third angles; `basis="equitorch"` uses

$$
 f_{gac}=\sum_{l,m,k}D^l_{km}(R_g)x^l_{makc},\qquad
 x^{l,a,\prime}_{mkc}=(2l+1)\sum_gw_gD^l_{km}(R_g)f_{gac}.
$$

$R_g$ is the global-to-local active rotation of the sampled quaternion, and $w_g$ are the normalized Haar quadrature weights. The number of third-angle samples `gamma_samples` defaults to 1 when $K_{max}=0$, and $3K_{max}+1$ otherwise. The spherical algebraic precision defaults to at least $3L$.

Input shape is `(...,J_SO3,C)` and output shape is `(...,G_SO3*P,C)`. Columns of `A` and rows of `B` for invalid slots in `frame_support` remain zero, so inputs in invalid slots do not contribute to the sampled field and analysis returns zero slots in the same regular storage.

`basis="sezm"` adopts the source's fixed real basis convention, modifying the Wigner evaluation arguments at construction time and folding them into the matrices. `sample_quaternions` stores the physical sampled frames, `haar_weights` stores the weight of each SO(3) point, and `grid_shape=(sphere_points,gamma_samples,P)` records the sampling factorization. Frame indices are defined separately from function copies, feature groups, and channels.

## Network Composition Extensions {#compositions}

`FocusFrameProjection` (connecting feature-group/frame-channel projections), `SphericalGridActivation` and `GatedSphericalGridActivation` (with independent scalar branches), and the quadratic polynomial network `PolynomialGridNetwork` belong to shared network compositions; see [Grid Nonlinearity and Polynomial Networks](../nn/grid.md).

## Quadrature and Symmetry Boundaries {#quadrature}

Linear recovery requires quadrature to cover the product of synthesis and analysis bases. If both inputs are truncated at $L$, analyzing a quadratic product back up to $L$ yields a spherical integrand polynomial of degree up to $3L$, so this algebraic precision must be covered. SO(3) additionally requires third-angle sampling to cover the corresponding frequencies.

Spaces truncated in $m$ are closed under SO(2) rotations about the fixed axis, whereas full SO(3) rotations also require complete components at every degree. Non-polynomial functions such as SiLU on a finite grid contain content beyond a fixed bandwidth, so analysis incurs quadrature and aliasing error. Linear recovery and source numerical alignment verify their respective contracts separately.

Source conversion maps actual projection matrices and network parameters onto the same layout and quadrature declarations, including fixed bases, normalizations, parameter transposes, and frozen states. Specific entry points are documented in [Conversion and Verification](../conversion/index.md).

## Angular Encoding on the Circle {#fourier}

`FourierBasis(M,with_one=True)` maps angles `(...)` to `(...,1+2*M)`:

$$
 (1,\sqrt2\cos\phi,\sqrt2\sin\phi,\ldots,\sqrt2\cos M\phi,\sqrt2\sin M\phi).
$$

`ZRotation` outputs the zero-frequency block and row-major concatenation of each positive-frequency rotation for the same frequencies, where each block is $[\cos m\phi,-\sin m\phi,\sin m\phi,\cos m\phi]$, giving a last axis of length $1+4M$. `with_one=False` omits the zero-frequency term or block. $M$ must be a non-negative integer; an empty frequency set preserves a trailing axis length of zero.

## Raw Rule Arrays {#rule-data}

`load_lebedev_rule(precision)` reads raw rules directly from the built-in NPZ, returning NumPy point arrays `(G_s,3)` and weights `(G_s,)` summing to 1. The key is formed by converting `precision` to an integer and formatting it as three digits, and the specified rule must exist. Projection constructors separately validate legal integer precisions and perform the corresponding basis and coordinate handling.

## API {#api}

::: equitorch.GridProjection
::: equitorch.ToSphericalGrid
::: equitorch.FromSphericalGrid
::: equitorch.SO3GridProjection
::: equitorch.irreps.grid.SphericalGridLayout
::: equitorch.irreps.grid.SO3FrameLayout
::: equitorch.FourierBasis
::: equitorch.ZRotation

::: equitorch.core.spherical_grid.load_lebedev_rule
