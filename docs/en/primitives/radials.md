# Radial Bases, Envelopes, and Scalar Switches

Radial operations generate scalar coefficients from distance, a rotation-invariant quantity. Basis functions expand the distance, envelopes define the interaction support, and distance mappings provide short-range smoothing. These three components can be combined according to the required functional and derivative boundary behavior to produce message weights or physical pairwise terms.

## Input Shapes and Representations {#shapes}

Modules on this page consume floating-point tensors directly and return tensors. Radial features are even scalars or SO(3) scalars, with the channel axis indexing the basis functions. The leading axes of the input may represent edges, nodes, or an arbitrary sampling domain, and each element is evaluated independently.

| Module | Input | Output |
|---|---|---|
| `RadialBasis` | `(...)` | `(...,K)` |
| `ExponentialBernsteinRadialBasis` | `(...)` | `(...,K)` |
| `RadialFeatures` | `(...)` | `(...,K)` |
| Cutoffs, `InnerClamp`, `BridgingSwitch` | `(...)` | `(...)` |

Here $K$ is the number of basis functions. An input of shape `(E,1)` preserves the singleton axis and produces `(E,1,K)`. The `GaussianSmearing` interface flattens its input and outputs `(r.numel(),K)`. See [Graph Processing](../data/processing.md) for edge lengths and periodic lattice shift contracts from geometric computation.

## Parameterized Radial Bases {#basis}

`RadialBasis` first computes $u=ar+b$ and then generates $K$ function values. It evaluates the declared function directly, while truncation is handled by an external envelope.

### Bessel Expansion

Both Bessel configurations use the same function family (where $u=ar+b$ is the evaluation coordinate and $r$ is the physical distance):

$$
 B_n(u)=A\frac{\sin(\omega_n u)}{u},
 \qquad \omega_n^{\mathrm{init}}=\frac{n\pi}{r_c},\quad n=1,\ldots,K.
$$

`bessel_sin` defaults to $A=\sqrt{\frac{2}{r_c}}$ and `bessel_sinc` defaults to $A=\frac{r_c}{\pi}$. Both default to $a=1,b=0$. Setting `trainable=True` registers the angular wavenumbers as parameters, whereas fixed wavenumbers are stored as persistent buffers. With explicit input scaling, the wavenumber with respect to physical distance is additionally multiplied by $a$.

`zero_policy="limit"` evaluates $A\omega_n\operatorname{sinc}(\omega_nu)$ ($B_n(0)=A\omega_n$), where $\operatorname{sinc}(x)=\frac{\sin(x)}{x}$. The kernel uses a Taylor polynomial up to $x^8$ for $|x|<0.1$, through which local input derivatives and mixed frequency derivatives are computed. `undefined` performs direct division, which is undefined at $u=0$ and can produce NaNs.

`torch_sinc` uses $A\omega_n\,\mathrm{torch.sinc}(\frac{1}{\pi_*}\omega_nu)$, suitable for conversions that need to preserve this computational expression. `bessel_pi` stores the actual positive scalar tensor $\pi_*$ constructed as persistent state. Higher-order autograd behavior under this option follows `torch.sinc`.

### Gaussian Expansion

The Gaussian configuration uses

$$
 G_n(r)=\exp\!\left[-\frac{(u-\mu_n)^2}{2\sigma_n^2}\right].
$$

Centers are initialized uniformly on $[0,r_c]$, with default $\sigma_n=\frac{r_c}{K}$. `gaussian_width` accepts either a shared positive standard deviation or $K$ positive standard deviations. `trainable` controls the centers, while `trainable_width` independently controls the widths (defaulting to `trainable`). Learnable widths are parameterized via `log_sigma`.

Fixed Gaussians can also store $c_n<0$ via `gaussian_coefficient` to compute $\exp[c_n(u-\mu_n)^2]$ directly. This option is mutually exclusive with explicit standard deviations and learnable widths. Fixed centers, per-basis fixed coefficients, and explicit coefficient tensors are stored as persistent buffers; a coefficient corresponding to a shared fixed standard deviation is stored as a Python scalar.

### Chebyshev Expansion

The Chebyshev configuration outputs consecutive degrees

$$
 C_n(r)=T_{n+n_0}(u),\qquad
 T_0(u)=1,\quad T_1(u)=u,\quad
 T_{k+1}(u)=2uT_k(u)-T_{k-1}(u).
$$

By default, $a=\frac{2}{r_c},b=-1,n_0=0$, mapping $[0,r_c]$ onto $[-1,1]$. `order_start` specifies $n_0$, and `trainable=True` learns the scale $a$. The recurrence preserves input gradients.

## Exponential Bernstein Basis with Envelope {#bernstein}

`ExponentialBernsteinRadialBasis` maps the distance to an exponential variable and multiplies by a compactly supported envelope within the same module. Let $q=K-1$, then

$$
 B_n(r)=\binom qn e^{-\alpha(q-n)r}
             (1-e^{-\alpha r})^n f_c(r),\quad n=0,\ldots,q,
$$

$$
 f_c(r)=
 \begin{cases}
  \exp[-\frac{r^2}{r_c^2-r^2}],&r<r_c,\\
  0,&r\ge r_c.
 \end{cases}
$$

The domain of invocation is strictly positive distances or empty tensors. The implementation uses $\log(1-e^{-\alpha r})$, so $0\cdot(-\infty)$ may occur at zero distance. `fixed_alpha=True` uses $\alpha=1$ while retaining the `_alpha` parameter coordinate. When set to `False`, $\alpha=\operatorname{softplus}(\_\alpha)$ is used, initialized via `initial_alpha`. The envelope has continuous derivatives of all orders at the positive cutoff radius. Constant buffers and initial parameters are constructed in FP32.

This family is used for distance encoding in orbital Hamiltonian networks. Its composition with graphs, orbital matrices, and time conditions is declared by the respective networks.

![Four radial basis function families](../assets/radials_basis.png)

*Illustrative parameters ($r_c=5.0$): `bessel_sin` ($K=4, u=r$), `gaussian` ($K=5, \sigma=1.0$), `chebyshev` ($K=5, u=\frac{2r}{r_c}-1\in[-1,1]$), and `ExponentialBernsteinRadialBasis` with its built-in cutoff envelope ($K=5$).*

## Cutoffs and Short-Range Smoothing {#envelopes}

`PolynomialCutoff` uses the DimeNet polynomial. Letting $u=\frac{r}{r_c}$,

$$
 P_p(u)=1-\frac{1}{2}\left((p+1)(p+2)\right)u^p+p(p+2)u^{p+1}
              -\frac{1}{2}\left(p(p+1)\right)u^{p+2}.
$$

By default, `truncate=True` returns zero for $r\ge r_c$ and has continuous second derivatives at the cutoff. `truncate=False` evaluates the polynomial over the entire input domain. Negative distances enter the polynomial evaluation directly.

`C3Cutoff` computes, for $u=\operatorname{clip}(\frac{r}{r_c},0,1)$,

$$
 f(r)=\mathbf1_{u<1}[1+a u^p+b u^{p+1}+c u^{p+2}+d u^{p+3}],
$$

$$
 \begin{aligned}
 a&=-\frac{1}{6}\left((p+1)(p+2)(p+3)\right),& b&=\frac{1}{2}\left(p(p+2)(p+3)\right),\\
 c&=-\frac{1}{2}\left(p(p+1)(p+3)\right),& d&=\frac{1}{6}\left(p(p+1)(p+2)\right).
 \end{aligned}
$$

It has continuous third derivatives at $r_c$ and returns one for negative distances. `dtype=None` uses Python floats for the radius and coefficients, whereas specifying a floating-point `dtype` stores the radius and coefficients as persistent tensors.

`CosineCutoff` uses $\frac{1}{2}[1+\cos(\pi\min(\frac{r}{r_c},1))]$, which is continuous up to the first derivative at $r_c$ on the non-negative distance domain.

`XPLORCutoff` returns one for $r<r_{\rm on}$, and between the two radii evaluates

$$
 X(r)=\frac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3}.
$$

By default it returns zero for $r\ge r_c$. This piecewise function has continuous first derivatives at both transition points. `truncate=False` keeps the polynomial continuation for $r\ge r_c$, while the inner region remains constant at one.

Short-range operations share the normalized variable

$$
 t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right).
$$

`InnerClamp` maps distances to

$$
 \widetilde r=
 \begin{cases}
 r_{\rm in}+(r_{\rm out}-r_{\rm in})(20t^4-45t^5+36t^6-10t^7),&r<r_{\rm out},\\
 r,&r\ge r_{\rm out}.
 \end{cases}
$$

It freezes the distance on the inner side and joins smoothly back to the identity map on the outer side, continuous up to the third derivative at both boundaries. `BridgingSwitch` computes $35t^4-84t^5+70t^6-20t^7$, which is zero on the inner side and one on the outer side. Both act elementwise; graph-level products or reductions are handled by higher-level compositions.

![Cutoff functions and short-range switching curves](../assets/radials_cutoffs.png)

*Left: `PolynomialCutoff(p=6)`, `C3Cutoff(p=6)`, `CosineCutoff`, and `XPLORCutoff(r_on=3.0)` on a unified horizontal axis $u=r/r_c$ ($r_c=5.0$). Right: smooth transitions of `InnerClamp(0.6, 1.4)` and `BridgingSwitch(0.6, 1.4)` in the short-range interval.*

## Composition and Shared Scalar Kernels {#composition}

`RadialFeatures(basis, cutoff)` computes, on the same distance input,

$$
 R_n(r)=B_n(r)f_c(r).
$$

The basis must append a trailing axis of length $K$, and the envelope must return a tensor of the same shape as the input. Both are matched elementwise at identical positions.

```python
import torch
from equitorch import RadialBasis, PolynomialCutoff
from equitorch.nn import RadialFeatures

features = RadialFeatures(
    RadialBasis(16, r_cut=5.0, kind="bessel_sin"),
    PolynomialCutoff(r_max=5.0, p=6),
)
r = torch.tensor([1.0, 2.0, 4.0])
values = features(r)  # (3,16)
```

`GaussianSmearing` with fixed uniform centers uses the center spacing and `basis_width_scalar` to determine widths, requiring at least two centers. It stores a buffer of centers and a Python exponential coefficient, and can be used in network compositions employing that parameterization.

`equitorch.core.radial_functions` provides functions acting directly on broadcastable scalars. `gaussian` accepts either an exponential coefficient or standard deviations, and divides the output by `normalization*widths` to achieve the desired normalization. `bessel` and `sinc` provide the origin evaluation described above. `cosine_spline` computes

$$
 w(x)=\frac{1}{4}[1-\cos(\omega(\operatorname{clip}(x,a,b)-a))]^2.
$$

With $\omega=\frac{2\pi}{b-a}$, it vanishes at both endpoints and outside the interval. For other frequencies, the right-hand continuation is $\frac{1}{4}[1-\cos(\omega(b-a))]^2$. `polynomial_cutoff` evaluates the unmasked polynomial, and `xplor_cutoff` accepts a truncation switch.

Pairwise physical energies can reuse `screened_coulomb`, defined as

$$
 a_{ij}=\frac{a_0}{Z_i^\gamma+Z_j^\gamma},\qquad
 V_{ij}(r)=k\frac{1}{r}\left(Z_iZ_j\right)\sum_s c_s e^{-\frac{1}{a_{ij}}d_sr}.
$$

Distances and endpoint nuclear charges are matched by broadcasting, and input distances must be positive. Screening parameters are provided by the caller. Energy envelopes, pair-counting factors, and node or graph reductions belong to the composition contract in [Physical Readouts](../nn/physical_readout.md).

## API {#api}

::: equitorch.RadialBasis
    options:
      heading_level: 3

::: equitorch.ExponentialBernsteinRadialBasis
    options:
      heading_level: 3

::: equitorch.PolynomialCutoff
    options:
      heading_level: 3

::: equitorch.C3Cutoff
    options:
      heading_level: 3

::: equitorch.CosineCutoff
    options:
      heading_level: 3

::: equitorch.XPLORCutoff
    options:
      heading_level: 3

::: equitorch.InnerClamp
    options:
      heading_level: 3

::: equitorch.BridgingSwitch
    options:
      heading_level: 3

::: equitorch.nn.RadialFeatures
    options:
      heading_level: 3

::: equitorch.nn.GaussianSmearing
    options:
      heading_level: 3

::: equitorch.core.radial_functions
    options:
      heading_level: 3
