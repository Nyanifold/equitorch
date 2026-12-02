# Real Spherical Harmonics and Directional Embeddings

Spherical harmonics map Cartesian directions onto finite-degree SO(3) representations, providing geometric inputs for direction-conditioned tensor products. `SphericalHarmonics` generates the complete sequence from degree 0 up to the maximum degree, while `SphericalHarmonicEmbedding` further declares output degrees, canonical copies, and coordinate bases. When constructing directional messages, first establish this representation contract, then choose matching [tensor product paths](tensor_product.md).

## Mathematical Definition and Real Basis {#definition}

Let $\mathbf r=(x,y,z)$ and $\widehat{\mathbf r}=(\widehat x,\widehat y,\widehat z)=\frac{\mathbf r}{\|\mathbf r\|}$. Degrees are concatenated in order $l=0,\ldots,L$, and within each degree ordered as $m=-l,\ldots,l$, giving a total output dimension of $(L+1)^2$. Under the `phase="real"` and `normalization="component"` conventions, the low-degree real spherical harmonics are

$$
 \mathbf Y^0=\begin{pmatrix} 1 \end{pmatrix},\qquad
 \mathbf Y^1=\sqrt3\begin{pmatrix} \widehat y \\ \widehat z \\ \widehat x \end{pmatrix},\qquad
 \mathbf Y^2=\begin{pmatrix}
 \sqrt{15}\,\widehat x\widehat y\\
 \sqrt{15}\,\widehat y\widehat z\\
 \dfrac{\sqrt5(2\widehat z^2-\widehat x^2-\widehat y^2)}{2}\\
 \sqrt{15}\,\widehat x\widehat z\\
 \dfrac{\sqrt{15}(\widehat x^2-\widehat y^2)}{2}
 \end{pmatrix},
$$

$$
 \mathbf Y^3=\begin{pmatrix}
 \dfrac{\sqrt{70}\,\widehat y(3\widehat x^2-\widehat y^2)}{4}\\
 \sqrt{105}\,\widehat x\widehat y\widehat z\\
 \dfrac{\sqrt{42}\,\widehat y(4\widehat z^2-\widehat x^2-\widehat y^2)}{4}\\
 \dfrac{\sqrt7\,\widehat z(2\widehat z^2-3\widehat x^2-3\widehat y^2)}{2}\\
 \dfrac{\sqrt{42}\,\widehat x(4\widehat z^2-\widehat x^2-\widehat y^2)}{4}\\
 \dfrac{\sqrt{105}\,\widehat z(\widehat x^2-\widehat y^2)}{2}\\
 \dfrac{\sqrt{70}\,\widehat x(\widehat x^2-3\widehat y^2)}{4}
 \end{pmatrix}.
$$

Under the Wigner representation in the same real basis, spherical harmonics satisfy rotational covariance and spatial inversion laws:

$$
 \mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}),\qquad
 \mathbf Y^l(-\widehat{\mathbf r})=(-1)^l\mathbf Y^l(\widehat{\mathbf r}).
$$

The primitive's `o3_irreps` and default `irreps_out` are `1x0e+1x1o+1x2e+...`, while `so3_irreps` provides the parity-free declaration of the same degrees.

Normalizations are referenced to unit directions. Let $\mathbf Y^l_{\rm component}$ denote the real basis above, $d\Omega$ the spherical measure ($\int_{S^2}d\Omega=4\pi$), and $P_l$ the Legendre polynomial satisfying $P_l(1)=1$; then

$$
 \mathbf Y^l_{\rm norm}=\frac{\mathbf Y^l_{\rm component}}{\sqrt{2l+1}},\qquad
 \mathbf Y^l_{\rm integral}=\frac{\mathbf Y^l_{\rm component}}{\sqrt{4\pi}}.
$$

Under the `component` convention, real spherical harmonics satisfy the following fundamental identities:

| Identity | Form and usage under `component` convention |
|---|---|
| Addition theorem | $\sum_{m=-l}^l Y_m^l(\widehat{\mathbf r})Y_m^l(\widehat{\mathbf s})=(2l+1)P_l(\widehat{\mathbf r}\cdot\widehat{\mathbf s})$; setting $\widehat{\mathbf r}=\widehat{\mathbf s}$ gives the per-degree squared norm $\|\mathbf Y^l\|^2=2l+1$. |
| Orthogonality | $\frac{1}{4\pi}\int_{S^2}Y_m^l(\widehat{\mathbf r})Y_{m'}^{l'}(\widehat{\mathbf r})\,d\Omega=\delta_{ll'}\delta_{mm'}$, determining the measure and normalization factors of the [spherical grid analysis matrix](grid.md#spherical). |
| Spherical & solid harmonics | $\Delta_{S^2}Y_m^l=-l(l+1)Y_m^l$; solid spherical harmonics $\mathcal Y_m^l(\mathbf r)=\|\mathbf r\|^l Y_m^l(\widehat{\mathbf r})$ are homogeneous polynomials of degree $l$ satisfying $\Delta_{\mathbb R^3}\mathcal Y_m^l=0$. |
| Inversion & rotation | $Y^l(-\widehat{\mathbf r})=(-1)^l Y^l(\widehat{\mathbf r})$ is used to verify O(3) parity, and $Y^l(R\widehat{\mathbf r})=D^l(R)Y^l(\widehat{\mathbf r})$ is used to verify SO(3) equivariance. |

## Evaluation Domains and Automatic Differentiation {#evaluation}

By default, `evaluation="polynomial"` evaluates using homogeneous Cartesian polynomials, with coefficient tables supporting $L=0,\ldots,8$. When `normalize_input=True`, `torch.nn.functional.normalize` is applied first while preserving all leading axes. When disabled, it yields solid spherical harmonics:

$$
 \mathcal Y^l(\mathbf r)=\|\mathbf r\|^l\mathbf Y^l(\widehat{\mathbf r}).
$$

A zero vector remains zero after default normalization; the polynomial output at degree 0 is the corresponding normalization constant, and positive degrees are zero. Near the origin, normalization follows the epsilon rule of `F.normalize`. The Cartesian polynomial path is suited for computations requiring pole gradients, position derivatives, or higher-order automatic differentiation.

`evaluation="legendre"` follows the [default angle convention](../nn/edge_frames.md#angle-origins), measuring the polar angle from physical $+Z$ and the azimuth from $+X$ toward $+Y$. It evaluates via the $z$ component, $\phi=\operatorname{atan2}(y,x)$, and associated Legendre recurrences, and the constructor accepts any non-negative $L$. The angle and square-root expressions on this path contain derivative singularities at the poles. When normalization is disabled, it uses $\operatorname{clip}(z,-1,1)$ as the cosine of the polar angle and the planar azimuth of the input, evaluating this angular formula on all inputs; this agrees with the directional spherical harmonic definition only on the unit sphere. The zero vector is also evaluated by this angular expression.

`phase="real"` uses the native real basis shown above. `condon_shortley` multiplies each component by $(-1)^{|m|}$. If $S_l$ denotes this diagonal sign matrix, the matching rotation representation is $S_lD^l(R)S_l^{-1}$. Subsequent rotations and tensor products must use representation matrices and coupling coefficients matching the chosen basis.

Inputs and outputs share the same floating-point dtype, and coefficient scaling buffers move with the module to the target device. Polynomial or Legendre operations execute in the input precision at runtime.

## Sparse Degrees, Copies, and Coordinate Specifications {#embedding}

When you need sparse degrees, replicated copies, or coordinate permutations (such as `cartesian_order=(2,0,1)` to align with the e3nn basis) beyond the full spherical harmonics, use the shared network module [SphericalHarmonicEmbedding](../nn/interactions.md#sh-embedding).

## API {#api}

::: equitorch.SphericalHarmonics
    options:
      heading_level: 3
