# Representation Rotation, Coordinate Mapping, and Local Alignment

Rotation computation involves three connected contracts: geometric inputs determine an active rotation, the representation calculator generates Wigner-D matrices of each degree, and the action module applies the matrices to features while optionally retaining local frequencies. Pure coordinate reordering can be reused independently; see [Edge Directions and Local Coordinate Frames](../nn/edge_frames.md) for the geometric conventions of edge frames.

## Active Rotations and Representation Basis {#convention}

Physical vectors use `xyz` order, while degree-1 real spherical harmonic coefficients use `y/z/x` order. For the same active rotation $R$, the representation matrices satisfy

$$
 \mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}),\qquad
 D^l(R_1R_2)=D^l(R_1)D^l(R_2).
$$

Quaternions use $(w,x,y,z)$ order, and Euler angles use the active ZYZ convention $R=Z(\alpha)Y(\beta)Z(\gamma)$. Canonical copies and independent channels of a feature share the representation matrices.

An improper $O(3)$ rotation matrix can be written as $G=(-I)(-G)$, where $-G\in SO(3)$. Parity-aware matrix entry points evaluate

$$
 \rho_{l,p}(G)=
 \begin{cases}D^l(G),&\det G>0,\\pD^l(-G),&\det G<0.\end{cases}
$$

For $SO(3)$ representations without parity declarations, the input domain is proper rotations. Matrix callers must provide valid orthogonal matrices, and exact group actions on quaternions require unit quaternions after the selected normalization policy.

## Constructing Representation Matrices {#matrices}

`RepresentationMatrix(irreps)` prepares `WignerD` and fixed angular-momentum tables at construction time. It provides the following entry points sharing the same output layout.

| Entry point | Geometric input |
|---|---|
| `forward(R)`, `from_matrix(R)` | Active Cartesian matrix `(...,3,3)` |
| `from_quaternion(q)` | Quaternion `(...,4)` |
| `from_eulers(alpha,beta,gamma)` | Three broadcastable angle tensors |
| `from_vector(v)` | Cartesian vector `(...,3)`, defining a frame via smooth edge quaternions |

The default output is the row-major concatenation of square matrices for each canonical `(l,p)` block. Letting $d_b=2l_b+1$ for each block, the trailing axis length is

$$
 Q=\sum_b d_b^2.
$$

Each `(l,p)` stores one matrix; multiplicity does not duplicate matrices. Different parities at the same degree occupy separate blocks. Leading axes and floating-point precision of inputs and outputs are preserved by the corresponding calculator, and the module is moved to the input device before execution.

At construction time, `mmax=M`, `inverse`, and `flat` can be specified to obtain the truncated matrix formats described below. `inverse=True` or `flat=True` requires an explicit `mmax`. `mmax` is a non-negative integer capped at the maximum angular degree; boolean and floating-point truncations are rejected.

The one-shot functions `representation_from_quaternion`, `representation_from_eulers`, `representation_from_matrix`, and `representation_from_vector` construct a calculator per call. The latter three accept optional truncation parameters; when `mmax=None`, they directly return packed square matrices, in which case `inverse` and `flat` do not participate in format selection. For repeated evaluations, construct `RepresentationMatrix` to reuse the fixed tables.

```python
import torch
from equitorch import Irreps, RepresentationAction, RepresentationMatrix

irreps = Irreps("2x0e+3x1o")
matrices = RepresentationMatrix(irreps)
action = RepresentationAction(irreps)
x = torch.randn(4, 11)
identity = matrices(torch.eye(3))  # (10,); 2 scalar copies and 3 vector copies share the matrices
assert action(x, identity).shape == x.shape
```

## Wigner Polynomials and Numerical Policies {#wigner}

`WignerD(L,irreps=...)` generates the same packed square matrices from quaternions. When no representation is given, it outputs $l=0,\ldots,L$; when an explicit representation is given, it outputs per canonical block with maximum degree not exceeding $L$. An explicit empty representation outputs a trailing axis of length zero, while `WignerD(0)` outputs the degree-0 identity block.

Degree 0 is the identity matrix, degree 1 directly computes the rotation matrix in the `y/z/x` basis, and degree 2 and above use Cayley–Klein polynomials with a fixed complex-to-real basis change. By default, `polynomial_evaluation="cartesian"` uses Cartesian monomials, preserving transverse derivatives at the poles. `"polar"` uses polar coordinates and Horner expressions, and pole derivatives follow that execution branch.

| `normalization` | Quaternion handling |
|---|---|
| `unit` | Computes $\frac{q}{\max(\lVert q\rVert,10^{-10})}$ in FP64 |
| `epsilon` | Uses a smooth norm with epsilon in the input or declared compute precision |
| `none` | Uses the values provided by the caller |

`unit` normalizes nonzero inputs whenever $\lVert q\rVert\ge10^{-10}$. Below this threshold, the processed result may still be non-unit, in which case—just like non-unit inputs under `epsilon` and `none`—the declared polynomial continuation is evaluated. Orthogonality, group composition, and transpose-as-inverse properties require the evaluated quaternions to be unit quaternions.

`compute_dtype` controls the calculation policy for inputs, norms, and the degree-1 block, while `complex_dtype` controls real and imaginary conversions prior to the real-basis transform. When `compute_dtype=None`, outputs use the input floating-point precision; when a compute precision is explicitly specified, outputs also adopt that precision.

`polynomial_blocks` can supply fixed real polynomial tables per angular degree, each entry consisting of exponents `(K,4)` and coefficients `((2*l+1)**2,K)`. Explicit tables are evaluated with their registered numerical values. Degrees lacking a fixed table use the analytic construction, with `analytic_lmin` specifying the starting degree of the analytic part. `norm_powers` can append non-negative integer powers of the squared quaternion norm for each degree; degrees 0 and 1 must be zero, and all default to zero.

Default analytic constants are reconstructed from their mathematical values across device and precision transfers, whereas source fixed polynomial tables preserve actual checkpoint states. Construction configuration, physical basis, and fixed coefficients jointly define the conversion contract.

## Shared Block Matrices and Truncated Rescaling {#blocks}

`RotationBlockPlan(irreps,M)` slices the packed square matrices so that each block retains rows with $|m|\le\min(l,M)$. Let $r_b=2\min(l_b,M)+1$; the matrix dimensions are

$$
 F=\sum_bd_b,\qquad S=\sum_br_b,\qquad T=\sum_br_bd_b.
$$

These dimensions count each canonical representation block once, independent of base multiplicity and independent channels.

| `matrix(packed,inverse=...,flat=...)` | Trailing shape |
|---|---|
| Forward dense | `(S,F)` |
| Inverse dense | `(F,S)` |
| Forward or inverse packed rectangular | `(T,)`, row-major concatenation per block in the corresponding orientation |

`forward(packed)` returns the dense forward and inverse matrix pair. The forward matrix is $P_MD$, and the inverse matrix is $D^{\mathsf T}P_M^{\mathsf T}S_M$. By default, `inverse_rescale=True` applies

$$
 s_l=\sqrt{\frac{2l+1}{2M+1}},
$$

to blocks with $l>M$, and one to the remaining blocks. When disabled, $S_M=I$. Full recovery, truncated projection, and rescaled recovery correspond to distinct operators, so composite operations should declare scaling explicitly.

Index and inverse-rescaling buffers are non-persistent state; upon transfer, inverse rescaling is reconstructed from construction-time values. The truncated mode of `RepresentationMatrix` uses the default rescaling; construct this plan directly or use `EdgeFrame` when independent scaling control is needed.

## Applying Packed Matrices to Features {#action}

`RepresentationAction` computes, according to the declared representation,

$$
 y^{(l,p)}_{amc}=\sum_nD^l_{mn}x^{(l,p)}_{anc}.
$$

Plain storage is `(...,D)` and explicit channeled storage is `(...,D,C)`, where $D=\sum_b\mu_bd_b$. Input matrices have shape `(...,Q)`, and matrix leading axes can broadcast to existing feature leading axes—for example, a single global matrix can act on all samples. Broadcast results must preserve the leading shape of the features.

`forward` can accept `rep`, or first construct matrices from three Euler angles. Both features without leading axes and empty representations have well-defined shapes; empty representations preserve gradient connectivity to inputs and matrices via zero-dimensional matrix multiplication. This interface consumes packed square matrices; see [O(2) Group Action and O(3)↔O(2) Alignment](o2_alignment.md) for O(3)↔O(2) alignment and 2D O(2) group actions.

## Cartesian Coordinate Ordering {#remapping}

`ToEuc` converts the `y/z/x` coefficients of each degree-1 block into `xyz` order, `FromEuc` is the inverse permutation, and other degrees pass through unchanged. Both plain and explicit channeled inputs preserve their original shapes, canonical copies, and independent channels. These two modules only change coordinate order; any degree-1 spherical harmonic normalization factor is declared by the caller.

## Edge Quaternions {#geometry}

`build_edge_quaternion` maps `(...,3)` edge vectors to smooth two-chart quaternions `(...,4)`. An `edge_len (...,1)` with the same leading axes can be provided, and $\sqrt{\mathrm{edge\_len}^2+\epsilon^2}$ is used internally. Both vector and quaternion norms are affected by the smoothing policy; see [EdgeFrame](../nn/edge_frames.md) for alignment accuracy and derivative conventions.

## API {#api}

::: equitorch.RepresentationMatrix
::: equitorch.RotationBlockPlan
::: equitorch.RepresentationAction
::: equitorch.core.wigner_d.WignerD
::: equitorch.core.rotation.representation_from_quaternion
::: equitorch.core.rotation.representation_from_eulers
::: equitorch.core.rotation.representation_from_matrix
::: equitorch.core.rotation.representation_from_vector
::: equitorch.core.rotation.build_edge_quaternion
::: equitorch.ToEuc
::: equitorch.FromEuc
