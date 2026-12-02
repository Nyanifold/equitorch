# Direct Product Decomposition and Symmetric Many-Body Contraction

Multiple irreps can first be combined into direct-product coordinates and then transformed into an irreducible representation basis, or symmetric powers of the same input can be contracted directly with trainable path weights. The former provides fixed basis changes and orbital-matrix expansions, while the latter provides channel-wise many-body nonlinearities. When choosing, first clarify the product axes already present in the input, the actual output coordinates, and the parameter degrees of freedom to retain.

## Fixed Basis Change for Full Direct Products {#product}

`IrrepsProduct(*factors)` accepts one or more `Irrep` or `Irreps` objects, or a list/tuple of them. Each `Irreps` factor represents its own direct sum, and a direct product is taken across factors. All factors must belong to either SO(3) or O(3); O(3) outputs multiply the parities of the factors.

Let the dimension of the $i$-th factor be $D_i$, so the product dimension is $D_\times=\prod_iD_i$. Each factor uses canonical `(m,copy)` coordinates, flattened in nested order according to the given factor sequence, with the last factor's index varying fastest. The module consumes an already formed product tensor.

The full CG transformation $C$ maps the orthonormal product basis to the full coupled orthonormal basis, so $C^{\mathsf T}C=CC^{\mathsf T}=I$. An optional permutation-symmetric subspace is selected by an orthogonal projector $P$ satisfying $P^{\mathsf T}=P$ and $P^2=P$. The full space takes $P=I$.

The module combines these two fixed actions into a matrix $M$, with the two directions given by

$$
 M=CP,\qquad y=Mx,\qquad x'=M^{\mathsf T}y.
$$

`IrrepsProduct` implements the forward direction, and `IrrepsFactorize` implements the transpose direction. By the orthogonality condition above, the two are inverses of each other for the full direct product. When a projector is specified, the product-domain round-trip is $M^{\mathsf T}M=P$, and the coupled-domain round-trip is $MM^{\mathsf T}=CPC^{\mathsf T}$. These two round-trips preserve the components of the selected subspace in product coordinates and coupled coordinates, respectively.

| `channeled` | `IrrepsProduct` Input and Output | `IrrepsFactorize` Input and Output |
|---|---|---|
| `False` | `(...,D_product)` → `(...,D_irreps)` | Opposite direction |
| `True` | `(...,D_product,C)` → `(...,D_irreps,C)` | Opposite direction |

The component axis is fixed by the boolean declaration, and the input component length must match exactly. The explicit channel width may vary across calls, with all channels sharing the same matrix. Leading axes are preserved intact.

```python
import torch
from equitorch import Irrep, Irreps
from equitorch.core.irreps_product import IrrepsProduct, IrrepsFactorize

# Example 1: rank-2 vector matrix T in R^{3x3} (1o x 1o -> 0e + 1e + 2e)
vec = Irrep(1, -1)
prod_mat = IrrepsProduct(vec, vec, dtype=torch.float64)
fact_mat = IrrepsFactorize(vec, vec, dtype=torch.float64)
T = torch.randn(2, 3, 3, dtype=torch.float64)
y = prod_mat(T.reshape(2, 9))  # (2, 9): 0e (trace) + 1e (antisymmetric) + 2e (traceless symmetric)
T_rec = fact_mat(y).reshape(2, 3, 3)
assert torch.allclose(T_rec, T)

# Example 2: mixed-axis matrix (0e+1o) x (1o) -> 0e + 1e + 1o + 2e (total dimension 12)
A, B = Irreps("0e+1o"), Irreps("1o")
prod_mix = IrrepsProduct(A, B, dtype=torch.float64)
fact_mix = IrrepsFactorize(A, B, dtype=torch.float64)
M = torch.randn(2, A.dim, B.dim, dtype=torch.float64)
M_rec = fact_mix(prod_mix(M.reshape(2, -1))).reshape(2, A.dim, B.dim)
assert torch.allclose(M_rec, M)
```

### Permutation-Symmetric Subspaces

Specifying `symmetry` requires every factor to be the same single irrep with multiplicity 1. Suppose there are $k$ factors and $U_\pi$ denotes permutation of their direct-product axes.

Group-theoretically, a non-increasing positive integer partition $\lambda = [\lambda_1, \lambda_2, \dots, \lambda_r]$ summing to $k$ (satisfying $\lambda_1 \ge \lambda_2 \ge \cdots \ge \lambda_r \ge 1,\; \sum_{i=1}^r \lambda_i = k$) corresponds to a **Young diagram**, i.e., an irreducible representation of the symmetric group $S_k$ on $k$ elements (of dimension $d_\lambda = \chi^\lambda(e)$ and character $\chi^\lambda$). Passing that partition retains the component of $V^{\otimes k}$ belonging to that $S_k$ irreducible isotypic subspace, whose orthogonal projection operator is:

$$
 P_\lambda = \frac{d_\lambda}{k!}\sum_{\pi\in S_k}\chi^\lambda(\pi)\,U_\pi, \qquad \sum_{\lambda\vdash k} P_\lambda = I,\quad P_\lambda P_\mu = \delta_{\lambda\mu}P_\lambda.
$$

Common partitions correspond to:
- **`[k]` (single-row Young diagram, i.e., `"sym"`)**: fully symmetric subspace ($d_\lambda=1,\; \chi(\pi)=1$), $P_{\rm sym}=\frac{1}{k!}\sum_{\pi\in S_k}U_\pi$;
- **`[1, 1, ..., 1]` (single-column Young diagram, i.e., `"alt"`)**: fully antisymmetric subspace ($d_\lambda=1,\; \chi(\pi)=\operatorname{sgn}(\pi)$), $P_{\rm alt}=\frac{1}{k!}\sum_{\pi\in S_k}\operatorname{sgn}(\pi)U_\pi$;
- **`[2, 1]` (hook-shaped mixed-symmetry Young diagram for $k=3$)**: corresponds to the 2D standard irreducible representation of $S_3$ ($d_{[2,1]}=2$, transposition character $0$, 3-cycle character $-1$), projecting onto the full mixed-symmetry isotypic component of three factors:

$$
 P_{[2,1]}=\frac{1}{3}\bigl(2I-U_{(123)}-U_{(132)}\bigr),\qquad k=3.
$$

The current implementation directly supports `"sym"`, `"alt"`, and `[2, 1]` (other general partitions must be supplied directly or constructed externally). During construction, $P=QQ^{\mathsf T}$ is represented via an orthonormal basis $Q$ of the subspace and combined into $M$.

`irreps_out` describes the full coupled coordinates actually returned, with dimension equal to $D_\times$. After projection, some coordinates in this space are subject to linear constraints. `active_irreps` gives the abstract decomposition of the projected subspace and `symmetry_dim` gives its dimension; both describe the reachable subspace. Output slicing must still follow the full `irreps_out`. `IrrepsFactorize` likewise takes the full coupled coordinates.

### Matrix Construction and Execution

At construction time, the CG transformation is generated from the actual path definitions of `e3nn`'s `FullTensorProduct`, with factor column permutations and output canonical block ordering folded into the matrix simultaneously. `factor_order_plans`, `product_input_order`, and `output_order_plan` expose these fixed coordinate relationships.

An explicit `dtype` determines the evaluation precision of the CG data, after which factor transformations and projections are combined in FP64 and finally stored in the specified precision. When omitted, `FullTensorProduct` is evaluated first in the default precision and then combined in FP64. Subsequent `.to(dtype=...)` converts the stored values.

The only persistent transformation buffer is `to_irreps` of shape `(D_irreps,D_product)`, and `from_irreps` returns its transposed view. Forward performs a single matrix multiplication. Construction depends on `e3nn`, while runtime uses the stored matrix. Specific compositions for orbital bases, Cartesian components, and spin-operator bases are documented in [Tensor Readouts](../nn/tensor_readout.md).

## Symmetric Powers of the Same Input {#contraction}

`SymmetricContraction` consumes features directly and computes

$$
 y_{kmc}=\sum_{\nu\in\mathcal C_k}\sum_\alpha w_{k\nu\alpha c}
 \sum_{a_1\cdots a_\nu}U^{km,\nu\alpha}_{a_1\cdots a_\nu}
 \prod_{q=1}^{\nu}x_{a_qc}.
$$

$k$ indexes the output irrep and its canonical copy, $\nu$ is the polynomial degree, and $\alpha$ enumerates basis paths. Each product factor uses the input from the same sample and same channel; canonical copies and irrep components are absorbed into $a_q$, while channels remain independent.

Input is always `(...,D_in,C)` and output is `(...,D_out,C)`, including $C=1$ when constructed with plain `Irreps`. Both ends may declare different canonical multiplicities per degree, and explicit output channels must match input channels. Input and output irreps must be non-empty and belong both to SO(3) or both to O(3).

`correlation=n` selects degrees $1,\ldots,n$ for each output label, allowing $n=1,\ldots,8$. `correlation=0` selects only the constant degree, which can only produce trivial scalars. A dict may declare the maximum degree separately per output irrep label and must cover all output labels. Expansions with positive maximum degree include all positive degrees up to that maximum.

## Basis, Paths, and Output Reachability {#basis}

`ContractionPlan` fixes the mathematical basis, input/output ordering, and parameter segments, providing three basis modes.

| `basis_mode` | Parameter Paths |
|---|---|
| `per_irrep` | Constructs a reduced symmetric basis separately per output irrep; unreachable outputs retain a zero column |
| `joint` | Jointly selects a reduced symmetric basis across all output labels; positive degrees omit unreachable path columns |
| `recursive` | Left-associative CG paths, retaining redundant coordinates and polynomial-canceling paths in the raw nonzero basis |

All three basis modes retain one all-zero placeholder column for degree-0 non-trivial outputs, and `joint` also stores logical weight coordinates for that segment.

The degree-4 basis of `recursive` applies a filter of $l<12$ and parity $(-1)^l$ after every coupling step, covering both intermediate irreps and the final output. Degree-4 O(3) output segments must also satisfy this condition. Labels without parity cannot pass this filter, so SO(3) degree-4 segments are all zero, while degrees 1–3 under `correlation=4` are still generated according to their respective rules. When degree-4 SO(3) symmetric powers are needed, choose a reduced basis mode.

`basis_order` is a permutation of all canonical input `(l,p)` block labels that determines the order of basis construction. `basis_input_order` returns the actual ordering; feature tensors still use canonical storage, and execution indices are generated at construction time. Multiplicities at each degree participate in the basis input as independent canonical copies.

Each `ContractionSegment` corresponds to one degree, output label, and output copy, recording path count, logical weight slice, normalization, and activity flags. Segments are ordered by degree, canonical output block, and copy; within a weight segment the layout is `(path,C)`. `segment.active` indicates that the raw basis contains nonzero coefficients, while `polynomial_active` indicates that it remains nonzero after symmetrizing over identical commuting inputs. Recursive antisymmetric paths can satisfy the former while canceling identically as a polynomial.

The execution basis scales the raw basis by the segment normalization factor

$$
 s=\left(\frac{\|U\|_F^2}{2l_{out}+1}\right)^{-\frac{1}{2}}
$$

taking factor 1 for a zero basis. `plan.basis(segment,normalized=True)` returns a normalized CPU FP64 copy (returning the raw basis copy by default), and mutating the returned tensor leaves cached data unaffected.

`irreps_out` corresponds to the full output storage, while `active_irreps` retains labels and output copies that have at least one polynomially active segment. Unreachable output blocks remain zero. `symmetrize_coupling_basis` performs input-axis symmetrization on an explicit basis, computing the full permutation average via progressive insertion averaging.

## Logical Weights and Conditional Tables {#weights}

`weight_numel` is the logical coordinate length across all segments. Internal-weight mode stores coordinates of raw nonzero bases as trainable `weights` initialized to $U(-0.5,0.5)$, and placeholder coordinates of zero bases as a zero-valued fixed `Parameter` `frozen_weights`. The actual number of trainable parameters may be smaller than the logical length.

`forward(x,weight=...)` can supply full logical external weights overriding internal weights. `internal_weights=False` requires passing weights at call time with shape `(...,weight_numel)`, whose leading axes may broadcast against the input's existing axes. Weight broadcasting must preserve the input sample and feature-group shapes. When the entire output is unreachable, a zero operator maintaining zero-derivative connections to both input and weights is returned.

`ContractionWeights`, which generates many-body weight tables via element table lookup or soft coefficient mixing, and `SymmetricPolynomial`, which encapsulates layout and contraction strategies, belong to shared network compositions; see [Conditional Symmetric Polynomials and Table Weights](../nn/interactions.md#symmetric-polynomial). Basis conversion from source networks is covered in [Many-Body Parameter Mapping](../conversion/contractions.md).

## API {#api}

::: equitorch.core.irreps_product.IrrepsProduct
::: equitorch.core.irreps_product.IrrepsFactorize
::: equitorch.irreps.contraction.ContractionSegment
::: equitorch.irreps.contraction.ContractionPlan
::: equitorch.irreps.contraction.symmetrize_coupling_basis
::: equitorch.core.symmetric_contraction.SymmetricContraction
