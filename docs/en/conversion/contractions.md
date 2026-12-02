# Coupling Bases and Weight Coordinate Conversion for Symmetric Polynomials

Input component ordering, coupling bases, and trainable paths of many-body contractions jointly define the parameter space. Conversion first places actual source coefficients into target input coordinates, then solves for the weight basis transform, and finally registers state mappings by degree and output copy. Exchange symmetry over identical inputs determines which coefficients are observable, while raw parameter coordinates are simultaneously preserved by the source parameterization.

## Symmetric Inputs and Coefficient Matrices {#coefficients}

`CouplingBasisTransform` accepts real coefficient tensors of shape `(D,...,D,d_out,P)`, where the first $\nu$ axes of equal length are factors of the same input, followed by output components and paths. `degree=nu` ranges over `0..8`, input and output component axes have positive length, and path count `P` may be zero.

For the same exchangeable input, we first take the permutation average over the input axes:

$$
 U_{sym}=\frac1{\nu!}\sum_{\pi\in S_\nu}\operatorname{Permute}_{\pi}(U),
$$

and then flatten the coefficient axes to obtain source and target matrices $B_s,B_t\in\mathbb R^{K\times P}$. Construction solves on CPU in FP64 from coefficient snapshots, while at call time parameter tensors retain their own `dtype`/`device`.

## Observable Components and Parameter Nullspace {#nullspace}

Target weights $w_t=A w_s$ satisfy $B_tA=B_s$. The plan requires equal path counts, equal numerical polynomial ranks, compatible coefficient spaces, and checks invertibility of the full matrix $A$.

Denoting the orthonormal bases of the SVD right nullspaces of each matrix by $V_{s,0}$ and $V_{t,0}$, the actual mapping is

$$
 A=B_t^+B_s+V_{t,0}V_{s,0}^{\mathsf T}.
$$

The first term determines the observable polynomial, and the second maps source unobservable coordinates to the target nullspace. The number of parameters remains $P$, while the numerical polynomial rank may be smaller than $P$. These nullspace coordinates belong to the raw weight parameterization, and their state and derivatives are handled by the same $A$.

The pseudoinverse and both right numerical nullspaces above are truncated using the same threshold, with directions whose singular values do not exceed this threshold assigned to the numerical nullspace. Both ranks use a common singular-value threshold:

$$
 \tau=\max(atol,rtol\max(\sigma_{max}(B_s),\sigma_{max}(B_t))).
$$

Coefficient residuals must satisfy $\|B_tA-B_s\|_F\le atol+rtol\|B_s\|_F$, and the mapping matrix must additionally satisfy $\sigma_{min}(A)>\max(atol,rtol\,\sigma_{max}(A))$. `rank`, `residual_l2`, and `condition_number` record the polynomial rank, actual residual, and condition number of $A$, respectively. When `P=0`, an empty mapping is used with `rank=0`, `residual_l2=0`, and `condition_number=1`.

## Weight Shapes and Differentiable Evaluation {#weights}

Call shapes are `(...,P,C)`, where the last two axes explicitly give paths and independent channels. The mapping is

$$
 w_{t,qc}=\sum_pA_{qp}w_{s,pc}.
$$

$A$ is solved at construction time from detached basis coefficients, cast to the weight `dtype`/`device` at runtime, and evaluated via `einsum`. Leading sample, element, or feature-group axes are preserved, and parameter gradients flow back through the transpose of this true matrix.

```python
import torch
from equitorch.convert.modules.contraction import CouplingBasisTransform
from equitorch.convert.base.verification import compare_tensor

basis = torch.zeros(2,2,1,3,dtype=torch.float64)
basis[0,0,0,0] = 1
basis[1,1,0,1] = 1
basis[0,1,0,2] = basis[1,0,0,2] = .5
mix = torch.tensor([[1.,.4,.2],[.3,1.2,.1],[.2,.5,1.]],dtype=torch.float64)
source_basis = torch.einsum("...p,pq->...q", basis, mix)
plan = CouplingBasisTransform(source_basis, basis, degree=2)
weights = torch.randn(3,2,dtype=torch.float64,requires_grad=True)
x = torch.randn(4,2,2,dtype=torch.float64)
source = torch.einsum("ijmp,pc,nic,njc->nmc", source_basis, weights, x, x)
target = torch.einsum("ijmp,pc,nic,njc->nmc", basis, plan(weights), x, x)
metric = compare_tensor(source, target, representation_axes=(-2,), atol=1e-12, rtol=1e-12)
```

If the third column equals the first, the polynomial rank of the basis is two, while the full parameter mapping remains three-dimensional.

```python
redundant = basis.clone()
redundant[...,2] = redundant[...,0]
source_redundant = torch.einsum("...p,pq->...q", redundant, mix)
redundant_plan = CouplingBasisTransform(source_redundant, redundant, degree=2)
assert redundant_plan.rank == 2
assert torch.linalg.matrix_rank(redundant_plan.matrix) == 3
```

## Actual U Tensors and Input Order in MACE {#mace}

`MaceContractionConversionPlan` reads source `U_tensors` according to the degree of each target `ContractionSegment`. Source input coordinates are expanded from the raw block order of `coupling_irreps` into `(l,p,copy,m)`, the target generates the same coordinate labels from `plan.basis_inputs`, and each input coefficient axis is permuted accordingly.

Source scalar outputs are augmented with a component axis, and higher-order outputs move their leading `m` axis before the path axis. The resulting source basis and the target's actual `normalized=True` segment basis are passed to `CouplingBasisTransform`. When source `U` is in FP64, `atol=1e-11` and `rtol=1e-10` are used; other precisions use `1e-6` and `1e-5`.

This plan handles one degree/output-copy segment while preserving element weights and leading axes at call time. The full MACE converter connects this segment mapping to actual parameter names, species tables, and head paths. Model wiring is documented in [MACE](../networks/mace.md).

## Segmentwise Mapping of cuEq Joint Bases {#joint}

`JointContractionConversionPlan` reads `etp.polynomial` and `weight` from a single-element source `SymmetricContraction`. The source has `projection=None`, and the target uses `basis_mode=joint` while holding internal active weights.

Source inputs/outputs use `ir_mul`, with each raw term having actual multiplicity `C` and repeated terms corresponding to multiple canonical copies. The roles of weight, repeated inputs, and output for each operation must be `(0,1,...,1,2)`, with channel mode `u` and per-segment size `(C,)`; when `C=1`, empty modes with all unit channels eliminated are also accepted.

The actual descriptor groups coefficient columns by degree, output label, and output copy. Each segment permutes input coordinates and computes a dense basis transform, with every source parameter column assigned exactly once. Source `(1,P,C)` weights are gathered segmentwise, transformed, and flattened at call time to write into the active coordinates of `target.contraction.weights`.

## Raw Parameters with Fixed Projections {#projected}

`ProjectedContractionConversionPlan` handles single-element sources with fixed real `projection`, while the target uses external-weight `recursive` parameterization. Suppose source raw weights have $P$ rows, the projection matrix is `(P,Q)`, and the actual joint basis has $Q$ columns. The coefficients corresponding to each source raw parameter are jointly determined by the joint basis and the projection:

$$
 B^{raw}_{s,p}=\sum_qB^{joint}_{s,q}\,\Pi_{pq}.
$$

Each non-zero projection row belongs to one degree/output group, and zero projection rows fill the remaining parameter nullspace coordinates in the same group. After solving an invertible mapping per segment, all $P$ rows form a one-to-one correspondence. Generally linearly dependent source coefficients are likewise handled through the nullspace term of `CouplingBasisTransform`.

An FP64 snapshot of the projection is saved during construction. `apply(weights,projection)` verifies the projection shape, `requires_grad=False`, and equality of the current value with that snapshot before mapping the weights. Changes in projection values correspond to a new mathematical basis and require reconstructing the plan.

Outer `weights` of the target `SymmetricPolynomial` allocate active recursive coordinates according to whether the raw coupling basis is non-zero. Inactive logical segments where the raw coupling basis is zero are padded with structural zeros by the weight-providing procedure, while parameter nullspaces arising from symmetrizing identical inputs remain preserved. Parameter states, sharing, and frozen roles are verified against the actual source in the session. Degrees and parity domains are declared with the target plan; see [Symmetric Contractions](../primitives/irreps_product.md).

## Registering into a Unified State Session {#session}

`map_symmetric_polynomial` reads the wrapped `sym_contraction` on the source. The `joint` branch maps `source.sym_contraction.weight` to `target.contraction.weights`, while the projected branch uses source `weight` together with `projection` as explicit inputs to `map` to generate `target.weights`.

`convert_symmetric_polynomial` orchestrates `ConversionSession`, planning, fixed-state classification, and final commitment, returning a report covering both trainable and frozen parameters. Source fixed projections and actual descriptor definitions participate in the same parameter mapping, and numerical verification checks gradients, mixed derivatives, and HVPs according to [Parameter and Mixed Derivatives in Source Coordinates](verification.md#parameter-derivatives).

Below we verify both matching parameterizations using single-element cuEq primitives. An outer `nn.Module` provides the registration root, and source values are evaluated by the actual `sym_contraction`.

```python
import torch
from torch import nn
import cuequivariance as cue
import cuequivariance_torch as cuet
from equitorch import ChanneledIrreps, Irreps
from equitorch.nn import SymmetricPolynomial
from equitorch.convert.modules.contraction import convert_symmetric_polynomial
from equitorch.convert.base.verification import verify_module_conversion

spec = cue.Irreps("O3", "2x0e+2x1o")
x = torch.randn(3,8,dtype=torch.float64)*.2
indices = torch.zeros(3,dtype=torch.long)
for projected, mode in ((False,"joint"),(True,"recursive")):
    source = nn.Module()
    source.sym_contraction = cuet.SymmetricContraction(
        spec, spec, 2, 1, layout=cue.ir_mul, dtype=torch.float64,
        math_dtype=torch.float64, original_mace=projected, method="naive",
    )
    target = SymmetricPolynomial(
        ChanneledIrreps(Irreps("1x0e+1x1o"),2), degree=2,
        basis_mode=mode, storage="flat",
    ).double()
    conversion = convert_symmetric_polynomial(source, target)
    verified = verify_module_conversion(
        source, target, x, conversion=conversion,
        reference_forward=lambda module,value: {
            "features": module.sym_contraction(value,indices).unflatten(-1,(4,2))
        },
        target_forward=lambda module,value: {"features": module(value).unflatten(-1,(4,2))},
        outputs={"features": (-2,)}, loss_key="features", energy_is_scalar=False,
        parameter_hvp_projections=3,
    )
    assert conversion.complete and verified.fully_verified
```

## API {#api}

::: equitorch.convert.modules.contraction.CouplingBasisTransform
::: equitorch.convert.modules.contraction.MaceContractionConversionPlan
::: equitorch.convert.modules.contraction.JointContractionConversionPlan
::: equitorch.convert.modules.contraction.ProjectedContractionConversionPlan
::: equitorch.convert.modules.contraction.map_symmetric_polynomial
::: equitorch.convert.modules.contraction.convert_symmetric_polynomial
