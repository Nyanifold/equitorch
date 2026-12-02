# Cartesian Tensor and Orbital Matrix Readouts

Tensor tasks can first predict irreducible coefficients and then recover observable coordinates through fixed basis transformations. Symmetric rank-2 Cartesian tensors require scalars and quadrupoles, orbital matrices require the direct product of two-endpoint orbital irreps, and spin operators further require an independent integer-degree operator space. Shared readouts connect these basis transformations with learned projections, element masks, and Hermitian constraints.

## Representation of Symmetric Rank-2 Tensors {#symmetric}

`SymmetricTensorReadout` consumes a complete degree-zero, -one, and -two coefficient slot of shape `(...,9)`. It actually uses the degree-zero scalar $s$ and degree-two coefficients $q_m$, structurally masking out the three degree-one input slots. The output is

$$
 T_{ij}=\frac{s}{\sqrt3}\delta_{ij}+\sum_{m=-2}^2C^{(2m)}_{ij}q_m.
$$

$C^{(2m)}$ is the fixed mapping from the real irreducible basis to symmetric traceless Cartesian matrices, defined by the symmetric direct product of two vectors in `IrrepsFactorize`. Hence $s=\operatorname{tr}(T)/\sqrt3$, the degree-two part is traceless, and the output is flattened in row-major order `(xx,xy,xz,yx,yy,yz,zx,zy,zz)` to `(...,9)`.

Under the matching coefficient basis, this mapping satisfies

$$
 T'=RTR^{\mathsf T}.
$$

It applies to SO(3) and can also express O(3) using the corresponding even-parity tensor space `0e+1e+2e`. The masked degree-one slots contribute nothing to the output. Leading sample axes of the input are preserved intact, and the fixed recovery layer directly consumes and returns tensors.

## Coefficient Basis, Precision, and Execution {#basis}

`coefficient_basis="native"` uses the equitorch real spherical harmonics basis. `"cyclic"` uses the coefficient basis corresponding to cyclic coordinate rotation; let

$$
 B=\begin{pmatrix}0&0&1\\1&0&0\\0&1&0\end{pmatrix},\qquad
 \mathcal B=\operatorname{diag}(D^0(B),D^1(B),D^2(B)).
$$

The two input coefficient conventions are related by $c_{cyclic}=\mathcal Bc_{native}$. The readout recovers the same physical xyz tensor according to this basis declaration. The cyclic configuration is used for source output heads that adopt this coordinate convention.

| `execution` | Actual Operation and Dtype |
|---|---|
| `matrix` | Combines fixed transformations at construction; forward runs `coefficients @ matrix`, requiring input dtype and device to match matrix |
| `factorized` | Casts input to `compute_dtype`, masks degree-one slots, optionally changes coefficient basis, then invokes Factorize and Cartesian index selection |

`factorized` is used by default. The `matrix` route constructs the basis transformation in true FP64 and then casts once to the specified `dtype`. The `factorized` route constructs Factorize at the specified precision, and subsequent module precision moves convert stored transformations. `compute_dtype` returns the current precision of the fixed recovery matrices.

`parts(scalar,quadrupole)` accepts `(...,1)` and `(...,5)`, whose leading axes must match exactly. The method inserts zero degree-one slots, casts to `compute_dtype`, and applies the selected recovery route.

```python
import torch
from equitorch.nn import SymmetricTensorReadout

readout = SymmetricTensorReadout(
    coefficient_basis="native", execution="matrix", dtype=torch.float64,
)
coefficients = torch.randn(4, 9, dtype=torch.float64)
tensor = readout(coefficients).reshape(4, 3, 3)
assert tensor.shape == (4, 3, 3)
```

UMA's stress head uses native/factorized recovery and separately declares graph-level FP64 reduction, while Equiformer V3's stress head uses matrix. eSEN's optional factorized rank-2 head uses cyclic/factorized. Equivariance of the reconstruction layer is guaranteed by the fixed basis, while upstream networks generating scalars and quadrupoles must still satisfy the corresponding irrep actions.

Converters map according to the source instance's actual CG tables, coefficient basis, activations, epsilon, and dropout configuration, preserving the construction rounding of source constants as model state. The fixed recovery mapping and upstream learned parameters each have their own coordinate contracts; see [Conversion and Verification](../conversion/index.md).

## Unified Orbital Operator Expansion Base {#expansion}

`OrbitalExpansion` is the pure algebraic single-block base for orbital matrix readouts. It does not route through `Rank2TensorReadout` (spinless blocks are Rank-2 $\mathcal O_L \otimes \mathcal O_R$, whereas spinful blocks are Rank-3 $\mathcal O_L \otimes \mathcal O_R \otimes \mathcal S$), and it stays decoupled from element tables, graph cutoffs, `pair_reverse` symmetrization, or full-matrix assembly. Under one interface it orthogonally combines four axes:

- **Consistent $SO(3)$ and $O(3)$ group support**: `irreps_in`, `orbitals_left`, `orbitals_right`, and (when `spinful=True`) the spin operator axis must all belong to the same group (`SO(3)` or `O(3)`). Under `O(3)`, scalar bias applies strictly to true scalars `0e` and never to pseudoscalars `0o`.
- **Static and dynamic weights (`internal_weights`)**: `internal_weights=True` holds static `PerIrrepLinear` parameters and optional static `bias`; `internal_weights=False` consumes external `weights` and optional external `bias_weights` (retaining reserved auxiliary `weights` coordinates in the spinless single-branch mode for QHNet protocol compatibility).
- **Spinless and spinful (`spinful`)**: `spinful=False` outputs real `(..., D_left, D_right)` blocks; `spinful=True` couples the spin operator axis (`1x0+1x1` under `SO(3)`, `1x0e+1x1e` under `O(3)`) across dual real/imaginary branches and contracts via the Pauli basis to complex `(..., 2*D_left, 2*D_right)` blocks.
- **Irreps-level masking**: Because `IrrepsFactorize` is strictly block-diagonal across orbital shell pairs, every coupled output coordinate $k$ belongs uniquely to one left/right shell pair $(s_L(k), s_R(k))$. `irrep_mask(mask_left, mask_right)` constructs the boolean coupled-space mask $M^{\mathrm{irrep}}_k = M_L(s_L(k)) \wedge M_R(s_R(k))$ and zeroes invalid paths before matrix expansion:

$$
 z^{L,\alpha}_M=\left(\sum_c W^L_{\alpha c} x^{L,c}_M + \mathbf{1}_{L=0,\,p\ne -1} b_\alpha\right) M^{\mathrm{irrep}}_{L,\alpha},
 \qquad H_{\mu\nu}=\sum_{L,M,\alpha} C^{LM\alpha}_{\mu\nu}\, z^{L,\alpha}_M.
$$

This masking preserves exact $SO(3)/O(3)$ equivariance, is mathematically identical to post-expansion matrix masking, and supports staying directly in coupled irreps space via `factorize=False` (omitting the `IrrepsFactorize` matrix while still applying irreps-level masking in `forward`), `project(...)`, or `forward(..., return_irreps=True)`. `expand(...)` runs `IrrepsFactorize` and shell-major `(copy, m)` reordering; when `orbitals_left == orbitals_right`, `transpose_irreps(...)` applies the exact signed-permutation transpose/conjugate-transpose directly in coupled irreps space. Upon dtype migration, `_apply` reconstructs `IrrepsFactorize` in FP64 before casting to the target dtype.

## Two-Endpoint Orbital Representations and Graph-Level Readout {#orbitals}

`OperatorBlockReadout` is the thin graph-level wrapper over two `OrbitalExpansion` instances (`onsite` for nodes and `offsite` for directed pairs), without duplicating linear projections, inverse CG factorization, or Pauli contraction.

`orbitals` accepts two forms:

- **Element mapping `Mapping[int, Irreps | str]`** (DeepH-2, QHNetV2, and general multi-element $SO(3)/O(3)$ models): all element orbitals must share the same group; taking the maximum multiplicity per canonical `(l, p)` label (with `e < o`) forms the common padded representation

$$
 \mathcal O=\bigoplus_{(l,p)}\left(\max_Z\mu_{Z,l,p}\right)V_{l,p},\qquad
 O=\dim\mathcal O,
$$

and precomputes `type_orbital_mask` and `type_shell_mask`. During forward, shell masks indexed by `atomic_numbers` are passed to both `OrbitalExpansion` branches so element masking happens directly in **coupled irreps space**.
- **Single common `Irreps | str`** (QHNet, QHFlow2, and fixed-template models): all atoms share the same orbital slots without constructing or applying `orbital_mask`.

`internal_weights`, `bias`, `spinful`, and `factorize` forward directly to `onsite` and `offsite`. Static mode (`internal_weights=True`) takes `(nodes, pairs, data)`; dynamic mode (`internal_weights=False`) accepts external `onsite_weights`, `offsite_weights`, `onsite_bias`, `offsite_bias` (plus `*_imag_*` when `spinful=True`). When `factorize=False`, matrix expansion is skipped while both element irreps-level masking and `symmetrize` (via `transpose_irreps`) remain exact in coupled irreps space.

## Spin Operator Space and Complex Matrices {#spin}

`spinful=True` couples a third spin operator representation beyond the two orbital factors:

- `1x0+1x1` under $SO(3)$;
- **`1x0e+1x1e`** under $O(3)$ ($I$ is a true scalar `0e`, while the Pauli spin operator $\boldsymbol\sigma$ is an axial vector `1e` with $U(-I)=I_2$ under spatial inversion).

The conjugation action on two-component spin space satisfies $\tfrac12\otimes(\tfrac12)^*\cong 0\oplus 1$. The operator basis $(I,\sigma_y,\sigma_z,\sigma_x)$ aligns with equitorch's degree-one `(y, z, x)` order. Real and imaginary branches pass through `OrbitalExpansion` projection, irreps-level masking, and the shared `IrrepsFactorize` to yield complex coefficients $T_{\mu\nu q}$, then `irreps_to_spin_matrix` contracts

$$
 H_{\mu s,\nu s'}=\sum_{q=0}^3T_{\mu\nu q}(\sigma_q)_{ss'}.
$$

Output axes interleave $\uparrow,\downarrow$ per orbital, doubling width from $O$ to $2O$, and transform as $(D_{\mathcal O_L}(g)\otimes U(g))\,H\,(D_{\mathcal O_R}(g)\otimes U(g))^\dagger$. Spinless outputs are real floating-point tensors, whereas spinful outputs use the corresponding complex dtype (`complex64` / `complex128`).

## Dictionary, Reverse Pairs, and Hermitian Constraints {#dictionary}

The explicit dictionary contract of `OperatorBlockReadout.forward(nodes, pairs, data, ...)` is:

| Field | Shape and Role |
|---|---|
| `pair_index` | `(2,P)`, required; sender `src` first, receiver `dst` second |
| `atomic_numbers` | `(N,)`, required for element-mapping `orbitals` to index shell masks |
| `pair_reverse` | `(P,)`, required when `symmetrize != None`; reverse pair row index |
| `pair_shifts` | `(P,3)`, optional integer periodic lattice shifts, passed through if present |

Rows belong to receiver `dst` and columns to sender `src`. Reverse pairs reverse both endpoints and lattice shifts, satisfying `pair_reverse[pair_reverse[e]] == e`.

After both `OrbitalExpansion` branches apply irreps-level masking and expansion, the readout applies graph-level Hermitian symmetrization according to `symmetrize`:

$$
 H_{ii} \leftarrow s\,(H_{ii} + H_{ii}^\dagger),\qquad
 H_e \leftarrow s\,(H_e + H_{\mathrm{rev}(e)}^\dagger),
$$

with $s=\tfrac12$ for `"mean"` (DeepH-2, QHNetV2, QHFlow2), $s=1$ for `"sum"` (QHNet), and no symmetrization for `None`. Because `pair_reverse` swaps `src` and `dst`, the irreps-level mask is closed under conjugate transposition and no post-expansion matrix mask is needed. Returned keys:

| Returned Key (configurable) | Spinless Shape | Spinful Shape |
|---|---|---|
| `onsite_key` (default `onsite_blocks`) | `(N,O,O)` | `(N,2O,2O)` |
| `offsite_key` (default `offsite_blocks`) | `(P,O,O)` | `(P,2O,2O)` |
| `mask_key` (default `orbital_mask`, element-mapping mode only) | `(N,O)` bool | `(N,2O)` bool, repeated across both spins |
| `pair_index`, optional `pair_shifts` | Same as input | Same as input |

```python
import torch
from equitorch.nn import OperatorBlockReadout

readout = OperatorBlockReadout(
    "2x0e+2x1e+2x1o+2x2e", "2x0e+2x1e+2x1o+2x2e",
    {1: "1x0e", 6: "1x0e+1x1o"},
)
data = {
    "atomic_numbers": torch.tensor([1, 6]),
    "pair_index": torch.tensor([[0, 1], [1, 0]]),
    "pair_reverse": torch.tensor([1, 0]),
    "pair_shifts": torch.zeros(2, 3),
}
output = readout(torch.randn(2, 24), torch.randn(2, 24), data)
assert output["offsite_blocks"].shape == (2, 4, 4)
```

All four native Hamiltonian models—DeepH2, QHNetV2, QHNet, and QHFlow2—consume `OrbitalExpansion` uniformly through `OperatorBlockReadout` (static weights with element tables for DeepH2/QHNetV2; dynamic weights with a common orbital template for QHNet/QHFlow2).

## API {#api}

::: equitorch.nn.readouts.tensor_readout.SymmetricTensorReadout
::: equitorch.nn.Rank2TensorReadout
::: equitorch.nn.PairMatrixReadout
::: equitorch.nn.OperatorBlockReadout

::: equitorch.nn.readouts.hamiltonian.OrbitalExpansion