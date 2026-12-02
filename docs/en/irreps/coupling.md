# Coupling Selection, Copy Paths, and Execution Grouping

Tensor product construction plans determine which representations can couple, which canonical copies connect, and the coordinates of each weight. Executors then organize the same plan into concrete contractions. When building networks or external weight generators, read the actual path metadata so scalar output columns align with tensor product parameter columns.

## Three Numberings and Label Rules {#coordinates}

An input representation consists of canonical blocks, each with a multiplicity. Distinguish among base block indices, intra-block copy indices, and canonical global copy indices. `representation_copies(irreps)` returns `(block,local_copy,irrep_dimension)` ordered by canonical block and intra-block copy; the list position is the global copy index, while independent channels are declared separately.

`cg_couplings(left,right)` generates allowed outputs for SO(3)/O(3) labels:

$$
 |l_1-l_2|\le l_3\le l_1+l_2,\qquad
 p_3=p_1p_2\quad\text{for O(3)}.
$$

Both endpoints must belong to SO(3) or both to O(3). Outputs are sorted by ascending angular degree, one label per valid degree.

`o2_couplings` (aliased as `so2_couplings`) returns output representations and independent real branches:

| Input Irreps | Branch | SO(2) Output | O(2) Output |
|---|---|---|---|
| `0`, `0` / `0e/o`, `0e/o` | `product` | `0` | `0e` (same parity) or `0o` (opposite parity) |
| `0` / `0e`, `m` ($m>0$) | `product` | `m` | `m` |
| `0o`, `m` ($m>0$) | `pseudoproduct` | — | `m` |
| Equal and non-zero ($m=n>0$) | `dot`, `cross`, `sum` | `0`, `0`, `2*m` | `0e`, `0o`, `2*m` |
| Unequal and non-zero ($m\ne n>0$) | `difference`, `sum` | `|m-n|`, `m+n` | `|m-n|`, `m+n` |

Real formulas and normalizations for each branch are given in [O(2) / SO(2) Tensor Products](../primitives/o2_ops.md#tensor-product). The two zero-frequency outputs each have independent path coordinates.

## Fixed Output and Explicit Path Selection {#weighted}

`TensorProductPlan(in1,in2,out,...)` declares weighted SO(3)/O(3) paths, and `SO2TensorProductPlan` uses the same hierarchy plus branch names. Inputs and outputs use base representations, while `channels=C` separately specifies the independent channel count, which must be a positive integer.

| Plan | `paths` | `copy_paths` |
|---|---|---|
| SO(3)/O(3) | `(i,j,k)` canonical block indices | `(I,J,K)` global copy indices |
| SO(2) | `(i,j,k,branch)` | `(I,J,K,branch)` |

Omitting `paths` selects all valid base couplings. Omitting `copy_paths` generates the three-way Cartesian product of copies across selected base blocks. Explicit copy paths must be unique, within declared bounds, and satisfy base path selection, group, and branch rules. Construction fails if no valid path remains.

Modes `uuu`, `u1u`, and `uu1` specify how independent channels connect, while copy connections are controlled by paths. The plan stores `C` and path math, and actual input/output channel roles are validated by [Tensor Product Modules](../primitives/tensor_product.md#channel-modes).

```python
from equitorch.irreps import TensorProductPlan

plan = TensorProductPlan(
    "2x1", "1x0", "2x1", channels=4, mode="u1u",
    copy_paths=[(0, 0, 1), (1, 0, 0)],
)
assert plan.weight_paths == ((0, 0, 1), (1, 0, 0))
```

In SO(3), explicit base `paths` preserve their declared order with entries lacking copy paths removed, while weight columns are ordered by canonical global copy triples. In SO(2), actual weight columns are sorted by `(I,J,K,branch)`, and `paths` summarizes the canonical blocks and branches actually used. When generating weights, use the actual order of `weight_paths` or `copy_paths`.

## Automatic Independent Outputs {#full}

When `irreps_out` is omitted, the plan creates an independent output copy for every pair of input copies and every allowed coupling, setting `full=True`. Identical output labels are canonically merged while preserving the independent identity of each input pair. This mode does not accept explicit `paths`/`copy_paths`, and `output_filter` can be used to filter output labels.

SO(3) filters accept `Irrep` or label strings, while SO(2) filters accept non-negative integer frequencies or `SO2Irrep`. `output_blocks` stores pre-merge per-coupling output blocks, whereas `irreps_out` and `output_layout` describe the canonically merged storage.

The two automatic-output plans follow these metadata conventions:

- For SO(3), output indices in `paths` point to unmerged `output_blocks`, while `copy_paths.output_block` points to the canonically merged output.
- For SO(2), output indices in `paths` point to canonically merged blocks, while `output_blocks` separately retains original per-branch blocks.

For SO(3) automatic output, `segment_to_canonical` provides gather indices mapping per-output-copy segment coefficients to canonical `(m,copy)` coefficients; this attribute is `None` for fixed-output plans. Indices and raw path tables each serve distinct roles, and converting source block order also requires [Layout Plans](layout.md#source-order).

## Path Records and Normalization {#records}

`ProductCopyPath` and `SO2ProductCopyPath` are immutable records. Shared fields include the two global input copies, global output copy, both base blocks and intra-block copies, output block and intra-block copy, and the three endpoint labels. SO(2) records also store `branch`.

For a fixed SO(3) angular-degree triple $(l_1,l_2,l_{out})$, the coupling tensor maps the product of two inputs' components to output components. Taking the unit-Frobenius-norm tensor $C^{3j}$ under this library's consistent real basis and phase convention, the component reference tensor is

$$
 \|C^{3j}\|_F=1,\qquad
 C^{component}=\sqrt{2l_{out}+1}\,C^{3j}.
$$

In the component reference, the sum of squared coefficients over all input components for each fixed output component equals 1, and the squared norm of the full tensor is $2l_{out}+1$. O(3) uses the same rotational coupling tensor, with parity filtered by the label rules above.

Suppose an output copy actually receives $n$ paths, and let $q=C$ for `uu1` and $q=1$ for other modes. Path records for SO(3) store the scale

$$
 s_{component}=\frac1{\sqrt{nq}},\qquad
 s_{3j}=\sqrt{\frac{2l_{out}+1}{nq}}.
$$

The final coupling coefficients under both references satisfy $s_{component}C^{component}=s_{3j}C^{3j}$. Normalizations for path count and channel summation are computed over the actually selected copy connections.

In SO(2), `irrep_normalization="component"` multiplies by an extra $1/\sqrt{2}$ when both inputs have positive frequency, and $1$ otherwise. `path_normalization="element"` multiplies by an additional $1/\sqrt{nq}$; either option can be set to `none` to disable. The resulting value is stored in `coefficient_scale`, relative to the raw real coupling formulas defined on the tensor product page.

`copy_paths` is a tuple of path records, and `weight_paths` gives the corresponding global indices. The number of paths $P$ and channels $C$ determine the full weight count $C*P$ for channel-wise weighted modules. Automatic unweighted full products also organize their independent outputs using these records.

## Recognizing Contraction Structure from Path Sets {#execution}

`tensor_product_execution_groups(paths)` groups paths by shared base coupling block (and SO(2) branch) and returns `TensorProductExecutionGroup`. For a group's three endpoint copy sets $A$, $B$, and $T$, it recognizes the following patterns:

| `pattern` | Condition and Organization |
|---|---|
| `cartesian` | Paths form the full Cartesian product $A\times B\times T$ |
| `aligned` | Each path uses one independent copy at each of the three endpoints, in one-to-one correspondence |
| `pair_to_output` | Every pair in $A\times B$ maps to a unique output, and output copies are unique per path |
| `pair_to_first` | $B\times T$ forms the same bijection with the first input's copies |
| `pair_to_second` | $A\times T$ forms the same bijection with the second input's copies |
| `sparse` | Preserves all remaining explicit connections |

Classification tests `cartesian`, `aligned`, the three `pair` directions, and finally `sparse` in order. Bijections may include fixed permutations. Copy indices are local indices within that base block, `copies` gives the ordered copy list per endpoint, `path_indices` maps execution tensor order back to original weight columns, and `sparse` additionally provides `local_paths` as list-position triples.

These groups preserve the original mathematical paths and parameter identities while providing batched contraction layouts for actual executors. Construction plans hold Python metadata, while tensor buffers and learnable parameters are created by consuming modules. Grouping switches and execution policies are covered in [Runtime Configuration](../nn/regularization.md#execution).

## API {#api}

::: equitorch.irreps.cg_couplings
::: equitorch.irreps.tensor_product.representation_copies
::: equitorch.irreps.ProductCopyPath
::: equitorch.irreps.TensorProductPlan
::: equitorch.irreps.o2_couplings
::: equitorch.irreps.ProductCopyPathO2
::: equitorch.irreps.TensorProductPlanO2
::: equitorch.irreps.SO2ProductCopyPath
::: equitorch.irreps.SO2TensorProductPlan
::: equitorch.irreps.tp_execution.TensorProductExecutionGroup
::: equitorch.irreps.tp_execution.tensor_product_execution_groups
