# Representation Splitting and Grouped Composition

A single feature tensor can concatenate multiple irreducible representation blocks. When different angular degrees require different mappings, `SplitIrreps` splits canonical blocks into contiguous groups, and `Separable` invokes modules on each group and returns either the grouped or concatenated result as declared. The input layout is determined by the constructor.

## Defining Groups by Canonical Blocks {#blocks}

Plain `Irreps` uses `(...,D)`, while `ChanneledIrreps(base,C)` or an equivalent tuple specification uses `(...,D,C)`. Here $D$ encompasses both canonical copies and $m$ components, while independent channels $C$ are kept separate. The component axis is fixed as the last axis or the second-to-last axis, respectively.

A unit in grouping is one canonical `(l,p)` block, including all canonical copies and $m$ components of that block. Non-negative integers in `split_num_irreps` specify how many blocks each group contains. When no placeholder is present, the sum of group sizes must equal the number of canonical blocks. When a single `-1` or `Ellipsis` is present, the sum of the remaining group sizes must not exceed the number of canonical blocks, and the placeholder receives the remaining blocks. A zero-size group produces an empty representation with $D=0$ in its shape.

For example, `3x0e+2x1o` has two canonical blocks. `[1,-1]` places all scalar copies into one group and all vector copies into the other group, with component lengths three and six, respectively.

$$
 \operatorname{Split}(x)=(x_{I_1},\ldots,x_{I_K}),\qquad
 I_1\mathbin{\dot\cup}\cdots\mathbin{\dot\cup}I_K=\{1,\ldots,D\}.
$$

`SplitIrreps` returns a tuple of slice views into the input, preserving all leading axes and independent channels. In-place modifications to the returned views affect the shared storage. Construction-time metadata `output_layouts`, `irreps_out`, and `split_sizes` give the output layouts, representations, and component lengths, respectively.

```python
import torch
from equitorch import ChanneledIrreps, Irreps, SplitIrreps

irreps = ChanneledIrreps(Irreps("3x0e+2x1o"), 10)
split = SplitIrreps(irreps, [1, -1])
scalars, vectors = split(torch.randn(5, 9, 10))
# scalars is (5,3,10), vectors is (5,6,10)
```

## Applying Modules to Each Group {#composition}

`Separable` accepts `sub_modules` matching the number of split groups, where `None` denotes the identity map. Each module consumes the group tensor at the corresponding position, and groups are evaluated independently:

$$
 y=\operatorname{concat}\bigl(f_1(x_{I_1}),\ldots,f_K(x_{I_K})\bigr).
$$

By default, `cat_after=True` concatenates the results along the declared component axis. Submodules may change the group width, provided that all other axes match for concatenation. `cat_after=False` returns a list of results, allowing groups to have different output shapes. Concatenation mode requires at least one group, and a single group may have component length zero. Given an empty representation with an empty group sequence, `SplitIrreps` returns an empty tuple, `Separable(cat_after=False)` returns an empty list, and concatenation mode fails due to `torch.cat([])`. The output representations of submodules are declared jointly by the caller and submodules, and the composer directly concatenates the returned tensors.

Splitting and concatenation preserve the group action, and each submodule must still satisfy its own equivariance contract (see [Representation Splitting Orchestration](../nn/interactions.md#separable-orchestration)). For example, an even-scalar group can use ordinary scalar activations, while higher-order representations can use [Scalar Gates](activations.md), [Per-Irrep Linear](linears.md), or [Equivariant Normalization](normalization.md). Applying arbitrary elementwise nonlinearities directly to higher-order components generally does not preserve rotational equivariance.

Source conversion needs to parse group counts and storage semantics, recovering the true group and copy ordering from the source representation during mapping. See [Storage Layout](../irreps/layout.md) for the canonical block layout.

## API {#api}

::: equitorch.SplitIrreps
    options:
      heading_level: 3

::: equitorch.Separable
    options:
      heading_level: 3
