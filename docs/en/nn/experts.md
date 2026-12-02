# Expert Weights, System Partitioning, and Export

Expert composition first mixes parameters according to invariant coefficients and then applies each system's effective matrix to its corresponding row domain. Nodes, edges, or intermediate channels within the same system share this matrix. Representation structure is preserved by the connected linear primitive, while how coefficients are generated from conditions or compositions is declared by the routing network.

## Coefficients and Parameter Mixing {#mixing}

`mix_expert_weights` accepts an expert tensor `(P,*parameter_shape)` and coefficients `(B,P)`, computing

$$
 \Theta_b=\sum_{p=1}^Pa_{bp}\Theta_p.
$$

It returns `(B,*parameter_shape)`, preserving gradients with respect to both expert parameters and coefficients. The function uses the provided coefficients directly, inputs must satisfy contraction device and dtype requirements, and autocast for the parameter device type is explicitly disabled during mixing.

`ExpertCoefficientNorm` provides two source formulas for floating-point `(B,P)` logits, where $B$ and $P$ must be positive:

$$
 \begin{aligned}
 a_{bp}^{softmax}&=\operatorname{softmax}_p(z_b)+0.005,\\
 a_{bp}^{absolute}&=\frac{|z_{bp}|+2/B}{\sum_q(|z_{bq}|+2/B)}.
 \end{aligned}
$$

The former has row sums equal to $1+0.005P$, while the latter is L1-normalized. The offset in `absolute_l1` depends on the input number of systems $B$ and is baked into the batch semantics. The construction modes are `softmax_floor` and `absolute_l1`, respectively.

## Contiguous Row Domains and Chunk Intersections {#partition}

`SegmentPartition` is an immutable Python row-slicing plan recording `num_systems`, `num_rows`, and `(system,start,stop)` tuples. The number of systems must be positive, and the number of rows may be zero. Slices contiguously cover all rows starting from zero within the current input chunk, with strictly increasing system indices, and systems outside the current chunk may be omitted.

`from_sizes(sizes,start=0,rows=None)` builds the current chunk intersection from contiguous per-system row counts. `sizes` can be a sequence of integers or a 1D `INT32`/`INT64` Tensor, with the latter read into Python values at construction time. The chunk lies within the total row domain, and `rows` defaults to all rows from `start` onward.

Zero-length systems and zero-length intersections touching chunk boundaries can be retained in the plan. All slice coordinates are relative to the current chunk, while system indices continue to point into the full coefficient table. Construction occurs outside compiled tensor execution, and input rows must already be ordered by system.

```python
from equitorch.nn import SegmentPartition

partition = SegmentPartition.from_sizes((2, 0, 3), start=2, rows=1)
assert partition.num_systems == 3
assert partition.num_rows == 1
assert partition.segments == ((0, 0, 0), (1, 0, 0), (2, 0, 1))
```

In graph data, `GraphPartition` describes the complete domain partitioning of nodes and edges, whereas `SegmentPartition` describes the execution slices of a particular tensor row chunk. Both can be connected via the same graph counts; see [graph partition data](../data/index.md).

## Dense Expert Linears {#dense}

`ExpertLinear(P,I,O)` stores `(P,O,I)` weights and an optional `(O,)` shared bias, mixing matrices per system and computing

$$
 y_n=W_{b(n)}x_n+b_0,\qquad W_b=\sum_pa_{bp}W_p.
$$

Inputs are `(N,...,I)`, coefficients are `(B,P)`, and `partition` must have `N` rows and `B` systems. It returns `(N,...,O)`, keeping intermediate axes independent while each system slice uses its own matrix.

`execution=linear` uses `F.linear` with bias. `execution=matmul` uses `x@W.T`, concatenating all segments before adding the shared bias. Both store output-first matrices with identical parameter coordinates, while actual kernel fusion and autocast behavior follow the chosen expression.

Both experts and bias are initialized uniformly in $[-1/\sqrt I,1/\sqrt I]$. The bias is independent of the expert coefficients, and parameter trainability is configured by the caller.

```python
import torch
from equitorch.nn import ExpertLinear, SegmentPartition

linear = ExpertLinear(3, 4, 2)
coefficients = torch.softmax(torch.randn(2, 3), dim=-1)
partition = SegmentPartition.from_sizes((2, 1))
y = linear(torch.randn(3, 4), coefficients, partition)
assert y.shape == (3, 2)
```

## SO(2) Expert Linears {#so2}

`ExpertSO2Linear` stores an expert axis for the full logical weights of `SO2Linear`, mixing per system and invoking the same external-weight primitive segment by segment. Both ends declare frequencies, canonical multiplicities, and channels separately, with `mixing` selecting `complex` or `real`.

Flat inputs are `(N,...,D_in)` and explicit-channel inputs are `(N,...,D_in,C_in)`, with outputs using the independent output layout. The leading axis is partitioned by `partition`, while other leading axes share that system's matrix. The core linear has no bias, and expert parameters default to `(P,weight_numel)`.

Weights are initialized from a normal distribution with zero mean and standard deviation $1/\max(1,C_{in})$, scaled according to the declared independent channels. The weights themselves preserve the SO(2) frequency structure; see [linear primitives](../primitives/o2_ops.md#linear) for rotation actions and complex block definitions.

## Fixed-Coefficient Export for Single Layers and Module Trees {#merge}

`ExpertLinear.merged_linear_layer(coefficients,system=...)` exports a standard layer for the selected coefficient row. The `linear` route returns `nn.Linear`, while the `matmul` route returns `ScalarAffine` configured for `matmul`. It preserves the selected effective weights, shared bias, dtype, device, parameter trainability flags, and module training mode.

`merge_expert_layers(module,coefficients,system=...)` deep-copies a module tree and replaces `ExpertLinear` and `ExpertSO2Linear` instances with the corresponding standard linear or `SO2Linear`. It requires explicitly selecting a valid system row, and both coefficients and effective exported weights must be finite. Exported module construction runs inside a `fork_rng` scope, preserving the corresponding CPU/CUDA RNG state.

After export, the effective matrices become new `Parameter`s, while derivatives with respect to coefficients and the expert axis belong to the pre-export model. Optimizers and parameter conversion reports are built against the new coordinates, and source parameter trainability flags are preserved on the merged matrices.

## Module and Parameter Sharing {#sharing}

Export preserves sharing relationships using object identity of modules and expert parameters. When one expert module is referenced along multiple paths, those paths share the same exported module. Multiple consumers of the same expert `Parameter` also continue to share the merged `Parameter`.

When dense and SO(2) flat storage reference the same expert coordinates, export connects the different shapes via fixed reshape parametrizations. Sharing is determined by parameter identity, so distinct tensors with equal numerical values remain separate coordinates. Once tree replacement finishes, the utility clears any execution cache hooks actually provided in the tree.

Low-rank increments and expert mixing can be connected on the weight side along their respective coordinates; see [low-rank parameterization](low_rank.md) for factor sharing and merge semantics.

## UMA Routing Context and Chunking {#routing}

UMA's `MOLE`, `MOLEDGL`, and `MOLE_SO2Linear` wrap shared expert layers for source composition. `MOLEGlobals` holds the current `(B,P)` coefficients, contiguous row counts, and chunk start offset; the leading axis of actual inputs can represent nodes or edges as declared by the owning projection. `MOLE` uses `F.linear`, while `MOLEDGL` uses `matmul` and restricts inputs to 2D or 3D with zero chunk offset.

`capture_mole_routing` captures the coefficient connections and immutable row counts of the current forward pass prior to chunking, and `mole_routing_scope` binds that routing and `start` for a chunk, restoring the prior context upon exit or exception. Checkpointed recomputation can read the current forward pass's binding accordingly.

General expert layers directly accept coefficients and `SegmentPartition`, whereas framework wrappers receive the context. Data preparation provides full graph node/edge counts, and concrete models select the row domain for each projection. See [Fairchem UMA](../networks/fairchem.md) for routing generation, composition sampling, and model configuration.

## Conditional Freezing and Model Applicability Domains {#applicability}

Fixing the effective coefficients of a single graph only freezes the matrices under that condition. In eval mode, the UMA backbone's `merge_experts` computes the routing for the selected graph and exports an independent copy, attaching `ExpertMergeGuard` to validate the actual charge, spin, preparation category, dataset, and composition conditions of subsequent inputs.

`absolute_l1` routing also retains the original system count $B$. Compositions containing `self` counts match exact counts, while other composition configurations check according to declared proportions. Dataset heads additionally have namespace selection, and whole-model export preserves applicability-domain checks on both the backbone and heads.

Conditional applicability domains belong to model-level semantics, whereas general `merge_expert_layers` exports strictly according to explicit coefficients. Source conversion verifies expert axes, coefficient formulas, parameter sharing, biases, and execution expressions; see [conversion and verification](../conversion/index.md).

## API {#api}

::: equitorch.nn.experts.mix_expert_weights
::: equitorch.nn.ExpertCoefficientNorm
::: equitorch.nn.SegmentPartition
::: equitorch.nn.ExpertLinear
::: equitorch.nn.ExpertSO2Linear
::: equitorch.nn.merge_expert_layers
