# DeepH-2's Local Attention and Orbital-Spin Readout

`DeepH2` builds node and edge features from atomic types and distances, performs `SO(2)` mixing and scalar multi-head attention in edge coordinates, and then restores global `SO(3)` states. Nodes read out `onsite` blocks, persistent edges read out `offsite` blocks, and reverse periodic pairs determine the Hermitian constraint of the matrices.

The architecture follows [DeepH-2: Enhancing deep-learning electronic structure via an equivariant local-coordinate transformer](https://arxiv.org/abs/2401.17015v1), using the equivariant local-coordinate transformer (ELCT) wiring of Sections III B / III C and Figure 2. Local gating, statistical axes, scalar logits, and hidden widths are defined in this implementation as configured below.

## Nodes, Edges, and Local Representations {#representations}

`hidden_irreps` is a parity-free `SO(3)` representation containing trivial scalars, and multiplicities may differ across angular degrees `l`. Nodes and edges use the same representation and canonical flat layout, with shapes `(N,D)` and `(E,D)`, respectively. States are stored across layers in global coordinates, and each ELCT layer temporarily rotates them to its edge local frames to perform message passing and edge updates.

The local representation is obtained by full restriction, with frequency multiplicity $q_m=\sum_{l\ge m}\mu_l$ and total dimension still `D`. `SO2Linear` mixes across all copies of the same frequency, and `SO2GatedMLP` generates scalar updates and real gates for positive frequencies from zero-frequency features. Shared primitives are documented in [local interactions](../nn/interactions.md#local-gates).

`hidden_irreps=None` starts from `4x0+2x1+1x2` and pads angular degrees `l≥3` as required by orbital outputs. Spinless readout requires up to the sum of the two endpoint orbital angular momenta, while spinful readout also couples integer degree `1`. Explicit hidden representations must cover the full target coupling labels, and the readout builder checks reachability.

## Preparing the Graph Domain and Periodic Images {#inputs}

Raw inputs read `pos` `(N,3)` and `int64` `atomic_numbers` `(N,)`, and may optionally provide `batch`, `cell`, `pbc`, precomputed `edge_index`, and `unit_shifts`. `prepare` calls the shared `prepare_edge_domain` and populates the following fixed keys.

| Field | Shape and Rule |
|---|---|
| `batch` | `(N,)` graph indices |
| `edge_index`, `unit_shifts` | `(2,E)`, `(E,3)`, message and persistent edge domain |
| `pair_index`, `pair_shifts` | elementwise equal to message edges and periodic lattice shifts |
| `pair_reverse` | `(E,)`, index of the reverse periodic edge |

Indices follow `[source,target]`, and displacements are

$$
 v_e=r_{target(e)}-r_{source(e)}+s_e\,cell_{b(e)}.
$$

Every `(source,target,shift)` has a corresponding `(target,source,-shift)`. Nonzero lattice images of the same atom are independent `offsite` entries, while zero-shift `onsite` blocks reside in the node domain. Elements must be covered by the `orbitals` table, and directions must be finite and nonzero. Positions and `cutoff` share the same length unit.

`prepare` returns a shallow copy and validates consistency between persistent edges and pairs. `forward` runs `prepare` automatically when `pair_reverse` is missing, and otherwise consumes the fully prepared result. Geometry is recomputed from current `pos`/`cell`, while discrete topology is updated by the preparation step when structures change. Shared validation and periodic graph entry points are described in [graph domain preparation](../data/processing.md#matrix-pairs).

`LocalFrameMap` uses `EdgeFrame`'s `exact` policy to construct frames aligning edges with `+Z`, retaining all frequencies. Geometry and Wigner-`D` matrices are computed in FP64 and cast back to the input precision, and the forward/inverse representation matrices are reused across initialization and all layers. `edge_roll` `(E,)` may specify independent roll angles per edge; local `SO(2)` operations and inverse rotations jointly preserve gauge consistency of physical outputs.

## Geometric Initialization {#initialization}

Atomic numbers look up a degree-0 type embedding. Each edge concatenates the target and source type embeddings with the `ExponentialBernsteinRadialBasis` distance encoding, and two independent `ScalarFeedForward` modules produce the edge embedding and node neighbor embedding, respectively.

Both output widths equal the total local zero-frequency multiplicity. These values are placed in local `m=0` with all other frequencies zeroed, and then inverse-rotated into global edge features. Node neighbor embeddings are likewise inverse-rotated, summed by `target`, and added to the raw node type embeddings. Initialization thus captures both type and directional geometric information.

## Shared Node Intermediates and Edge Updates {#elct}

Each layer applies `IrrepsRMSNorm` separately to global nodes and edges. Letting $F_e$ denote the full map from global to edge-local coordinates, $u_e$ the local gated intermediate features from both endpoint nodes, and $v_e$ the local coefficients of the normalized edge:

$$
 \begin{aligned}
 u_e&=G_n[L_sF_eN_n(x_s)+L_tF_eN_n(x_t)],\\
 v_e&=F_eN_e(h_e).
 \end{aligned}
$$

$u_e$ enters both the node message branch and the edge branch. The edge increment passes through two local linear layers and a real gate:

$$
 \Delta h_e=F_e^{-1}L_{last}G_e[L_{first}v_e+L_nu_e],
 \qquad h'_e=h_e+\Delta h_e.
$$

The updated edge remains a global `SO(3)` feature. Node and edge statistics and parameters are independent, and pre-normalization is applied before each residual.

## Neighbor-Normalized Multi-Head Node Messages {#attention}

Local messages use

$$
 m_e=G_m[u_e+L_mv_e].
$$

All of its zero-frequency coefficients generate `H` logits, and each head runs `ScatterSoftmax` over incoming edges of the same receiving node. The value projection uses `ChanneledIrreps(local_irreps,H)` to obtain `(E,D,H)`. Each head holds the full local representation, and `heads` declares this additional output axis.

$$
 \alpha_{eh}=\frac{\exp(\ell_{eh})}
 {\sum_{e':target(e')=target(e)}\exp(\ell_{e'h})},
 \qquad \widetilde m_e=\sum_h\alpha_{eh}V(m_e)_h.
$$

Scalar weights are shared across all representation components of each head; locally weighted values are first summed over heads, then inverse-rotated and aggregated by `target`:

$$
 x'_i=x_i+\sum_{e:target(e)=i}F_e^{-1}\widetilde m_e.
$$

Numerical stabilization and grouping rules for softmax are described in [aggregation](../primitives/scatter.md). Head outputs are combined directly by summation, restoring features to `(N,D)`.

## Global Feed-Forward and Final Statistics {#ffn}

After the message residual, nodes and edges each execute another pre-RMS normalization and global feed-forward block:

$$
 x''=x'+\operatorname{FFN}_n[N'_n(x')],\qquad
 h''=h'+\operatorname{FFN}_e[N'_e(h')].
$$

Each FFN consists of `GlobalGatedLinear` followed by `PerIrrepLinear`, sharing scalar nonlinearities and invariant gates across the corresponding higher-degree components. After stacking `layers` times, nodes and edges undergo a final `IrrepsRMSNorm` before entering independent orbital projections.

## Spinless and Spinful Operator Spaces {#spin}

`spinful=False` uses a real two-orbital factor expansion. `spinful=True` further uses the integer-degree operator isomorphism

$$
 \tfrac12\otimes(\tfrac12)^*\cong0\oplus1
$$

to couple the two endpoint orbital representations with this integer-degree factor. Real and imaginary parts are produced by two independent per-irrep linear layers, four coefficients are recovered via three-factor `Factorize`, and the block is constructed in the unnormalized Pauli basis:

$$
 H_{ab}=A^0_{ab}I+A^x_{ab}\sigma_x+A^y_{ab}\sigma_y+A^z_{ab}\sigma_z.
$$

The coefficient vector is ordered internally as `y/z/x`, corresponding to `sigma_y`, `sigma_z`, `sigma_x`. Output slots are arranged as `(orbital,spin)` with consecutive `↑`, `↓` per orbital. Under an active spatial rotation and corresponding spin rotation $U$:

$$
 H'=(D_{orb}(R)\otimes U)H(D_{orb}(R)\otimes U)^\dagger.
$$

Because operator conjugation gives identical output transformations for $U$ and $-U$, integer-degree internal representations suffice to express this readout. Joint rotation equivariance and the Hermitian condition form the symmetry contract of this output head, while time-reversal and reflection actions are declared separately by the task. Exact coefficients and element slots are documented in [spin readout](../nn/tensor_readout.md#spin).

## Output Dictionary and Matrix Symmetrization {#outputs}

| Return Key | Spinless Shape | Spinful Shape |
|---|---|---|
| `onsite_blocks` | `(N,O,O)` | `(N,2O,2O)` |
| `offsite_blocks` | `(E,O,O)` | `(E,2O,2O)` |
| `orbital_mask` | `(N,O)` | `(N,2O)` |
| `pair_index`, `pair_shifts` | `(2,E)`, `(E,3)` | same edge domain |

`O` is the common padded orbital width of the element table; row orbitals belong to `target` and column orbitals belong to `source`. The readout applies element masking directly in coupled irreps space across both spinless and spinful branches before matrix expansion, then averages `onsite` with its conjugate transpose and `offsite` with the conjugate transpose of the reverse pair. Distinct periodic lattice images are each stored as separate blocks.

Spinless outputs share the real coefficient dtype, while spinful coefficients in FP32/FP64 produce `complex64`/`complex128`, respectively. `forward` returns a new dictionary containing only physical outputs, while hidden states pass between local tensors.

```python
import torch
from equitorch.nn.models.deeph2 import DeepH2

model = DeepH2(layers=1, heads=2)
data = model.prepare({
    "pos": torch.tensor([[0.,0.,0.], [1.,.2,.3]]),
    "atomic_numbers": torch.tensor([8,1]),
})
result = model(data)
assert result["onsite_blocks"].shape == (2,5,5)
assert result["offsite_blocks"].shape == (2,5,5)

spin_model = DeepH2(layers=1, heads=2, spinful=True)
spin_result = spin_model(data)
assert spin_result["onsite_blocks"].shape == (2,10,10)
assert spin_result["onsite_blocks"].is_complex()
```

## API {#api}

::: equitorch.nn.models.deeph2.DeepH2
::: equitorch.nn.models.deeph2.blocks.ELCTBlock
