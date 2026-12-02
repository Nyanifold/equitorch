# QHNetV2's Global Node and Local Pair States

QHNetV2 predicts Hamiltonians using global SO(3) node features and SO(2) features bound to directed atom-pair frames. Each layer sequentially updates node messages, node many-body features along nearest neighbors, and persistent pair states, finally lifting pairs back to global coefficients for orbital readout.

The architecture comes from the paper [Efficient Prediction of SO(3)-Equivariant Hamiltonian Matrices via SO(2) Local Frames](https://proceedings.mlr.press/v306/yu26y.html), with local operations and network connections following Figure 1, Figure 2, and Equations (9)–(16). Rules left unspecified by the literature—copy coupling, zero norms, and tied nearest neighbors—are realized as the construction configurations below.

## Two Representation Types and Complete Lifting {#representations}

`hidden_irreps` is a parity-free SO(3) node representation that must contain trivial scalars. `pair_irreps` is an SO(2) frequency representation. Both use `C=1` with all width placed in multiplicity, having field shapes `(N,D_node)` and `(P,D_pair)`. Same-frequency linear layers mix all copies at that frequency.

If the node multiplicities per degree are $h_l$, the local width after full restriction is

$$
 \mu_m^{node}=\sum_{l\ge m}h_l.
$$

Persistent pair widths $q_m$ are declared independently and must be positive and non-increasing. The complete lifted representation is constructed as

$$
 g_l=q_l-q_{l+1},\qquad q_{M+1}=0,
 \qquad \mathcal I_{pair}^{global}=\bigoplus_lg_lV_l
$$

and the maximum pair frequency cannot exceed the maximum node degree. Both node and lifted pair representations must cover the labels required by the orbital direct product, checked by `OperatorBlockReadout` at construction time.

The default node irreps `64x0+32x1+16x2` have dimension 240 and local representation `112x0+48x1+16x2`. The default pair irreps `128x0+64x1+32x2` have dimension 320 and lift to `64x0+32x1+32x2`. Both branches have their own independent linear weights and storage widths.

Table 6 of the paper for QH9 uses node widths 256, 128, 64, 32, 16, corresponding to local widths 496, 240, 112, 48, 16; persistent pair widths are 1024, 256, 64, 32, 16, whose complete lifted widths are 768, 192, 32, 16, 16. The table also lists `hidden ffn mirreps`. This constructor unifies the frequency widths of pair endpoint linear outputs, gated features, and output linear layers to `pair_irreps`, with the hidden width of gating scalar MLPs set to `q_0`.

## Message Graphs, Matrix Pairs, and Geometry {#inputs}

`prepare` calls `prepare_edge_domain`, reads `pos` `(N,3)` and `atomic_numbers` `(N,)`, and can consume `batch`, `cell`, `pbc`, existing graph indices, and periodic lattice shifts. Elements must appear in the constructor's `orbitals` table.

| Prepared Field | Shape and Meaning |
|---|---|
| `batch` | `(N,)`, node graph indices |
| `edge_index`, `unit_shifts` | `(2,E)`, `(E,3)`, message edges and integer lattice shifts |
| `pair_index`, `pair_shifts` | `(2,P)`, `(P,3)`, matrix pair domain and shifts |
| `pair_reverse` | `(P,)`, reverse index with swapped endpoints and negated shifts |

Indices are `[source,target]` with direction $v=r_{target}-r_{source}+\mathrm{shift}\,cell$. The default message domain is controlled by `cutoff`, and the pair domain consists of all directed off-diagonal atom pairs in each non-periodic molecule. When `pair_index` is given explicitly, the reverse plan is generated on that domain. `prepare` uses `complete_pairs=True`, requiring non-periodic message geometry; see [Graph Preparation](../data/processing.md#matrix-pairs) for domain index and shift checks.

`prepare` returns a shallow copy while preserving AD connections on position and unit-cell tensors. `forward` prepares automatically when `pair_reverse` is missing and consumes the prepared interface when present. Local frames require finite nonzero directions; coincident atoms and discrete topology changes after geometry updates are handled by the data preparer.

Both `node_frame` and `pair_frame` reuse `LocalFrameMap`, building `+Z`-aligned frames via `EdgeFrame`'s `exact` policy, computing geometry and Wigner-D in FP64 before casting to feature precision. All frequencies are retained, and forward/inverse matrices are reused in pairs. When node irreps and lifted pair irreps share the same angular label sequence, pair representation matrices are shared across both branches while copy routing runs separately. See [Edge Frames](../nn/edge_frames.md) for details.

## Type and Radial Initialization {#initialization}

Atomic-number table lookup generates node degree-zero embeddings, with remaining node components initialized to zero. Each pair concatenates target and source atom-type embeddings, linearly maps them and distance Bernstein encodings separately before multiplying, and passes them through a scalar MLP to produce initial `m=0` values for the pair. All positive frequencies are initialized to zero.

Distances use `ExponentialBernsteinRadialBasis` with fixed `alpha=1`. Positions and `cutoff` share the same units; Table QH9 in the paper uses Bohr. The constructor's default representations are a small-scale execution config.

## Directional Node Messages {#messages}

Let $F_e=PD(R_e)$ denote the global-to-local map. Sending nodes first pass through `GlobalGatedLinear`, then execute `SO2Linear` and `SO2GatedMLP` in the local frame:

$$
 u_e=\operatorname{SO2Gate}\!\left[L_{SO2}F_e\operatorname{before}(x_{source(e)})\right].
$$

Endpoints take inner products across all `m` for each corresponding SO(3) copy—including degree zero—forming `(E,num_copies)` invariants. These and radial inputs are linearly mapped separately, multiplied pointwise, and passed through `ScalarFeedForward` to yield real scalar modulation coefficients per local copy. `SO2RealGate` broadcasts coefficients across corresponding cosine/sine components.

Modulated local messages are rotated back, summed at `target`, passed through another `GlobalGatedLinear`, and used to update nodes:

$$
 x_i'=\operatorname{IrrepsRMSNorm}
 \!\left[x_i+\operatorname{after}\sum_{e:target(e)=i}F_e^{-1}(g_e\odot u_e)\right].
$$

See [Normalization](../primitives/normalization.md) and [Shared Interactions](../nn/interactions.md#local-gates) for node RMS statistics, trivial scalar gates, and local gate interfaces.

## Nearest-Neighbor Local Many-Body Updates {#many-body}

For each incoming edge, the receiving node's `x'` is restricted to that edge's frame, passed through `SO2Polynomial` and `SO2GatedMLP`, and rotated back to form a candidate increment. Distances on a detached tensor determine the nearest-neighbor mask, selecting all tied directions satisfying

$$
 |d_e-d_{min,i}|\le nearest\_rtol\,|d_{min,i}|
$$

with zero absolute tolerance. Candidates are weighted-averaged under this mask and added to the node. Nodes with no incoming edges receive zero local many-body increment. Discrete changes in distance selection and geometric derivatives within fixed topology follow the actual computation graph.

`SO2Polynomial` uses `correlation` factors of the same input, performs `correlation-1` full tensor products keeping all reachable intermediate frequencies and copy paths, and finally mixes to target frequencies via `SO2Linear`. When `correlation=1`, only the final linear layer runs. Each product includes all pairings of input copies. Zero-times-positive frequency keeps one multiplicative branch, while same-positive-frequency coupling keeps sum-frequency, zero-frequency dot, and cross paths. See [SO(2) Many-Body Compositions](../nn/interactions.md#so2-polynomial) for implementation and shapes.

Non-uniform widths across frequencies and all-copy pairings jointly determine intermediate sizes. Copy-pairing details from the paper are expressed through this explicit parameterization, and `correlation` is a public parameter of this constructor.

## Pair Residuals and Magnitude Normalization {#pairs}

Both updated endpoints are rotated into the same pair frame, summed through independent `SO2Linear` layers, and passed through a gate and output linear layer to produce the increment:

$$
 p'=\operatorname{MagnitudeNorm}
 \!\left[p+L_{out}\operatorname{SO2Gate}(L_tF_{pair}x_t+L_sF_{pair}x_s)\right].
$$

The two endpoint matrices are equivalent to one SO(2) linear map on concatenated endpoints, with bias held on the target side. Pair states stay in the same frame across layers and are finally rotated back to global via their complete lifted representation.

`SO2MagnitudeNorm` is a composition layer of this network. Zero frequency uses signed scalar `LayerNorm`. For each `m>0`, smooth magnitudes are normalized along that frequency's multiplicity:

$$
 \rho_a=\sqrt{x_{cos,a}^2+x_{sin,a}^2+\epsilon_{norm}^2},
 \qquad y_{\alpha,a}=x_{\alpha,a}\frac{\operatorname{LayerNorm}(\rho)_a}{\rho_a}.
$$

Defaults are `epsilon_norm=1e-6` and scalar variance `epsilon_var=1e-5`, with independent affine parameters per frequency. Normalized magnitudes can be negative, reversing vector direction accordingly when multiplied back. Zero vectors map back to zero, with actual smoothing and derivatives following this formula. The module accepts flat features of plain `SO2RealIrreps`.

## Orbital Outputs and Local Rolls {#outputs}

`OperatorBlockReadout` projects final nodes and global pairs independently through dual `OrbitalExpansion` branches, applies element orbital masking directly in coupled irreps space before matrix expansion, and performs reverse-block symmetrization.

| Return Key | Shape and Meaning |
|---|---|
| `onsite_blocks` | `(N,O,O)`, real symmetric atomic blocks |
| `offsite_blocks` | `(P,O,O)`, `target` row orbitals, `source` column orbitals |
| `orbital_mask` | `(N,O)`, valid element slots |
| `pair_index`, `pair_shifts` | Indices and lattice shifts corresponding to the input pair domain |

`O` is the common padded width of the element orbital table, and reverse blocks satisfy the transpose relation. `forward` returns a new physical result dictionary, while node and pair features pass through local tensors. See [Orbital Matrices](../nn/tensor_readout.md#orbitals) for exact readout contracts.

`edge_roll` `(E,)` and `pair_roll` `(P,)` can specify local axial roll angles separately. Within a single forward pass, initialization, layer updates, and lifting of each persistent pair use the same pair frame. SO(2)-equivariant operations and complete lifting ensure recovered physical outputs satisfy local gauge consistency and global SO(3) equivariance.

```python
import torch
from equitorch.nn.models.qhnet_v2 import QHNetV2

model = QHNetV2(layers=1)
data = model.prepare({
    "pos": torch.tensor([[0.,0.,0.], [.9,.2,.3], [-.2,1.,.4]]),
    "atomic_numbers": torch.tensor([8,1,1]),
})
result = model(data)
assert result["onsite_blocks"].shape == (3,5,5)
assert result["offsite_blocks"].shape == (6,5,5)
```

## API {#api}

::: equitorch.nn.models.qhnet_v2.QHNetV2
::: equitorch.nn.models.qhnet_v2.blocks.QHNetV2Block
::: equitorch.nn.models.qhnet_v2.SO2MagnitudeNorm
