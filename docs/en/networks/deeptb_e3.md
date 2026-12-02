# DeePTB-E3 (SLEM / LEM) Local $SO(2)$ Tight-Binding Hamiltonian Networks

`DeePTBE3` reproduces the complete DeePTB-E3 (`NNENV`, `prediction.method = "e3tb"`, `overlap = False`) tight-binding Hamiltonian prediction framework, providing both **SLEM** (`DeePTBSlemBackbone`, maintaining node, edge, and node-hidden environment tracks) and **LEM** (`DeePTBLemBackbone`, maintaining node and edge tracks) equivariant backbones, with full support for `s, p, d, f, g` atomic orbitals ($l_{\mathrm{orb}} \le 4$, coupled angular momentum up to $L_{\max} = 8$).

The source anchor is the [official DeePTB repository](https://github.com/deepmodeling/DeePTB) (commit `597a0361d1111f4a6dce66996b366fd43442816c`): `dptb.nn.deeptb.NNENV`, `dptb.nn.embedding.slem.Slem`, `dptb.nn.embedding.lem.Lem`, `dptb.nn.tensor_product.SO2_Linear`, and `dptb.nn.hamiltonian.E3Hamiltonian`. Built natively on `equitorch`'s unified `ir_mul` representation and static-graph masking, this implementation eliminates upstream dynamic `active_edges` slicing and in-place slice writes, enabling arbitrary-order coordinate/parameter autodiff and CUDA `torch.compile(fullgraph=True)`.

> [!IMPORTANT]
> **Symmetry Contract ($SO(3)$ / $SE(3)$ Equivariance and Spatial Inversion)**
> The outer layers of `DeePTBE3` (`SeparableLayerNorm`, `DeePTBGate`, `DeePTBE3ElementLinear`, `DeePTBScaleShift`, `DeePTBReadout`) retain $O(3)$ `(l, p)` block separation for one-to-one weight parity with upstream `e3nn` modules. However, for lossless weight migration and exact numerical parity with upstream `SO2_Linear`, `DeePTBSO2Linear` applies parity-free complex $SO(2)$ mixing in the local edge frame ($\widetilde{y}^{(m)} = (W_u^{(m)} + i W_v^{(m)}) \widetilde{x}^{(m)}$). Consequently, **the full `DeePTBE3` network is strictly $SO(3)$ rotation-equivariant, translation-invariant, and node-permutation-equivariant, while spatial inversion $-I$ is broken solely inside `DeePTBSO2Linear`** (it is not an $O(3)$ parity-equivariant network).

---

## Orbital Basis Specification and Representation Layout {#representations}

`OrbitalPairSpec` (a pure-Python metadata class that never allocates tensors) parses per-species orbital bases (e.g. `{"H": "2s1p", "C": "2s2p1d"}` or `{"La": ["1s", "2p", "3d", "4f", "5g"]}`), builds the shared `full_basis`, enumerates upper-triangular orbital pairs $(i_{\mathrm{orb}} \le j_{\mathrm{orb}})$, and constructs the coupled spherical tensor representation `orbpair_irreps`:

$$
\text{orbpair\_irreps} = \bigoplus_{a \le b} \bigoplus_{L = |l_a - l_b|}^{l_a + l_b} \left(L,\, (-1)^{l_a + l_b}\right).
$$

- **Angular momentum range**: Supports $l_{\mathrm{orb}} \in \{0,1,2,3,4\}$ (`s, p, d, f, g`), corresponding to $L_{\max} \le 8$.
- **Memory layout**: All internal irreducible representations use `equitorch`'s canonical `ir_mul` layout (sorted by ascending `l`, with `e < o` within each `l`). `irreps_hidden` must cover every `(l, p)` label required by `orbpair_irreps`.
- **Feature shapes**: Node features `(N, D)`, edge features `(E, D)`, and two-body scalar `latents` `(E, latent_dim)`.

---

## Graph Convention, Edge Direction, and Static-Graph Masking {#inputs}

`DeePTBE3` follows `equitorch`'s unified atomic-graph contract (matching `QHNet` and `DeepH-2`):

| Input Key | Shape and Semantics |
|---|---|
| `pos` | `(N, 3)` Cartesian atomic coordinates in `(x, y, z)` order |
| `atomic_numbers` / `atom_types` | `(N,)` atomic numbers or species indices encoded by `orbital_spec` |
| `edge_index` | `(2, E)` in **`[src, dst]`** order (`dst` = center atom, `src` = neighbor atom); built automatically by `prepare()` if omitted |
| `cell` / `unit_shifts` / `batch` | Optional periodic cell `(B, 3, 3)`, lattice shifts `(E, 3)`, and batch indices `(N,)` |

In `equitorch`, edge displacements are defined as $\mathbf{d}_e = \mathbf{r}_{\mathrm{dst}(e)} - \mathbf{r}_{\mathrm{src}(e)} + \mathbf{s}_e\,\mathbf{C}_{b(e)}$. To match upstream DeePTB (`[center, neighbor]`, $\mathbf{r}_{\mathrm{neighbor}} - \mathbf{r}_{\mathrm{center}} + \mathbf{s}^{\mathrm{ref}}_e\,\mathbf{C}$), the backbone negates displacements internally to form center-to-neighbor vectors:

$$
\mathbf{v}_e = -\mathbf{d}_e = \mathbf{r}_{\mathrm{src}(e)} - \mathbf{r}_{\mathrm{dst}(e)} - \mathbf{s}_e\,\mathbf{C}_{b(e)}.
$$

Thus cross-framework conversion simply flips the two rows of `edge_index` and sets `unit_shifts = -edge_cell_shift`, preserving both forward geometry and higher-order derivatives with respect to `pos` and `cell`.

**Static-graph inactive-edge masking**: When edges exceed the cutoff $r_{\max}$ (including per-species dictionary cutoffs $r_{ij} = \frac{1}{2}(r_{\max,i} + r_{\max,j})$), the model avoids dynamic indexing and instead zeroes inactive edges at every update, aggregation, and readout boundary via `edge_mask = (cutoff > 0)`, paired with zero-norm-safe differentiation inside `SeparableLayerNorm`. This preserves exact equivalence with upstream `active_edges` while eliminating dynamic control flow and graph breaks.

---

## SLEM and LEM Backbone Architectures {#architecture}

### 1. Initialization Layer (`DeePTBInitLayer`)

Each edge computes a smooth cutoff (`polynomial` or piecewise `cosine`) and `BesselRadialBasis` expansion, combines endpoint species embeddings into initial scalar two-body `latents` and per-degree radial weights, and modulates spherical harmonics $Y^l(\hat{\mathbf{v}}_e)$ to produce initial edge features $h_e^{(0)}$. Initial node features $x_i^{(0)}$ aggregate incoming edges scaled by $1/\sqrt{\bar{d}}$ (`avg_num_neighbors`) followed by a species-conditioned linear map. SLEM additionally initializes the node hidden-environment track $u_i^{(0)}$.

### 2. Edge-Local $SO(2)$ Linear Layer (`DeePTBSO2Linear`)

`DeePTBEdgeFrame` uses `EdgeFrame(reference="euler", roll_mode="fixed", inverse_rescale=False)` (zero phase shift, up to $l \le 8$) to rotate features into the edge-aligned frame ($\hat{\mathbf{v}}_e \mapsto +\hat{\mathbf{z}}$), applies `SO2Linear(mixing="complex")` with optional radial MLP gating (`front=True` before the linear map, `front=False` after), and rotates back to the global frame via inverse Wigner-$D$ matrices.

### 3. Per-Layer Updates

- **SLEM layer (`DeePTBSlemLayer`)**: Sequentially executes:
  1. `DeePTBSlemUpdateHidden`: couples edge features and two-body `latents` via `DeePTBSO2Linear`, `SeparableLayerNorm`, and `DeePTBGate` to update the node hidden environment $u_i$;
  2. `DeePTBUpdateNode`: aggregates center/neighbor node and hidden-environment messages to update $x_i$ (with optional learnable residual weights `res_update`);
  3. `DeePTBSlemUpdateEdge`: combines endpoint node features, hidden environments, and two-body `latents` to update edge features $h_e$ and scalar `latents`.
- **LEM layer (`DeePTBLemLayer`)**: Omits the separate node hidden-environment track and sequentially runs `DeePTBUpdateNode` followed by `DeePTBLemUpdateEdge` (feeding normalized endpoint nodes and edge features jointly through local `DeePTBSO2Linear` and `DeePTBGate`).

---

## Per-Species Scale/Shift and Orbital Block Readout {#readout}

Backbone outputs pass through `DeePTBScaleShift` (per-species `node_scale_shift` and per-bond-species `edge_scale_shift`, adding scalar `0e` shifts and scaling all irrep copies by species) into `DeePTBReadout`:

- **`factorize=False`**: Returns coupled upper-triangular reduced matrix elements (RME) in `ir_mul` layout of shape `(N, D_RME)` / `(E, D_RME)`.
- **`factorize=True`** (matching upstream `transform=True`): Expands each upper-triangular orbital pair $(l_1, l_2)$ via `fp64`-constructed Clebsch-Gordan factorization bases into flattened $[(2l_1+1)(2l_2+1)]$ orbital block elements matching upstream `E3Hamiltonian` entry-for-entry. Use `unpack_upper_triangular_blocks(packed, orbital_spec, symmetrize=...)` to recover `(M, N_orb, N_orb)` square blocks in the shared basis (pass `symmetrize=True` for onsite blocks).

> [!NOTE]
> **Relation to Shared `OperatorBlockReadout`**
> `OperatorBlockReadout` (see [Tensor & Orbital Readouts](../nn/tensor_readout.md)) targets full `(N, O, O)` / `(E, O, O)` square blocks and spinful operators. Upstream DeePTB-E3's `E3Hamiltonian` parameterizes only upper-triangular orbital pairs $(a \le b)$ with a fixed flat width $D_{\mathrm{RME}}$ shared between `factorize=True` and `factorize=False`; `DeePTBReadout` serves as the exact 1-to-1 readout head while reusing `equitorch.core.IrrepsFactorize`'s analytic CG convention.

---

## Usage Example {#usage}

```python
import torch
from equitorch.nn.models.deeptb_e3 import (
    DeePTBE3,
    unpack_upper_triangular_blocks,
)

basis = {"H": "2s1p", "C": "2s2p1d", "O": "2s2p1d"}
model = DeePTBE3(
    basis=basis,
    backbone="slem",  # "slem" or "lem"
    n_layers=2,
    n_radial_basis=8,
    r_max=5.0,
    irreps_hidden="8x0e + 4x1o + 4x1e + 4x2e + 2x2o + 2x3o + 2x4e",
    avg_num_neighbors=4.0,
    tp_radial_emb=True,
    tp_radial_channels=(32,),
    latent_channels=(32,),
    latent_dim=32,
    factorize=True,
)

data = model.prepare(
    {
        "pos": torch.tensor([[0.0, 0.0, 0.0], [1.2, 0.3, -0.2], [-0.4, 1.3, 0.5]]),
        "atomic_numbers": torch.tensor([6, 8, 1]),
    }
)
out = model(data)
onsite_packed = out["node_features"]    # (N, D_RME)
offsite_packed = out["edge_features"]   # (E, D_RME)

onsite_blocks = unpack_upper_triangular_blocks(
    onsite_packed, model.orbital_spec, symmetrize=True
)
assert onsite_blocks.shape == (3, model.orbital_spec.full_basis_norb, model.orbital_spec.full_basis_norb)
```

For lossless cross-framework weight conversion, edge-direction alignment, and forward/backward/higher-order AD verification, see [Orbital Model Conversion](../conversion/orbital_models.md#deeptb-e3).

---

## API {#api}

::: equitorch.nn.models.deeptb_e3.OrbitalPairSpec
::: equitorch.nn.models.deeptb_e3.DeePTBE3
::: equitorch.nn.models.deeptb_e3.DeePTBSlemBackbone
::: equitorch.nn.models.deeptb_e3.DeePTBLemBackbone
::: equitorch.nn.models.deeptb_e3.DeePTBReadout
::: equitorch.nn.models.deeptb_e3.DeePTBScaleShift
::: equitorch.nn.models.deeptb_e3.DeePTBEdgeFrame
::: equitorch.nn.models.deeptb_e3.DeePTBSO2Linear
::: equitorch.nn.models.deeptb_e3.SeparableLayerNorm
::: equitorch.nn.models.deeptb_e3.DeePTBGate
::: equitorch.nn.models.deeptb_e3.DeePTBInitLayer
::: equitorch.nn.models.deeptb_e3.DeePTBSlemLayer
::: equitorch.nn.models.deeptb_e3.DeePTBLemLayer
::: equitorch.nn.models.deeptb_e3.unpack_upper_triangular_blocks
