# Chapter 2: Graph Data, Radial Expansions, and Message Passing (Non-Periodic Systems)

In Chapter 1, we learned how to test rotational and inversion symmetries using `Irreps` and rotation matrices. For **non-periodic atomistic systems** such as isolated molecules, physical laws must also satisfy two additional natural symmetries:
1. **Global Translation Invariance**: Shifting the entire molecule to another corner of the room must not change the molecular energy or atomic force magnitudes;
2. **Atomic Permutation Equivariance**: Swapping the input indices of two hydrogen atoms must correspondingly swap their predicted forces.

Representing atoms as **nodes of a graph** and relative position vectors between atoms as **directed edges** naturally satisfies both translation invariance and index permutation equivariance. This chapter walks through the complete pipeline of non-periodic graph construction, radial basis expansion, smooth cutoff envelopes, and scalar message passing.

---

## 2.1 Non-Periodic Molecular Graph Representations and Differentiable Edge Geometry {#molecular-graph}

### Graph Field Conventions and "Topology / Geometry Separation"

Given a molecule with $N$ atoms, each atom has an atomic number $Z_i$ and 3D coordinates $\mathbf{r}_i \in \mathbb{R}^3$. After setting an interaction cutoff radius $r_{\mathrm{cut}} > 0$, all atom pairs within distance $r_{\mathrm{cut}}$ form the directed edge set:

$$
E = \{(i, j) \mid i \neq j,\ \|\mathbf{r}_j - \mathbf{r}_i\|_2 \le r_{\mathrm{cut}}\}.
$$

In `equitorch`'s graph dictionary contract, the directed edge index `edge_index` has shape `(2, E)`: **row 0 is the sender `src = edge_index[0]`, and row 1 is the receiver `dst = edge_index[1]`**. The relative displacement vector and distance on each edge are:

$$
\mathbf{r}_e = \mathbf{r}_{\mathrm{dst}(e)} - \mathbf{r}_{\mathrm{src}(e)}, \qquad r_e = \|\mathbf{r}_e\|_2.
$$

> **Why separate "finding neighbors" from "computing edge vectors"?**
> Neighbor search (`prepare_edge_domain`) outputs discrete integer indices `edge_index`, which are not directly differentiable; whereas computing edge lengths and displacement vectors (`edge_geometry` / `edge_displacements`) executes inside the PyTorch computation graph. As long as `pos` has `requires_grad=True`, gradients flow cleanly from energy through $r_e, \mathbf{r}_e$ back to coordinates to yield conservative atomic forces $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$.

---

### Example 2.1: QM9 Graph Construction, Cutoff Statistics, and Translation Invariance Verification

First, load a real molecular sample with `equitorch.data.load_qm9()` and use `SpeciesTable` to map discrete atomic numbers (`1, 6, 7, 8, 9`) to 0-based contiguous class indices (for subsequent `nn.Embedding` lookup):

```python
import torch
from equitorch.data import load_qm9, SpeciesTable
from equitorch.processing import prepare_edge_domain, edge_geometry

mol = load_qm9(num=1, dtype=torch.float64)[0]
table = SpeciesTable(atomic_numbers=(1, 6, 7, 8, 9))
mol["atom_types"] = table.encode(mol["atomic_numbers"])

print("Molecule name:", mol["name"])
print("Num atoms N:", mol["pos"].shape[0])
print("Raw atomic numbers:", mol["atomic_numbers"].tolist())
print("Encoded types:     ", mol["atom_types"].tolist())
```

```text
Molecule name: gdb_368
Num atoms N: 15
Raw atomic numbers: [6, 8, 6, 6, 7, 6, 1, 1, 1, 1, 1, 1, 1, 1, 1]
Encoded types:      [1, 3, 1, 1, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
```

Next, call `prepare_edge_domain` under different cutoff radii `r_cut` to generate neighbor graphs, then call `edge_geometry` to compute the relative displacement vector and edge length for each edge:

```python
for r_cut in (2.0, 3.5, 5.0):
    g = prepare_edge_domain(mol, cutoff=r_cut)
    vec, length = edge_geometry(
        g["pos"], g["edge_index"], g["unit_shifts"], g["cell"], g["batch"]
    )
    N = g["pos"].shape[0]
    E = g["edge_index"].shape[1]
    print(f"r_cut={r_cut:.1f} Å -> num edges E={E:3d}, avg degree={E / N:.2f}, "
          f"dist range=[{length.min():.3f}, {length.max():.3f}] Å")
```

```text
r_cut=2.0 Å -> num edges E= 46, avg degree=3.07, dist range=[1.090, 1.797] Å
r_cut=3.5 Å -> num edges E=122, avg degree=8.13, dist range=[1.090, 3.351] Å
r_cut=5.0 Å -> num edges E=196, avg degree=13.07, dist range=[1.090, 4.806] Å
```

Finally, verify **global translation invariance**: add a large translation vector $\mathbf{t} = (12.3, -4.5, 7.8)$ to all atoms simultaneously. Since $\mathbf{r}_e$ depends only on coordinate differences $\mathbf{r}_{\mathrm{dst}} - \mathbf{r}_{\mathrm{src}}$, edge vectors and edge lengths remain numerically invariant:

```python
g_base = prepare_edge_domain(mol, cutoff=3.5)
vec_base, len_base = edge_geometry(
    g_base["pos"], g_base["edge_index"], g_base["unit_shifts"], g_base["cell"], g_base["batch"]
)

shift = torch.tensor([[12.3, -4.5, 7.8]], dtype=torch.float64)
vec_shifted, len_shifted = edge_geometry(
    g_base["pos"] + shift, g_base["edge_index"], g_base["unit_shifts"], g_base["cell"], g_base["batch"]
)
print("Max edge vector error after shift:", (vec_base - vec_shifted).abs().max().item())
print("Max edge length error after shift:", (len_base - len_shifted).abs().max().item())
assert torch.allclose(vec_base, vec_shifted)
assert torch.allclose(len_base, len_shifted)
```

```text
Max edge vector error after shift: 8.881784197001252e-16
Max edge length error after shift: 8.881784197001252e-16
```

![QM9 molecular cutoff sphere and directed edge topology](../assets/tutorials/vis_2_1_molecular_graph.png)

*Figure 2.1: Local cutoff sphere of QM9 molecule #0 at $r_{\mathrm{cut}}=2.8\,\text{\AA}$, directed edges pointing to the central atom, and the corresponding sparse adjacency distance matrix.*

---

## 2.2 Radial Envelopes / Cutoffs and Radial Basis Expansion {#radial-basis}

The edge length $r_e = \|\mathbf{r}_e\|_2$ is strictly invariant under both translations and rotations (a true `0e` scalar from Chapter 1). However, feeding a single number into a linear layer is too narrow, so we typically expand the scalar distance $r_e \in (0, r_{\mathrm{cut}}]$ into a feature vector using a set of **Radial Basis functions**:

- **Bessel Basis (`kind="bessel_sin"`)**: $B_n(r) = \sqrt{\frac{2}{r_{\mathrm{cut}}}}\frac{\sin(\omega_n r)}{r}$ (good orthogonality and high-frequency resolution; most commonly used);
- **Gaussian Basis (`kind="gaussian"`)**: Uniformly places Gaussian bell curves over $[0, r_{\mathrm{cut}}]$;
- **Chebyshev Basis (`kind="chebyshev"`)** and **Exponential Bernstein Basis (`ExponentialBernsteinRadialBasis`)**: Orthogonal polynomial expansions.

### Why Must We Multiply by a Smooth Cutoff Envelope $f_{\mathrm{cut}}(r_e)$?

Imagine that during molecular vibrations, the distance between a pair of atoms stretches slightly from $r_{\mathrm{cut}} - 0.001$ to $r_{\mathrm{cut}} + 0.001$. As soon as it crosses $r_{\mathrm{cut}}$, that edge **suddenly disappears from the graph**! If the basis functions or their derivatives are nonzero at $r = r_{\mathrm{cut}}$, the total energy $E$ or atomic forces $-\nabla E$ will undergo an instantaneous jump, violating energy conservation in molecular dynamics simulations.

Therefore, we must multiply by a smooth envelope function $f_{\mathrm{cut}}(r)$ (e.g., the DimeNet-style `PolynomialCutoff(r_max, p=6)` whose first and second derivatives vanish continuously at the cutoff, or `C3Cutoff` which is continuous up to the third derivative). In `equitorch`, `equitorch.nn.RadialFeatures(basis, cutoff)` combines $R_n(r) = B_n(r) f_{\mathrm{cut}}(r)$ in one step.

---

### Example 2.2: Force and Stiffness Continuity Experiment for a Dimer Crossing $r_{\mathrm{cut}}$

First, compose the enveloped radial expansion module and inspect its output shape:

```python
import torch
from equitorch.core import RadialBasis, PolynomialCutoff
from equitorch.nn import RadialFeatures

r_cut = 5.0
basis = RadialBasis(8, r_cut=r_cut, kind="bessel_sin").double()
cutoff = PolynomialCutoff(r_max=r_cut, p=6).double()
radial_feat = RadialFeatures(basis, cutoff)

sample_r = torch.tensor([1.2, 3.0, 5.0, 5.5], dtype=torch.float64)
print("Unenveloped Bessel basis shape:", basis(sample_r).shape)
print("Enveloped value at r=5.0, 5.5:", radial_feat(sample_r)[2:].abs().max().item())
```

```text
Unenveloped Bessel basis shape: torch.Size([4, 8])
Enveloped value at r=5.0, 5.5: 0.0
```

Next, evaluate the first derivative (radial force) and second derivative (stiffness) of a pair of atoms at points `4.999` and `5.001` straddling $r_{\mathrm{cut}}=5.0\,\text{\AA}$:

```python
w = torch.linspace(1.0, -0.5, 8, dtype=torch.float64)
r_near = torch.tensor([4.999, 5.001], dtype=torch.float64, requires_grad=True)

# 1) Without envelope: edge disappears beyond r_cut, hard-truncating energy to 0
e_raw = torch.where(r_near <= r_cut, (basis(r_near) * w).sum(dim=-1), torch.zeros_like(r_near))
# 2) With PolynomialCutoff(p=6)
e_smooth = (radial_feat(r_near) * w).sum(dim=-1)

f_raw = -torch.autograd.grad(e_raw.sum(), r_near, retain_graph=True)[0]
f_smooth = -torch.autograd.grad(e_smooth.sum(), r_near, create_graph=True)[0]
k_smooth = torch.autograd.grad(f_smooth.sum(), r_near)[0]

print("Force without envelope (4.999 vs 5.001):   ", [round(x, 6) for x in f_raw.detach().tolist()])
print("Force with envelope (4.999 vs 5.001):      ", f_smooth.detach().tolist())
print("Stiffness with envelope (4.999 vs 5.001):  ", k_smooth.detach().tolist())
assert abs(f_raw[0].item() - f_raw[1].item()) > 1e-1
assert torch.allclose(f_smooth, torch.zeros_like(f_smooth), atol=1e-7)
assert torch.allclose(k_smooth, torch.zeros_like(k_smooth), atol=1e-5)
```

```text
Force without envelope (4.999 vs 5.001):    [0.227164, -0.0]
Force with envelope (4.999 vs 5.001):       [4.065380883928887e-10, -0.0]
Stiffness with envelope (4.999 vs 5.001):   [-1.2194306054140645e-06, 0.0]
```

As shown, without an envelope the force drops abruptly from `0.227` to `0` at `5.0`; with `PolynomialCutoff(p=6)`, both force and stiffness approach `0` smoothly!

![Radial basis waveforms and cutoff envelope three-panel plot](../assets/tutorials/vis_2_2_radials_and_cutoffs.png)

*Figure 2.2: Left shows `RadialBasis` Bessel and Gaussian waveforms; middle shows `PolynomialCutoff(p=6)` and its first and second derivatives vanishing smoothly at $r_{\mathrm{cut}}$; right compares the force impulse jump versus smooth transition when crossing $r_{\mathrm{cut}}$.*

---

## 2.3 Scalar Message Passing on Non-Periodic Graphs and the Blind Spot of Pure-Distance Models {#scalar-mpnn}

Given edge indices `edge_index` and smooth radial features $\mathbf{R}(r_e)$, a standard scalar graph message-passing layer consists of three steps:
1. **Gather (Edge Message Generation)**: Modulate sender node features with edge features $m_e = h_{\mathrm{src}(e)} \odot \mathrm{MLP}(\mathbf{R}(r_e))$;
2. **Aggregate (Receiver Reduction)**: Use `equitorch.ScatterSum` to sum all incoming edge messages targeting the same receiver atom $i$: $M_i = \sum_{e:\mathrm{dst}(e)=i} m_e$ (if attention competition weights are needed, combine with `equitorch.ScatterSoftmax`);
3. **Update (Nodewise Update)**: Apply a residual update and read out each atom's energy contribution with `ScalarMLPFunction`, then sum over atoms.

---

### Example 2.3: Pure-Distance MPNN and a Degenerate Counterexample with Equal Bond Lengths but Different Bond Angles

First, assemble a minimal 30-line pure-radial (SchNet-style) model:

```python
import math
import torch
import torch.nn as nn
from equitorch.data import SpeciesTable
from equitorch.processing import edge_displacements
from equitorch.core import RadialBasis, PolynomialCutoff, ScatterSum
from equitorch.nn import RadialFeatures
from equitorch.nn.mlp import ScalarMLPFunction

class PureRadialMPNN(nn.Module):
    def __init__(self, num_types=2, hidden_dim=16, num_basis=8, r_cut=2.5):
        super().__init__()
        self.embed = nn.Embedding(num_types, hidden_dim)
        self.radial = RadialFeatures(
            RadialBasis(num_basis, r_cut=r_cut, kind="bessel_sin"),
            PolynomialCutoff(r_max=r_cut, p=6),
        )
        self.edge_mlp = ScalarMLPFunction(num_basis, hidden_dim, hidden_layers_depth=1, hidden_layers_width=32, nonlinearity="silu")
        self.node_mlp = ScalarMLPFunction(hidden_dim, 1, hidden_layers_depth=1, hidden_layers_width=16, nonlinearity="silu")
        self.scatter = ScatterSum()

    def forward(self, pos, atom_types, edge_index):
        h = self.embed(atom_types)                               # (N, C)
        vec = edge_displacements(pos, edge_index)                # (E, 3)
        dist = torch.linalg.vector_norm(vec, dim=-1)             # (E,)
        filt = self.edge_mlp(self.radial(dist))                  # (E, C)
        msg = h[edge_index[0]] * filt                            # (E, C)
        agg = self.scatter(msg, edge_index, num_nodes=pos.shape[0])
        h = h + agg
        return self.node_mlp(h).sum()
```

Now construct two completely different geometries where all distances from the central atom to the 4 ligands are **identical at $1.5\,\text{\AA}$**:
- **Configuration A**: Square planar (bond angles $90^\circ / 180^\circ$);
- **Configuration B**: Regular tetrahedron (bond angle $109.5^\circ$).

```python
torch.manual_seed(0)
model = PureRadialMPNN().double()
d = 1.5
s = d / math.sqrt(3.0)
pos_square = torch.tensor([[0,0,0], [d,0,0], [-d,0,0], [0,d,0], [0,-d,0]], dtype=torch.float64)
pos_tetra  = torch.tensor([[0,0,0], [s,s,s], [s,-s,-s], [-s,s,-s], [-s,-s,s]], dtype=torch.float64)
types = SpeciesTable((1, 6)).encode(torch.tensor([6, 1, 1, 1, 1]))
edge_center = torch.tensor([[1, 2, 3, 4], [0, 0, 0, 0]], dtype=torch.long)

e_sq = model(pos_square, types, edge_center)
e_tet = model(pos_tetra, types, edge_center)
print(f"Square planar single-layer output:      {e_sq.item():.10f}")
print(f"Regular tetrahedron single-layer output:{e_tet.item():.10f}")
assert torch.allclose(e_sq, e_tet)
```

```text
Square planar single-layer output:      2.5636024370
Regular tetrahedron single-layer output:2.5636024370
```

Their outputs are **completely identical**! A single message-passing layer that looks only at edge-length scalars cannot tell a square planar geometry from a regular tetrahedron at all.

![Degenerate counterexample with equal bond lengths and different bond angles](../assets/tutorials/vis_2_3_degenerate_angles.png)

*Figure 2.3: Square planar and regular tetrahedral configurations share the exact same set of bond lengths $\{1.5, 1.5, 1.5, 1.5\}\,\text{\AA}$, leaving a single-layer pure-radial network completely "blind" to the difference; once directional spherical harmonic components ($l \ge 2$) are introduced, the two become immediately distinguishable.*

> **Why Do We Need Chapter 3?** To sense bond angles and 3D spatial arrangements within a single layer, nodes and edges must pass **directional higher-order features**, not just distance scalars. In the next chapter, we upgrade the rotational equivariance laws of Chapter 1 to arbitrary-degree 3D angular momentum representations!

---

## Chapter Summary & Further Reading

- **Graph Construction & Geometry**: `prepare_edge_domain` produces discrete `edge_index`, while `edge_geometry`/`edge_displacements` preserve coordinate gradients.
- **Radial Features**: `RadialFeatures(RadialBasis(...), PolynomialCutoff(...))` ensures force and stiffness remain smooth and continuous across the cutoff radius.
- **Motivating Limitations**: Pure-scalar message passing is blind to angle-degenerate configurations, requiring directional higher-order equivariant features.
- **Further Reading**: [Graph Processing & Differentiable Geometry](../data/processing.md) · [Radial Bases & Cutoffs](../primitives/radials.md) · [Scatter Sum & Softmax](../primitives/scatter.md)
