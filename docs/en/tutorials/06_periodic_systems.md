# Chapter 6: Periodic Boundary Condition (PBC) Systems

The first five chapters covered the complete building blocks from non-periodic molecular graphs to $O(3)/O(2)$ equivariant operators. In crystalline materials, surface catalysis, and low-dimensional nanostructures, atoms are arranged in an infinitely repeating periodic lattice (Periodic Boundary Conditions, PBC). This chapter shows how `equitorch` uses the **unit cell matrix $\mathbf{A}$ and integer lattice shifts $\mathbf{S}_e$** to fold all periodic geometry into `(E, 3)` edge vectors—enabling **zero-modification reuse** of every equivariant module from Chapters 3–5—and reads out conservative atomic forces and stress tensors in a single pass via **virtual strain automatic differentiation**.

---

## 6.1 3D and Low-Dimensional (2D/1D) Periodic Systems, Unit Cells, and Integer Lattice Shifts $\mathbf{S}_e$ {#pbc-geometry}

A periodic primitive cell is jointly described by a $3\times 3$ unit cell matrix $\mathbf{A}$ whose rows are the three lattice basis vectors, together with a 3-axis periodicity flag `pbc`:

$$
\mathbf{A} = \begin{pmatrix} \mathbf{a}_1^\top \\ \mathbf{a}_2^\top \\ \mathbf{a}_3^\top \end{pmatrix} \in \mathbb{R}^{3\times 3}, \qquad
\mathrm{pbc} = (p_1, p_2, p_3) \in \{\mathrm{True}, \mathrm{False}\}^3.
$$

- **3D bulk crystals**: `pbc = (True, True, True)`;
- **2D surface slabs / layered materials**: e.g., `pbc = (True, True, False)` (the 3rd axis is the vacuum normal);
- **1D nanowires / chains**: e.g., `pbc = (True, False, False)`;
- **0D isolated molecules**: `pbc = (False, False, False)`.

In a periodic lattice, neighbor $j$ of atom $i$ may reside not in the primary unit cell, but in an adjacent or farther periodic image cell. Thus, besides the in-cell indices `(src(e), dst(e))`, each directed edge $e$ carries an **integer lattice shift vector** $\mathbf{S}_e = (S_{e,1}, S_{e,2}, S_{e,3}) \in \mathbb{Z}^3$ (identically 0 along non-periodic axes). The unified differentiable edge displacement vector is therefore:

$$
\mathbf{r}_e = \mathbf{r}_{\mathrm{dst}(e)} + \mathbf{S}_e \mathbf{A} - \mathbf{r}_{\mathrm{src}(e)}, \qquad r_e = \|\mathbf{r}_e\|_2.
$$

When calling `equitorch.processing.prepare_edge_domain(data, cutoff=r_cut)`, as long as the input dictionary contains `cell` and a `pbc` that is not all `False`, it automatically constructs directed edges `edge_index` `(2, E)` and `unit_shifts` `(E, 3)` spanning periodic images; `edge_geometry` then computes $\mathbf{r}_e$ and $r_e$ as usual while preserving gradients with respect to both `pos` and `cell`.

---

## 6.2 Multi-Image Neighbor Graphs and Zero-Modification Reuse of Equivariant Operators {#multi-image-reuse}

When the unit cell dimensions are smaller than $2 r_{\mathrm{cut}}$, a periodic graph develops **multi-image parallel edges** that do not appear in non-periodic molecules:
- The same pair of unit-cell atoms `(i, j)` can be connected by multiple edges with different $\mathbf{S}_e$;
- Atom $i$ can even connect to an image of itself in a neighboring cell (**self-image edges** with `src == dst` and $\mathbf{S}_e \neq \mathbf{0}$).

**Why can every equivariant module from previous chapters run on crystals without changing a single line of code?** Because all unit-cell and cross-image geometry has already been folded by `edge_geometry` into plain `(E, 3)` edge vectors and `(E,)` edge lengths! Downstream `RadialBasis`, `SphericalHarmonics`, `TensorProduct`, `EdgeFrame`, `O3ToO2Aligned`, and `ScatterSum` never need to know whether an edge crosses a unit-cell boundary.

---

### Example 6.1 & 6.2: Inspecting Multi-Image Edges on an MP Crystal and Lattice Integer-Translation Invariance

First, load an offline Materials Project crystal sample and inspect its self-image edges and multi-image parallel edges at $r_{\mathrm{cut}}=5.0\,\text{\AA}$:

```python
from collections import Counter
import torch
from equitorch.data import load_mp
from equitorch.processing import prepare_edge_domain, edge_geometry

mp0 = load_mp(num=1, dtype=torch.float64)[0]
print(f"Crystal {mp0['name']}: N={mp0['pos'].shape[0]}, pbc={mp0['pbc'].tolist()}")

r_cut = 5.0
g = prepare_edge_domain(mp0, cutoff=r_cut)
edge_index, shifts = g["edge_index"], g["unit_shifts"]
vec, length = edge_geometry(g["pos"], edge_index, shifts, g["cell"], g["batch"])
print(f"Generated E={edge_index.shape[1]} periodic directed edges at cutoff {r_cut} Å")

self_mask = edge_index[0] == edge_index[1]
print(f"Self-image edge count: {self_mask.sum().item()}, sample shifts S_e: {shifts[self_mask][:3].tolist()}")

pair_counts = Counter(zip(edge_index[0].tolist(), edge_index[1].tolist()))
multi_pairs = [(pair, cnt) for pair, cnt in pair_counts.items() if cnt > 1]
print(f"Found {len(multi_pairs)} multi-image atom pairs, e.g., {multi_pairs[0][0]} has {multi_pairs[0][1]} parallel edges")
```

```text
Crystal mp-1187225: N=4, pbc=[True, True, True]
Generated E=200 periodic directed edges at cutoff 5.0 Å
Self-image edge count: 48, sample shifts S_e: [[-1.0, 1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 1.0, 0.0]]
Found 16 multi-image atom pairs, e.g., (0, 2) has 16 parallel edges
```

Next, verify **lattice integer-translation invariance**: shift atom 0 in the unit cell by one full lattice vector $\mathbf{a}_1$ and rebuild the graph—the multiset of all edge distances remains strictly identical:

```python
mp_wrapped = dict(mp0)
mp_wrapped["pos"] = mp0["pos"].clone()
mp_wrapped["pos"][0] = mp_wrapped["pos"][0] + mp0["cell"][0]  # r_0 -> r_0 + a_1

g_w = prepare_edge_domain(mp_wrapped, cutoff=r_cut)
_, len_w = edge_geometry(g_w["pos"], g_w["edge_index"], g_w["unit_shifts"], g_w["cell"], g_w["batch"])

diff_max = (torch.sort(length).values - torch.sort(len_w).values).abs().max().item()
print("Max diff in sorted edge lengths after integer lattice shift:", diff_max)
assert torch.allclose(torch.sort(length).values, torch.sort(len_w).values)
```

```text
Max diff in sorted edge lengths after integer lattice shift: 0.0
```

![3x3 2D periodic lattice multi-image edges schematic](../assets/tutorials/vis_6_1_pbc_multi_image.png)

*Figure 6.1: Multi-image neighbor relations across the primary unit cell $(0,0)$ and its 8 surrounding image cells. The cutoff circle around central atom $i$ simultaneously covers images of atom $j$ in different cells as well as self-images of atom $i$ in adjacent cells (red self-image edges).*

---

## 6.3 Autograd Readout of Conservative Forces, Virial, and Stress Tensors for Periodic Systems {#stress-autograd}

In crystal dynamics (NPT ensemble) and structure relaxation, in addition to atomic forces $\mathbf{F}_i$, we need the system's response to unit-cell deformation—the **Cauchy stress tensor** $\boldsymbol{\sigma} \in \mathbb{R}^{3\times 3}$.

### Virtual Strain Method

Introduce a symmetric $3\times 3$ infinitesimal strain matrix $\boldsymbol{\varepsilon} = \boldsymbol{\varepsilon}^\top$ with forward value $\mathbf{0}$ (`requires_grad=True`), and apply an affine deformation to both atomic coordinates and the unit cell:

$$
\mathbf{r}_i(\boldsymbol{\varepsilon}) = \mathbf{r}_i(\mathbf{I} + \boldsymbol{\varepsilon}), \qquad
\mathbf{A}(\boldsymbol{\varepsilon}) = \mathbf{A}(\mathbf{I} + \boldsymbol{\varepsilon}).
$$

A single backward automatic differentiation pass from total energy $E$ through $\mathbf{r}_e(\boldsymbol{\varepsilon})$ simultaneously yields both physical quantities:
1. **Atomic forces (`1o` polar vector)**: $\mathbf{F}_i = -\frac{\partial E}{\partial \mathbf{r}_i}$;
2. **Virial and stress (`0e + 2e` symmetric rank-2 tensor)**: $\mathbf{W} = -\frac{\partial E}{\partial \boldsymbol{\varepsilon}}\big|_{\mathbf{0}},\quad \boldsymbol{\sigma} = \frac{1}{\Omega}\frac{\partial E}{\partial \boldsymbol{\varepsilon}}\big|_{\mathbf{0}}$ (where unit-cell volume $\Omega = |\det \mathbf{A}|$).

In `equitorch`, apply the symmetric strain using `equitorch.processing.apply_graph_strain(pos, disp, batch, cell=cell)`, and then differentiate directly with `equitorch.nn.scalar_gradients(E, (pos, disp), ...)`.

---

### Example 6.3: Building a Periodic Edge-Aligned $O(2)$ Potential and Checking Force & Stress Autograd

First, define a 2-layer periodic potential network combining Chapter 5's `O3ToO2Aligned(..., mmax=1, o2=True)`, `LinearO2`, and `GateO2`:

```python
import torch
import torch.nn as nn
from equitorch import (
    ChanneledIrreps, RadialBasis, PolynomialCutoff,
    O3ToO2Aligned, O2AlignedToO3, LinearO2, GateO2, SplitIrreps, ScatterSum,
    FromEuc, ToEuc, RepresentationAction,
)
from equitorch.core import representation_from_eulers
from equitorch.core.wigner_d import WignerD
from equitorch.data import load_mp
from equitorch.processing import prepare_edge_domain, edge_geometry, apply_graph_strain
from equitorch.nn import EdgeFrame, RadialFeatures, scalar_gradients

class PeriodicO2Potential(nn.Module):
    def __init__(self, channels=6, mmax=1, r_cut=5.0):
        super().__init__()
        self.o3_spec = ChanneledIrreps("1x0e + 1x1o + 1x2e", channels)
        self.radial = RadialFeatures(
            RadialBasis(8, r_cut=r_cut, kind="bessel_sin"),
            PolynomialCutoff(r_max=r_cut, p=6),
        )
        self.wigner = WignerD(2, irreps=self.o3_spec.irreps)
        self.frame = EdgeFrame(
            self.o3_spec.irreps, mmax=mmax, reference="smooth",
            inverse_rescale=False, compute_dtype=torch.float64,
        )
        self.to_o2 = O3ToO2Aligned(self.o3_spec, mmax=mmax, o2=True)
        self.to_o3 = O2AlignedToO3(self.o3_spec, mmax=mmax, o2=True)
        o2_spec = ChanneledIrreps(self.to_o2.irreps_o2, channels)  # o2: 3x0e + 2x1

        self.edge_env = nn.Linear(8, channels, bias=False)
        self.lin1 = LinearO2(o2_spec, o2_spec)
        o2_hid = ChanneledIrreps("o2: 5x0e + 2x1", channels)
        self.lin2 = LinearO2(o2_spec, o2_hid)
        self.split = SplitIrreps(o2_hid, [1, 1])
        self.gate_o2 = GateO2(torch.sigmoid, ChanneledIrreps("o2: 2x1", channels), mode="real")
        self.scatter = ScatterSum()
        self.head = nn.Linear(channels, 1, bias=False)

    def forward(self, pos, cell, batch, edge_index, unit_shifts):
        N = pos.shape[0]
        vec, length = edge_geometry(pos, edge_index, unit_shifts, cell, batch)
        env = torch.nn.functional.silu(self.edge_env(self.radial(length)))
        D_fwd, D_inv = self.frame(vec, self.wigner)

        # Layer 1: lift edge-local axial (m=0) radial features to global 0e+1o+2e node features
        seed_o2 = pos.new_zeros(vec.shape[0], self.to_o2.irreps_o2.dim, env.shape[-1])
        seed_o2[:, :3, :] = env.unsqueeze(1)
        h1 = self.scatter(self.to_o3(self.lin1(seed_o2), D_inv), edge_index, num_nodes=N)

        # Layer 2: rotate into edge-local frame -> mmax=1 truncation -> LinearO2 + GateO2 -> rotate back and aggregate
        m2 = self.lin2(self.to_o2(h1[edge_index[0]], D_fwd))
        s_all, higher = self.split(m2)
        s_out = torch.nn.functional.silu(s_all[:, :3, :])
        h_out = self.gate_o2(higher, s_all[:, 3:, :])
        m2_o2 = torch.cat([s_out, h_out], dim=-2) * env.unsqueeze(1)
        h2 = h1 + self.scatter(self.to_o3(m2_o2, D_inv), edge_index, num_nodes=N)

        return self.head(h2[:, 0, :]).sum()
```

Next, apply a zero-initialized virtual strain `disp` on the `MP[0]` crystal, compute forces and stress in one shot with `scalar_gradients`, and verify against central finite differences:

```python
torch.manual_seed(0)
mp0 = load_mp(num=1, dtype=torch.float64)[0]
g0 = prepare_edge_domain(mp0, cutoff=5.0)
model = PeriodicO2Potential(channels=6).double()

pos0 = g0["pos"].detach().clone().requires_grad_(True)
cell0 = g0["cell"].unsqueeze(0).detach().clone()
disp = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)

pos_def, cell_def = apply_graph_strain(pos0, disp, g0["batch"], cell=cell0)
E = model(pos_def, cell_def, g0["batch"], g0["edge_index"], g0["unit_shifts"])
g_pos, g_disp = scalar_gradients(E, (pos0, disp), create_graph=False)
forces = -g_pos
vol = torch.abs(torch.linalg.det(cell0[0]))
stress = g_disp[0] / vol

eps = 1e-6
fd_stress = torch.zeros(3, 3, dtype=torch.float64)
for i in range(3):
    for j in range(3):
        dp = torch.zeros(1, 3, 3, dtype=torch.float64); dp[0, i, j] = eps
        dm = torch.zeros(1, 3, 3, dtype=torch.float64); dm[0, i, j] = -eps
        pp, cp = apply_graph_strain(pos0.detach(), dp, g0["batch"], cell=cell0)
        pm, cm = apply_graph_strain(pos0.detach(), dm, g0["batch"], cell=cell0)
        Ep = model(pp, cp, g0["batch"], g0["edge_index"], g0["unit_shifts"])
        Em = model(pm, cm, g0["batch"], g0["edge_index"], g0["unit_shifts"])
        fd_stress[i, j] = (Ep - Em) / (2.0 * eps * vol)

print("Stress symmetry error ||σ - σ^T||:", (stress - stress.T).abs().max().item())
print("Max diff AD stress vs finite difference:", (stress - fd_stress).abs().max().item())
assert torch.allclose(stress, stress.T)
assert torch.allclose(stress, fd_stress, atol=1e-9)
```

```text
Stress symmetry error ||σ - σ^T||: 0.0
Max diff AD stress vs finite difference: 4.6385853491592854e-11
```

Finally, verify that the entire periodic model (including the `mmax=1` edge-aligned network as well as the autograd forces and stress) obeys the exact physical transformation laws under an improper $O(3)$ transformation ($\det Q = -1$): energy is invariant, forces transform as $\mathbf{F}Q^\top$, and stress transforms as $Q\boldsymbol{\sigma}Q^\top$:

```python
a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_1o = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_1o)).T
Q = -R_so3  # Multiply by spatial inversion -I, det(Q) = -1

pos_r = (pos0.detach() @ Q.T).requires_grad_(True)
cell_r = cell0 @ Q.T
disp_r = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
pos_dr, cell_dr = apply_graph_strain(pos_r, disp_r, g0["batch"], cell=cell_r)
E_r = model(pos_dr, cell_dr, g0["batch"], g0["edge_index"], g0["unit_shifts"])
gp_r, gd_r = scalar_gradients(E_r, (pos_r, disp_r), create_graph=False)
forces_r = -gp_r
stress_r = gd_r[0] / torch.abs(torch.linalg.det(cell_r[0]))

print("O(3) energy invariance error:", (E - E_r).abs().item())
print("O(3) force equivariance error:", torch.linalg.vector_norm(forces_r - forces @ Q.T, dim=-1).max().item())
print("O(3) stress equivariance error:", torch.linalg.matrix_norm(stress_r - Q @ stress @ Q.T).item())
assert torch.allclose(E, E_r)
assert torch.allclose(forces_r, forces @ Q.T)
assert torch.allclose(stress_r, Q @ stress @ Q.T)
```

```text
O(3) energy invariance error: 3.885780586188048e-16
O(3) force equivariance error: 9.44261740627199e-15
O(3) stress equivariance error: 1.1424162772750837e-15
```

![Unit cell virtual strain deformation and energy-strain tangent verification](../assets/tutorials/vis_6_3_virtual_strain_stress.png)

*Figure 6.3: Schematic of affine unit-cell and atomic deformation under uniaxial virtual strain $\varepsilon_{xx}$ (left), and empirical comparison showing that the tangent slope of the network potential curve $E(\varepsilon_{xx})$ at $\varepsilon_{xx}=0$ matches the autograd stress product $\Omega\sigma_{xx}$ (right).*

---

## Chapter Summary and Further Reading

- **Unified Periodic Geometry**: `prepare_edge_domain` and `edge_geometry` fold 3D/2D/1D periodic unit cells and integer lattice shifts $\mathbf{S}_e$ into `(E, 3)` edge vectors, allowing all equivariant modules from Chapters 3–5 to run on crystalline systems without modification.
- **Virtual Strain Autograd**: `apply_graph_strain` paired with `scalar_gradients` reads out both conservative atomic forces (`1o`) and symmetric stress tensors (`0e + 2e`) in a single backward pass.
- **Further Reading**: [Graph Processing & Differentiable Geometry](../data/processing.md) · [Physical Readouts](../nn/physical_readout.md) · [Gradient Outputs](../nn/gradient_output.md)
