# Chapter 1: Symmetry and Group Equivariance Foundations

In the physical modeling of atomistic systems (molecules, clusters, and crystals), there is one fundamental fact: **physical laws do not change depending on how we orient or rotate the entire system**. Embedding this geometric prior directly into the backbone of a neural network is the core idea of **Equivariant Neural Networks**.

This chapter **does not assume prior knowledge of abstract group theory or representation theory**—we introduce concepts only as needed, combining intuition with runnable `equitorch` code to clarify two things:
1. What "group action", "representation", and "equivariance" mean;
2. The exact differences between the three most common 3D/2D symmetries in physical modeling: $SO(2)$, $SO(3)$, and $O(3)$.

---

## 1.1 Symmetry Transformations, Representation Matrices, and Equivariant Commuting Diagrams {#equivariance-diagram}

### Understanding "Group" and "Representation" in One Sentence

- **Symmetry Group**: Geometrically, there is no need to memorize abstract axioms—just think of it as a complete **"set of rigid operations that preserve the shape of an object"** (such as all 3D rotations). Applying any operation $g_2$ followed by $g_1$ produces another operation $g_1 g_2$ in the same set, and every operation can be inverted.
- **Linear Representation**: Neural networks process numerical tensors (scalars, vectors, and higher-order features). When we rotate a molecule in space by $g$, its feature tensor $x$ must transform along with it. If this transformation can be written as **matrix multiplication** $x \mapsto \rho(g)\, x$ satisfying "rotating by $g_2$ then $g_1$" equals "rotating once by $g_1 g_2$" (i.e., $\rho(g_1 g_2) = \rho(g_1)\rho(g_2)$), then this rule mapping geometric operations $g$ to matrices $\rho(g)$ is called a **representation** on the feature space.

Three intuitive examples:
1. **Scalars** (such as total molecular energy $E$ or atomic charges): Rotating the molecule leaves the energy unchanged, so its "transformation matrix" is simply the $1\times 1$ identity number $\rho(g) = [1]$;
2. **3D Vectors** (such as atomic positions $\mathbf{r}_i$ or atomic forces $\mathbf{F}_i$): Given a molecular rotation matrix $R \in \mathbb{R}^{3\times 3}$, the vector is multiplied by the corresponding $3\times 3$ rotation matrix;
3. **Higher-Order Geometric Features** (such as quadrupole moments or orbital shapes, introduced in Chapter 3): Likewise correspond to larger square matrices, just with dimensions $5\times 5$, $7\times 7$, and so on.

### What Do "Equivariant" and "Invariant" Mean?

`equitorch` uniformly adopts the **Active Transformation** viewpoint: the camera and coordinate axes stay fixed while we directly rotate or flip the molecule and its features in space. Let a network layer or function $f$ map an input feature $x$ to an output $f(x)$. Saying **$f$ is equivariant** means that the following two paths must yield **identical results** (i.e., the **commuting diagram closes**):

- **Path A**: First compute the output $f(x)$, then rotate the result along with the molecule via $\rho_{\mathrm{out}}(g)f(x)$;
- **Path B**: First rotate the input along with the molecule via $\rho_{\mathrm{in}}(g)x$, then feed it into the function to compute $f(\rho_{\mathrm{in}}(g)x)$.

$$
f\big(\rho_{\mathrm{in}}(g) x\big) = \rho_{\mathrm{out}}(g) f(x).
$$

```text
          x  ───────  f  ───────▶  f(x)
          │                         │
   ρ_in(g)│                         │ ρ_out(g)
          ▼                         ▼
     ρ_in(g)x ──────  f  ───────▶ f(ρ_in(g)x) == ρ_out(g)f(x)
```

When the output is a scalar ($\rho_{\mathrm{out}}(g) \equiv I$), the equation reduces to $f(\rho_{\mathrm{in}}(g)x) = f(x)$, which is what is commonly called **invariance** (e.g., energy prediction); when the output is a force or dipole moment vector, the arrows along both paths must rotate synchronously.

---

### Example 1.1: Step-by-Step Verification of the Equivariant Commuting Diagram on a Water Molecule with `equitorch`

Let us verify this commuting diagram hands-on using a water molecule $\mathrm{H_2O}$. First, import the required tools and construct the water coordinates.

```python
import torch
from equitorch import Irreps, FromEuc, ToEuc, RepresentationAction
from equitorch.core import representation_from_eulers

# Construct Cartesian coordinates of 3 atoms in H2O (N=3, 3) in standard (x, y, z) order
r_euc = torch.tensor(
    [
        [0.0000,  0.0000,  0.1173],   # O
        [0.0000,  0.7572, -0.4692],   # H1
        [0.0000, -0.7572, -0.4692],   # H2
    ],
    dtype=torch.float64,
)
print("Original Euclidean coordinates (x, y, z):\n", r_euc)
```

```text
Original Euclidean coordinates (x, y, z):
 tensor([[ 0.0000,  0.0000,  0.1173],
        [ 0.0000,  0.7572, -0.4692],
        [ 0.0000, -0.7572, -0.4692]], dtype=torch.float64)
```

In `equitorch`, a first-degree vector representation is written as `"1x1o"` (where `1` is the number of canonical copies and `1o` denotes a "degree-1 polar vector", explained in the next section). Pay close attention to a core convention: `equitorch`'s internal first-degree real spherical harmonic basis uses **`(y, z, x)`** ordering rather than `(x, y, z)`! Therefore, we use `FromEuc` to permute `(x, y, z)` to `(y, z, x)`, and `ToEuc` to convert back when needed:

```python
irreps_1o = Irreps("1x1o")
from_euc = FromEuc(irreps_1o)
to_euc = ToEuc(irreps_1o)

r_1o = from_euc(r_euc)  # Permute to (y, z, x) order
print("equitorch internal 1o representation (y, z, x):\n", r_1o)
assert torch.allclose(to_euc(r_1o), r_euc)
```

```text
equitorch internal 1o representation (y, z, x):
 tensor([[ 0.0000,  0.1173,  0.0000],
        [ 0.7572, -0.4692,  0.0000],
        [-0.7572, -0.4692,  0.0000]], dtype=torch.float64)
```

Next, we define two functions on `r_1o` for comparison:
1. `f_equiv`: Computes each atom's displacement vector from the center of mass, multiplied by its distance to the center of mass $\|\mathbf{r}_i - \bar{\mathbf{r}}\|_2$ (direction rotates with the molecule while distance scalar is invariant $\implies$ equivariant);
2. `f_non_equiv`: Directly squares each coordinate component $x^2$ (analogous to naively applying elementwise nonlinearities like `ReLU` to a vector $\implies$ breaks equivariance).

We call `representation_from_eulers` to generate the representation matrix `rep` for a 3D rotation, apply it via `RepresentationAction`, and compare the errors of both paths in `float64`:

```python
def f_equiv(x_1o: torch.Tensor) -> torch.Tensor:
    rel = x_1o - x_1o.mean(dim=0, keepdim=True)
    dist = torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
    return rel * dist

def f_non_equiv(x_1o: torch.Tensor) -> torch.Tensor:
    return x_1o ** 2

# Generate representation matrix for an arbitrary 3D rotation using Z-Y-Z Euler angles
alpha = torch.tensor(0.7, dtype=torch.float64)
beta = torch.tensor(1.1, dtype=torch.float64)
gamma = torch.tensor(-0.4, dtype=torch.float64)
rep = representation_from_eulers(irreps_1o, alpha, beta, gamma)
action = RepresentationAction(irreps_1o)

# Check commuting diagram closure residual (2-norm along vector axis dim=-1)
lhs_eq = f_equiv(action(r_1o, rep))
rhs_eq = action(f_equiv(r_1o), rep)
err_eq = torch.linalg.vector_norm(lhs_eq - rhs_eq, dim=-1).mean()

lhs_neq = f_non_equiv(action(r_1o, rep))
rhs_neq = action(f_non_equiv(r_1o), rep)
err_neq = torch.linalg.vector_norm(lhs_neq - rhs_neq, dim=-1).mean()

print(f"Equivariant function commuting diagram error:     {err_eq.item():.3e}")
print(f"Non-equivariant function commuting diagram error: {err_neq.item():.3e}")
assert err_eq < 1e-14
assert err_neq > 1e-1
```

```text
Equivariant function commuting diagram error:     4.292e-17
Non-equivariant function commuting diagram error: 3.510e-01
```

The equivariant function reaches the double-precision machine limit of `4.292e-17`, whereas componentwise squaring yields an error as large as `0.351`.

![Rotation commuting diagram four-panel vector field comparison](../assets/tutorials/vis_1_1_commuting_diagram.png)

*Figure 1.1: Comparison of the rotation commuting diagram on the water molecule. For the equivariant map $f_{\mathrm{eq}}$, the two paths (Path ② and Path ④ green arrows) coincide strictly; for non-equivariant componentwise squaring $x^2$, the arrows deflect visibly after rotation.*

> **Testing Convention Tip**: When checking equivariance errors for vectors or higher-order tensors, do not take `abs` on individual coordinate components separately, because the scale of each component redistributes under coordinate rotations; the standard practice is to take the Euclidean $\ell_2$ norm along the equivariant dimension via `torch.linalg.vector_norm(..., dim=...)`.

---

## 1.2 Physical Distinctions Between $SO(2)$, $SO(3)$, and $O(3)$ Equivariance {#group-differences}

In practical physical modeling, we also encounter three different kinds of "rotational / orthogonal symmetries". Understanding their differences determines which type of `Irreps` a model should declare:

### 1. $SO(2)$: 2D Planar Rotations Around a Fixed Axis

When an axis (for example, the bond axis $\hat{\mathbf{z}}$ between two atoms) is fixed, only rotations by an angle $\phi \in [0, 2\pi)$ in the plane perpendicular to that axis remain. These rotations form the 2D rotation group $SO(2)$:

$$
R_z(\phi) = \begin{pmatrix} \cos\phi & -\sin\phi & 0 \\ \sin\phi & \cos\phi & 0 \\ 0 & 0 & 1 \end{pmatrix}.
$$

In `equitorch`, `equitorch.ZRotation` generates axial rotation matrices, combined with `equitorch.IrrepsO2` for the "edge-aligned local frame" acceleration in Chapter 5.

### 2. $SO(3)$: Pure 3D Rotations (Distinguishes Left/Right Handedness)

All rigid rotation matrices in 3D space (satisfying $R^\top R = I$ and determinant $\det R = +1$) form the group $SO(3)$. Note: **in the real world you cannot turn your left hand into your right hand through pure rotations**—similarly, $SO(3)$ **does not include mirror reflections or spatial inversion**.

In `equitorch`, strings without parity suffixes (such as `Irreps("1x0 + 1x1 + 1x2")`) denote $SO(3)$ representations. Such representations allow directly adding positions $\mathbf{r}$ and cross products $\mathbf{a} \times \mathbf{b}$, so they guarantee only rotational equivariance and **can distinguish left- and right-handed mirror-image chiral molecules**.

### 3. $O(3)$: 3D Rotations + Spatial Inversion / Mirror Reflections (Distinguishes Parity `e` and `o`)

Adding spatial inversion $P = -I$ (mapping every point $(x, y, z)$ to $(-x, -y, -z)$, equivalent to centrosymmetric inversion with determinant $\det = -1$) and mirror reflections yields the full 3D orthogonal group $O(3)$ (including $\det Q = \pm 1$).

Why must **parity labels** `e` (even, $+1$) and `o` (odd, $-1$) be introduced under $O(3)$? Because some physical quantities flip sign under mirror reflection / spatial inversion while others do not! Simply remember these four most common roles:

| `equitorch` Label | Physical Name | Sign Under Spatial Inversion $P=-I$ | Intuitive Physical Examples |
|---|---|---|---|
| `0e` | True Scalar | **Unchanged** ($+1$) | Energy $E$, atomic charge, bond length $r_{ij}$ |
| `0o` | Pseudoscalar | **Flips sign** ($-1$) | Chiral volume $(\mathbf{v}_1 \times \mathbf{v}_2)\cdot \mathbf{v}_3$ |
| `1o` | Polar Vector | **Flips sign** ($-1$) | Position $\mathbf{r}$, atomic force $\mathbf{F}$, electric dipole moment |
| `1e` | Axial Vector / Pseudovector | **Unchanged** ($+1$) | Cross product $\mathbf{v}_1 \times \mathbf{v}_2$, angular momentum $\mathbf{L}$, magnetic field $\mathbf{B}$, spin |

Why does the cross product of two polar vectors $\mathbf{v}_1 \times \mathbf{v}_2$ stay unchanged under inversion $P=-I$? Because $\mathbf{v}_1 \mapsto -\mathbf{v}_1$ and $\mathbf{v}_2 \mapsto -\mathbf{v}_2$, so $(-\mathbf{v}_1)\times(-\mathbf{v}_2) = +\mathbf{v}_1\times\mathbf{v}_2$—the two minus signs cancel out! Under mirror reflection, an axial vector behaves oppositely to a polar vector because the right-hand rule flips orientation (see Figure 1.3 right).

---

### Example 1.2: Equidistant 4-Species Chiral Tetrahedron—Why $O(3)$ Must Distinguish `0e` from `0o`

Consider a classic chemical chiral center (analogous to $\mathrm{CHFClBr}$): a central carbon atom sits at the origin, surrounded by 4 distinct atom types (`H`, `F`, `Cl`, `Br`) at the vertices $\mathbf{r}_0, \mathbf{r}_1, \mathbf{r}_2, \mathbf{r}_3$ of a regular tetrahedron with **identical bond lengths** $d = 1.5\,\text{\AA}$.

Reflect the original molecule across a mirror (for instance, flipping the $y$-coordinate: $M = \operatorname{diag}(1, -1, 1)$), and the two molecules become mirror-image enantiomers (Figure 1.2). In 3D space, **no matter how you rotate the mirrored molecule, it can never be superimposed onto the original molecule**.

![Equidistant 4-species chiral tetrahedron mirror comparison](../assets/tutorials/vis_1_2_chiral_tetrahedra.png)

*Figure 1.2: 3D structural comparison of an equidistant 4-species regular tetrahedron (vertices at $(\pm s, \pm s, \pm s)$) before and after mirror reflection: after mirror inversion, no 3D rotation can align it with the original molecule.*

First, let us construct the 4 equidistant vertex coordinates `pos` in code, assign each of the 4 distinct atom types a random 3D species embedding vector `species_emb` of shape `(4, 3)`, and confirm all bond lengths equal `1.5 Å`:

```python
import math
import torch
from equitorch import Irreps, FromEuc, ToEuc, RepresentationAction
from equitorch.core import representation_from_eulers, representation_from_matrix

d = 1.5
s = d / math.sqrt(3.0)
pos = torch.tensor([
    [ s,  s,  s],   # Atom 0: H
    [ s, -s, -s],   # Atom 1: F
    [-s,  s, -s],   # Atom 2: Cl
    [-s, -s,  s],   # Atom 3: Br
], dtype=torch.float64)

torch.manual_seed(0)
species_emb = torch.randn(4, 3, dtype=torch.float64)  # 3D random species embedding vector per atom

print("Distances from 4 vertices to origin:", [round(x, 6) for x in torch.linalg.vector_norm(pos, dim=-1).tolist()])
print("Species embedding shape:", tuple(species_emb.shape))
```

```text
Distances from 4 vertices to origin: [1.5, 1.5, 1.5, 1.5]
Species embedding shape: (4, 3)
```

Since both the original and mirrored molecules have identical bond lengths of $1.5\,\text{\AA}$ and identical bond angles of $109.5^\circ$, pure even scalars (`0e`) cannot tell left-handed from right-handed configurations apart. Therefore, we introduce the following chiral expression, which is **invariant to permutation of the 4 atom indices**, to distinguish them:

$$
\mathbf{A}_t = \sum_{a=0}^{3} c_{a, t}\, \mathbf{r}_a \quad (t = 0, 1, 2), \qquad
\chi = (\mathbf{A}_0 \times \mathbf{A}_1) \cdot \mathbf{A}_2.
$$

Where:

- $\mathbf{r}_a \in \mathbb{R}^3$ is the 3D coordinate vector of the $a$-th surrounding atom (corresponding to `pos[a]`, $a \in \{0, 1, 2, 3\}$);
- $c_{a, t} \in \mathbb{R}$ is the $t$-th channel component of the $a$-th atom's 3D species embedding vector (corresponding to `species_emb[a, t]` above, $t \in \{0, 1, 2\}$);
- Each channel vector $\mathbf{A}_t$ is a weighted sum of all 4 atomic coordinates by the corresponding embedding channel, and taking the scalar triple product of the 3 channel vectors $\mathbf{A}_0, \mathbf{A}_1, \mathbf{A}_2$ yields $\chi$; because every $\mathbf{A}_t$ sums over atom indices $a=0,1,2,3$, $\chi$ remains permutation-invariant regardless of how the input atoms are ordered.

Second, compute the chiral descriptor $\chi$ defined above in code and compare it with the result after mirror reflection ($y \mapsto -y$):

```python
def chiral_descriptor(pos_in: torch.Tensor, emb_in: torch.Tensor):
    A = pos_in.T @ emb_in                             # (3, 3), 3 columns are A_0, A_1, A_2
    cross_01 = torch.linalg.cross(A[:, 0], A[:, 1])   # A_0 x A_1, 1e axial vector
    chi = torch.dot(cross_01, A[:, 2])                # (A_0 x A_1) . A_2, 0o pseudoscalar
    return chi, cross_01, A[:, 2]

chi_orig, cross_orig, a2_orig = chiral_descriptor(pos, species_emb)

M_mirror = torch.diag(torch.tensor([1.0, -1.0, 1.0], dtype=torch.float64))
pos_mirror = pos @ M_mirror.T
chi_mirror, cross_mirror, a2_mirror = chiral_descriptor(pos_mirror, species_emb)

print(f"Original molecule chi = {chi_orig.item():+.4f}, Mirrored molecule chi = {chi_mirror.item():+.4f}")
```

```text
Original molecule chi = +2.3968, Mirrored molecule chi = -2.3968
```

Third, apply an arbitrary 3D rigid rotation to the mirrored molecule and verify that $\chi$ remains `-2.3968`—proving that no matter how the mirrored molecule is rotated, it can **never coincide with the original molecule**, and our `0o` expression distinguishes them immediately:

```python
alpha, beta, gamma = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_rot = representation_from_eulers("1x1o", alpha, beta, gamma)
pos_mir_rot = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(pos_mirror), D_rot))

chi_mir_rot, _, _ = chiral_descriptor(pos_mir_rot, species_emb)
print(f"Rotated mirrored molecule chi = {chi_mir_rot.item():+.4f} (still opposite sign to original)")
assert torch.allclose(chi_mir_rot, chi_mirror)
```

```text
Rotated mirrored molecule chi = -2.3968 (still opposite sign to original)
```

![Chiral descriptor chi and O(3) spatial inversion sign comparison](../assets/tutorials/vis_1_3_chi_parity.png)

*Figure 1.3: Left compares the even-scalar bond length $d$ (`0e`) and chiral descriptor $\chi$ (`0o`) across the original, mirror-reflected, and rotated-mirrored molecules; right illustrates the characteristic signs of `0e/0o/1e/1o` in `equitorch` under spatial inversion $P=-I$.*

Finally, we pack `[bond_length(0e), chi(0o), cross_01(1e), A_2(1o)]` into `Irreps("1x0e + 1x0o + 1x1e + 1x1o")` in `equitorch` and verify that `representation_from_matrix(..., M_mirror)` automatically produces the exact same sign transformations according to $\det = -1$:

```python
irreps_o3 = Irreps("1x0e + 1x0o + 1x1e + 1x1o")
D_mirror = representation_from_matrix(irreps_o3, M_mirror)
act_o3 = RepresentationAction(irreps_o3)

feat = torch.cat([
    torch.tensor([d], dtype=torch.float64),
    chi_orig.unsqueeze(0),
    FromEuc("1x1e")(cross_orig.unsqueeze(0))[0],
    FromEuc("1x1o")(a2_orig.unsqueeze(0))[0],
]).unsqueeze(0)

feat_by_eqt = act_o3(feat, D_mirror)
print("Before/after mirror reflection [0e(bond len), 0o(chi)]:",
      [round(feat[0, 0].item(), 4), round(feat[0, 1].item(), 4)], "->",
      [round(feat_by_eqt[0, 0].item(), 4), round(feat_by_eqt[0, 1].item(), 4)])
assert torch.allclose(feat_by_eqt[0, 0], torch.tensor(d, dtype=torch.float64))
assert torch.allclose(feat_by_eqt[0, 1], chi_mirror)
assert torch.allclose(feat_by_eqt[0, 2:5], FromEuc("1x1e")(cross_mirror.unsqueeze(0))[0])
assert torch.allclose(feat_by_eqt[0, 5:8], FromEuc("1x1o")(a2_mirror.unsqueeze(0))[0])
```

```text
Before/after mirror reflection [0e(bond len), 0o(chi)]: [1.5, 2.3968] -> [1.5, -2.3968]
```

---

## Chapter Summary & Further Reading

- **Core Intuition**: Representations $\rho(g)$ translate rotations/reflections into matrices; equivariance means "transform then compute" and "compute then transform" yield identical results.
- **Key APIs**: `Irreps` declares representations, `FromEuc`/`ToEuc` convert between `(x,y,z)` and `(y,z,x)`, and `representation_from_eulers`/`representation_from_matrix` together with `RepresentationAction` execute group actions.
- **Further Reading**: [SO(3)/O(3) Irreducible Representations](../irreps/o3.md) · [Rotations & Wigner-D Matrices](../primitives/rotation.md)
