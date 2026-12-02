# Chapter 3: $SO(3)/O(3)$ Representation Spaces, Single-Input Equivariant Operators, and Invariant Functions

The counterexample at the end of Chapter 2 showed us that passing only scalar distances cannot distinguish 3D geometric configurations. To let a network truly "see" 3D directions and angles, every atom must carry higher-order directional features that rotate synchronously with the molecule. Combining geometric intuition with code, this chapter explains step by step:
1. How to expand 3D directions into non-mixing angular momentum blocks using **real spherical harmonics**;
2. How `equitorch` orthogonally separates **canonical copies $\mu$** from **independent channels $C$**;
3. Why rotational symmetry forces equivariant linear layers into a **block-diagonal structure** (the intuition behind Schur's lemma);
4. How to extract invariants, perform gated nonlinearities, and normalize features without breaking equivariance.

---

## 3.1 $SO(3)/O(3)$ Irreducible Representations, Real Spherical Harmonics, and `equitorch` Tensor Layout {#so3-irreps}

### Understanding Irreducible Representations and Angular Degree $l$ via "Harmonic Sound Decomposition"

Just as a complex sound wave can be decomposed into a fundamental frequency and its harmonics, any 3D directional distribution on the sphere can be expanded by angular degree $l = 0, 1, 2, \dots, L$ into a set of orthogonal basis functions—the **Real Spherical Harmonics** $\mathbf{Y}^{(l)}(\hat{\mathbf{r}})$:

- **$l = 0$ (1D, $m=0$)**: Spherically symmetric scalar ($Y^0_0 = 1$), completely invariant under rotations;
- **$l = 1$ (3D, $m=-1, 0, +1$)**: Three mutually orthogonal dipole lobes, proportional to **$(\hat{y}, \hat{z}, \hat{x})$** under `equitorch`'s default `component` normalization:
  $$\mathbf{Y}^1(\hat{\mathbf{r}}) = \sqrt{3}\begin{pmatrix} \hat{y} \\ \hat{z} \\ \hat{x} \end{pmatrix};$$
- **$l = 2$ (5D, $m=-2,\dots,+2$)**: Quadrupole lobes analogous to $d$-orbitals in chemistry;
- **General degree $l$**: Has $2l+1$ components in total (indexed by magnetic order $m=-l,\dots,+l$).

Why is each degree-$l$ block called an **irreducible representation (`irrep`)**? Because **3D rotations only ever linearly mix the $2l+1$ components within the same $l$-block (multiplying by the $(2l+1)\times(2l+1)$ rotation matrix $D^{(l)}(R)$); they never turn $l=1$ into $l=2$, nor can those $2l+1$ directions be split into smaller rotationally closed subspaces**. Concatenating multiple blocks together (called a **direct sum**, joined by `+`, e.g., `"1x0e + 1x1o + 1x2e"`) simply concatenates their components end-to-end.

Under spatial inversion $\hat{\mathbf{r}} \mapsto -\hat{\mathbf{r}}$, spherical harmonics satisfy $\mathbf{Y}^{(l)}(-\hat{\mathbf{r}}) = (-1)^l \mathbf{Y}^{(l)}(\hat{\mathbf{r}})$, meaning they naturally carry parity `0e, 1o, 2e, 3o, ...` (which can be generated directly with `Irreps.spherical(L)`).

### Core Design of `equitorch` Tensor Layout: Orthogonal Separation of Multiplicity $\mu$ and Independent Channels $C$

In conventional frameworks, 64 channels of `"0e + 1o + 2e"` often have to be written as `"64x0e + 64x1o + 64x2e"`. In `equitorch`, to prevent coupling paths from exploding quadratically with channel count, two dimensions are explicitly separated:

1. **Canonical copies $\mu$ (`equitorch.Irreps`)**: For example, `Irreps("4x0e + 3x1o + 2x2e")` specifies canonical copies $\mu = 4, 3, 2$ per block, with total base dimension `dim_irreps` $= 4\times 1 + 3\times 3 + 2\times 5 = 23$, corresponding to a standard tensor shape `(N, 23)`. Inside each block, the layout is fixed to **`ir_mul` (magnetic order `m` first, then `copy`)**.
2. **Independent channels axis $C$ (`equitorch.ChanneledIrreps`)**: `ChanneledIrreps("1x0e + 1x1o + 1x2e", 64)` places 64 parallel feature channels on the **last independent dimension**, giving tensor shape **`(N, 9, 64)`**. This completely decouples "which angular degrees couple with each other" from "how many channels run in parallel".

---

### Example 3.1: Verifying $O(3)$ Rotation and Mirror-Inversion Equivariance of Real Spherical Harmonics

First, instantiate `SphericalHarmonics(l_max=3)` and inspect its output representation and tensor dimension:

```python
import torch
from equitorch import Irreps, SphericalHarmonics, RepresentationAction, FromEuc, ToEuc
from equitorch.core import representation_from_eulers, representation_from_matrix

sh = SphericalHarmonics(l_max=3, normalization="component", normalize_input=True).double()
print("O(3) spherical harmonics output irreps:", sh.o3_irreps)
print("Total output dim (L+1)^2:", sh.o3_irreps.dim)
```

```text
O(3) spherical harmonics output irreps: 1x0e + 1x1o + 1x2e + 1x3o
Total output dim (L+1)^2: 16
```

Next, construct a random orthogonal matrix $Q \in O(3)$ containing inversion ($\det Q = -1$), and verify that "reflect coordinates then compute spherical harmonics" matches "compute spherical harmonics then apply the $O(3)$ representation matrix":

```python
torch.manual_seed(0)
r = torch.randn(5, 3, dtype=torch.float64)
a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_1o = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_1o)).T
Q = -R_so3  # Multiply by spatial inversion -I to build an O(3) transform matrix with det(Q) = -1

D_Q = representation_from_matrix(sh.o3_irreps, Q)
action = RepresentationAction(sh.o3_irreps)

lhs = sh(r @ Q.T)
rhs = action(sh(r), D_Q)
err = torch.linalg.vector_norm(lhs - rhs, dim=-1).max()
print(f"Max O(3) equivariance error of SphericalHarmonics at det=-1: {err.item():.3e}")
assert err < 1e-13
```

```text
Max O(3) equivariance error of SphericalHarmonics at det=-1: 1.723e-15
```

![ToSphericalGrid 3D polar lobe plots and ChanneledIrreps memory layout](../assets/tutorials/vis_3_1_sh_and_layout.png)

*Figure 3.1: 3D polar lobe plots of real spherical harmonics rendered with `ToSphericalGrid` (the three $l=1$ lobes point along the $y, z, x$ axes respectively) and a schematic of the `(N, D, C)` 3D memory block layout of `ChanneledIrreps`.*

---

## 3.2 Why Are Equivariant Linear Layers Block-Diagonal? (Schur's Lemma Intuition) {#schur-linear}

Suppose an input feature contains `"1x0e + 1x1o"` (1 scalar + 1 3D vector, 4 dimensions total), and we want to learn a linear layer $y = W x + b$. Why can't we use an ordinary `nn.Linear(4, 4)`?

Two simple counterexamples make this clear:
1. **No cross-block mixing**: Adding a `0e` scalar linearly to the $z$-component of a `1o` vector amounts to picking a fixed spatial arrow out of thin air—once the molecule rotates, that arrow fails to rotate with it, immediately breaking equivariance! Weights between different $(l, p)$ blocks must be **identically zero**.
2. **Equal scaling across all directions within a block**: Consider a single `1o` vector $(y, z, x)^\top$, and suppose a linear layer multiplies $y$ by $2$ and $z$ by $5$ (i.e., diagonal matrix $\operatorname{diag}(2, 5, 1)$). Rotating the molecule by $90^\circ$ around the $x$-axis swaps $y$ and $z$: "scale then rotate" gives $(5z, 2y, x)$, while "rotate then scale" gives $(2z, 5y, x)$—they are unequal! Hence, **all $m$ components within the same block must share a single scalar weight** $w \cdot I_{2l+1}$.

This is the direct consequence of the famous **Schur's Lemma** on 3D real representations! Generalizing to a $(l, p)$ block with $\mu_{\mathrm{in}}$ canonical copies and $C_{\mathrm{in}}$ independent channels, weights may only mix copies and channels (with size $(\mu_{\mathrm{out}}C_{\mathrm{out}}) \times (\mu_{\mathrm{in}}C_{\mathrm{in}})$) while being shared identically across all $2l+1$ magnetic components:

$$
Y^{(l,p)}_{m, c} = \sum_{c'=1}^{K_{\mathrm{in}}} W^{(l,p)}_{c, c'} X^{(l,p)}_{m, c'} + \delta_{l, 0}\,\delta_{p, +1}\, b_c.
$$

Also remember: **the bias term $b_c$ can only be added to even scalars `0e` (or `0` in $SO(3)$)**; adding bias to any `0o` or $l > 0$ component breaks equivariance.

In `equitorch`, `equitorch.PerIrrepLinear(irreps_in, irreps_out, bias=True)` automatically implements this block-diagonal linear map (with flattened `(..., D*C)` on the last axis of inputs/outputs); for spherical tensors `(..., (L+1)^2, C)` with one copy per degree, you can also use the specialized high-frequency variants `equitorch.nn.SphericalChannelLinear` and `DegreeChannelLinear`.

---

### Example 3.2: Extracting the Jacobian via Autograd to See the Block Structure Directly

Instantiate `PerIrrepLinear("2x0e + 2x1o + 1x2e")` (total dimension $2 + 2\times 3 + 5 = 13$) and compute its full $13\times 13$ Jacobian matrix using PyTorch automatic differentiation:

```python
import torch
from equitorch import Irreps, PerIrrepLinear

torch.manual_seed(0)
irreps = Irreps("2x0e + 2x1o + 1x2e")  # dim = 2 + 6 + 5 = 13
lin = PerIrrepLinear(irreps, irreps, bias=True).double()

x = torch.randn(13, dtype=torch.float64, requires_grad=True)
jac = torch.autograd.functional.jacobian(lambda t: lin(t.unsqueeze(0)).squeeze(0), x)
print("Jacobian shape:", jac.shape)
print("0e (2x2) block max nonzero magnitude:", round(jac[:2, :2].abs().max().item(), 6))
print("Cross-block (0e <-> 1o/2e) max magnitude:", jac[:2, 2:].abs().max().item())
```

```text
Jacobian shape: torch.Size([13, 13])
0e (2x2) block max nonzero magnitude: 1.00802
Cross-block (0e <-> 1o/2e) max magnitude: 0.0
```

Now verify that within the `1o` block (indices `2:8`, laid out as `3 x 2` in `(m, copy)` order) all three directions $m=-1, 0, +1$ share the exact same $2\times 2$ matrix, and that the `2e` block (indices `8:13`) is a scalar multiple of the identity $w I_5$:

```python
j_1o = jac[2:8, 2:8].reshape(3, 2, 3, 2)  # (m_out, copy_out, m_in, copy_in)
for m1 in range(3):
    for m2 in range(3):
        if m1 == m2:
            assert torch.allclose(j_1o[m1, :, m2, :], j_1o[0, :, 0, :])
        else:
            assert torch.allclose(j_1o[m1, :, m2, :], torch.zeros(2, 2, dtype=torch.float64))

j_2e = jac[8:, 8:]
print("2e block diagonal entries:", [round(v, 4) for v in j_2e.diag().tolist()])
assert torch.allclose(j_2e, j_2e[0, 0] * torch.eye(5, dtype=torch.float64))
print("Schur block-diagonal and intra-block I_{2l+1} repeated structure verified!")
```

```text
2e block diagonal entries: [-0.1537, -0.1537, -0.1537, -0.1537, -0.1537]
Schur block-diagonal and intra-block I_{2l+1} repeated structure verified!
```

![Schur block-diagonal weight Jacobian heatmap comparison](../assets/tutorials/vis_3_2_schur_jacobian.png)

*Figure 3.2: Comparison of the $13\times 13$ Jacobian heatmaps between an ordinary `nn.Linear(13, 13)` (left) and `PerIrrepLinear("2x0e + 2x1o + 1x2e")` (right).*

---

## 3.3 Invariant Functions, Gating, and Equivariant Normalization {#invariants-and-gating}

Chapter 1 already proved that directly applying `x ** 2` or `SiLU(x)` to a vector breaks rotational equivariance. So where does nonlinearity in an equivariant neural network come from? The secret is: **first turn features into rotationally invariant scalars, pass those through nonlinear activations, and then use them as a unified "scaling factor" to modulate higher-order vectors (preserving direction while scaling only length)**.

### Three Primitives for Extracting $O(3)$ Invariants

1. **Splitting pass-through scalars**: Directly slice out `0e` scalar blocks from a direct-sum representation using `equitorch.SplitIrreps`;
2. **Same-type inner product (`equitorch.TensorDot`)**: The dot product $\mathbf{u}\cdot\mathbf{v} = \sum_{m=-l}^l u_m v_m$ of two same-degree vectors is strictly invariant under rotations and inversions (rotations preserve vector lengths and angles);
3. **Normalized squared contraction (`equitorch.TensorNorm`)**: Computes the squared sum divided by $\sqrt{2l+1}$ for each copy and each channel, i.e., $n_{a,c}(x) = \frac{1}{\sqrt{2l_a+1}} \sum_m x_{a,m,c}^2 \in V^{(0e)}$.

### Gating Primitive `equitorch.Gate` and Equivariant Normalization `equitorch.EquivariantNorm`

- **`equitorch.Gate(act_gates, irreps_gated)`** performs only pure gated multiplication `forward(gated, gates)`: it pairs each gated copy $a$ with an invariant gate scalar $g_{q(a), c}$, applies an activation $\phi$ (such as `Sigmoid` / `SiLU`), and uniformly scales all $2l_a+1$ components of that copy:
  $$y_{a, m, c} = x_{a, m, c}\, \phi(g_{q(a), c}).$$
  (If you want to combine "split scalars + activate + gate" in one step, higher-level compositions provide `equitorch.nn.IrrepsGatedActivation` and `SphericalGate`.)
- **`equitorch.EquivariantNorm`**: Computes blockwise RMS norms to rescale the magnitudes of higher-order vectors, likewise allowing mean subtraction (`center=True`) only on `0e` and never shifting the directional center of $l > 0$ blocks.

---

### Example 3.3: Comparing Rotation Equivariance Errors Between `Gate` and Elementwise `SiLU`

First, inspect the input and output shapes of `TensorNorm`, `TensorDot`, and `EquivariantNorm` on a channeled representation:

```python
import torch
import torch.nn.functional as F
from equitorch import (
    ChanneledIrreps, IrrepsLayout, Gate,
    TensorDot, TensorNorm, EquivariantNorm, RepresentationAction,
)
from equitorch.core import representation_from_eulers

spec = ChanneledIrreps("2x1o + 1x2e", 8)
layout = IrrepsLayout(spec)  # Canonical copies num_copies = 3 (two 1o + one 2e), dim = 11

x_gated = torch.randn(4, layout.dim, 8, dtype=torch.float64)
gates = torch.randn(4, layout.num_copies, 8, dtype=torch.float64)  # 1 0e gate scalar per copy

print("TensorNorm output shape:", TensorNorm(spec).double()(x_gated).shape)
print("TensorDot  output shape:", TensorDot(spec).double()(x_gated, x_gated).shape)
print("EquivNorm  output shape:", EquivariantNorm(spec).double()(x_gated).shape)
```

```text
TensorNorm output shape: torch.Size([4, 3, 8])
TensorDot  output shape: torch.Size([4, 3, 8])
EquivNorm  output shape: torch.Size([4, 11, 8])
```

Next, compare `Gate(torch.sigmoid, spec)` against direct elementwise `F.silu(x_gated)` under the same random 3D rotation to inspect their commuting diagram errors:

```python
gate = Gate(torch.sigmoid, spec).double()
alpha = torch.tensor(0.9, dtype=torch.float64)
beta = torch.tensor(0.5, dtype=torch.float64)
gamma = torch.tensor(-1.2, dtype=torch.float64)
D = representation_from_eulers(spec.irreps, alpha, beta, gamma)
act = RepresentationAction(spec)

# Gate path (gates are 0e invariants and stay unchanged under rotation)
y_gate_lhs = gate(act(x_gated, D), gates)
y_gate_rhs = act(gate(x_gated, gates), D)
err_gate = torch.linalg.vector_norm(y_gate_lhs - y_gate_rhs, dim=-2).max()

# Elementwise SiLU path (breaks equivariance)
y_silu_lhs = F.silu(act(x_gated, D))
y_silu_rhs = act(F.silu(x_gated), D)
err_silu = torch.linalg.vector_norm(y_silu_lhs - y_silu_rhs, dim=-2).max()

print(f"Gate rotation equivariance max error:             {err_gate.item():.3e}")
print(f"Elementwise SiLU rotation equivariance max error: {err_silu.item():.3e}")
assert err_gate < 1e-14
assert err_silu > 1e-1
```

```text
Gate rotation equivariance max error:             6.014e-16
Elementwise SiLU rotation equivariance max error: 1.658e+00
```

![Gate dataflow architecture and spherical nonlinear distortion comparison](../assets/tutorials/vis_3_3_gate_flow.png)

*Figure 3.3: Left shows the standard split-gate dataflow of `SplitIrreps` + `ScalarActivation` + `Gate`; middle shows that applying elementwise `SiLU` directly to higher-order features distorts the polar cross-section of the spherical function upon rotation; right shows that after `Gate`, the spherical cross-sections from both paths overlap strictly.*

---

## Chapter Summary & Further Reading

- **Core Intuition**: Spherical harmonics decompose directions into non-mixing degree-$l$ blocks; equivariant linear layers can only mix within the same degree (Schur block-diagonal); nonlinearities rely on `0e` invariant gates scaling higher-order blocks to preserve directions.
- **Bridge to Chapter 4**: Since single-input linear layers **can never** change the angular momentum degree (they cannot produce `2e` from `1o`, nor cross-multiply information from two sources), the next chapter introduces the **bilinear Tensor Product**, which enables cross-degree coupling!
- **Further Reading**: [Channeled Representations](../irreps/channeled.md) · [Real Spherical Harmonics](../primitives/spherical_harmonics.md) · [Per-Irrep Linears](../primitives/linears.md) · [Activations & Gating](../primitives/activations.md)
