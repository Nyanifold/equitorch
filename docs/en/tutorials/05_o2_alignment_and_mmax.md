# Chapter 5: $O(2)/SO(2)$ Representation Space, Edge-Axis Alignment, `mmax` Truncation, and Dimensionality Reduction for $SO(3)/O(3)$ Equivariance

In Chapter 4, we saw how 3D CG tensor products handle coupling between arbitrary angular momenta. However, when the maximum angular degree $L$ grows to $4, 5, 6$ (as in high-accuracy large models like EquiformerV2/V3, eSCN, and eSEN), the path count and compute cost of global 3D CG tensor products explode as $O(L^6)$ ($O(L^5)$ for spherical harmonic convolutions), rapidly becoming a memory and speed bottleneck.

Modern high-degree equivariant networks bypass this bottleneck with a remarkably elegant geometric idea: **since an edge already singles out a primary direction $\hat{\mathbf{r}}_e$, why not rotate features into a local coordinate frame where that edge is the $z$-axis?** Once the $z$-axis is fixed, 3D rotational symmetry immediately reduces to 2D planar rotational symmetry around that axis ($SO(2)/O(2)$), slashing the computational complexity from $O(L^6)$ down to $O(L^2 M)$! This chapter walks you through this core mechanism using intuitive 2D matrices and circular harmonics.

---

## 5.1 From the $SO(3)$ Tensor Product Bottleneck to the $O(2)/SO(2)$ Real Representation Space {#o2-irreps}

### Geometric Dimensionality Reduction: Fixing the Edge Axis Leaves Only 2D Symmetry

Imagine a bond connecting atom $i$ and atom $j$. If we first rotate the local molecular coordinate system so that the edge vector points along the local $+z$-axis $(0, 0, 1)^\top$, then as long as this $+z$-axis remains fixed, the only remaining spatial symmetries are **rotations and mirror reflections in the 2D $(x, y)$ plane perpendicular to the axis**!

This is where the 2D orthogonal group $O(2)$ and the 2D rotation group $SO(2)$ enter the picture. On a planar circle, any periodic function can be expanded as a Fourier series by frequency $m = 0, 1, 2, \dots, M$. Consequently, the irreducible representations of $SO(2)/O(2)$ are far simpler than those in 3D:

- **Zero frequency $m = 0$ (1D scalar)**: completely invariant to rotations around the $z$-axis.
  - Under $SO(2)$, there is only one type `0`;
  - Under $O(2)$, which includes in-plane mirror reflections (such as $y \mapsto -y$, equivalent to azimuthal angle $\phi \mapsto -\phi$), it splits into a **true scalar `0e`** (multiplies by $+1$ under reflection) and a **pseudoscalar `0o`** (multiplies by $-1$ under reflection, corresponding to clockwise/counterclockwise circulation in the plane).
- **Positive frequencies $m > 0$ (2D cosine/sine pair)**: each frequency $m \ge 1$ consists of a real pair $(x_{m,c}, x_{m,s})^\top$ (corresponding to $\cos m\phi$ and $\sin m\phi$, ordered **cosine first, sine second** in `equitorch`). Rotating by $\phi$ around the $z$-axis multiplies by the standard $2\times 2$ rotation matrix:
  $$\rho_m(\phi) = \begin{pmatrix} \cos(m\phi) & -\sin(m\phi) \\ \sin(m\phi) & \cos(m\phi) \end{pmatrix},$$
  while under a mirror reflection $\phi \mapsto -\phi$, $\cos(m\phi)$ stays unchanged and $\sin(m\phi)$ flips sign, so the reflection matrix is simply $M_m = \operatorname{diag}(1, -1)$!

In `equitorch`, 2D representations are declared with `equitorch.IrrepsO2` (aliased as `SO2RealIrreps`). When a representation contains only $m \ge 1$ frequencies yet you want to enable $O(2)$ reflection symmetry, simply add the prefix `"o2: 3x1 + 2x2"`.

---

### Example 5.1: Matrix Action of $O(2)$ Representations Under 2D Rotation and Mirror Reflection

```python
import math
import torch
from equitorch import IrrepsO2, RepresentationMatrixO2, RepresentationActionO2

irreps_o2 = IrrepsO2("1x0e + 1x0o + 1x1 + 1x2")  # Total dim = 1 + 1 + 2 + 2 = 6
mat_gen = RepresentationMatrixO2(irreps_o2)
act_o2 = RepresentationActionO2(irreps_o2)

phi = math.pi / 4.0
c, s = math.cos(phi), math.sin(phi)
R_rot = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)         # det = +1 pure rotation
R_ref = torch.tensor([[1.0, 0.0], [0.0, -1.0]], dtype=torch.float64) # det = -1 mirror reflection

D_rot = mat_gen(R_rot)
D_ref = mat_gen(R_ref)
print("O(2) mirror reflection 6x6 representation matrix diagonal:", D_ref.diag().tolist())

x = torch.randn(3, irreps_o2.dim, dtype=torch.float64)
assert torch.allclose(act_o2(x, R_rot), x @ D_rot.T)
assert torch.allclose(act_o2(x, R_ref), x @ D_ref.T)
print("Rotation and reflection matrix action checks passed!")
```

```text
O(2) mirror reflection 6x6 representation matrix diagonal: [1.0, -1.0, 1.0, -1.0, 1.0, -1.0]
Rotation and reflection matrix action checks passed!
```

![Circular Fourier harmonics and 0e/0o mirror reflection](../assets/tutorials/vis_5_1_o2_circle_harmonics.png)

*Figure 5.1: Sign-flipping behavior of zero-frequency `0e` and `0o` under mirror reflection $\phi \mapsto -\phi$ (left), and waveform symmetries of positive-frequency cosine components (even, middle) and sine components (odd, right).*

---

## 5.2 Equivalence Between $SO(2)$ Real Representations and Complex Multiplication (and $O(2)$ Reflection Constraints) {#so2-complex-linear}

### Why Do $SO(2)$ Linear Layers Have Cross-Terms While 3D `PerIrrepLinear` Does Not?

In Chapter 3, we saw that 3D `PerIrrepLinear` can only apply a scalar multiple of the identity $w I_{2l+1}$ within a given $l$ block. In the 2D plane, however, **a rotation commutes with another family of linear matrices**!

Specifically, any $2\times 2$ matrix of the form $\begin{pmatrix} u & -v \\ v & u \end{pmatrix}$ (geometrically: scaling by $\sqrt{u^2+v^2}$ followed by rotating by a fixed phase angle $\arctan(v/u)$) **commutes** with every 2D rotation matrix $\rho_m(\phi)$ (rotations in the plane always commute!). Therefore, for multi-channel positive-frequency features $(x_c, x_s)^\top \in \mathbb{R}^{2\times C_{\mathrm{in}}}$, the most general **$SO(2)$-equivariant linear layer** uses a pair of real weight matrices $(W_u, W_v)$:

$$
\begin{pmatrix} y_c \\ y_s \end{pmatrix}
= \begin{pmatrix} W_u & -W_v \\ W_v & W_u \end{pmatrix}
  \begin{pmatrix} x_c \\ x_s \end{pmatrix}
= \begin{pmatrix} W_u x_c - W_v x_s \\ W_v x_c + W_u x_s \end{pmatrix}.
$$

Viewing the real pair $(x_c, x_s)$ as a complex number $z = x_c + i x_s$ and $(W_u, W_v)$ as a complex weight matrix $W_{\mathbb{C}} = W_u + i W_v$, the equation above is **bit-for-bit identical to complex matrix multiplication $y_c + i y_s = W_{\mathbb{C}} z$**!

### What Changes When $O(2)$ Mirror Reflections Are Added?

If we also require equivariance under local planar mirror reflections $M_m = \operatorname{diag}(1, -1)$:
- The antisymmetric cross-term $W_v$ flips sign under reflection ($M_m \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix} M_m^{-1} = -\begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix}$), so **$O(2)$ reflection forces $W_v \equiv 0$**, leaving only the real weights $W_u$ (halving the parameter count!);
- Meanwhile, `0e` and `0o` are mapped independently, and **biases are forbidden on `0o`**.

In `equitorch`, `equitorch.LinearO2` (aliased as `SO2Linear`) automatically detects whether it is given `SO2RealIrreps` (enabling full complex-like mixing $(W_u, W_v)$) or parity-aware `IrrepsO2` (automatically setting $W_v = 0$ and separating `0e`/`0o`). Likewise, `equitorch.TensorProductO2`, `equitorch.GateO2`, and `equitorch.NormO2` all automatically enforce the constraints of their respective groups.

---

### Example 5.2: Verifying Bitwise Equivalence of `SO2Linear` with Complex Multiplication and `LinearO2` Reflection Equivariance

First, check that in $SO(2)$ mode the internal weights of `SO2Linear` match complex matrix multiplication:

```python
import torch
from equitorch import ChanneledIrreps, IrrepsO2, SO2RealIrreps, LinearO2, SO2Linear, RepresentationActionO2

so2_spec = ChanneledIrreps(SO2RealIrreps("1x1"), 4)
so2_lin = SO2Linear(so2_spec, so2_spec, bias=False).double()

# Extract weights (2*C_out, C_in) -> first 4 rows are real part W_u, last 4 rows are imag part W_v
W = so2_lin.weights.reshape(8, 4)
W_u, W_v = W[:4], W[4:]
W_C = torch.complex(W_u, W_v)

x = torch.randn(6, 2, 4, dtype=torch.float64)
y_real = so2_lin(x)

z = torch.complex(x[:, 0], x[:, 1])  # x_c + i * x_s
y_C = z @ W_C.T
y_from_complex = torch.stack((y_C.real, y_C.imag), dim=1)
print("Max diff SO2Linear vs complex matrix multiply:", (y_real - y_from_complex).abs().max().item())
assert torch.allclose(y_real, y_from_complex)
```

```text
Max diff SO2Linear vs complex matrix multiply: 2.220446049250313e-16
```

Next, verify that `LinearO2("1x0e + 1x0o + 1x1")` in $O(2)$ mode is strictly equivariant under an arbitrary 2D mirror reflection ($\det = -1$):

```python
o2_spec = ChanneledIrreps(IrrepsO2("1x0e + 1x0o + 1x1"), 4)
lin_o2 = LinearO2(o2_spec, o2_spec).double()  # Automatically sets mixing="real" and omits bias for 0o
act_o2 = RepresentationActionO2(o2_spec)

R_ref = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float64)  # det = -1 mirror reflection
x_o2 = torch.randn(5, o2_spec.irreps.dim, 4, dtype=torch.float64)
lhs = lin_o2(act_o2(x_o2, R_ref))
rhs = act_o2(lin_o2(x_o2), R_ref)
print("LinearO2 O(2) reflection equivariance max error:", (lhs - rhs).abs().max().item())
assert torch.allclose(lhs, rhs)
```

```text
LinearO2 O(2) reflection equivariance max error: 4.440892098500626e-16
```

![Complex-plane rotation/scaling vs. 2x2 real block matrix](../assets/tutorials/vis_5_2_so2_complex_vs_real.png)

*Figure 5.2: Multiplying by a complex weight $w = u+iv$ in the complex plane is equivalent to the $2\times 2$ real block linear transformation $(W_u, -W_v; W_v, W_u)$ with antisymmetric cross-terms in the $SO(2)$ positive-frequency real representation; under $O(2)$ mirror reflection constraints, the cross-term $W_v$ must vanish.*

---

## 5.3 Local Edge-Axis Alignment, `mmax` Frequency Truncation, and Dimensionality Reduction for Global $SO(3)/O(3)$ Equivariance {#edge-alignment-mmax}

Now let us combine the previous two sections to see how **ultra-cheap local $O(2)/SO(2)$ operators** build **strictly globally $O(3)/SO(3)$-equivariant 3D network layers**:

1. **Rotate into the edge-local frame (`equitorch.nn.EdgeFrame`)**:
   For each edge direction $\hat{\mathbf{r}}_e$, construct a right-handed rotation matrix $R_e \in SO(3)$ that rotates $\hat{\mathbf{r}}_e$ onto the local $+z$-axis. Even when the entire molecule undergoes an arbitrary global 3D rotation or inversion $g \in O(3)$, the old and new local frames differ **only by a 2D planar rotation or reflection $h_e(g) \in O(2)$ around the local $+z$-axis**!
   In this frame, the edge's own spherical harmonics $Y^l_m(\hat{\mathbf{z}})$ **collapse entirely onto the $m=0$ central axis** (all $m \neq 0$ components vanish), so an expensive spherical-harmonic tensor product degenerates into an independent linear layer per $m$ (which is why `equitorch.AlignedSO3Convolution` is mathematically identical to `TensorProduct(..., mode="u1u")`).
2. **Reorder into standard $O(2)$ blocks with $J$-twist (`equitorch.O3ToO2Aligned(..., o2=True)`)**:
   Once rotated into the local frame, global $(l, p)$ blocks are unpacked by $|m|$ into the $O(2)$ channel pool. One sign detail $s_0 = p(-1)^l$ deserves attention:
   - Natural-parity blocks such as `0e, 1o, 2e` ($s_0 = +1$) have an $m=0$ component along the edge axis that behaves as `0e`, and their $(+m, -m)$ pair directly forms `cos/sin`;
   - Unnatural-parity blocks such as `0o, 1e, 2o` ($s_0 = -1$) have an $m=0$ component that flips sign under local mirror reflection (belonging to **`0o`**), and their $(+m, -m)$ pair also picks up an extra minus sign under reflection. Therefore, `O3ToO2Aligned(..., o2=True)` automatically applies a $90^\circ$ rotation $J = \begin{pmatrix}0 & -1\\ 1 & 0\end{pmatrix}$ (called the **$J$-twist**) so that $m$-blocks from all sources obey the exact same standard $O(2)$ transformation law.
3. **Why does `mmax` ($M \le L$) frequency truncation remain strictly equivariant while providing huge speedups?**
   - Given maximum feature degree $L$, choosing a smaller cutoff frequency `mmax = M` (e.g., $L=4, M=1$) makes `O3ToO2Aligned` retain only local components with $|m| \le M$ and discard high-frequency transverse components $|m| > M$; after processing, `O2AlignedToO3` zero-pads $|m| > M$ and rotates back to the global frame.
   - **Why is equivariance completely uncompromised?** Because local $O(2)$ transformations around the edge axis **only mix components with the same $|m|$** and never mix $|m| \le M$ with $|m| > M$! Hence, "truncating $|m| > M$ and zero-padding afterward" commutes exactly with global rotations and inversions.
   - **Speedup**: global CG tensor products $O(L^6)$ $\to$ untruncated alignment $O(L^3)$ $\to$ **with `mmax` truncation, only $O(L^2 M)$**!

---

### Example 5.3: Spherical Harmonics Collapse, `AlignedSO3Convolution` Equivalence, and Global $O(3)$ Equivariance with `mmax=1`

Part 1: Verify that after edge alignment, all $m \neq 0$ components of high-degree ($L=4$) spherical harmonics collapse precisely to `0`:

```python
import torch
from equitorch import (
    Irreps, ChanneledIrreps, SphericalHarmonics, TensorProduct,
    AlignedSO3Convolution, O3ToO2Aligned, O2AlignedToO3,
    LinearO2, GateO2, SplitIrreps, RepresentationAction, FromEuc, ToEuc,
)
from equitorch.core import representation_from_eulers, representation_from_matrix
from equitorch.core.wigner_d import WignerD
from equitorch.nn import EdgeFrame

L = 4
sh = SphericalHarmonics(L, normalization="component", normalize_input=True).double()
ev = torch.tensor([[1.2, -0.7, 0.9]], dtype=torch.float64)
y_glob = sh(ev)

frame_full = EdgeFrame(sh.so3_irreps, mmax=L, reference="smooth", inverse_rescale=False, compute_dtype=torch.float64).double()
D_fwd, _ = frame_full(ev, WignerD(L, irreps=sh.so3_irreps).double())
y_loc = torch.bmm(D_fwd, y_glob.unsqueeze(-1)).squeeze(-1)

m_nonzero_max = 0.0
idx = 0
for l in range(L + 1):
    for m in range(-l, l + 1):
        val = abs(y_loc[0, idx].item())
        if m == 0:
            assert abs(val - (2 * l + 1) ** 0.5) < 1e-13
        else:
            m_nonzero_max = max(m_nonzero_max, val)
        idx += 1
print(f"Max aligned spherical harmonics component for m != 0: {m_nonzero_max:.3e}")
```

```text
Max aligned spherical harmonics component for m != 0: 5.107e-15
```

Part 2: Verify that `AlignedSO3Convolution` matches global `TensorProduct(..., mode="u1u")` bit-for-bit after converting weights via `to_so2_weights`:

```python
torch.manual_seed(0)
spec_so3 = ChanneledIrreps("1x0 + 1x1 + 1x2", 4)
edge_irr = Irreps("1x0 + 1x1 + 1x2")
tp = TensorProduct(spec_so3, edge_irr, spec_so3, mode="u1u", internal_weights=False).double()
conv = AlignedSO3Convolution(spec_so3, edge_irr, spec_so3).double()

x_c = torch.randn(3, spec_so3.irreps.dim, 4, dtype=torch.float64)
ev_c = torch.randn(3, 3, dtype=torch.float64)
w_c = torch.randn(3, 4, len(tp.plan.copy_paths), dtype=torch.float64)

y_tp = tp(x_c, SphericalHarmonics(2).double()(ev_c), w_c)
y_conv = conv(x_c, ev_c, conv.to_so2_weights(w_c))
print("Max diff TensorProduct vs AlignedSO3Convolution:", (y_tp - y_conv).abs().max().item())
assert torch.allclose(y_tp, y_conv)
```

```text
Max diff TensorProduct vs AlignedSO3Convolution: 2.6645352591003757e-15
```

Part 3: Verify that even when including unnatural parity `1e` and truncating $|m|=2, 3, 4$ (keeping only `mmax=1`), the full closed loop `O3ToO2Aligned -> LinearO2 -> GateO2 -> O2AlignedToO3` maintains strict global $O(3)$ equivariance to $10^{-14}$ precision under global improper reflections ($\det Q = -1$):

```python
o3_spec = ChanneledIrreps("1x0e + 1x1e + 1x1o + 1x2e + 1x3o + 1x4e", 8)
calc = WignerD(4, irreps=o3_spec.irreps).double()
frame_m1 = EdgeFrame(o3_spec.irreps, mmax=1, reference="smooth", inverse_rescale=False, compute_dtype=torch.float64).double()
to_o2 = O3ToO2Aligned(o3_spec, mmax=1, o2=True).double()
to_o3 = O2AlignedToO3(o3_spec, mmax=1, o2=True).double()
print("O3ToO2Aligned(mmax=1, o2=True) local O(2) irreps:", to_o2.irreps_o2)

o2_in = ChanneledIrreps(to_o2.irreps_o2, 8)
o2_hid = ChanneledIrreps("o2: 10x0e + 1x0o + 5x1", 8)
lin_o2 = LinearO2(o2_in, o2_hid).double()
split_o2 = SplitIrreps(o2_hid, [1, 2])
gate_o2 = GateO2(torch.sigmoid, ChanneledIrreps("o2: 1x0o + 5x1", 8), mode="real").double()
lin_back = LinearO2(ChanneledIrreps("o2: 4x0e + 1x0o + 5x1", 8), o2_in).double()

def local_o2_block(x_feat, edge_vec):
    df, di = frame_m1(edge_vec, calc)
    z = lin_o2(to_o2(x_feat, df))
    s_all, gated = split_o2(z)
    s_act = torch.nn.functional.silu(s_all[:, :4, :])
    g_out = gate_o2(gated, s_all[:, 4:, :])
    return to_o3(lin_back(torch.cat([s_act, g_out], dim=-2)), di)

x_in = torch.randn(5, o3_spec.irreps.dim, 8, dtype=torch.float64)
ev_in = torch.randn(5, 3, dtype=torch.float64)
a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
D_1o = representation_from_eulers("1x1o", a, b, g)
R_so3 = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.eye(3, dtype=torch.float64)), D_1o)).T
Q = -R_so3  # det(Q) = -1

act_o3 = RepresentationAction(o3_spec)
D_Q = representation_from_matrix(o3_spec.irreps, Q)
lhs = local_o2_block(act_o3(x_in, D_Q), ev_in @ Q.T)
rhs = act_o3(local_o2_block(x_in, ev_in), D_Q)
err_o3 = torch.linalg.vector_norm(lhs - rhs, dim=-2).max()
print(f"Global O(3) (det=-1) equivariance error of mmax=1 + O(2) gated loop: {err_o3.item():.3e}")
assert err_o3 < 1e-13
```

```text
O3ToO2Aligned(mmax=1, o2=True) local O(2) irreps: 5x0e + 1x0o + 5x1
Global O(3) (det=-1) equivariance error of mmax=1 + O(2) gated loop: 1.576e-14
```

![Local frame spherical harmonics collapse, mmax truncation mask, and timing comparison](../assets/tutorials/vis_5_3_alignment_mmax_perf.png)

*Figure 5.3: Left: spherical harmonic features collapse onto the $m=0$ central axis after aligning to the edge-local frame; middle: retained region for `mmax=1` (red box) vs. zeroed high-frequency wings in the $(l,m)$ pyramid; right: measured single-layer forward+backward runtime scaling with $L$, showing how edge-aligned truncation reduces the $O(L^6)$ bottleneck to nearly flat linear growth.*

---

## Chapter Summary and Further Reading

- **Geometric Essence**: Edge alignment turns "3D coupling about an arbitrary direction" into "2D same-frequency linear operations around the $z$-axis", dramatically reducing both parameters and compute.
- **$O(2)$ vs. $SO(2)$**: $SO(2)$ allows complex cross-terms $(W_u, W_v)$, whereas $O(2)$ reflection enforces $W_v = 0$ and separates `0e`/`0o`; `O3ToO2Aligned(..., o2=True)` seamlessly bridges global $O(3)$ parity via the $J$-twist.
- **Further Reading**: [O(2)/SO(2) Irreducible Representations](../irreps/o2.md) · [O(2) Linear, Tensor Product & Gating](../primitives/o2_ops.md) · [O(2) Group Action & O(3)↔O(2) Alignment](../primitives/o2_alignment.md) · [Aligned Spherical Harmonic Convolution](../primitives/aligned_convolution.md)
