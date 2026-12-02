#!/usr/bin/env python3
"""Generate all tutorial figures into docs/assets/tutorials/ using real equitorch computations."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib_eqt_tutorials")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch
import numpy as np
import torch
import torch.nn as nn

from equitorch.irreps import Irreps, ChanneledIrreps, IrrepsO2, SO2RealIrreps
from equitorch.core import (
    FromEuc,
    ToEuc,
    SphericalHarmonics,
    ToSphericalGrid,
    PerIrrepLinear,
    RepresentationAction,
    representation_from_eulers,
    representation_from_matrix,
    RadialBasis,
    PolynomialCutoff,
    CosineCutoff,
    XPLORCutoff,
    TensorProduct,
    LinearO2,
    SO2Linear,
    O3ToO2Aligned,
    O2AlignedToO3,
    ScatterSum,
)
from equitorch.core.wigner_d import WignerD
from equitorch.data import load_qm9, load_mp
from equitorch.processing import prepare_edge_domain, edge_geometry, apply_graph_strain
from equitorch.nn import EdgeFrame, RadialFeatures, scalar_gradients

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 180
plt.rcParams["savefig.dpi"] = 180

OUT_DIR = Path(__file__).resolve().parents[1] / "docs" / "assets" / "tutorials"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, name: str) -> None:
    path = OUT_DIR / name
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {path.relative_to(OUT_DIR.parents[2])}")


# ---------------------------------------------------------------------------
# Chapter 1: Vis 1.1 & Vis 1.2
# ---------------------------------------------------------------------------

def make_vis_1_1() -> None:
    """Vis 1.1: 四宫格旋转交换图向量场对比（等变 vs 非等变）。"""
    _r_euc = torch.tensor(
        [
            [0.0, 0.0, 0.25],
            [0.0, 0.85, -0.45],
            [0.0, -0.85, -0.45],
        ],
        dtype=torch.float64,
    )
    # Use xy-plane projection (by rotating into xy for clear 2D quiver)
    # Build water in xy plane: O at (0, 0.2), H1 at (0.8, -0.4), H2 at (-0.8, -0.4)
    r_2d = torch.tensor(
        [
            [0.0, 0.25, 0.0],
            [0.82, -0.40, 0.0],
            [-0.82, -0.40, 0.0],
        ],
        dtype=torch.float64,
    )
    irreps_1o = Irreps("1x1o")
    from_euc = FromEuc(irreps_1o)
    to_euc = ToEuc(irreps_1o)
    x_1o = from_euc(r_2d)

    def f_equiv(feat):
        rel = feat - feat.mean(dim=0, keepdim=True)
        dist = torch.linalg.vector_norm(rel, dim=-1, keepdim=True)
        return 0.65 * rel * dist

    def f_nonequiv(feat):
        # Component-wise square in (y, z, x) -> breaks SO(3) equivariance
        return 0.75 * (feat ** 2)

    theta = torch.tensor(np.deg2rad(55.0), dtype=torch.float64)
    zero = torch.tensor(0.0, dtype=torch.float64)
    rep = representation_from_eulers(irreps_1o, theta, zero, zero)
    act = RepresentationAction(irreps_1o)

    x_rot = act(x_1o, rep)
    pos_0 = to_euc(x_1o).numpy()
    pos_r = to_euc(x_rot).numpy()

    eq_fx_then_r = to_euc(act(f_equiv(x_1o), rep)).numpy()
    eq_r_then_fx = to_euc(f_equiv(x_rot)).numpy()

    neq_fx_then_r = to_euc(act(f_nonequiv(x_1o), rep)).numpy()
    neq_r_then_fx = to_euc(f_nonequiv(x_rot)).numpy()
    fx_0_eq = to_euc(f_equiv(x_1o)).numpy()
    fx_0_neq = to_euc(f_nonequiv(x_1o)).numpy()

    fig, axes = plt.subplots(2, 2, figsize=(9.6, 8.2))
    panels = [
        (axes[0, 0], pos_0, fx_0_eq, None, "① 原始构型与向量场 $x,\\ f(x)$", "#1f77b4", None),
        (axes[0, 1], pos_r, eq_fx_then_r, None, "② 先算 $f(x)$ 再旋转 $\\rho(R)f(x)$", "#1f77b4", None),
        (axes[1, 0], pos_r, fx_0_eq * 0, None, "③ 先旋转输入 $\\rho(R)x$", "#2ca02c", None),
        (axes[1, 1], pos_r, eq_r_then_fx, eq_fx_then_r, "④ $f(\\rho(R)x)$ 对比（绿等变重合 / 红非等变偏折）", "#2ca02c", (neq_r_then_fx, neq_fx_then_r)),
    ]

    for idx, (ax, pts, vec_a, vec_ref, title, col_a, neq_pair) in enumerate(panels):
        # Draw H2O bonds
        for h in (1, 2):
            ax.plot([pts[0, 0], pts[h, 0]], [pts[0, 1], pts[h, 1]], "-", color="#9aa0a6", lw=2.2, zorder=1)
        ax.scatter(pts[0:1, 0], pts[0:1, 1], s=220, color="#d62728", edgecolor="black", zorder=3, label="O")
        ax.scatter(pts[1:, 0], pts[1:, 1], s=130, color="#f0f0f0", edgecolor="black", zorder=3, label="H")

        if idx == 0:
            ax.quiver(pts[:, 0], pts[:, 1], vec_a[:, 0], vec_a[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#1f77b4", width=0.013, label="等变 $f_{\\mathrm{eq}}(x)$", zorder=4)
            ax.quiver(pts[:, 0], pts[:, 1], fx_0_neq[:, 0], fx_0_neq[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#d62728", alpha=0.65, width=0.011, label="非等变 $x^2$", zorder=4)
        elif idx == 1:
            ax.quiver(pts[:, 0], pts[:, 1], vec_a[:, 0], vec_a[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#1f77b4", width=0.013, label="$\\rho(R)f_{\\mathrm{eq}}(x)$", zorder=4)
            ax.quiver(pts[:, 0], pts[:, 1], neq_fx_then_r[:, 0], neq_fx_then_r[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#d62728", alpha=0.65, width=0.011, label="$\\rho(R)(x^2)$", zorder=4)
        elif idx == 2:
            ax.annotate("旋转 $R = 55^\\circ$", xy=(0.75, 0.78), xytext=(-0.15, 1.02),
                        arrowprops=dict(arrowstyle="->", lw=1.8, color="#333333"), fontsize=10, ha="center")
        else:
            neq_lhs, neq_rhs = neq_pair
            ax.quiver(pts[:, 0], pts[:, 1], vec_ref[:, 0], vec_ref[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#1f77b4", width=0.016, alpha=0.5, label="$\\rho(R)f_{\\mathrm{eq}}(x)$", zorder=4)
            ax.quiver(pts[:, 0], pts[:, 1], vec_a[:, 0], vec_a[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#2ca02c", width=0.009, label="$f_{\\mathrm{eq}}(\\rho(R)x)$ (完全重合)", zorder=5)
            ax.quiver(pts[:, 0], pts[:, 1], neq_rhs[:, 0], neq_rhs[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#ff7f0e", width=0.012, alpha=0.8, label="$\\rho(R)f_{\\mathrm{neq}}(x)$", zorder=4)
            ax.quiver(pts[:, 0], pts[:, 1], neq_lhs[:, 0], neq_lhs[:, 1], angles="xy", scale_units="xy", scale=1.0, color="#d62728", width=0.012, label="$f_{\\mathrm{neq}}(\\rho(R)x)$ (严重偏折)", zorder=5)

        ax.set_xlim(-1.45, 1.45)
        ax.set_ylim(-1.35, 1.35)
        ax.set_aspect("equal")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_title(title, fontsize=10.5, pad=6)
        if idx in (0, 1, 3):
            ax.legend(loc="lower left", fontsize=8, framealpha=0.9)

    fig.suptitle("旋转交换图数值验证：等变映射两路径完全重合 vs 非等变逐分量平方偏折", fontsize=12.5, fontweight="bold", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    save_fig(fig, "vis_1_1_commuting_diagram.png")


def make_vis_1_2() -> None:
    """Vis 1.2: 等距离 4 类型手性四面体镜像不重合 3D 可视化。"""
    fig = plt.figure(figsize=(10.4, 4.5))

    d = 1.5
    s = d / np.sqrt(3.0)
    pos_orig = np.array([
        [ s,  s,  s],   # H
        [ s, -s, -s],   # F
        [-s,  s, -s],   # Cl
        [-s, -s,  s],   # Br
    ])
    M_y = np.diag([1.0, -1.0, 1.0])  # Mirror across y=0 plane
    pos_mir = pos_orig @ M_y.T

    species = [("H", "#f0f0f0", 150), ("F", "#2ca02c", 200), ("Cl", "#1f77b4", 240), ("Br", "#d62728", 270)]

    def draw_tet(ax, pts, title):
        ax.scatter([0], [0], [0], s=250, color="#333333", edgecolor="black", zorder=5)
        ax.text(0.0, 0.0, 0.23, "C", fontsize=10, fontweight="bold", ha="center", va="bottom")
        for idx, (lbl, col, sz) in enumerate(species):
            p = pts[idx]
            ax.plot([0, p[0]], [0, p[1]], [0, p[2]], color="#666666", lw=2.3, zorder=2)
            ax.scatter([p[0]], [p[1]], [p[2]], s=sz, color=col, edgecolor="black", zorder=6)
            ax.text(p[0] * 1.32, p[1] * 1.32, p[2] * 1.28, lbl, fontsize=10, fontweight="bold", ha="center", va="center")
        tri = pts[[1, 2, 3, 1]]
        ax.plot(tri[:, 0], tri[:, 1], tri[:, 2], "--", color="#999999", lw=1.1, zorder=1)
        ax.set_xlim(-1.3, 1.3)
        ax.set_ylim(-1.3, 1.3)
        ax.set_zlim(-1.3, 1.3)
        ax.view_init(elev=16, azim=18)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title(title, fontsize=11)

    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    draw_tet(ax1, pos_orig, "原手性分子 (如 L-CHFClBr)\n等键长 $d=1.5\\,$Å，顶点 $(\\pm s, \\pm s, \\pm s)$")

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    draw_tet(ax2, pos_mir, "镜面反射分子 (如 D-CHFClBr)\n镜面 $y \\mapsto -y$ 后，任意三维旋转均无法重合")

    fig.tight_layout()
    save_fig(fig, "vis_1_2_chiral_tetrahedra.png")


def make_vis_1_3() -> None:
    """Vis 1.3: 手性赝标量 chi 与 O(3) 反演宇称对比（单独成图）。"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.2))

    d = 1.5
    s = d / np.sqrt(3.0)
    pos_orig = np.array([
        [ s,  s,  s],
        [ s, -s, -s],
        [-s,  s, -s],
        [-s, -s,  s],
    ])
    M_y = np.diag([1.0, -1.0, 1.0])
    pos_mir = pos_orig @ M_y.T
    a, b, g = torch.tensor([0.7, 1.1, -0.4], dtype=torch.float64)
    D_rot = representation_from_eulers("1x1o", a, b, g)
    pos_mir_rot = ToEuc("1x1o")(RepresentationAction("1x1o")(FromEuc("1x1o")(torch.from_numpy(pos_mir)), D_rot)).numpy()

    torch.manual_seed(0)
    species_emb = torch.randn(4, 3, dtype=torch.float64).numpy()

    def calc_chi(pts: np.ndarray) -> float:
        A = pts.T @ species_emb
        return float(np.dot(np.cross(A[:, 0], A[:, 1]), A[:, 2]))

    chi_vals = [calc_chi(pos_orig), calc_chi(pos_mir), calc_chi(pos_mir_rot)]
    bond_vals = [d, d, d]
    x = np.arange(3)
    width = 0.34

    b1 = ax1.bar(x - width / 2, bond_vals, width, label="偶标量键长 $d$ ($0e$)", color="#4c72b0", edgecolor="black", alpha=0.88)
    b2 = ax1.bar(x + width / 2, chi_vals, width, label="手性描述子 $\\chi$ ($0o$)", color="#dd8452", edgecolor="black", alpha=0.9)
    ax1.axhline(0, color="black", lw=1.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(["原分子", "镜面反射", "镜像后再旋转"], fontsize=9.5)
    ax1.set_ylim(-3.15, 3.15)
    ax1.set_ylabel("标量数值", fontsize=9.5)
    ax1.set_title("键长 ($0e$) 无法分辨镜像，手性描述子 $\\chi$ ($0o$) 反号且旋转不变", fontsize=10)
    ax1.legend(loc="upper right", fontsize=8.5)
    ax1.grid(True, axis="y", linestyle=":", alpha=0.5)
    for rect in b1:
        v = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    for rect in b2:
        v = rect.get_height()
        ax1.text(rect.get_x() + rect.get_width() / 2, v + (0.10 if v >= 0 else -0.14), f"{v:+.3f}", ha="center", va="bottom" if v >= 0 else "top", fontsize=8.5, fontweight="bold")

    # Right: Compare invariant 0e vs chiral pseudoscalar 0o + equitorch parity eigenvalues
    irreps_mix = Irreps("1x0e + 1x0o + 1x1e + 1x1o")
    P_inv = -torch.eye(3, dtype=torch.float64)
    D_inv = representation_from_matrix(irreps_mix, P_inv)
    act = RepresentationAction(irreps_mix)
    ones = torch.ones(1, irreps_mix.dim, dtype=torch.float64)
    vals = act(ones, D_inv)[0].numpy()
    labels = ["$0e$\n(键长)", "$0o$\n($\\chi$)", "$1e_y$", "$1e_z$\n(轴矢量)", "$1e_x$", "$1o_y$", "$1o_z$\n(极矢量)", "$1o_x$"]
    colors = ["#2ca02c" if v > 0 else "#d62728" for v in vals]
    bars = ax2.bar(np.arange(len(vals)), vals, color=colors, edgecolor="black", alpha=0.85)
    ax2.axhline(0, color="black", lw=1.0)
    ax2.set_xticks(np.arange(len(vals)))
    ax2.set_xticklabels(labels, fontsize=8.2)
    ax2.set_ylim(-1.45, 1.45)
    ax2.set_ylabel("空间反演 $P=-I$ 特征值", fontsize=9.5)
    ax2.set_title("equitorch $O(3)$ 反演符号：$0e/1e$ 不变 vs $0o/1o$ 变号", fontsize=10)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + (0.08 if v > 0 else -0.18), f"{v:+.0f}", ha="center", fontsize=9, fontweight="bold")
    ax2.grid(True, axis="y", linestyle=":", alpha=0.5)

    fig.tight_layout()
    save_fig(fig, "vis_1_3_chi_parity.png")


# ---------------------------------------------------------------------------
# Chapter 2: Vis 2.1, Vis 2.2, Vis 2.3
# ---------------------------------------------------------------------------

def make_vis_2_1() -> None:
    """Vis 2.1: QM9 分子截断球与有向边拓扑图 + 邻接稀疏矩阵。"""
    mol = load_qm9(num=1, dtype=torch.float64)[0]
    g = prepare_edge_domain(mol, cutoff=2.8)
    pos = g["pos"].numpy()
    Z = g["atomic_numbers"].numpy()
    edge_index = g["edge_index"].numpy()
    N = pos.shape[0]

    # Center atom i=0
    center = 0
    r_cut = 2.8
    # Project onto principal plane (xy) via PCA for clean 2D view
    pos_c = pos - pos[center]
    _, _, vt = np.linalg.svd(pos_c, full_matrices=False)
    pts2d = pos_c @ vt[:2].T

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.8))
    ax = axes[0]
    circle = plt.Circle((0, 0), r_cut, color="#1f77b4", alpha=0.09, zorder=0)
    circle_edge = plt.Circle((0, 0), r_cut, color="#1f77b4", fill=False, linestyle="--", lw=1.6, zorder=1)
    ax.add_patch(circle)
    ax.add_patch(circle_edge)

    # Draw incoming edges to center atom 0
    for s, t in edge_index.T:
        if t == center:
            ax.annotate("", xy=pts2d[t], xytext=pts2d[s],
                        arrowprops=dict(arrowstyle="->", lw=1.5, color="#ff7f0e", alpha=0.85), zorder=2)
        elif s < t:
            ax.plot([pts2d[s, 0], pts2d[t, 0]], [pts2d[s, 1], pts2d[t, 1]], "-", color="#cccccc", lw=0.8, zorder=1)

    z_colors = {1: "#f5f5f5", 6: "#555555", 7: "#3050f8", 8: "#ff0d0d", 9: "#90e050"}
    z_names = {1: "H", 6: "C", 7: "N", 8: "O", 9: "F"}
    for idx in range(N):
        c = z_colors.get(int(Z[idx]), "#999999")
        sz = 260 if idx == center else (180 if Z[idx] > 1 else 100)
        ec = "#ff7f0e" if idx == center else "black"
        lw = 2.4 if idx == center else 1.0
        ax.scatter(pts2d[idx, 0], pts2d[idx, 1], s=sz, color=c, edgecolor=ec, linewidth=lw, zorder=4)
        ax.text(pts2d[idx, 0] + 0.08, pts2d[idx, 1] + 0.08, f"{z_names.get(int(Z[idx]), str(Z[idx]))}{idx}", fontsize=8.5, zorder=5)

    ax.set_xlim(-4.5, 3.3)
    ax.set_ylim(-3.3, 3.3)
    ax.set_aspect("equal")
    ax.set_title(f"QM9 分子截断球与有向边 ($r_{{\\mathrm{{cut}}}}={r_cut}\\,\\mathrm{{Å}},\\ E={edge_index.shape[1]}$)", fontsize=10.5)
    ax.set_xlabel("PCA 主平面 $u_1$ (Å)")
    ax.set_ylabel("PCA 主平面 $u_2$ (Å)")
    ax.grid(True, linestyle=":", alpha=0.45)

    ax2 = axes[1]
    adj = np.zeros((N, N))
    _, lengths = edge_geometry(g["pos"], g["edge_index"], g["unit_shifts"], g["cell"], g["batch"])
    for (s, t), dist in zip(edge_index.T, lengths.numpy()):
        adj[t, s] = dist
    masked = np.ma.masked_where(adj == 0, adj)
    im = ax2.imshow(masked, cmap="viridis_r", interpolation="nearest")
    cbar = fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    cbar.set_label("边长 $r_e$ (Å)")
    ax2.set_xlabel("发送端 `src = edge_index[0]`")
    ax2.set_ylabel("接收端 `dst = edge_index[1]`")
    ax2.set_title("邻接稀疏矩阵（无自环，$r_e \\leq r_{\\mathrm{cut}}$）", fontsize=10.5)
    ax2.set_xticks(range(0, N, 2))
    ax2.set_yticks(range(0, N, 2))

    fig.tight_layout()
    save_fig(fig, "vis_2_1_molecular_graph.png")


def make_vis_2_2() -> None:
    """Vis 2.2: 径向基波形 + 截断包络 f, f', f'' + 有无包络跨 r_cut 力跳变对比。"""
    r_cut = 5.0
    r = torch.linspace(0.2, 5.8, 500, dtype=torch.float64, requires_grad=True)

    bessel = RadialBasis(6, r_cut=r_cut, kind="bessel_sin").double()
    gauss = RadialBasis(6, r_cut=r_cut, kind="gaussian").double()
    poly = PolynomialCutoff(r_max=r_cut, p=6).double()
    cos_cut = CosineCutoff(r_max=r_cut).double()
    xplor = XPLORCutoff(r_on=3.5, r_cut=r_cut).double()

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.2))

    # Left: RadialBasis waveforms
    ax = axes[0]
    with torch.no_grad():
        yb = bessel(r[r <= r_cut])
        yg = gauss(r[r <= r_cut])
        rr = r[r <= r_cut].numpy()
        for k in range(4):
            ax.plot(rr, yb[:, k].numpy(), lw=1.6, label=f"Bessel $n={k+1}$")
        for k in range(3):
            ax.plot(rr, yg[:, k * 2].numpy(), "--", lw=1.3, alpha=0.75, label=f"Gaussian $k={k*2}$")
    ax.axvline(r_cut, color="black", linestyle=":", lw=1.2)
    ax.set_title("`RadialBasis` 基函数波形对比", fontsize=10.5)
    ax.set_xlabel("距离 $r$ (Å)")
    ax.set_ylabel("基函数值 $B_n(r)$")
    ax.legend(fontsize=7.5, ncol=2, loc="upper right")
    ax.grid(True, linestyle=":", alpha=0.45)

    # Middle: PolynomialCutoff f, f', f''
    ax2 = axes[1]
    f_poly = poly(r)
    df_poly = torch.autograd.grad(f_poly.sum(), r, create_graph=True)[0]
    d2f_poly = torch.autograd.grad(df_poly.sum(), r)[0]
    r_np = r.detach().numpy()
    ax2.plot(r_np, f_poly.detach().numpy(), lw=2.0, label="$f_{\\mathrm{poly}}(r)$ ($p=6$)")
    ax2.plot(r_np, df_poly.detach().numpy(), lw=1.8, linestyle="--", label="$f'_{\\mathrm{poly}}(r)$")
    ax2.plot(r_np, d2f_poly.detach().numpy(), lw=1.6, linestyle="-.", label="$f''_{\\mathrm{poly}}(r)$")
    with torch.no_grad():
        ax2.plot(r_np, cos_cut(r).numpy(), ":", lw=1.6, label="$f_{\\mathrm{cos}}(r)$")
        ax2.plot(r_np, xplor(r).numpy(), "-.", lw=1.3, alpha=0.8, label="$f_{\\mathrm{XPLOR}}(r)$")
    ax2.axvline(r_cut, color="#d62728", linestyle=":", lw=1.4, label="$r_{\\mathrm{cut}}=5.0$")
    ax2.set_title("截断包络及其一/二阶导数在 $r_{\\mathrm{cut}}$ 处归零", fontsize=10.5)
    ax2.set_xlabel("距离 $r$ (Å)")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(True, linestyle=":", alpha=0.45)

    # Right: Damped Bessel + Force jump without cutoff when edge leaves topology
    ax3 = axes[2]
    r_scan = torch.linspace(3.5, 5.5, 400, dtype=torch.float64, requires_grad=True)
    # Toy pseudo-energy: sum of weighted bessel basis inside r <= r_cut
    w = torch.tensor([1.0, -0.6, 0.4, -0.3, 0.2, -0.1], dtype=torch.float64)
    inside = r_scan <= r_cut
    e_no_cut = torch.where(inside, (bessel(r_scan) * w).sum(dim=-1), torch.zeros_like(r_scan))
    e_with_cut = (bessel(r_scan) * poly(r_scan).unsqueeze(-1) * w).sum(dim=-1)
    f_no_cut = -torch.autograd.grad(e_no_cut.sum(), r_scan, retain_graph=True)[0]
    f_with_cut = -torch.autograd.grad(e_with_cut.sum(), r_scan)[0]
    rs = r_scan.detach().numpy()
    # Mask step jump visually for clarity
    fn = f_no_cut.detach().numpy()
    ax3.plot(rs, fn, color="#d62728", lw=1.8, alpha=0.85, label="无包络力 $F(r)$（在 $r_{\\mathrm{cut}}$ 跳变）")
    ax3.plot(rs, f_with_cut.detach().numpy(), color="#2ca02c", lw=2.2, label="乘 `PolynomialCutoff` 后力连续归零")
    ax3.axvline(r_cut, color="black", linestyle=":", lw=1.3)
    ax3.set_title("跨过截断半径时的保守力连续性对比", fontsize=10.5)
    ax3.set_xlabel("距离 $r$ (Å)")
    ax3.set_ylabel("径向力 $-\\mathrm{d}E/\\mathrm{d}r$")
    ax3.legend(fontsize=8.5, loc="lower right")
    ax3.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "vis_2_2_radials_and_cutoffs.png")


def make_vis_2_3() -> None:
    """Vis 2.3: 等键长不同键角的几何退化反例图（平面正方形 vs 正四面体）。"""
    # Four neighbors all at distance d=1.5 around center (0,0,0)
    d = 1.5
    sq = np.array([[d, 0, 0], [-d, 0, 0], [0, d, 0], [0, -d, 0]], dtype=np.float64)
    tet = d / np.sqrt(3) * np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]], dtype=np.float64)

    sh = SphericalHarmonics(l_max=2, normalization="component", normalize_input=True).double()
    sh_sq = sh(torch.tensor(sq)).sum(dim=0).numpy()
    sh_tet = sh(torch.tensor(tet)).sum(dim=0).numpy()

    fig = plt.figure(figsize=(12.2, 4.2))
    ax1 = fig.add_subplot(1, 3, 1, projection="3d")
    ax2 = fig.add_subplot(1, 3, 2, projection="3d")
    ax3 = fig.add_subplot(1, 3, 3)

    for ax, pts, title, col in [
        (ax1, sq, "构型 A：平面正方形\n（键长均为 $1.5\\,Å$，夹角 $90^\\circ/180^\\circ$）", "#1f77b4"),
        (ax2, tet, "构型 B：正四面体\n（键长均为 $1.5\\,Å$，夹角 $109.5^\\circ$）", "#ff7f0e"),
    ]:
        ax.scatter([0], [0], [0], s=220, color="#d62728", edgecolor="black", zorder=5)
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=140, color=col, edgecolor="black", zorder=5)
        for p in pts:
            ax.plot([0, p[0]], [0, p[1]], [0, p[2]], color="#444444", lw=2.0)
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(-1.6, 1.6)
        ax.set_zlim(-1.6, 1.6)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")

    idx = np.arange(9)
    w = 0.36
    ax3.bar(idx - w / 2, np.abs(sh_sq), width=w, color="#1f77b4", label="平面正方形 $|\\sum Y^l_m|$")
    ax3.bar(idx + w / 2, np.abs(sh_tet), width=w, color="#ff7f0e", label="正四面体 $|\\sum Y^l_m|$")
    ax3.set_xticks(idx)
    ax3.set_xticklabels(["0,0", "1,-1", "1,0", "1,1", "2,-2", "2,-1", "2,0", "2,1", "2,2"], fontsize=7.5, rotation=30)
    ax3.set_ylim(0, 5.8)
    ax3.set_ylabel("$|\\sum_e Y^l_m(\\hat{\\mathbf{r}}_e)|$")
    ax3.set_title("$l=0$ 完全退化，必须靠 $l \\geq 2$ 球谐分辨", fontsize=10.5)
    ax3.legend(fontsize=8.5, loc="upper right")
    ax3.grid(True, axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.subplots_adjust(wspace=0.32)
    save_fig(fig, "vis_2_3_degenerate_angles.png")


# ---------------------------------------------------------------------------
# Chapter 3: Vis 3.1, Vis 3.2, Vis 3.3
# ---------------------------------------------------------------------------

def make_vis_3_1() -> None:
    """Vis 3.1: ToSphericalGrid 实球谐 3D 极坐标瓣图 + ChanneledIrreps 张量布局图。"""
    grid = ToSphericalGrid(Irreps(2), grid="equiangular", grid_scale=3).double()
    pts = grid.points.numpy()
    # Grid resolution: lat = 2*(L+1)*3 = 18, lon = (2*L+3)*3 = 21
    lat, lon = 18, 21

    fig = plt.figure(figsize=(13.5, 4.6))
    specs = [
        (0, "$Y^0_0$ (球对称)"),
        (1, "$Y^1_{-1} \\propto y$"),
        (2, "$Y^1_{0} \\propto z$"),
        (3, "$Y^1_{+1} \\propto x$"),
        (6, "$Y^2_{0} \\propto 2z^2-x^2-y^2$"),
    ]
    for i, (comp_idx, label) in enumerate(specs):
        ax = fig.add_subplot(1, 6, i + 1, projection="3d")
        coeff = torch.zeros(1, 9, 1, dtype=torch.float64)
        coeff[0, comp_idx, 0] = 1.0
        vals = grid(coeff)[0, :, 0].numpy()
        r = np.abs(vals).reshape(lat, lon)
        X = (r[:, :, None] * pts.reshape(lat, lon, 3))[:, :, 0]
        Y = (r[:, :, None] * pts.reshape(lat, lon, 3))[:, :, 1]
        Z = (r[:, :, None] * pts.reshape(lat, lon, 3))[:, :, 2]
        # Close periodic lon seam
        X = np.concatenate([X, X[:, :1]], axis=1)
        Y = np.concatenate([Y, Y[:, :1]], axis=1)
        Z = np.concatenate([Z, Z[:, :1]], axis=1)
        v_col = vals.reshape(lat, lon)
        v_col = np.concatenate([v_col, v_col[:, :1]], axis=1)
        norm_v = (v_col - v_col.min()) / (v_col.max() - v_col.min() + 1e-12)
        ax.plot_surface(X, Y, Z, facecolors=plt.cm.coolwarm(norm_v), rstride=1, cstride=1, linewidth=0, antialiased=True, alpha=0.92)
        lim = max(1.0, r.max())
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_zlim(-lim, lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_zticks([])
        ax.set_title(label, fontsize=9.5)

    # Panel 6: ChanneledIrreps (N, D, C) layout diagram
    ax6 = fig.add_subplot(1, 6, 6)
    ax6.axis("off")
    ax6.set_xlim(0, 10)
    ax6.set_ylim(0, 10)
    blocks = [
        (0.5, 1.4, "#4c72b0", "0e\n(1)"),
        (1.9, 3.6, "#dd8452", "1o: y,z,x\n(3)"),
        (5.5, 4.1, "#55a868", "2e: -2..+2\n(5)"),
    ]
    for c_row, y0 in enumerate([6.8, 5.2, 3.6, 2.0]):
        alpha = 1.0 - 0.15 * c_row
        for x0, w, col, txt in blocks:
            rect = patches.Rectangle((x0, y0), w, 1.1, facecolor=col, edgecolor="black", alpha=alpha)
            ax6.add_patch(rect)
            if c_row == 0:
                ax6.text(x0 + w / 2, y0 + 0.55, txt, ha="center", va="center", color="white", fontsize=7.2, fontweight="bold")
        ax6.text(0.1, y0 + 0.55, f"c={c_row}", ha="right", va="center", fontsize=7.5)
    ax6.text(5.0, 9.0, "`ChanneledIrreps`\n形状 `(N, D, C)` 内存分块", ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax6.text(5.0, 0.8, "横轴 D=dim_irreps (ir_mul)\n纵轴 C=独立通道数", ha="center", va="center", fontsize=8)

    fig.tight_layout()
    save_fig(fig, "vis_3_1_sh_and_layout.png")


def make_vis_3_2() -> None:
    """Vis 3.2: 13x13 雅可比权重矩阵热力图对比（nn.Linear vs PerIrrepLinear）。"""
    torch.manual_seed(0)
    irreps = Irreps("2x0e + 2x1o + 1x2e")  # dim = 2 + 6 + 5 = 13
    lin_std = nn.Linear(13, 13, bias=True).double()
    lin_eq = PerIrrepLinear(irreps, irreps, bias=True).double()

    x = torch.randn(13, dtype=torch.float64, requires_grad=True)
    jac_std = torch.autograd.functional.jacobian(lambda t: lin_std(t), x).detach().numpy()
    jac_eq = torch.autograd.functional.jacobian(lambda t: lin_eq(t.unsqueeze(0)).squeeze(0), x).detach().numpy()

    vmax = max(np.abs(jac_std).max(), np.abs(jac_eq).max())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6))
    tick_labels = ["$0e_0$", "$0e_1$", "$1o_{y,0}$", "$1o_{y,1}$", "$1o_{z,0}$", "$1o_{z,1}$", "$1o_{x,0}$", "$1o_{x,1}$", "$2e_{-2}$", "$2e_{-1}$", "$2e_0$", "$2e_1$", "$2e_2$"]

    for ax, mat, title in [
        (axes[0], jac_std, "普通 `nn.Linear(13, 13)` 雅可比矩阵\n（跨阶混合，破坏旋转等变性）"),
        (axes[1], jac_eq, "`PerIrrepLinear(\"2x0e + 2x1o + 1x2e\")` 雅可比矩阵\n（Schur 分块对角 + 块内 $I_{2l+1}$ 重复）"),
    ]:
        im = ax.imshow(mat, cmap="coolwarm", vmin=-vmax, vmax=vmax)
        ax.set_xticks(range(13))
        ax.set_yticks(range(13))
        ax.set_xticklabels(tick_labels, fontsize=7, rotation=45)
        ax.set_yticklabels(tick_labels, fontsize=7)
        # Draw block boundaries at 2 and 8
        for b in (1.5, 7.5):
            ax.axhline(b, color="black", lw=1.5, linestyle="--")
            ax.axvline(b, color="black", lw=1.5, linestyle="--")
        ax.set_title(title, fontsize=10)

    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.03, label="Jacobian $\\partial y_i / \\partial x_j$")
    fig.savefig(OUT_DIR / "vis_3_2_schur_jacobian.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("Saved docs/assets/tutorials/vis_3_2_schur_jacobian.png")


def make_vis_3_3() -> None:
    """Vis 3.3: Gate 数据流框图 + 球面非线性旋转畸变 vs Gate 保等变对比。"""
    from equitorch.core import Gate
    fig = plt.figure(figsize=(12.5, 4.5))

    # Left: Schematic flow of SplitIrreps + ScalarActivation + Gate
    ax0 = fig.add_subplot(1, 3, 1)
    ax0.axis("off")
    ax0.set_xlim(0, 10)
    ax0.set_ylim(0, 10)
    boxes = [
        (0.5, 7.5, 9.0, 1.6, "#e8eef5", "输入拼接特征 (如 `4x0e + 2x1o + 1x2e`)"),
        (0.5, 5.0, 2.7, 1.5, "#d4edda", "直通标量\n`1x0e`"),
        (3.6, 5.0, 2.8, 1.5, "#fff3cd", "门控标量\n`3x0e` (G=3)"),
        (6.8, 5.0, 2.7, 1.5, "#f8d7da", "高阶特征\n`2x1o + 1x2e`"),
        (0.5, 2.5, 2.7, 1.4, "#c3e6cb", "`ScalarActivation`\nSiLU(s)"),
        (3.6, 2.5, 5.9, 1.4, "#f5c6cb", "`equitorch.core.Gate(act, spec)`\n$x_{amc} \\cdot \\phi(g_{a,c})$"),
        (0.5, 0.3, 9.0, 1.4, "#d1ecf1", "拼接输出：严格保持 $O(3)$ 等变性"),
    ]
    for x, y, w, h, col, txt in boxes:
        ax0.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2", facecolor=col, edgecolor="#333333"))
        ax0.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.2)
    ax0.set_title("`SplitIrreps` + `Gate` 数据流架构", fontsize=10.5)

    # Middle & Right: Spherical function evaluated on S^2 after SiLU vs Gate under 45-deg rotation
    torch.manual_seed(1)
    grid = ToSphericalGrid(Irreps(2), grid="equiangular", grid_scale=3).double()
    _pts = grid.points  # (378, 3)
    # Show equivariance error in polar cross-section (theta=pi/2, phi in [0, 2pi])
    phis = np.linspace(0, 2 * np.pi, 240)
    dirs = torch.tensor(np.stack([np.cos(phis), np.sin(phis), np.zeros_like(phis)], axis=-1), dtype=torch.float64)
    sh = SphericalHarmonics(2, normalization="component", normalize_input=True).double()
    Y_dirs = sh(dirs)  # (240, 9)

    spec_gated = ChanneledIrreps("1x1o + 1x2e", 1)
    irr_full = Irreps("1x0e + 1x1o + 1x2e")
    x_full = torch.tensor([[0.8, 1.2, -0.3, 0.6, 0.4, -0.7, 0.5, 0.9, -0.4]], dtype=torch.float64)  # (1, 9)
    alpha = torch.tensor(np.deg2rad(60.0), dtype=torch.float64)
    z0 = torch.tensor(0.0, dtype=torch.float64)
    D = representation_from_eulers(irr_full, alpha, z0, z0)
    act = RepresentationAction(irr_full)

    # Path A: f(D x), Path B: D f(x)
    # 1) Component-wise SiLU (non-equivariant)
    y_silu_1 = torch.nn.functional.silu(act(x_full, D))
    y_silu_2 = act(torch.nn.functional.silu(x_full), D)
    # 2) Gate (equivariant)
    gate = Gate(torch.sigmoid, spec_gated).double()
    def apply_gate(t):
        s = torch.nn.functional.silu(t[:, :1])
        g = t[:, :1].expand(1, 2).unsqueeze(-1)  # (1, 2, 1)
        high = gate(t[:, 1:].unsqueeze(-1), g).squeeze(-1)
        return torch.cat([s, high], dim=-1)
    y_gate_1 = apply_gate(act(x_full, D))
    y_gate_2 = act(apply_gate(x_full), D)

    ax1 = fig.add_subplot(1, 3, 2, projection="polar")
    r_s1 = (Y_dirs @ y_silu_1[0]).numpy()
    r_s2 = (Y_dirs @ y_silu_2[0]).numpy()
    ax1.plot(phis, np.abs(r_s1), lw=2.0, color="#d62728", label="$f(D(R)x)$")
    ax1.plot(phis, np.abs(r_s2), lw=2.0, linestyle="--", color="#1f77b4", label="$D(R)f(x)$")
    ax1.set_title("逐分量 `SiLU`：两路径球面截线畸变偏离", fontsize=10)
    ax1.legend(loc="upper right", bbox_to_anchor=(1.12, 1.02), fontsize=8)

    ax2 = fig.add_subplot(1, 3, 3, projection="polar")
    r_g1 = (Y_dirs @ y_gate_1[0]).numpy()
    r_g2 = (Y_dirs @ y_gate_2[0]).numpy()
    ax2.plot(phis, np.abs(r_g1), lw=2.6, color="#2ca02c", alpha=0.65, label="$f(D(R)x)$")
    ax2.plot(phis, np.abs(r_g2), lw=1.5, linestyle="--", color="#111111", label="$D(R)f(x)$")
    ax2.set_title("`Gate` 门控：两路径球面截线严格重合", fontsize=10)
    ax2.legend(loc="upper right", bbox_to_anchor=(1.12, 1.02), fontsize=8)

    fig.tight_layout()
    save_fig(fig, "vis_3_3_gate_flow.png")


# ---------------------------------------------------------------------------
# Chapter 4: Vis 4.1, Vis 4.2, Vis 4.3
# ---------------------------------------------------------------------------

def make_vis_4_1() -> None:
    """Vis 4.1: TensorProductPlan 副本路径与 uuu/u1u/uu1 通道模式对比图。"""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    ax = axes[0]
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.set_title("`paths` (块级) $\\to$ `copy_paths` (全局副本级)", fontsize=10.5)
    # Left column: input1 copies (2x0e + 3x1o -> copies 0..4)
    in1_labels = ["0e (copy 0)", "0e (copy 1)", "1o (copy 2)", "1o (copy 3)", "1o (copy 4)"]
    in2_labels = ["0e (copy 0)", "1o (copy 1)"]
    out_labels = ["0e (copy 0)", "1o (copy 1)", "1o (copy 2)", "2e (copy 3)"]
    y_in1 = np.linspace(8.2, 1.8, 5)
    y_in2 = [6.6, 3.4]
    y_out = np.linspace(7.8, 2.2, 4)
    for y, lbl in zip(y_in1, in1_labels):
        col = "#4c72b0" if "1o" in lbl else "#bbbbbb"
        ax.add_patch(FancyBboxPatch((0.2, y - 0.4), 2.3, 0.8, boxstyle="round,pad=0.1", facecolor=col, edgecolor="black"))
        ax.text(1.35, y, lbl, ha="center", va="center", color="white" if "1o" in lbl else "black", fontsize=8)
    for y, lbl in zip(y_in2, in2_labels):
        col = "#dd8452" if "1o" in lbl else "#bbbbbb"
        ax.add_patch(FancyBboxPatch((3.8, y - 0.4), 2.2, 0.8, boxstyle="round,pad=0.1", facecolor=col, edgecolor="black"))
        ax.text(4.9, y, lbl, ha="center", va="center", color="white" if "1o" in lbl else "black", fontsize=8)
    for y, lbl in zip(y_out, out_labels):
        col = "#55a868" if "2e" in lbl else "#bbbbbb"
        ax.add_patch(FancyBboxPatch((7.4, y - 0.4), 2.3, 0.8, boxstyle="round,pad=0.1", facecolor=col, edgecolor="black"))
        ax.text(8.55, y, lbl, ha="center", va="center", color="white" if "2e" in lbl else "black", fontsize=8)
    # Highlight paths=[(1,1,2)] -> copy_paths (2,1,3), (3,1,3), (4,1,3)
    for idx_i, style in [(2, ":"), (3, "-"), (4, ":")]:
        lw = 2.5 if idx_i == 3 else 1.4
        col = "#d62728" if idx_i == 3 else "#4c72b0"
        ax.plot([2.55, 3.75], [y_in1[idx_i], y_in2[1]], linestyle=style, lw=lw, color=col)
        ax.plot([6.05, 7.35], [y_in2[1], y_out[3]], linestyle=style, lw=lw, color=col)
    ax.text(5.0, 0.6, "例：`paths=[(1,1,2)]` 展开为 `(2,1,3),(3,1,3),(4,1,3)`\n`copy_paths=[(3,1,3)]` 仅保留红色主路 ($P=1$)", ha="center", va="center", fontsize=8.5)

    ax2 = axes[1]
    ax2.axis("off")
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 10)
    ax2.set_title("`equitorch` 三种正交独立通道模式 (`mode`)", fontsize=10.5)
    modes = [
        (7.4, "`uuu`", "$(N, D_1, C) \\otimes (N, D_2, C) \\to (N, D_3, C)$", "三端 C 通道逐一对应，权重 (C, P) 或 (N, C, P)", "#e8f4f8"),
        (4.4, "`u1u`", "$(N, D_1, C) \\otimes (N, D_2) \\to (N, D_3, C)$", "第二输入单通道 (如边球谐) 广播共享给全部 C 通道", "#fef3e2"),
        (1.4, "`uu1`", "$(N, D_1, C) \\otimes (N, D_2, C) \\to (N, D_3)$", "两输入 C 通道逐一对应并求和归约为单输出通道", "#eaf5ea"),
    ]
    for y, m, shp, desc, col in modes:
        ax2.add_patch(FancyBboxPatch((0.4, y - 0.5), 9.2, 2.2, boxstyle="round,pad=0.2", facecolor=col, edgecolor="#333333"))
        ax2.text(1.1, y + 0.9, m, fontsize=10.5, fontweight="bold", va="center")
        ax2.text(2.6, y + 0.9, shp, fontsize=9, va="center", family="monospace")
        ax2.text(0.8, y + 0.1, desc, fontsize=8.5, va="center")

    fig.tight_layout()
    save_fig(fig, "vis_4_1_tp_plans_and_modes.png")


def make_vis_4_2() -> None:
    """Vis 4.2: 3x3 <-> 0e + 1e + 2e 拼图 + H2O 多轨道哈密顿矩阵槽位填充。"""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Left: 3x3 decomposition components visually shown as 3x3 heatmaps
    ax = axes[0]
    ax.axis("off")
    ax.set_title("$3\\times 3$ 笛卡尔张量正交拆解：$1o \\otimes 1o = 0e \\oplus 1e \\oplus 2e$", fontsize=10.5)
    torch.manual_seed(7)
    M = torch.randn(3, 3, dtype=torch.float64)
    M_sym = 0.5 * (M + M.T)
    M_tr = torch.trace(M) / 3.0 * torch.eye(3, dtype=torch.float64)
    M_quad = M_sym - M_tr
    M_alt = 0.5 * (M - M.T)
    mats = [(M, "原矩阵 $M$\n(9 维)"), (M_tr, "$0e$ 迹\n(1 维)"), (M_alt, "$1e$ 反对称\n(3 维)"), (M_quad, "$2e$ 四极矩\n(5 维)")]
    for idx, (mat, lbl) in enumerate(mats):
        sub = ax.inset_axes([0.01 + idx * 0.255, 0.24, 0.19, 0.52])
        sub.imshow(mat.numpy(), cmap="coolwarm", vmin=-2.0, vmax=2.0)
        sub.set_xticks([0, 1, 2])
        sub.set_yticks([0, 1, 2])
        sub.set_xticklabels(["x", "y", "z"], fontsize=7)
        sub.set_yticklabels(["x", "y", "z"], fontsize=7)
        sub.set_title(lbl, fontsize=8.5)
        if idx == 0:
            ax.text(0.228, 0.5, "=", transform=ax.transAxes, fontsize=14, fontweight="bold", ha="center", va="center")
        elif idx in (1, 2):
            ax.text(0.228 + idx * 0.255, 0.5, "+", transform=ax.transAxes, fontsize=14, fontweight="bold", ha="center", va="center")

    # Right: H2O Hamiltonian block structure (O: 2s1p -> 5 orbitals, H1/H2: 1s -> 1 orbital each => 7x7)
    ax2 = axes[1]
    labels = ["O-1s", "O-2s", "O-$p_y$", "O-$p_z$", "O-$p_x$", "$\\mathrm{H}_1$-1s", "$\\mathrm{H}_2$-1s"]
    block_ids = np.zeros((7, 7))
    # Color code by block type: 1=onsite O-O, 2=onsite H-H, 3=offsite O-H, 4=offsite H-H
    block_ids[:5, :5] = 1
    block_ids[5:6, 5:6] = 2
    block_ids[6:7, 6:7] = 2
    block_ids[:5, 5:] = 3
    block_ids[5:, :5] = 3
    block_ids[5, 6] = block_ids[6, 5] = 4
    cmap = matplotlib.colors.ListedColormap(["#4c72b0", "#55a868", "#dd8452", "#c44e52"])
    ax2.imshow(block_ids, cmap=cmap, alpha=0.82)
    for b in (4.5, 5.5):
        ax2.axhline(b, color="black", lw=1.8)
        ax2.axvline(b, color="black", lw=1.8)
    ax2.set_xticks(range(7))
    ax2.set_yticks(range(7))
    ax2.set_xticklabels(labels, fontsize=8, rotation=30)
    ax2.set_yticklabels(labels, fontsize=8)
    ax2.text(2.0, 2.0, "O–O onsite\n(5×5)", ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
    ax2.text(5.0, 2.0, "O–$\\mathrm{H}_1$\n(5×1)", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax2.text(6.0, 2.0, "O–$\\mathrm{H}_2$\n(5×1)", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
    ax2.text(2.0, 5.0, "$\\mathrm{H}_1$–O offsite (1×5)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.text(2.0, 6.0, "$\\mathrm{H}_2$–O offsite (1×5)", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax2.set_title("$\\mathrm{H_2O}$ 多轨道块填入整分子哈密顿矩阵槽位", fontsize=10.5)

    fig.tight_layout()
    save_fig(fig, "vis_4_2_rank2_and_hamiltonian.png")


def make_vis_4_3() -> None:
    """Vis 4.3: 2O x 2O 自旋块 -> Pauli 四通道 -> O(3) 自然/非自然宇称块耦合树。"""
    fig, ax = plt.subplots(figsize=(11.5, 4.4))
    ax.axis("off")
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 8)

    stages = [
        (0.3, 2.8, 2.4, 2.4, "#e8eef5", "$2O\\times 2O$ 复自旋块\n[H↑↑  H↑↓]\n[H↓↑  H↓↓]"),
        (3.3, 4.5, 2.5, 1.8, "#d4edda", "实基 $\\{I, \\sigma_y, \\sigma_z, \\sigma_x\\}$\n`spin_matrix_to_irreps`\nTRS: 仅 $c_0 I$ (`0e`) 非零"),
        (3.3, 1.5, 2.5, 1.8, "#fff3cd", "虚基 $\\{iI, i\\sigma_y, i\\sigma_z, i\\sigma_x\\}$\nTRS: $c_{y,z,x}(i\\boldsymbol{\\sigma})$ (`1e`)"),
        (6.5, 4.5, 2.4, 1.8, "#d1ecf1", "与空间轨道 $l_i \\otimes l_j$ 耦合\n自然宇称块（蓝）\n例：`0e`, `1o`, `2e`"),
        (6.5, 1.5, 2.4, 1.8, "#fde2d2", "与 `1e` 自旋耦合产生\n非自然宇称块（橙）\n例：`0o`, `1e`, `2o`, `3e`"),
        (9.5, 2.8, 2.2, 2.4, "#e2e3f5", "`irreps_to_spin_matrix`\n+ `reverse_edge_rows`\n无损还原厄米复矩阵"),
    ]
    for x, y, w, h, col, txt in stages:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.2", facecolor=col, edgecolor="#333333"))
        ax.text(x + w / 2, y + h / 2, txt, ha="center", va="center", fontsize=8.3)

    arrows = [
        ((2.75, 4.4), (3.25, 5.4)),
        ((2.75, 3.6), (3.25, 2.4)),
        ((5.85, 5.4), (6.45, 5.4)),
        ((5.85, 5.1), (6.45, 2.7)),
        ((5.85, 2.4), (6.45, 2.4)),
        ((5.85, 2.7), (6.45, 5.1)),
        ((8.95, 5.4), (9.45, 4.4)),
        ((8.95, 2.4), (9.45, 3.6)),
    ]
    for p1, p2 in arrows:
        ax.annotate("", xy=p2, xytext=p1, arrowprops=dict(arrowstyle="->", lw=1.4, color="#444444"))

    ax.set_title("含自旋 $2O\\times 2O$ 矩阵 $\\leftrightarrow$ Pauli `0e+1e` 四通道 $\\leftrightarrow$ $O(3)$ 奇偶不可约耦合流程", fontsize=11.5)
    fig.tight_layout()
    save_fig(fig, "vis_4_3_spin_pauli_tree.png")


# ---------------------------------------------------------------------------
# Chapter 5: Vis 5.1, Vis 5.2, Vis 5.3
# ---------------------------------------------------------------------------

def make_vis_5_1() -> None:
    """Vis 5.1: 圆周傅里叶谐波与 0e/0o 镜面反射图。"""
    phi = np.linspace(0, 2 * np.pi, 400)
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))

    # Left: 0e vs 0o under mirror phi -> -phi
    ax = axes[0]
    ax.axhline(0, color="#666666", linestyle="--", lw=1.4, label="反射轴 $\\phi=0$ ($y \\mapsto -y$)")
    c_x, c_y = np.cos(phi), np.sin(phi)
    ax.plot(c_x - 1.5, c_y, lw=2.2, color="#2ca02c", label="$0e$ (真标量，$+1$)")
    ax.plot(c_x + 1.5, c_y, lw=2.2, color="#d62728", label="$0o$ (赝标量，环流反向 $-1$)")
    # Tangent arrows on 0o (ccw top, cw bottom? No, reflection flips circulation!)
    ax.annotate("", xy=(1.5 - 0.3, 1.05), xytext=(1.5 + 0.3, 1.05), arrowprops=dict(arrowstyle="->", lw=2.0, color="#d62728"))
    ax.annotate("", xy=(1.5 + 0.3, -1.05), xytext=(1.5 - 0.3, -1.05), arrowprops=dict(arrowstyle="->", lw=2.0, color="#d62728"))
    ax.text(-1.5, 0, "$0e$\n反射不变", ha="center", va="center", fontsize=9.5, color="#2ca02c", fontweight="bold")
    ax.text(1.5, 0, "$0o$\n反射反号", ha="center", va="center", fontsize=9.5, color="#d62728", fontweight="bold")
    ax.set_xlim(-2.8, 2.8)
    ax.set_ylim(-1.45, 1.45)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title("零频 $m=0$：`0e` 与 `0o` 的镜面反射行为", fontsize=10.5)
    ax.legend(loc="upper center", fontsize=8)

    # Middle: cos(m*phi) even under phi -> -phi
    ax2 = axes[1]
    for m, col in [(1, "#1f77b4"), (2, "#ff7f0e"), (3, "#2ca02c")]:
        ax2.plot(phi - np.pi, np.cos(m * (phi - np.pi)), lw=1.8, color=col, label=f"$\\cos({m}\\phi)$ (偶)")
    ax2.axvline(0, color="black", linestyle="--", lw=1.2)
    ax2.set_title("正频余弦分量（$M_m$ 特征值 $+1$）", fontsize=10.5)
    ax2.set_xlabel("方位角 $\\phi \\in [-\\pi, \\pi]$")
    ax2.legend(fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.45)

    # Right: sin(m*phi) odd under phi -> -phi
    ax3 = axes[2]
    for m, col in [(1, "#1f77b4"), (2, "#ff7f0e"), (3, "#2ca02c")]:
        ax3.plot(phi - np.pi, np.sin(m * (phi - np.pi)), lw=1.8, color=col, label=f"$\\sin({m}\\phi)$ (奇)")
    ax3.axvline(0, color="black", linestyle="--", lw=1.2)
    ax3.set_title("正频正弦分量（$M_m$ 特征值 $-1$）", fontsize=10.5)
    ax3.set_xlabel("方位角 $\\phi \\in [-\\pi, \\pi]$")
    ax3.legend(fontsize=8.5)
    ax3.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "vis_5_1_o2_circle_harmonics.png")


def make_vis_5_2() -> None:
    """Vis 5.2: 复平面旋转缩放与 2x2 实分块矩阵对照图。"""
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.3))

    ax = axes[0]
    z = 1.0 + 0.4j
    w = 0.85 + 0.65j
    wz = w * z
    ax.axhline(0, color="#888888", lw=0.8)
    ax.axvline(0, color="#888888", lw=0.8)
    ax.annotate("", xy=(z.real, z.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.3, color="#1f77b4"))
    ax.text(z.real + 0.05, z.imag + 0.05, "$z = x_c + i x_s$", color="#1f77b4", fontsize=10)
    ax.annotate("", xy=(wz.real, wz.imag), xytext=(0, 0), arrowprops=dict(arrowstyle="->", lw=2.3, color="#d62728"))
    ax.text(wz.real + 0.05, wz.imag + 0.05, "$w z = (u+iv)(x_c+ix_s)$", color="#d62728", fontsize=10)
    ang = np.linspace(np.angle(z), np.angle(wz), 40)
    ax.plot(0.55 * np.cos(ang), 0.55 * np.sin(ang), color="#2ca02c", lw=1.8)
    ax.text(0.42, 0.36, "$\\alpha=\\arg w$", color="#2ca02c", fontsize=9.5)
    ax.set_xlim(-0.3, 1.55)
    ax.set_ylim(-0.2, 1.35)
    ax.set_aspect("equal")
    ax.grid(True, linestyle=":", alpha=0.45)
    ax.set_xlabel("实部 / $\\cos$ 分量")
    ax.set_ylabel("虚部 / $\\sin$ 分量")
    ax.set_title("$SO(2)$ 等变线性 = 复平面旋转缩放 ($B_m \\neq 0$)", fontsize=10.5)

    ax2 = axes[1]
    torch.manual_seed(0)
    so2_spec = ChanneledIrreps(SO2RealIrreps("1x1"), 4)
    so2_lin = SO2Linear(so2_spec, so2_spec, bias=False).double()
    W = so2_lin.weights.detach().reshape(8, 4)
    Wu, Wv = W[:4].numpy(), W[4:].numpy()
    mat_real = np.block([[Wu, -Wv], [Wv, Wu]])
    im = ax2.imshow(mat_real, cmap="coolwarm", vmin=-np.abs(mat_real).max(), vmax=np.abs(mat_real).max())
    ax2.axhline(3.5, color="black", lw=1.8, linestyle="--")
    ax2.axvline(3.5, color="black", lw=1.8, linestyle="--")
    ax2.set_xticks([1.5, 5.5])
    ax2.set_xticklabels(["输入 $\\cos$ ($c$)", "输入 $\\sin$ ($s$)"])
    ax2.set_yticks([1.5, 5.5])
    ax2.set_yticklabels(["输出 $\\cos$ ($c$)", "输出 $\\sin$ ($s$)"])
    ax2.text(1.5, 1.5, "$W_u$", ha="center", va="center", fontsize=12, fontweight="bold")
    ax2.text(5.5, 1.5, "$-W_v$\n($O(2)$ 下为 0)", ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax2.text(1.5, 5.5, "$+W_v$\n($O(2)$ 下为 0)", ha="center", va="center", fontsize=9.5, fontweight="bold")
    ax2.text(5.5, 5.5, "$W_u$", ha="center", va="center", fontsize=12, fontweight="bold")
    ax2.set_title("等价实分块矩阵 $(W_u, -W_v; W_v, W_u)$", fontsize=10.5)
    fig.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)

    fig.tight_layout()
    save_fig(fig, "vis_5_2_so2_complex_vs_real.png")


def make_vis_5_3() -> None:
    """Vis 5.3: 局部架球谐坍缩 + (l,m) 金字塔 mmax 截断掩码 + L=1..5 耗时与参数量曲线。"""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4))

    # Left: SphericalHarmonics before vs after edge alignment (collapse to m=0)
    L = 4
    sh = SphericalHarmonics(L, normalization="component", normalize_input=True).double()
    ev = torch.tensor([[1.2, -0.7, 0.9]], dtype=torch.float64)
    y_glob = sh(ev)  # (1, 25)
    calc = WignerD(L, irreps=sh.so3_irreps).double()
    frame = EdgeFrame(sh.so3_irreps, mmax=L, reference="smooth", inverse_rescale=False, compute_dtype=torch.float64).double()
    D_fwd, _ = frame(ev, calc)
    y_loc = torch.bmm(D_fwd, y_glob.unsqueeze(-1)).squeeze(-1)

    grid_glob = np.full((L + 1, 2 * L + 1), np.nan)
    grid_loc = np.full((L + 1, 2 * L + 1), np.nan)
    idx = 0
    for degree in range(L + 1):
        for m in range(-degree, degree + 1):
            grid_glob[degree, L + m] = abs(y_glob[0, idx].item())
            grid_loc[degree, L + m] = abs(y_loc[0, idx].item())
            idx += 1

    ax0 = axes[0]
    im0 = ax0.imshow(np.hstack([grid_glob, np.full((L + 1, 1), np.nan), grid_loc]), cmap="YlGnBu", vmin=0)
    ax0.set_yticks(range(L + 1))
    ax0.set_yticklabels([f"$l={degree}$" for degree in range(L + 1)])
    ax0.set_xticks([L, 2 * L + 1 + L])
    ax0.set_xticklabels(["全局系 $Y^l_m(\\hat{\\mathbf{r}}_e)$", "局部对齐后 $D(R_e)Y^l_m$"])
    ax0.set_title("对齐后球谐坍缩到 $m=0$ 中轴", fontsize=10.5)
    fig.colorbar(im0, ax=ax0, fraction=0.046, pad=0.04, label="$|Y^l_m|$")

    # Middle: (l, m) pyramid with mmax=1 retention mask
    ax1 = axes[1]
    M_cut = 1
    mask = np.full((L + 1, 2 * L + 1), np.nan)
    for degree in range(L + 1):
        for m in range(-degree, degree + 1):
            mask[degree, L + m] = 1.0 if abs(m) <= M_cut else 0.25
    ax1.imshow(mask, cmap="RdYlGn", vmin=-0.1, vmax=1.2)
    for degree in range(L + 1):
        for m in range(-degree, degree + 1):
            txt = f"{m:+d}" if m != 0 else "0"
            ax1.text(L + m, degree, txt, ha="center", va="center", fontsize=8.5,
                     color="white" if abs(m) <= M_cut else "#444444",
                     fontweight="bold" if abs(m) <= M_cut else "normal")
    rect = patches.Rectangle((L - M_cut - 0.5, -0.5), 2 * M_cut + 1, L + 1, fill=False, edgecolor="#d62728", lw=2.2)
    ax1.add_patch(rect)
    ax1.set_yticks(range(L + 1))
    ax1.set_yticklabels([f"$l={degree}$" for degree in range(L + 1)])
    ax1.set_xticks(range(2 * L + 1))
    ax1.set_xticklabels([str(m) for m in range(-L, L + 1)], fontsize=8)
    ax1.set_xlabel("磁量子数 $m$")
    ax1.set_title("$(l, m)$ 金字塔与 `mmax=1` 保留区（红框）", fontsize=10.5)

    # Right: Measured forward+backward runtime & param count for L=1..5
    ax2 = axes[2]
    Ls = [1, 2, 3, 4, 5]
    C = 16
    E_edges = 256
    t_tp, t_full_o2, t_m1_o2 = [], [], []
    for L_val in Ls:
        irr = Irreps(L_val)
        spec = ChanneledIrreps(irr, C)
        x = torch.randn(E_edges, irr.dim, C, requires_grad=True)
        ev_b = torch.randn(E_edges, 3)
        sh_b = SphericalHarmonics(L_val)
        y_b = sh_b(ev_b)
        tp = TensorProduct(spec, irr, spec, mode="u1u")
        calc_b = WignerD(L_val, irreps=irr)
        for mode_name, lst, M_use in [("tp", t_tp, None), ("full", t_full_o2, L_val), ("m1", t_m1_o2, 1)]:
            if mode_name != "tp":
                fr = EdgeFrame(irr, mmax=M_use, reference="smooth", inverse_rescale=False)
                to2 = O3ToO2Aligned(spec, mmax=M_use)
                to3 = O2AlignedToO3(spec, mmax=M_use)
                o2_irr = IrrepsO2(" + ".join(f"{len([1 for _, ir in irr if ir.l >= m])}x{m}" for m in range(M_use + 1)))
                lin = LinearO2(ChanneledIrreps(o2_irr, C), ChanneledIrreps(o2_irr, C))
            # warmup + measure 5 iters
            for it in range(6):
                if it == 1:
                    t0 = time.perf_counter()
                if mode_name == "tp":
                    out = tp(x, y_b)
                else:
                    df, di = fr(ev_b, calc_b)
                    out = to3(lin(to2(x, df)), di)
                _g = torch.autograd.grad(out.square().sum(), x, retain_graph=True)[0]
            dt = (time.perf_counter() - t0) / 5.0 * 1e3
            lst.append(dt)

    ax2.plot(Ls, t_tp, "o-", lw=2.0, color="#d62728", label="全局 `TensorProduct` (u1u)")
    ax2.plot(Ls, t_full_o2, "s-", lw=2.0, color="#1f77b4", label="边对齐 `mmax=L` ($O(L^3)$)")
    ax2.plot(Ls, t_m1_o2, "^-", lw=2.0, color="#2ca02c", label="边对齐 `mmax=1` ($O(L^2 M)$)")
    ax2.set_yscale("log")
    ax2.set_xticks(Ls)
    ax2.set_xlabel("最高角动量 $L$")
    ax2.set_ylabel("单层前向+反向耗时 (ms, $E=256, C=16$)")
    ax2.set_title("实测单层计算耗时随 $L$ 增长对比", fontsize=10.5)
    ax2.legend(fontsize=8)
    ax2.grid(True, which="both", linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "vis_5_3_alignment_mmax_perf.png")


# ---------------------------------------------------------------------------
# Chapter 6: Vis 6.1 & 6.2, Vis 6.3
# ---------------------------------------------------------------------------

def make_vis_6_1() -> None:
    """Vis 6.1 & 6.2: 3x3 二维周期晶格多镜像边 S_e 与截断圆示意图。"""
    fig, ax = plt.subplots(figsize=(6.8, 6.5))
    a1 = np.array([2.4, 0.0])
    a2 = np.array([0.4, 2.2])
    r0 = np.array([0.7, 0.9])   # Atom i
    r1 = np.array([1.9, 1.3])   # Atom j
    r_cut = 2.55

    # Draw 3x3 cells S in {-1, 0, 1}^2
    for s1 in (-1, 0, 1):
        for s2 in (-1, 0, 1):
            origin = s1 * a1 + s2 * a2
            corners = np.array([origin, origin + a1, origin + a1 + a2, origin + a2, origin])
            is_home = (s1 == 0 and s2 == 0)
            ax.plot(corners[:, 0], corners[:, 1],
                    linestyle="-" if is_home else "--",
                    lw=2.0 if is_home else 1.0,
                    color="#111111" if is_home else "#9aa0a6")
            ax.text(origin[0] + 0.15, origin[1] + 0.12, f"$\\mathbf{{S}}=({s1},{s2})$",
                    fontsize=7.5, color="#333333" if is_home else "#888888")
            p0 = r0 + origin
            p1 = r1 + origin
            ax.scatter([p0[0]], [p0[1]], s=130 if is_home else 75, color="#1f77b4", alpha=1.0 if is_home else 0.45, edgecolor="black", zorder=4)
            ax.scatter([p1[0]], [p1[1]], s=130 if is_home else 75, color="#dd8452", alpha=1.0 if is_home else 0.45, edgecolor="black", zorder=4)
            for p, lbl in [(p0, "i"), (p1, "j")]:
                dist = np.linalg.norm(p - r0)
                if 1e-6 < dist <= r_cut:
                    col = "#d62728" if lbl == "i" else "#2ca02c"
                    ax.annotate("", xy=p, xytext=r0, arrowprops=dict(arrowstyle="->", lw=1.8, color=col), zorder=3)
                    mid = 0.5 * (r0 + p)
                    tag = f"{lbl} ({s1},{s2})"
                    ax.text(mid[0], mid[1] + 0.08, tag, fontsize=7.5, color=col, ha="center", fontweight="bold",
                            bbox=dict(boxstyle="round,pad=0.1", facecolor="white", alpha=0.75, edgecolor="none"))

    circ = plt.Circle(r0, r_cut, color="#1f77b4", alpha=0.07, zorder=0)
    circ_e = plt.Circle(r0, r_cut, color="#1f77b4", fill=False, linestyle="-.", lw=1.6, zorder=1)
    ax.add_patch(circ)
    ax.add_patch(circ_e)
    ax.text(r0[0] + 0.12, r0[1] - 0.25, "中心原子 $i$", fontsize=9, fontweight="bold", color="#1f77b4",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="white", alpha=0.85, edgecolor="none"))
    ax.set_xlim(-2.6, 5.6)
    ax.set_ylim(-2.4, 4.6)
    ax.set_aspect("equal")
    ax.set_title("周期晶格多镜像邻居图：同一 $(i,j)$ 不同 $\\mathbf{S}_e$（含红线 $i\\to i$ 自镜像边）", fontsize=10.5)
    ax.set_xlabel("$x$ (Å)")
    ax.set_ylabel("$y$ (Å)")
    save_fig(fig, "vis_6_1_pbc_multi_image.png")


def make_vis_6_3() -> None:
    """Vis 6.3: 晶胞虚应变变形图 + 实测 E(eps_xx) 曲线与 AD 应力切线验证图。"""
    mp0 = load_mp(num=1, dtype=torch.float64)[0]
    g0 = prepare_edge_domain(mp0, cutoff=5.0)

    # Simple 2-layer periodic O(2) potential with nonzero l>0 features
    class DemoPeriodicModel(nn.Module):
        def __init__(self, channels=6, mmax=1, r_cut=5.0):
            super().__init__()
            self.o3_spec = ChanneledIrreps("1x0e + 1x1o + 1x2e", channels)
            self.radial = RadialFeatures(
                RadialBasis(8, r_cut=r_cut, kind="bessel_sin"),
                PolynomialCutoff(r_max=r_cut, p=6),
            )
            self.wigner = WignerD(2, irreps=self.o3_spec.irreps)
            self.frame = EdgeFrame(self.o3_spec.irreps, mmax=mmax, reference="smooth", inverse_rescale=False, compute_dtype=torch.float64)
            self.to_o2 = O3ToO2Aligned(self.o3_spec, mmax=mmax, o2=True)
            self.to_o3 = O2AlignedToO3(self.o3_spec, mmax=mmax, o2=True)
            o2_spec = ChanneledIrreps(self.to_o2.irreps_o2, channels)
            self.lin1 = LinearO2(o2_spec, o2_spec)
            self.lin2 = LinearO2(o2_spec, o2_spec)
            self.scatter = ScatterSum()
            self.edge_w = nn.Linear(8, channels, bias=False)
            self.out = nn.Linear(channels, 1, bias=False)

        def forward(self, pos, cell, batch, edge_index, unit_shifts):
            N = pos.shape[0]
            vec, length = edge_geometry(pos, edge_index, unit_shifts, cell, batch)
            rad = self.radial(length)
            env = torch.nn.functional.silu(self.edge_w(rad))  # (E, C)
            D_fwd, D_inv = self.frame(vec, self.wigner)
            # Layer 1: local m=0 radial seed -> O3 node features (0e+1o+2e)
            seed_o2 = pos.new_zeros(vec.shape[0], self.to_o2.irreps_o2.dim, env.shape[-1])
            seed_o2[:, :3, :] = env.unsqueeze(1)
            h1 = self.scatter(self.to_o3(self.lin1(seed_o2), D_inv), edge_index, num_nodes=N)
            # Layer 2: edge-aligned O(2) with nonzero m=1 -> O3 -> scalar energy
            m2 = self.lin2(self.to_o2(h1[edge_index[0]], D_fwd)) * env.unsqueeze(1)
            h2 = h1 + self.scatter(self.to_o3(m2, D_inv), edge_index, num_nodes=N)
            return self.out(h2[:, 0, :]).sum()

    torch.manual_seed(0)
    model = DemoPeriodicModel().double()
    pos0 = g0["pos"].detach().clone().requires_grad_(True)
    cell0 = g0["cell"].unsqueeze(0).detach().clone()
    disp = torch.zeros(1, 3, 3, dtype=torch.float64, requires_grad=True)
    pos_d, cell_d = apply_graph_strain(pos0, disp, g0["batch"], cell=cell0)
    E0 = model(pos_d, cell_d, g0["batch"], g0["edge_index"], g0["unit_shifts"])
    _, g_disp = scalar_gradients(E0, (pos0, disp), create_graph=False)
    slope_ad = g_disp[0, 0, 0].item()

    eps_vals = np.linspace(-0.04, 0.04, 41)
    energies = []
    with torch.no_grad():
        for e_xx in eps_vals:
            d = torch.zeros(1, 3, 3, dtype=torch.float64)
            d[0, 0, 0] = float(e_xx)
            p_s, c_s = apply_graph_strain(pos0, d, g0["batch"], cell=cell0)
            energies.append(model(p_s, c_s, g0["batch"], g0["edge_index"], g0["unit_shifts"]).item())
    energies = np.array(energies)
    e0_val = E0.item()

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))
    ax = axes[0]
    # 2D schematic of cell under uniaxial eps_xx = +0.18
    cell_orig = np.array([[0, 0], [2.4, 0], [2.8, 2.0], [0.4, 2.0], [0, 0]])
    F_str = np.array([[1.18, 0.0], [0.0, 1.0]])
    cell_def_2d = cell_orig @ F_str
    atoms_orig = np.array([[0.7, 0.6], [1.8, 1.3]])
    atoms_def = atoms_orig @ F_str
    ax.plot(cell_orig[:, 0], cell_orig[:, 1], "--", color="#888888", lw=1.6, label="原晶胞 $\\mathbf{A}$")
    ax.plot(cell_def_2d[:, 0], cell_def_2d[:, 1], "-", color="#1f77b4", lw=2.2, label="形变晶胞 $\\mathbf{A}(\\mathbf{I}+\\boldsymbol{\\varepsilon})$")
    ax.scatter(atoms_orig[:, 0], atoms_orig[:, 1], s=110, color="#aaaaaa", edgecolor="black")
    ax.scatter(atoms_def[:, 0], atoms_def[:, 1], s=140, color="#d62728", edgecolor="black", label="仿射移动原子")
    for a0, a1 in zip(atoms_orig, atoms_def):
        ax.annotate("", xy=a1, xytext=a0, arrowprops=dict(arrowstyle="->", lw=1.6, color="#2ca02c"))
    ax.set_xlim(-0.2, 3.5)
    ax.set_ylim(-0.3, 2.4)
    ax.set_aspect("equal")
    ax.set_title("单轴虚应变 $\\varepsilon_{xx}$ 下晶胞与原子协同仿射变形", fontsize=10.5)
    ax.legend(loc="upper left", fontsize=8.5)
    ax.grid(True, linestyle=":", alpha=0.45)

    ax2 = axes[1]
    ax2.plot(eps_vals, energies, "o-", ms=3.5, lw=2.0, color="#1f77b4", label="网络总能量 $E(\\varepsilon_{xx})$")
    tangent = e0_val + slope_ad * eps_vals
    ax2.plot(eps_vals, tangent, "--", lw=2.0, color="#d62728", label=f"AD 切线 $E(0) + \\Omega\\sigma_{{xx}}\\varepsilon_{{xx}}$\n(斜率 $\\Omega\\sigma_{{xx}} = {slope_ad:.4f}$)")
    ax2.scatter([0.0], [e0_val], s=70, color="#d62728", zorder=5)
    ax2.set_xlabel("单轴应变 $\\varepsilon_{xx}$")
    ax2.set_ylabel("总势能 $E$ (arb. unit)")
    ax2.set_title("自动微分应力 $\\sigma_{xx}$ 与势能曲线切线斜率严格吻合", fontsize=10.5)
    ax2.legend(fontsize=8.5)
    ax2.grid(True, linestyle=":", alpha=0.45)

    fig.tight_layout()
    save_fig(fig, "vis_6_3_virtual_strain_stress.png")


def main() -> None:
    make_vis_1_1()
    make_vis_1_2()
    make_vis_1_3()
    make_vis_2_1()
    make_vis_2_2()
    make_vis_2_3()
    make_vis_3_1()
    make_vis_3_2()
    make_vis_3_3()
    make_vis_4_1()
    make_vis_4_2()
    make_vis_4_3()
    make_vis_5_1()
    make_vis_5_2()
    make_vis_5_3()
    make_vis_6_1()
    make_vis_6_3()


if __name__ == "__main__":
    main()
