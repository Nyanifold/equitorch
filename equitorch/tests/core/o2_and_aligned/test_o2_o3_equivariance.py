"""O(3) -> O(2) 局部对齐、*O2 原语与 Section 7 权重转换定理完整测试矩阵。"""

from __future__ import annotations

import math
import pytest
import torch

from equitorch import (
    ChanneledIrreps,
    FullTensorProductO2,
    GateO2,
    Irreps,
    IrrepsO2,
    LinearO2,
    NormO2,
    O2AlignedToO3,
    O2ToO3,
    O3ToO2,
    O3ToO2Aligned,
    RepresentationAction,
    RepresentationActionO2,
    RepresentationMatrix,
    RepresentationMatrixO2,
    Separable,
    SphericalHarmonics,
    SplitIrreps,
    TensorProduct,
    TensorProductO2,
)
from equitorch.core import representation_from_vector
from equitorch.irreps import IrrepsRoutingPlan
from equitorch.core.rotation import build_edge_quaternion, _quaternion_to_rotation_matrix


def _random_o2_matrices(batch: int, *, reflect: bool | None, dtype=torch.float64):
    angles = torch.rand(batch, dtype=dtype) * (2.0 * math.pi)
    c, s = torch.cos(angles), torch.sin(angles)
    if reflect is None:
        signs = torch.where(
            torch.rand(batch) < 0.5,
            -torch.ones(batch, dtype=dtype),
            torch.ones(batch, dtype=dtype),
        )
    elif reflect:
        signs = -torch.ones(batch, dtype=dtype)
    else:
        signs = torch.ones(batch, dtype=dtype)
    row0 = torch.stack([c, -signs * s], dim=-1)
    row1 = torch.stack([s, signs * c], dim=-1)
    return torch.stack([row0, row1], dim=-2)


def _random_o3_matrices(batch: int, *, reflect: bool | None, dtype=torch.float64):
    A = torch.randn(batch, 3, 3, dtype=dtype)
    Q, R = torch.linalg.qr(A)
    diag = torch.diagonal(R, dim1=-2, dim2=-1)
    Q = Q * torch.where(diag < 0, -1.0, 1.0).unsqueeze(-2)
    det = torch.det(Q)
    if reflect is True:
        flip = det > 0
        Q = torch.where(flip.unsqueeze(-1).unsqueeze(-1), -Q, Q)
    elif reflect is False:
        flip = det < 0
        Q = torch.where(flip.unsqueeze(-1).unsqueeze(-1), -Q, Q)
    else:
        # 一半保留正交反射，一半取反确保同时含 +1 / -1
        half = batch // 2
        if half > 0:
            det_first = torch.det(Q[:half])
            Q[:half] = torch.where(
                (det_first > 0).unsqueeze(-1).unsqueeze(-1), -Q[:half], Q[:half]
            )
    return Q


def _full_o3_matrix(o3_ir: Irreps, R: torch.Tensor) -> torch.Tensor:
    rep = RepresentationMatrix(o3_ir).to(dtype=R.dtype, device=R.device)(R)
    act = RepresentationAction(o3_ir)
    D = o3_ir.dim
    eye = torch.eye(D, dtype=R.dtype, device=R.device)
    # apply act to each basis column e_j across batch
    cols = [act(eye[j].expand(*R.shape[:-2], D), rep) for j in range(D)]
    return torch.stack(cols, dim=-1)


def _equivariant_l2_error(a: torch.Tensor, b: torch.Tensor, *, channeled: bool) -> float:
    """遵循 dev-docs/08-testing-spec.md：等变维上使用 2-norm，再对 batch/channel 求均值。"""
    diff = a - b
    if channeled:
        # (..., D, C) -> norm over D, mean over batch & C
        return float(torch.linalg.vector_norm(diff, ord=2, dim=-2).mean().item())
    return float(torch.linalg.vector_norm(diff, ord=2, dim=-1).mean().item())


# ---------------------------------------------------------------------------
# 10.2 表示层解析、前缀糖、ChanneledIrreps、Routing、SplitIrreps 与非法混用拦截
# ---------------------------------------------------------------------------


@pytest.mark.equivariance
def test_irreps_o2_parsing_prefixes_and_invalid_mixing():
    so2_plain = IrrepsO2("4x0 + 3x1 + 2x2")
    assert not so2_plain.has_parity
    assert so2_plain == IrrepsO2("so2:4x0 + 3x1 + 2x2")

    o2_auto = IrrepsO2("4x0e + 2x0o + 3x1 + 2x2")
    assert o2_auto.has_parity
    assert o2_auto.get_mul(0, 1) == 4
    assert o2_auto.get_mul(0, -1) == 2
    assert o2_auto.get_mul(0) == 6

    o2_no_zero = IrrepsO2("o2:3x1 + 2x2")
    so2_no_zero = IrrepsO2("so2:3x1 + 2x2")
    assert o2_no_zero.has_parity and not so2_no_zero.has_parity
    assert o2_no_zero != so2_no_zero
    assert repr(o2_no_zero).startswith("o2:")

    # ChanneledIrreps 四群与前缀自动推断
    ci_o2 = ChanneledIrreps("o2:2x0e + 1x0o + 3x1", 8)
    assert isinstance(ci_o2.irreps, IrrepsO2) and ci_o2.irreps.has_parity
    ci_o2_explicit = ChanneledIrreps("2x0e + 3x1", 8, group="O2")
    assert ci_o2_explicit.irreps == IrrepsO2("o2:2x0e + 3x1")
    ci_o3 = ChanneledIrreps("2x0e + 3x1o", 4, group="O3")
    assert ci_o3.irreps == Irreps("2x0e + 3x1o")

    # 非法混用、O(2) 裸 0 与越界拦截
    for bad in ("0 + 0e", "so2:0e + 1", "o2:4x0 + 3x1", "o2:0", "o2:2x1e", "1o"):
        with pytest.raises(ValueError):
            IrrepsO2(bad)
    with pytest.raises(ValueError):
        IrrepsO2("2x0 + 3x1", o2=True)
    with pytest.raises(ValueError):
        IrrepsO2([(2, 0), (3, 1)], o2=True)
    with pytest.raises(ValueError):
        ChanneledIrreps("2x0 + 3x1", 8, group="O2")

    with pytest.raises(ValueError):
        IrrepsO2("o2:1x0e") + IrrepsO2("so2:1x0")
    with pytest.raises(ValueError):
        ChanneledIrreps("2x0e + 1x1", 4, group="SO2")
    with pytest.raises(ValueError):
        ChanneledIrreps("2x0e + 1x1o", 4, group="SO3")
    with pytest.raises(ValueError):
        LinearO2("o2:2x0e + 2x1", "o2:2x0e + 2x1", mixing="complex")
    with pytest.raises(ValueError):
        LinearO2("o2:2x1", "so2:2x1")
    with pytest.raises(ValueError):
        GateO2(None, "o2:2x0e + 2x1", mode="complex")
    with pytest.raises(ValueError):
        NormO2("o2:2x0o + 2x1", kind="layer", center=True)


@pytest.mark.equivariance
def test_routing_split_and_separable_on_o2():
    ir_in = ChanneledIrreps("o2:2x0e + 1x0o + 3x1", 4)
    ir_out = ChanneledIrreps("o2:1x0e + 2x0o + 2x1", 4)
    plan = IrrepsRoutingPlan(ir_in, ir_out)
    assert len(plan.source_indices) == 1 + 1 + 2 * 2

    with pytest.raises(ValueError):
        IrrepsRoutingPlan("o2:2x0e + 1x1", "so2:2x0 + 1x1")

    splitter = SplitIrreps("o2:2x0e + 1x0o + 3x1", [1, -1])
    x = torch.randn(5, splitter.input_dim, dtype=torch.float64)
    a, b = splitter(x)
    assert a.shape == (5, 2) and b.shape == (5, 1 + 6)
    assert splitter.irreps_out[0] == IrrepsO2("o2:2x0e")
    assert splitter.irreps_out[1] == IrrepsO2("o2:1x0o + 3x1")

    sep = Separable(
        ir_in,
        [1, -1],
        [
            torch.nn.SiLU(),
            LinearO2(
                ChanneledIrreps("o2:1x0o + 3x1", 4),
                ChanneledIrreps("o2:1x0o + 3x1", 4),
                bias=False,
            ),
        ],
    ).double()
    x_c = torch.randn(3, ir_in.irreps.dim, 4, dtype=torch.float64)
    y_c = sep(x_c)
    assert y_c.shape == x_c.shape


# ---------------------------------------------------------------------------
# 10.3 RepresentationMatrixO2 & 独立 *O2 原语 O(2) 等变性（含反向梯度）
# ---------------------------------------------------------------------------


@pytest.mark.equivariance
def test_representation_o2_homomorphism_and_so2_guard():
    irreps = IrrepsO2("o2:2x0e + 3x0o + 2x1 + 2x2")
    rep = RepresentationMatrixO2(irreps)
    act = RepresentationActionO2(irreps)
    Q1 = _random_o2_matrices(6, reflect=True)
    Q2 = _random_o2_matrices(6, reflect=None)
    D1 = rep(Q1)
    D2 = rep(Q2)
    D12 = rep(torch.matmul(Q1, Q2))
    assert torch.allclose(torch.matmul(D1, D2), D12, atol=1e-12)
    eye = torch.eye(irreps.dim, dtype=torch.float64).expand_as(D1)
    assert torch.allclose(torch.matmul(D1.transpose(-1, -2), D1), eye, atol=1e-12)

    x = torch.randn(6, irreps.dim, dtype=torch.float64)
    assert torch.allclose(act(x, Q1), torch.matmul(D1, x.unsqueeze(-1)).squeeze(-1), atol=1e-12)

    with pytest.raises(ValueError):
        RepresentationMatrixO2("so2:2x0 + 2x1")(Q1)


@pytest.mark.equivariance
@pytest.mark.parametrize("reflect", [False, True])
def test_o2_primitives_equivariance_and_backward(reflect):
    """变换律声明：
    - x: O(2) IrrepsO2 ("2x0e + 2x0o + 2x1 + 1x2")，按 rho^{O(2)}(Q) 变换
    - 外部权重 / gates(0e): O(2) 不变标量 (0e)
    - 输出 y 与输入梯度 dL/dx: 按 rho^{O(2)}(Q) 协变
    """
    dtype = torch.float64
    B, C = 5, 3
    ir_in = ChanneledIrreps("o2:2x0e + 2x0o + 2x1 + 1x2", C)
    ir_out = ChanneledIrreps("o2:3x0e + 2x0o + 2x1 + 1x2", C)
    Q = _random_o2_matrices(B, reflect=reflect, dtype=dtype)
    act_in = RepresentationActionO2(ir_in)
    act_out = RepresentationActionO2(ir_out)

    lin = LinearO2(ir_in, ir_out).to(dtype=dtype)
    tp = TensorProductO2(ir_in, ir_in, ir_out).to(dtype=dtype)
    ftp = FullTensorProductO2(
        ChanneledIrreps("o2:1x0e + 1x0o + 1x1", C),
        ChanneledIrreps("o2:1x0e + 1x0o + 1x1", C),
    ).to(dtype=dtype)
    act_ftp = RepresentationActionO2(ChanneledIrreps(ftp.output_layout.irreps, C))
    gate = GateO2(torch.nn.SiLU(), ir_in, mode="real").to(dtype=dtype)
    norm = NormO2(ir_in, kind="layer_rms", center=False).to(dtype=dtype)

    x = torch.randn(B, ir_in.irreps.dim, C, dtype=dtype, requires_grad=True)
    gates = torch.randn(B, gate.num_gates, C, dtype=dtype)
    Qx = act_in(x, Q)

    # LinearO2
    y_lin = lin(x)
    y_lin_q = lin(Qx)
    assert _equivariant_l2_error(act_out(y_lin, Q), y_lin_q, channeled=True) < 1e-12

    # 反向梯度等变性（以 Qx_leaf 为叶子求导，验证 dL/d(Qx) = rho(Q) dL/dx）
    w_loss = torch.randn_like(y_lin)
    (y_lin * w_loss).sum().backward()
    grad_x = x.grad.detach().clone()
    Qx_leaf = act_in(x.detach(), Q).requires_grad_(True)
    y_lin_q_leaf = lin(Qx_leaf)
    (y_lin_q_leaf * act_out(w_loss, Q)).sum().backward()
    grad_qx = Qx_leaf.grad.detach().clone()
    assert _equivariant_l2_error(act_in(grad_x, Q), grad_qx, channeled=True) < 1e-12

    # TensorProductO2
    x2 = torch.randn(B, ir_in.irreps.dim, C, dtype=dtype)
    Qx2 = act_in(x2, Q)
    assert (
        _equivariant_l2_error(act_out(tp(x, x2), Q), tp(Qx, Qx2), channeled=True)
        < 1e-12
    )

    # FullTensorProductO2
    xf = torch.randn(B, 4, C, dtype=dtype)
    act_f = RepresentationActionO2(ChanneledIrreps("o2:1x0e + 1x0o + 1x1", C))
    Qxf = act_f(xf, Q)
    assert (
        _equivariant_l2_error(
            act_ftp(ftp(xf, xf), Q).reshape(B, -1),
            ftp(Qxf, Qxf).reshape(B, -1),
            channeled=False,
        )
        < 1e-12
    )

    # GateO2 & NormO2
    assert (
        _equivariant_l2_error(
            act_in(gate(x.detach(), gates), Q), gate(Qx.detach(), gates), channeled=True
        )
        < 1e-12
    )
    assert (
        _equivariant_l2_error(
            act_in(norm(x.detach()), Q), norm(Qx.detach()), channeled=True
        )
        < 1e-12
    )


@pytest.mark.equivariance
def test_so2_complex_mixing_explicitly_breaks_reflection():
    """反例对照：确认 SO(2) complex 模式在镜面反射下显式破坏等变性。"""
    dtype = torch.float64
    B = 4
    Q_ref = _random_o2_matrices(B, reflect=True, dtype=dtype)
    # 借用 O(2) 作用矩阵检验反射下是否不变
    act_o2 = RepresentationActionO2("o2:2x1")
    lin_complex = LinearO2("so2:2x1", "so2:2x1", mixing="complex").to(dtype=dtype)
    x = torch.randn(B, 4, dtype=dtype)
    err = _equivariant_l2_error(
        act_o2(lin_complex(x), Q_ref), lin_complex(act_o2(x, Q_ref)), channeled=False
    )
    assert err > 1e-2


# ---------------------------------------------------------------------------
# 10.4 O3ToO2 / O2ToO3 / O3ToO2Aligned / O2AlignedToO3 往返、截断与伴随测试
# ---------------------------------------------------------------------------


@pytest.mark.equivariance
@pytest.mark.parametrize("matrix_format", ["dense", "packed", "full"])
def test_o3_o2_roundtrip_truncation_and_adjoint(matrix_format):
    dtype = torch.float64
    o3_ir = Irreps("2x0e + 1x0o + 2x1e + 2x1o + 1x2e + 1x2o + 1x3e + 1x3o")
    C = 3
    ci_o3 = ChanneledIrreps(o3_ir, C)
    B = 4
    r = torch.randn(B, 3, dtype=dtype)
    R_vec = _quaternion_to_rotation_matrix(build_edge_quaternion(r))
    D_full = _full_o3_matrix(o3_ir, R_vec)
    D_fwd = (
        D_full
        if matrix_format == "full"
        else representation_from_vector(
            o3_ir, r, mmax=3, flat=(matrix_format == "packed")
        )
    )
    D_inv = (
        D_full.transpose(-1, -2)
        if matrix_format == "full"
        else representation_from_vector(
            o3_ir, r, mmax=3, inverse=True, flat=(matrix_format == "packed")
        )
    )

    fwd_plain = O3ToO2(ci_o3, mmax=3, o2=True)
    inv_plain = O2ToO3(ChanneledIrreps(fwd_plain.o2_irreps, C), ci_o3)
    fwd_al = O3ToO2Aligned(ci_o3, mmax=3, matrix_format=matrix_format, o2=True)
    inv_al = O2AlignedToO3(ci_o3, mmax=3, matrix_format=matrix_format, o2=True)

    x = torch.randn(B, o3_ir.dim, C, dtype=dtype)
    assert torch.allclose(inv_plain(fwd_plain(x)), x, atol=1e-12)
    assert torch.allclose(inv_al(fwd_al(x, D_fwd), D_inv), x, atol=1e-12)

    # 伴随恒等 <y, A x> = <A^T y, x>
    y = torch.randn(B, fwd_al.irreps_o2.dim, C, dtype=dtype)
    lhs = (y * fwd_al(x, D_fwd)).sum()
    rhs = (inv_al(y, D_inv) * x).sum()
    assert torch.allclose(lhs, rhs, atol=1e-11)


@pytest.mark.equivariance
def test_induced_o2_transition_under_global_reflection():
    """验证全局反射 g in O(3)\\SO(3) 下，局部 O(2) 标准特征严格按 h(g, r) in O(2) 变换。"""
    dtype = torch.float64
    B = 5
    o3_ir = Irreps("2x0e + 1x0o + 2x1e + 2x1o + 1x2e + 1x2o")
    r = torch.randn(B, 3, dtype=dtype) + torch.tensor([0.3, -0.2, 0.5], dtype=dtype)
    g = _random_o3_matrices(B, reflect=True, dtype=dtype)
    r_g = torch.einsum("bij,bj->bi", g, r)

    R_align = _quaternion_to_rotation_matrix(build_edge_quaternion(r))
    R_align_g = _quaternion_to_rotation_matrix(build_edge_quaternion(r_g))
    h = torch.matmul(torch.matmul(R_align_g, g), R_align.transpose(-1, -2))
    # h 保持局部 z 轴不变且 det(h) = det(g) = -1
    ez = torch.tensor([0.0, 0.0, 1.0], dtype=dtype).expand(B, 3)
    assert torch.allclose(torch.einsum("bij,bj->bi", h, ez), ez, atol=1e-11)
    assert torch.allclose(torch.det(h), torch.det(g), atol=1e-11)
    Q = h[..., :2, :2]

    D_r = _full_o3_matrix(o3_ir, R_align)
    D_rg = _full_o3_matrix(o3_ir, R_align_g)
    D_g = _full_o3_matrix(o3_ir, g)

    to_o2 = O3ToO2Aligned(o3_ir, mmax=2, matrix_format="full", o2=True)
    act_o2 = RepresentationActionO2(to_o2.irreps_o2)

    x = torch.randn(B, o3_ir.dim, dtype=dtype)
    gx = torch.matmul(D_g, x.unsqueeze(-1)).squeeze(-1)
    local_x = to_o2(x, D_r)
    local_gx = to_o2(gx, D_rg)
    assert _equivariant_l2_error(act_o2(local_x, Q), local_gx, channeled=False) < 1e-11


# ---------------------------------------------------------------------------
# 10.5 端到端 O(3) -> O(2) -> O(3) 完整网络等变性（含反向梯度）
# ---------------------------------------------------------------------------


@pytest.mark.equivariance
@pytest.mark.parametrize("reflect", [False, True, None])
def test_end_to_end_o3_o2_o3_pipeline_equivariance_and_backward(reflect):
    """变换律声明：
    - r_ij: 1o 极向量，变换为 g @ r_ij
    - x: O(3) 混合宇称特征 ("2x0e + 1x0o + 2x1e + 2x1o + 1x2e + 1x2o")，变换为 rho^{O(3)}(g) x
    - 输出 y 与梯度 dL/dx, dL/dr_ij: 分别按 rho^{O(3)}(g) 与 g (1o) 协变
    """
    dtype = torch.float64
    B, C = 4, 3
    o3_ir = Irreps("2x0e + 1x0o + 2x1e + 2x1o + 1x2e + 1x2o")
    ci_o3 = ChanneledIrreps(o3_ir, C)
    to_o2 = O3ToO2Aligned(ci_o3, mmax=2, matrix_format="dense", o2=True)
    from_o2 = O2AlignedToO3(ci_o3, mmax=2, matrix_format="dense", o2=True)

    ci_o2 = ChanneledIrreps(to_o2.irreps_o2, C)
    lin1 = LinearO2(ci_o2, ci_o2).to(dtype=dtype)
    tp = TensorProductO2(ci_o2, ci_o2, ci_o2).to(dtype=dtype)
    norm = NormO2(ci_o2, kind="layer_rms", center=False).to(dtype=dtype)
    gate = GateO2(torch.nn.SiLU(), ci_o2, mode="real").to(dtype=dtype)
    lin2 = LinearO2(ci_o2, ci_o2).to(dtype=dtype)

    def forward_fn(x_in, r_in):
        D_fwd = representation_from_vector(o3_ir, r_in, mmax=2)
        D_inv = representation_from_vector(o3_ir, r_in, mmax=2, inverse=True)
        h = to_o2(x_in, D_fwd)
        h = lin1(h)
        h = h + tp(h, norm(h))
        g_scalars = torch.ones(B, gate.num_gates, C, dtype=dtype)
        h = lin2(gate(h, g_scalars))
        return from_o2(h, D_inv)

    r = torch.randn(B, 3, dtype=dtype, requires_grad=True)
    x = torch.randn(B, o3_ir.dim, C, dtype=dtype, requires_grad=True)
    g = _random_o3_matrices(B, reflect=reflect, dtype=dtype)
    D_g = _full_o3_matrix(o3_ir, g)

    gx = torch.einsum("bij,bjc->bic", D_g, x.detach()).requires_grad_(True)
    gr = torch.einsum("bij,bj->bi", g, r.detach()).requires_grad_(True)

    y = forward_fn(x, r)
    gy = forward_fn(gx, gr)
    expected_gy = torch.einsum("bij,bjc->bic", D_g, y)
    assert _equivariant_l2_error(expected_gy, gy, channeled=True) < 1e-11

    # 反向梯度等变性
    w_loss = torch.randn_like(y)
    (y * w_loss).sum().backward()
    grad_x = x.grad.detach().clone()
    grad_r = r.grad.detach().clone()

    gw_loss = torch.einsum("bij,bjc->bic", D_g, w_loss)
    (gy * gw_loss).sum().backward()
    grad_gx = gx.grad.detach().clone()
    grad_gr = gr.grad.detach().clone()

    assert (
        _equivariant_l2_error(
            torch.einsum("bij,bjc->bic", D_g, grad_x), grad_gx, channeled=True
        )
        < 1e-10
    )
    assert (
        _equivariant_l2_error(
            torch.einsum("bij,bj->bi", g, grad_r), grad_gr, channeled=False
        )
        < 1e-10
    )


# ---------------------------------------------------------------------------
# 10.6 内部黄金对拍：严格 O(3) TensorProduct == LinearO2(..., mixing="real")
# ---------------------------------------------------------------------------


@pytest.mark.equivariance
def test_section7_golden_o3_tp_equals_linear_o2_real():
    """直接数值验证第 7 节权重转换定理（含奇/偶 l1+l2+l3 与混合宇称 0e..2o）。"""
    dtype = torch.float64
    o3_in = Irreps("1x0e + 1x0o + 1x1e + 1x1o + 1x2e + 1x2o")
    o3_out = Irreps("1x0e + 1x0o + 1x1e + 1x1o + 1x2e + 1x2o")
    sh_ir = Irreps("1x0e + 1x1o + 1x2e + 1x3o + 1x4e")

    tp = TensorProduct(
        ChanneledIrreps(o3_in, 1), ChanneledIrreps(sh_ir, 1), ChanneledIrreps(o3_out, 1)
    ).to(dtype=dtype)
    sh = SphericalHarmonics(sh_ir.lmax).to(dtype=dtype)

    to_o2 = O3ToO2Aligned(o3_in, mmax=o3_in.lmax, matrix_format="full", o2=True)
    from_o2 = O2AlignedToO3(o3_out, mmax=o3_out.lmax, matrix_format="full", o2=True)
    lin_o2 = LinearO2(
        to_o2.irreps_o2, to_o2.irreps_o2, bias=False, mixing="real"
    ).to(dtype=dtype)

    # 通过在局部 z 轴 (0,0,1) 上探针求值提取精确 α_{l2} * C^{l3,m3}_{l1,m1;l2,0} 矩阵，
    # 验证整个转换矩阵在所有 (x, r) 上严格成立且可逆。
    B = 6
    ez = torch.tensor([[0.0, 0.0, 1.0]], dtype=dtype)
    y_ez = sh(ez).unsqueeze(-1)  # (1, sh_ir.dim, 1)

    # 构建从全局路径权重 W -> 局部标准 O(2) 基下线性矩阵 A(W)
    D_ez = _full_o3_matrix(
        o3_in, _quaternion_to_rotation_matrix(build_edge_quaternion(ez, eps=1e-12))
    ).expand(to_o2.irreps_o2.dim, o3_in.dim, o3_in.dim)
    with torch.no_grad():
        # 在局部标准 O(2) 基下的精确线性算子：
        local_eye_in = torch.eye(to_o2.irreps_o2.dim, dtype=dtype)
        # 将 local_eye_in 先转回全局 (at ez), 过 tp(at ez), 再转到局部 O(2)
        global_from_local = from_o2(local_eye_in, D_ez.transpose(-1, -2))
        tp_from_local = tp(
            global_from_local.unsqueeze(-1), y_ez.expand(to_o2.irreps_o2.dim, -1, -1)
        ).squeeze(-1)
        local_mat = to_o2(tp_from_local, D_ez)  # (D_o2, D_o2), 其中 row=in, col=out

        # 将 local_mat 的块对角部分直接写入 lin_o2.weights（验证非块对角项严格为零！）
        W_mat = local_mat.T  # (out, in)
        new_weights = torch.zeros_like(lin_o2.weights)
        for seg, (mul, ir) in zip(to_o2.irreps_o2.irrep_segments(), to_o2.irreps_o2):
            key = str(ir)
            s_w, e_w = lin_o2.weight_offsets[key]
            d_out, d_in = lin_o2.weight_shapes[key]
            sub = W_mat[seg[0] : seg[1], seg[0] : seg[1]]
            if ir.m == 0:
                new_weights[s_w:e_w] = sub.reshape(-1)
            else:
                # cos 块 (top-left) 与 sin 块 (bottom-right) 必须相等，交叉块必须为零！
                cc = sub[:mul, :mul]
                ss = sub[mul:, mul:]
                cs = sub[:mul, mul:]
                sc = sub[mul:, :mul]
                assert torch.allclose(cc, ss, atol=1e-12)
                assert torch.allclose(cs, torch.zeros_like(cs), atol=1e-12)
                assert torch.allclose(sc, torch.zeros_like(sc), atol=1e-12)
                new_weights[s_w:e_w] = cc.reshape(-1)
        lin_o2.weights.copy_(new_weights)

    # 在任意随机三维向量 r 和混合宇称特征 x 上对比前向与反向梯度！
    r = torch.randn(B, 3, dtype=dtype)
    r = (r / r.norm(dim=-1, keepdim=True)).requires_grad_(True)
    x = torch.randn(B, o3_in.dim, dtype=dtype, requires_grad=True)

    y_ref = tp(x.unsqueeze(-1), sh(r).unsqueeze(-1)).squeeze(-1)
    D_r = _full_o3_matrix(
        o3_in, _quaternion_to_rotation_matrix(build_edge_quaternion(r, eps=1e-12))
    )
    y_o2 = from_o2(lin_o2(to_o2(x, D_r)), D_r.transpose(-1, -2))
    assert _equivariant_l2_error(y_ref, y_o2, channeled=False) < 1e-7

    w_loss = torch.randn_like(y_ref)
    (y_ref * w_loss).sum().backward()
    gx_ref, gr_ref = x.grad.detach().clone(), r.grad.detach().clone()
    x.grad = None
    r.grad = None

    (y_o2 * w_loss).sum().backward()
    gx_o2, gr_o2 = x.grad.detach().clone(), r.grad.detach().clone()
    assert _equivariant_l2_error(gx_ref, gx_o2, channeled=False) < 1e-7
    assert _equivariant_l2_error(gr_ref, gr_o2, channeled=False) < 1e-6
