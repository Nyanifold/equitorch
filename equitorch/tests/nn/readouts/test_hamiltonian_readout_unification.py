"""统一轨道算子基座 OrbitalExpansion 与图级外壳 OperatorBlockReadout 的契约、掩码与协变性测试。

变换律声明：
- 输入节点/pair 特征按所声明的 SO(3) 或 O(3) 表示 ρ_in(g) 变换；
- 动态权重与真标量偏置承载平凡表示（标量不变量）；
- 耦合 irreps 输出（含 irreps-level masking）按 ρ_coupled(g) 变换；
- 无自旋轨道块按 D_L(g) H D_R(g)^T 变换；
- 有自旋轨道块按 (D_L(g) ⊗ U(g)) H (D_R(g) ⊗ U(g))† 变换，其中对 O(3) 空间反演 g = -I 有 U(-I) = I_2。
- 所有等变误差比较均在等变表示轴上采用 2-norm（compare_tensor）。
"""

from __future__ import annotations

import math
import pytest
import torch

from equitorch import ChanneledIrreps, Irreps, RepresentationAction, RepresentationMatrix
from equitorch.convert.base.verification import compare_tensor
from equitorch.nn import DeepH2, OperatorBlockReadout, OrbitalExpansion, QHFlow2, QHNet, QHNetV2
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.local_hamiltonian_models_helpers import orbital_matrix

dtype, device = symmetry.dtype, symmetry.device


def _check(first, second, axes, name, *, second_order=False):
    double = first.dtype in (torch.float64, torch.complex128)
    if second_order:
        atol = 1e-8 if double else 5e-4
        rtol = 1e-6 if double else 1e-3
    else:
        atol = 1e-10 if double else 1e-5
        rtol = 1e-8 if double else 1e-4
    compare_tensor(
        first,
        second,
        representation_axes=axes,
        name=name,
        atol=atol,
        rtol=rtol,
    )


def _spin_rotation(dtype, device, angle=0.731, axis=(2.0, -3.0, 5.0)):
    unit = torch.tensor(axis, dtype=dtype, device=device)
    unit = unit / unit.norm()
    real = torch.stack(
        (torch.stack((unit[2], unit[0])), torch.stack((unit[0], -unit[2])))
    )
    imag = torch.stack(
        (torch.stack((unit[0] * 0, -unit[1])), torch.stack((unit[1], unit[0] * 0)))
    )
    sigma = torch.complex(real, imag)
    return (
        math.cos(angle / 2) * torch.eye(2, device=device, dtype=sigma.dtype)
        - 1j * math.sin(angle / 2) * sigma
    )


def _specs(group: str, rectangular: bool, spinful: bool):
    if group == "so3":
        left = Irreps("2x0+1x1")
        right = Irreps("1x0+1x1+1x2") if rectangular else Irreps("2x0+1x1")
        max_l = left.lmax + right.lmax + int(spinful)
        in_ir = ChanneledIrreps(Irreps(max_l), 2)
    else:
        left = Irreps("2x0e+1x1o")
        right = Irreps("1x0e+1x1o+1x2e") if rectangular else Irreps("2x0e+1x1o")
        max_l = left.lmax + right.lmax + int(spinful)
        in_ir = Irreps([(2, (deg, p)) for deg in range(max_l + 1) for p in (1, -1)])
    return in_ir, left, right


def _dynamic_params(exp: OrbitalExpansion, batch: int, dtype, device):
    w = (
        torch.randn(batch, exp.num_path_weight, dtype=dtype, device=device) * 0.25
    ).requires_grad_()
    b = (
        torch.randn(batch, exp.num_bias, dtype=dtype, device=device) * 0.25
    ).requires_grad_()
    if not exp.spinful:
        return dict(weights=w, bias_weights=b), [w, b]
    wi = (
        torch.randn(batch, exp.num_path_weight, dtype=dtype, device=device) * 0.25
    ).requires_grad_()
    bi = (
        torch.randn(batch, exp.num_bias, dtype=dtype, device=device) * 0.25
    ).requires_grad_()
    return dict(
        weights=w, bias_weights=b, imag_weights=wi, imag_bias_weights=bi
    ), [w, b, wi, bi]


@pytest.mark.unit
@pytest.mark.higher_ad
@pytest.mark.parametrize("group", ["so3", "o3"])
@pytest.mark.parametrize("internal_weights", [True, False])
@pytest.mark.parametrize("spinful", [False, True])
@pytest.mark.parametrize("rectangular", [False, True])
def test_orbital_expansion_eight_quadrants_forward_and_ad(
    group, internal_weights, spinful, rectangular, dtype, device
):
    torch.manual_seed(17)
    in_ir, left, right = _specs(group, rectangular, spinful)
    exp = OrbitalExpansion(
        in_ir,
        left,
        right,
        spinful=spinful,
        internal_weights=internal_weights,
        bias=internal_weights,
        dtype=dtype,
    ).to(device=device)

    # O(3) 下真标量偏置严格不包含 0o 赝标量
    if group == "o3":
        assert exp.num_bias == exp.coupled_irreps.get_mul(0, 1)
        if spinful:
            assert exp.coupled_irreps.get_mul(0, -1) > 0

    batch = 3
    x = (
        torch.randn(batch, exp.input_layout.flat_dim, dtype=dtype, device=device) * 0.3
    ).requires_grad_()
    if internal_weights:
        kwargs, dyn_vars = {}, []
    else:
        kwargs, dyn_vars = _dynamic_params(exp, batch, dtype, device)

    out = exp(x, **kwargs)
    scale = 2 if spinful else 1
    assert out.shape == (batch, scale * left.dim, scale * right.dim)
    if spinful:
        assert out.dtype == (torch.complex128 if dtype == torch.float64 else torch.complex64)
    else:
        assert out.dtype == dtype

    loss = (out.abs().square() if spinful else out.square()).sum()
    variables = [x, *dyn_vars]
    grads = torch.autograd.grad(loss, variables, create_graph=True)
    for g in grads:
        assert torch.isfinite(g).all()
        if g.numel() > 0:
            assert g.norm() > 0

    directions = [torch.randn_like(v) for v in variables]
    hvps = torch.autograd.grad(
        sum((g * d).sum() for g, d in zip(grads, directions)),
        variables,
    )
    for h in hvps:
        assert torch.isfinite(h).all()


@pytest.mark.unit
@pytest.mark.contract
@pytest.mark.parametrize("group", ["so3", "o3"])
@pytest.mark.parametrize("internal_weights", [True, False])
@pytest.mark.parametrize("spinful", [False, True])
@pytest.mark.parametrize("rectangular", [False, True])
def test_orbital_expansion_irrep_masking_equivalence_and_gradient_isolation(
    group, internal_weights, spinful, rectangular, dtype, device
):
    torch.manual_seed(29)
    in_ir, left, right = _specs(group, rectangular, spinful)
    exp = OrbitalExpansion(
        in_ir,
        left,
        right,
        spinful=spinful,
        internal_weights=internal_weights,
        bias=internal_weights,
        dtype=dtype,
    ).to(device=device)

    batch = 3
    x = (
        torch.randn(batch, exp.input_layout.flat_dim, dtype=dtype, device=device) * 0.3
    ).requires_grad_()
    kwargs, dyn_vars = (
        ({}, []) if internal_weights else _dynamic_params(exp, batch, dtype, device)
    )

    # 非平凡壳层掩码：部分样本关闭不同壳层，包含全关样本
    shell_l = torch.zeros(batch, exp.num_left_shells, dtype=torch.bool, device=device)
    shell_r = torch.zeros(batch, exp.num_right_shells, dtype=torch.bool, device=device)
    shell_l[0, 0] = True
    shell_l[1, 1:] = True
    shell_r[0, 0] = True
    shell_r[1, :2] = True
    # sample 2: 两侧全 False，检验精确零输出与零梯度

    slot_l = shell_l.index_select(-1, exp._left_slot_to_shell)
    slot_r = shell_r.index_select(-1, exp._right_slot_to_shell)

    # 壳层级掩码 vs 槽位级掩码 -> 相同耦合 irreps 掩码
    m_shell = exp.irrep_mask(shell_l, shell_r)
    m_slot = exp.irrep_mask(slot_l, slot_r)
    assert torch.equal(m_shell, m_slot)

    # return_irreps=True 与 project(...) 逐比特一致
    proj = exp.project(x, **kwargs, mask_left=shell_l, mask_right=shell_r)
    ret_ir = exp(x, **kwargs, mask_left=slot_l, mask_right=slot_r, return_irreps=True)
    if spinful:
        assert torch.equal(proj[0], ret_ir[0]) and torch.equal(proj[1], ret_ir[1])
    else:
        assert torch.equal(proj, ret_ir)

    # irreps-level masking 展开 == 无掩码展开后施加矩阵级掩码
    masked_block = exp(x, **kwargs, mask_left=shell_l, mask_right=shell_r)
    unmasked_block = exp(x, **kwargs)
    if spinful:
        mat_l = slot_l.repeat_interleave(2, dim=-1)
        mat_r = slot_r.repeat_interleave(2, dim=-1)
    else:
        mat_l, mat_r = slot_l, slot_r
    expected_block = unmasked_block * (mat_l[:, :, None] & mat_r[:, None, :])
    _check(masked_block, expected_block, (-2, -1), "irrep vs matrix masking")
    assert torch.count_nonzero(masked_block[2]) == 0

    # 梯度隔离：被屏蔽的样本（sample 2）对输入特征及动态权重/偏置的梯度严格精确为 0
    loss = (masked_block.abs().square() if spinful else masked_block.square()).sum()
    grads = torch.autograd.grad(loss, [x, *dyn_vars])
    for g in grads:
        assert torch.count_nonzero(g[2]) == 0


@pytest.mark.equivariance
@pytest.mark.parametrize("group", ["so3", "o3"])
@pytest.mark.parametrize("internal_weights", [True, False])
@pytest.mark.parametrize("spinful", [False, True])
def test_orbital_expansion_so3_o3_and_spin_covariance(
    group, internal_weights, spinful, dtype, device
):
    torch.manual_seed(41)
    in_ir, left, right = _specs(group, rectangular=True, spinful=spinful)
    exp = OrbitalExpansion(
        in_ir,
        left,
        right,
        spinful=spinful,
        internal_weights=internal_weights,
        bias=internal_weights,
        dtype=dtype,
    ).to(device=device)

    batch = 3
    x = torch.randn(batch, exp.input_layout.flat_dim, dtype=dtype, device=device) * 0.3
    kwargs, _ = (
        ({}, []) if internal_weights else _dynamic_params(exp, batch, dtype, device)
    )
    shell_l = torch.tensor(
        [[True, False, True], [True, True, False], [False, True, True]],
        device=device,
    )[:, : exp.num_left_shells]
    shell_r = torch.tensor(
        [[True, True, False], [True, False, True], [True, True, True]],
        device=device,
    )[:, : exp.num_right_shells]

    R_proper = symmetry.rotation_matrix(dtype, device)
    U_proper = _spin_rotation(dtype, device)
    I3 = torch.eye(3, dtype=dtype, device=device)
    I2 = torch.eye(2, dtype=U_proper.dtype, device=device)

    cases = [(R_proper, U_proper, "proper")]
    if group == "o3":
        # 空间反演与不当旋转下，自旋算子基为 0e+1e（轴矢量），故 U(-I) = I_2
        cases.append((-I3, I2, "inversion"))
        cases.append((-R_proper, U_proper, "improper"))

    in_flat_ir = exp.input_layout.irreps * exp.input_layout.channels
    in_action = RepresentationAction(in_flat_ir).to(device=device, dtype=dtype)
    in_rep_mod = RepresentationMatrix(in_flat_ir).to(device=device, dtype=dtype)
    coup_action = RepresentationAction(exp.coupled_irreps).to(device=device, dtype=dtype)
    coup_rep_mod = RepresentationMatrix(exp.coupled_irreps).to(device=device, dtype=dtype)

    proj_base = exp.project(x, **kwargs, mask_left=shell_l, mask_right=shell_r)
    block_base = exp(x, **kwargs, mask_left=shell_l, mask_right=shell_r)

    for g_mat, u_spin, label in cases:
        x_rot = in_action(x, in_rep_mod(g_mat))
        proj_rot = exp.project(x_rot, **kwargs, mask_left=shell_l, mask_right=shell_r)
        coup_rep = coup_rep_mod(g_mat)
        if spinful:
            _check(
                coup_action(proj_base[0], coup_rep),
                proj_rot[0],
                (-1,),
                f"{group} {label} masked real irreps",
            )
            _check(
                coup_action(proj_base[1], coup_rep),
                proj_rot[1],
                (-1,),
                f"{group} {label} masked imag irreps",
            )
        else:
            _check(
                coup_action(proj_base, coup_rep),
                proj_rot,
                (-1,),
                f"{group} {label} masked irreps",
            )

        block_rot = exp(x_rot, **kwargs, mask_left=shell_l, mask_right=shell_r)
        d_left = orbital_matrix(left, g_mat)
        d_right = orbital_matrix(right, g_mat)
        if spinful:
            jl = torch.kron(d_left.to(u_spin.dtype).contiguous(), u_spin.contiguous())
            jr = torch.kron(d_right.to(u_spin.dtype).contiguous(), u_spin.contiguous())
            expected = jl @ block_base @ jr.mH
        else:
            expected = d_left @ block_base @ d_right.T
        _check(expected, block_rot, (-2, -1), f"{group} {label} orbital block")


@pytest.mark.contract
def test_orbital_expansion_contracts_and_fp64_rebuild():
    # 群混用必须拒绝
    with pytest.raises(ValueError, match="same group"):
        OrbitalExpansion("2x0e+2x1o+2x2e", "1x0e", "1x0")
    with pytest.raises(ValueError, match="same group"):
        OrbitalExpansion("2x0+2x1+2x2", "1x0e", "1x1o")
    with pytest.raises(ValueError, match="same group"):
        OperatorBlockReadout("2x0e+2x1o+2x2e", "2x0e+2x1o+2x2e", {1: "1x0e", 6: "1x0"})

    # 静态 bias 与动态权重互斥
    with pytest.raises(ValueError, match="Static bias"):
        OrbitalExpansion("2x0+2x1+2x2", "1x0+1x1", internal_weights=False, bias=True)

    # 非法 symmetrize 与自定义写入键冲突
    with pytest.raises(ValueError, match="symmetrize"):
        OperatorBlockReadout("2x0+2x1+2x2", "2x0+2x1+2x2", "1x0+1x1", symmetrize="avg")
    with pytest.raises(ValueError, match="nonempty string"):
        OperatorBlockReadout("2x0+2x1+2x2", "2x0+2x1+2x2", "1x0+1x1", onsite_key="")
    with pytest.raises(ValueError, match="distinct"):
        OperatorBlockReadout(
            "2x0+2x1+2x2",
            "2x0+2x1+2x2",
            "1x0+1x1",
            onsite_key="h_blk",
            offsite_key="h_blk",
        )
    with pytest.raises(ValueError, match="distinct"):
        OperatorBlockReadout(
            "2x0+2x1+2x2",
            "2x0+2x1+2x2",
            {1: "1x0"},
            onsite_key="h_diag",
            mask_key="h_diag",
        )
    with pytest.raises(ValueError, match="reserved"):
        OperatorBlockReadout(
            "2x0+2x1+2x2", "2x0+2x1+2x2", "1x0+1x1", onsite_key="pair_index"
        )

    # 自定义写入键名正常工作
    ro_custom = OperatorBlockReadout(
        "2x0+2x1+2x2",
        "2x0+2x1+2x2",
        {1: "1x0", 6: "1x0+1x1"},
        onsite_key="fock_diag",
        offsite_key="fock_offdiag",
        mask_key="fock_mask",
    )
    out_custom = ro_custom(
        torch.randn(2, 18),
        torch.randn(2, 18),
        {
            "atomic_numbers": torch.tensor([1, 6]),
            "pair_index": torch.tensor([[0, 1], [1, 0]]),
            "pair_reverse": torch.tensor([1, 0]),
        },
    )
    assert set(out_custom) == {"fock_diag", "fock_offdiag", "fock_mask", "pair_index"}
    assert out_custom["fock_diag"].shape == (2, 4, 4)
    assert out_custom["fock_offdiag"].shape == (2, 4, 4)
    assert out_custom["fock_mask"].shape == (2, 4)

    # 静态模式拒绝外部权重；非自旋拒绝 imag_weights；irrep_mask 与 mask_left 互斥
    exp_static = OrbitalExpansion("2x0+2x1+2x2", "1x0+1x1", internal_weights=True)
    x = torch.randn(2, exp_static.input_layout.flat_dim)
    with pytest.raises(ValueError, match="External weights"):
        exp_static(x, weights=torch.randn(2, exp_static.num_path_weight))
    with pytest.raises(ValueError, match="spinful=True"):
        exp_static(x, imag_weights=torch.randn(2, exp_static.num_path_weight))

    # 同一壳层内 m 分量掩码不一致必须报错
    bad_slot_mask = torch.tensor([[True, True, False, False]])  # p 轨道 3 槽 [T, F, F] 不一致
    with pytest.raises(ValueError, match="constant within each angular shell"):
        exp_static.irrep_mask(bad_slot_mask, bad_slot_mask)

    good_slot = torch.tensor([[True, False, False, False]])
    ir_m = exp_static.irrep_mask(good_slot, good_slot)
    with pytest.raises(ValueError, match="not both"):
        exp_static(x, mask_left=good_slot, irrep_mask=ir_m)

    # FP32 构造后 .double()（包括 internal_weights=False）须重建真实 FP64 CG
    torch.manual_seed(53)
    for internal in (True, False):
        exp = OrbitalExpansion(
            "2x0e+2x0o+2x1e+2x1o+2x2e+2x2o+2x3e+2x3o",
            "1x0e+1x1o",
            "1x0e+1x1o",
            spinful=True,
            internal_weights=internal,
            dtype=torch.float32,
        ).double()
        x64 = torch.randn(2, exp.input_layout.flat_dim, dtype=torch.float64)
        kw = {}
        if not internal:
            kw, _ = _dynamic_params(exp, 2, torch.float64, torch.device("cpu"))
        R = symmetry.rotation_matrix(torch.float64)
        U = _spin_rotation(torch.float64, torch.device("cpu"))
        in_ir = exp.input_layout.irreps
        x_rot = RepresentationAction(in_ir).double()(
            x64, RepresentationMatrix(in_ir).double()(-R)
        )
        b1 = exp(x64, **kw)
        b2 = exp(x_rot, **kw)
        d = orbital_matrix(Irreps("1x0e+1x1o"), -R)
        j = torch.kron(d.to(U.dtype).contiguous(), U.contiguous())
        err = (j @ b1 @ j.mH - b2).abs().max().item()
        assert err < 1e-12


@pytest.mark.unit
@pytest.mark.equivariance
@pytest.mark.parametrize("symmetrize", ["mean", "sum", None])
@pytest.mark.parametrize("spinful", [False, True])
def test_hamiltonian_block_readout_all_modes_and_o3_mixed_parity(
    symmetrize, spinful, dtype, device
):
    torch.manual_seed(67)
    # 刻意构造 O(3) 同阶含 1e 与 1o 的多元素轨道表，验证按 (l, p) 公共填充与 irreps 掩码
    orbitals = {1: "1x0e+1x1e", 8: "2x0e+1x1o"}
    in_ir = Irreps([(2, (deg, p)) for deg in range(4) for p in (1, -1)])
    ro = OperatorBlockReadout(
        in_ir,
        in_ir,
        orbitals,
        spinful=spinful,
        internal_weights=True,
        symmetrize=symmetrize,
        dtype=dtype,
    ).to(device=device)
    assert ro.orbital_irreps == Irreps("2x0e+1x1e+1x1o")

    nodes = torch.randn(3, in_ir.dim, dtype=dtype, device=device)
    pairs = torch.randn(2, in_ir.dim, dtype=dtype, device=device)
    data = {
        "atomic_numbers": torch.tensor([1, 8, 1], device=device),
        "pair_index": torch.tensor([[0, 1], [1, 0]], device=device),
        "pair_reverse": torch.tensor([1, 0], device=device),
    }
    out = ro(nodes, pairs, data)
    assert "pair_shifts" not in out
    assert "orbital_mask" in out

    mask = out["orbital_mask"]
    onsite, offsite = out["onsite_blocks"], out["offsite_blocks"]
    idx = data["pair_index"]
    # 验证 irreps 掩码经对称化后无效槽依然精确为 0（无需二次矩阵掩码）
    assert torch.count_nonzero(onsite[~(mask[:, :, None] & mask[:, None, :])]) == 0
    assert (
        torch.count_nonzero(offsite[~(mask[idx[1], :, None] & mask[idx[0], None, :])])
        == 0
    )
    if symmetrize is not None:
        _check(onsite, onsite.mH, (-2, -1), f"onsite hermitian {symmetrize}")
        _check(
            offsite,
            offsite[data["pair_reverse"]].mH,
            (-2, -1),
            f"offsite hermitian {symmetrize}",
        )

    # 单一公共 Irreps + 动态权重模式（无 orbital_mask、可选 pair_shifts）
    ro_dyn = OperatorBlockReadout(
        in_ir,
        in_ir,
        "1x0e+1x1o",
        spinful=spinful,
        internal_weights=False,
        symmetrize=symmetrize,
        dtype=dtype,
    ).to(device=device)
    kw_on, _ = _dynamic_params(ro_dyn.onsite, 3, dtype, device)
    kw_off, _ = _dynamic_params(ro_dyn.offsite, 2, dtype, device)
    dyn_out = ro_dyn(
        nodes,
        pairs,
        data,
        onsite_weights=kw_on["weights"],
        offsite_weights=kw_off["weights"],
        onsite_bias=kw_on["bias_weights"],
        offsite_bias=kw_off["bias_weights"],
        onsite_imag_weights=kw_on.get("imag_weights"),
        offsite_imag_weights=kw_off.get("imag_weights"),
        onsite_imag_bias=kw_on.get("imag_bias_weights"),
        offsite_imag_bias=kw_off.get("imag_bias_weights"),
    )
    assert "orbital_mask" not in dyn_out
    assert "pair_shifts" not in dyn_out
    if symmetrize is not None:
        _check(
            dyn_out["onsite_blocks"],
            dyn_out["onsite_blocks"].mH,
            (-2, -1),
            "dynamic onsite hermitian",
        )
        _check(
            dyn_out["offsite_blocks"],
            dyn_out["offsite_blocks"][data["pair_reverse"]].mH,
            (-2, -1),
            "dynamic offsite hermitian",
        )


@pytest.mark.model
def test_all_four_hamiltonian_models_use_unified_readout():
    torch.manual_seed(91)
    pos = torch.tensor(
        [[0.0, 0.0, 0.0], [0.95, 0.1, 0.0], [-0.3, 0.9, 0.2]], dtype=torch.float64
    )
    z = torch.tensor([8, 1, 1], dtype=torch.long)

    # 1. QHNet: keep_blocks=True 与 keep_blocks=False 严格一致
    qhnet = QHNet(hidden_size=4, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=4).double()
    assert isinstance(qhnet.readout, OperatorBlockReadout)
    assert not hasattr(qhnet, "expand_ii") and not hasattr(qhnet, "expand_ij")
    data = {"pos": pos, "atomic_numbers": z}
    out_full = qhnet(data, keep_blocks=False)["hamiltonian"]
    out_blk = qhnet(data, keep_blocks=True)
    _check(out_full, out_full.transpose(-1, -2), (-2, -1), "QHNet full symmetric")
    _check(
        out_blk["hamiltonian_diagonal_blocks"][0],
        out_full[0, :14, :14],
        (-2, -1),
        "QHNet O diagonal block matches full",
    )

    # 2. QHFlow2 (SO(3) & O(3))
    for o3_flag in (False, True):
        qhflow = QHFlow2(
            hidden_size=4,
            bottle_hidden_size=2,
            num_gnn_layers=1,
            num_ham_gnn_layers=1,
            radius_embed_dim=4,
            o3=o3_flag,
        ).double()
        assert isinstance(qhflow.readout, OperatorBlockReadout)
        assert not hasattr(qhflow, "expand_ii") and not hasattr(qhflow, "expand_ij")
        h_in = torch.randn(3, 14, 14, dtype=torch.float64)
        res = qhflow({"pos": pos, "atomic_numbers": z, "t": torch.tensor([0.5], dtype=torch.float64)}, h_in)
        _check(
            res["hamiltonian_diagonal_blocks"],
            res["hamiltonian_diagonal_blocks"].mT,
            (-2, -1),
            f"QHFlow2 o3={o3_flag} diagonal symmetric",
        )

    # 3. QHNetV2
    qhnet_v2 = QHNetV2(
        hidden_irreps="4x0+4x1+4x2",
        pair_irreps="8x0+4x1+2x2",
        orbitals={1: "1x0", 8: "1x0+1x1"},
        layers=1,
    ).double()
    assert isinstance(qhnet_v2.readout, OperatorBlockReadout)
    res_v2 = qhnet_v2({"pos": pos, "atomic_numbers": z})
    assert res_v2["onsite_blocks"].shape == (3, 4, 4)

    # 4. DeepH2 (spinful=False & True)
    for sp in (False, True):
        deeph2 = DeepH2(orbitals={1: "1x0", 8: "1x0+1x1"}, layers=1, heads=2, spinful=sp).double()
        assert isinstance(deeph2.readout, OperatorBlockReadout)
        res_d2 = deeph2({"pos": pos, "atomic_numbers": z})
        w = 8 if sp else 4
        assert res_d2["onsite_blocks"].shape == (3, w, w)


@pytest.mark.unit
@pytest.mark.contract
@pytest.mark.parametrize("group", ["so3", "o3"])
@pytest.mark.parametrize("internal_weights", [True, False])
@pytest.mark.parametrize("spinful", [False, True])
@pytest.mark.parametrize("rectangular", [False, True])
def test_orbital_expansion_factorize_false_preserves_mask_and_drops_matrix(
    group, internal_weights, spinful, rectangular, dtype, device
):
    torch.manual_seed(109)
    in_ir, left, right = _specs(group, rectangular, spinful)
    exp_full = OrbitalExpansion(
        in_ir,
        left,
        right,
        spinful=spinful,
        internal_weights=internal_weights,
        bias=internal_weights,
        factorize=True,
        dtype=dtype,
    ).to(device=device)
    exp_ir = OrbitalExpansion(
        in_ir,
        left,
        right,
        spinful=spinful,
        internal_weights=internal_weights,
        bias=internal_weights,
        factorize=False,
        dtype=dtype,
    ).to(device=device)

    assert exp_ir.factorize is None
    assert not any("factorize" in k for k in exp_ir.state_dict())
    exp_ir.load_state_dict(
        {k: v for k, v in exp_full.state_dict().items() if not k.startswith("factorize.")}
    )

    batch = 3
    x = torch.randn(batch, exp_ir.input_layout.flat_dim, dtype=dtype, device=device) * 0.3
    kwargs, _ = (
        ({}, []) if internal_weights else _dynamic_params(exp_ir, batch, dtype, device)
    )
    shell_l = torch.zeros(batch, exp_ir.num_left_shells, dtype=torch.bool, device=device)
    shell_r = torch.zeros(batch, exp_ir.num_right_shells, dtype=torch.bool, device=device)
    shell_l[0, 0] = True
    shell_l[1, :] = True
    shell_r[0, 0] = True
    shell_r[1, :2] = True

    out_ir = exp_ir(x, **kwargs, mask_left=shell_l, mask_right=shell_r)
    ref_ir = exp_full.project(x, **kwargs, mask_left=shell_l, mask_right=shell_r)
    if spinful:
        assert isinstance(out_ir, tuple) and len(out_ir) == 2
        assert out_ir[0].shape == (batch, exp_ir.coupled_irreps.dim)
        assert torch.equal(out_ir[0], ref_ir[0]) and torch.equal(out_ir[1], ref_ir[1])
        assert torch.count_nonzero(out_ir[0][2]) == 0
        assert torch.count_nonzero(out_ir[1][2]) == 0
        with pytest.raises(RuntimeError, match="factorize=False"):
            exp_ir.expand(*out_ir)
    else:
        assert out_ir.shape == (batch, exp_ir.coupled_irreps.dim)
        assert torch.equal(out_ir, ref_ir)
        assert torch.count_nonzero(out_ir[2]) == 0
        with pytest.raises(RuntimeError, match="factorize=False"):
            exp_ir.expand(out_ir)

    with pytest.raises(ValueError, match="factorize=False"):
        exp_ir(x, **kwargs, return_irreps=False)


@pytest.mark.unit
@pytest.mark.equivariance
@pytest.mark.parametrize("group", ["so3", "o3"])
@pytest.mark.parametrize("spinful", [False, True])
@pytest.mark.parametrize("symmetrize", ["mean", "sum", None])
def test_hamiltonian_block_readout_factorize_false_parity_with_matrix_mode(
    group, spinful, symmetrize, dtype, device
):
    torch.manual_seed(131)
    if group == "so3":
        orbitals = {1: "1x0", 8: "2x0+1x1"}
        in_ir = Irreps([(2, (deg, None)) for deg in range(4)])
    else:
        orbitals = {1: "1x0e+1x1e", 8: "2x0e+1x1o"}
        in_ir = Irreps([(2, (deg, p)) for deg in range(4) for p in (1, -1)])

    ro_mat = OperatorBlockReadout(
        in_ir,
        in_ir,
        orbitals,
        spinful=spinful,
        internal_weights=True,
        symmetrize=symmetrize,
        factorize=True,
        dtype=dtype,
    ).to(device=device)
    ro_ir = OperatorBlockReadout(
        in_ir,
        in_ir,
        orbitals,
        spinful=spinful,
        internal_weights=True,
        symmetrize=symmetrize,
        factorize=False,
        dtype=dtype,
    ).to(device=device)
    assert ro_ir.onsite.factorize is None and ro_ir.offsite.factorize is None
    ro_ir.load_state_dict(
        {k: v for k, v in ro_mat.state_dict().items() if ".factorize." not in k}
    )

    nodes = torch.randn(3, in_ir.dim, dtype=dtype, device=device)
    pairs = torch.randn(2, in_ir.dim, dtype=dtype, device=device)
    data = {
        "atomic_numbers": torch.tensor([1, 8, 1], device=device),
        "pair_index": torch.tensor([[0, 1], [1, 0]], device=device),
        "pair_reverse": torch.tensor([1, 0], device=device),
        "pair_shifts": torch.zeros(2, 3, dtype=dtype, device=device),
    }
    out_mat = ro_mat(nodes, pairs, data)
    out_ir = ro_ir(nodes, pairs, data)

    # 验证 irreps 空间掩码照常施加：被屏蔽的耦合坐标严格为 0
    shells = ro_ir.type_shell_mask[data["atomic_numbers"]]
    idx = data["pair_index"]
    on_ir_mask = ro_ir.onsite.irrep_mask(shells, shells)
    off_ir_mask = ro_ir.offsite.irrep_mask(shells[idx[1]], shells[idx[0]])

    if spinful:
        on_re, on_im = out_ir["onsite_blocks"]
        off_re, off_im = out_ir["offsite_blocks"]
        assert torch.count_nonzero(on_re[~on_ir_mask]) == 0
        assert torch.count_nonzero(on_im[~on_ir_mask]) == 0
        assert torch.count_nonzero(off_re[~off_ir_mask]) == 0
        assert torch.count_nonzero(off_im[~off_ir_mask]) == 0
        on_expanded = ro_mat.onsite.expand(on_re, on_im)
        off_expanded = ro_mat.offsite.expand(off_re, off_im)
    else:
        on_c = out_ir["onsite_blocks"]
        off_c = out_ir["offsite_blocks"]
        assert torch.count_nonzero(on_c[~on_ir_mask]) == 0
        assert torch.count_nonzero(off_c[~off_ir_mask]) == 0
        on_expanded = ro_mat.onsite.expand(on_c)
        off_expanded = ro_mat.offsite.expand(off_c)

    _check(on_expanded, out_mat["onsite_blocks"], (-2, -1), f"factorize=False onsite {group} {symmetrize}")
    _check(off_expanded, out_mat["offsite_blocks"], (-2, -1), f"factorize=False offsite {group} {symmetrize}")
