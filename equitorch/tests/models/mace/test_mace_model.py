"""MACE 整网转换验证（equitorch/tests/test_mace_model.py）。

覆盖（19 §6 / 04 §2）：
- 前向/反向/二阶 HVP（权重迁移后 vs 原始 MACE，00 §1.1 容差）
- 等变（旋转/平移/置换）+ 双体系（QM9 分子 + MP 晶体，fp32 + fp64）
- 多设置（correlation 2/3、max_ell 1/2、层数 2/3）
- 自检（04 §8：原始 MACE 类在 sys.modules）
"""

from __future__ import annotations

from equitorch.irreps import TransposeIrrepsLayout

from equitorch.tests.utils.symmetry import assert_equivariant
import sys

import pytest
import torch

from equitorch.convert.models.mace import convert_output
from equitorch.convert.base.verification import compare_tensor
from equitorch.data.fixtures import load_mp, load_qm9
from equitorch.data.keys import POSITIONS_KEY

from equitorch.tests.utils.mace import (
    species_for_source,
    build_eqt_model,
    build_reference_model,
    convert_and_load,
    default_cfg,
    default_dtype,
    fixture_data,
    reference_input,
    tolerances,
)


@pytest.mark.model
@pytest.mark.parity
def test_self_check_uses_original_class():
    """04 §8 自检：本文件确实 import 了原始 MACE 类。"""
    assert "mace.modules.blocks" in sys.modules, (
        "SELF-CHECK FAILED: mace.modules.blocks not in sys.modules. "
        "This test uses e3nn simulation, NOT the original MACE class!"
    )
    assert "mace.modules.models" in sys.modules


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("system", ["qm9", "mp"])
def test_forward_backward_hvp(dtype, system):
    """前向 + 反向 + 二阶 HVP（01 §7 唯一判定；分子 + 晶体双体系）。"""
    torch.set_default_dtype(dtype)
    src = (load_mp if system == "mp" else load_qm9)(1)[0]
    cfg = default_cfg(
        num_elements=4,
        num_layers=2,
        l_max=2,
        num_features=32,
        correlation=3,
        avg_num_neighbors=5.0,
    )
    cfg["atomic_numbers"] = list(
        species_for_source(src, cfg["num_elements"]).atomic_numbers
    )
    with default_dtype(dtype):
        ref = build_reference_model(cfg)
        eqt = build_eqt_model(cfg)
    eqt_sd, missing, unexpected = convert_and_load(ref, eqt)
    assert not unexpected, f"unexpected keys: {unexpected}"
    # missing 仅允许空权重 buffer / 常量 buffer
    # （键带 force_out.func. 前缀——子串匹配，2026-08-13）
    allowed_tokens = [
        "atomic_numbers",
        "r_max",
        "num_interactions",
        "spherical_harmonics.harmonics._scales",
    ]
    truly_missing = [
        m
        for m in missing
        if "tps." not in m
        and "symmetric_contractions.weights" not in m
        and ".cst" not in m
        and "._c" not in m
        and "_empty" not in m
        and not any(tok in m for tok in allowed_tokens)
    ]
    assert not truly_missing, f"truly missing weights: {truly_missing}"

    fwd_tol, hvp_tol = tolerances(dtype)
    data = fixture_data(src, cfg, dtype)
    ref_in = reference_input(data)

    ref.eval()
    eqt.eval()
    # 前向（training=True 保留图；禁止 no_grad——内部 autograd）
    ref_out = ref(
        ref_in,
        training=True,
        compute_force=True,
        compute_virials=False,
        compute_stress=False,
    )
    eqt_out = convert_output(
        eqt(data),
        node_feats_layout=TransposeIrrepsLayout.from_segments(
            eqt.force_out.func.node_feats_segments, device=data["pos"].device
        ),
    )
    for k in ("energy", "node_energy", "forces", "contributions", "node_feats"):
        compare_tensor(
            ref_out[k],
            eqt_out[k],
            name=k,
            representation_axes=(-1,) if k in ("forces", "node_feats") else (),
            **fwd_tol,
        )

    # 反向 dE/dpos
    g_ref = torch.autograd.grad(
        ref_out["energy"].sum(), ref_in["positions"], retain_graph=True
    )[0]
    g_eqt = torch.autograd.grad(
        eqt_out["energy"].sum(), data[POSITIONS_KEY], retain_graph=True
    )[0]
    compare_tensor(g_ref, g_eqt, name="dE/dpos", representation_axes=(-1,), **fwd_tol)

    # 二阶 HVP（随机投影）
    v = torch.randn_like(data[POSITIONS_KEY])

    def ref_en(p):
        ri = dict(ref_in)
        ri["positions"] = p
        return ref(
            ri, compute_force=False, compute_virials=False, compute_stress=False
        )["energy"].sum()

    def eqt_en(p):
        dd = dict(data)
        dd[POSITIONS_KEY] = p
        return eqt(dd)["total_energy"].sum()

    p_ref = ref_in["positions"].detach().clone().requires_grad_(True)
    p_eqt = data[POSITIONS_KEY].detach().clone().requires_grad_(True)
    Hv_ref = torch.autograd.functional.hvp(ref_en, p_ref, v)[1]
    Hv_eqt = torch.autograd.functional.hvp(eqt_en, p_eqt, v)[1]
    compare_tensor(
        Hv_ref, Hv_eqt, name="position HVP", representation_axes=(-1,), **hvp_tol
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("dtype", [torch.float64])
@pytest.mark.parametrize("system", ["qm9", "mp"])
def test_equivariance(dtype, system):
    """SO(3) 旋转 / 平移 / 置换等变（00 §1.1 等变容差，2-norm）。"""
    torch.set_default_dtype(dtype)
    src = (load_mp if system == "mp" else load_qm9)(1)[0]
    cfg = default_cfg(
        num_elements=4,
        num_layers=2,
        l_max=2,
        num_features=32,
        correlation=3,
        avg_num_neighbors=5.0,
    )
    cfg["atomic_numbers"] = list(
        species_for_source(src, cfg["num_elements"]).atomic_numbers
    )
    with default_dtype(dtype):
        eqt = build_eqt_model(cfg)
    tol = (
        dict(rtol=1e-10, atol=1e-12)
        if dtype == torch.float64
        else dict(rtol=1e-5, atol=1e-10)
    )
    data = fixture_data(src, cfg, dtype)
    eqt.eval()

    # 旋转（x' = x @ R.T；PBC 体系须同时旋转 cell 保持周期一致性）
    R = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))[0]
    if torch.det(R) < 0:
        R[:, 0] *= -1
    d1 = dict(data)
    d1[POSITIONS_KEY] = data[POSITIONS_KEY] @ R.T
    if "cell" in d1 and d1["cell"].abs().sum() > 0:
        d1["cell"] = data["cell"] @ R.T
    e1 = eqt(d1)["total_energy"]
    e0 = eqt(data)["total_energy"]
    assert_equivariant(e0, e1, **tol)
    f0 = eqt(data)["forces"]
    f1 = eqt(d1)["forces"]
    assert_equivariant(f0, f1 @ R, **tol)

    # 平移
    t = torch.randn(3, dtype=dtype)
    d2 = dict(data)
    d2[POSITIONS_KEY] = data[POSITIONS_KEY] + t
    e2 = eqt(d2)["total_energy"]
    assert_equivariant(e0, e2, **tol)

    # 置换（π⁻¹ 方向，dev-docs/20 C1 教训）
    n = data[POSITIONS_KEY].shape[0]
    perm = torch.randperm(n)
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n)
    d3 = dict(data)
    d3[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
    d3["node_attrs"] = data["node_attrs"][perm]
    d3["edge_index"] = inv[data["edge_index"]]
    e3 = eqt(d3)["total_energy"]
    assert_equivariant(e0, e3, **tol)
    f3 = eqt(d3)["forces"]
    assert_equivariant(f0[perm], f3, **tol)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("system", ["qm9", "mp"])
def test_batched_equivariance(dtype, system):
    """MACE B >= 2 异构多图批 O(3)/平移/跨图置换与图独立性（fp32 + fp64）。"""
    from equitorch.data.keys import BATCH_KEY, STRESS_KEY
    from equitorch.tests.utils.symmetry import rotation_matrix

    torch.manual_seed(206)
    if system == "qm9":
        frames = load_qm9(num=2, dtype=dtype)
    else:
        mp = load_mp(num=4, dtype=dtype)
        frames = [mp[0], mp[3]]
    assert frames[0][POSITIONS_KEY].shape[0] != frames[1][POSITIONS_KEY].shape[0]
    cfg = default_cfg(
        num_elements=6,
        num_layers=2,
        l_max=2,
        num_features=16,
        correlation=3,
        avg_num_neighbors=5.0,
    )
    cfg["atomic_numbers"] = list(species_for_source(frames, cfg["num_elements"]).atomic_numbers)
    with default_dtype(dtype):
        eqt = build_eqt_model(cfg).eval()
    data = fixture_data(frames, cfg, dtype)
    tol = (
        dict(rtol=1e-10, atol=1e-12)
        if dtype == torch.float64
        else dict(rtol=2e-5, atol=2e-5)
    )

    out0 = eqt(dict(data))

    for improper in (False, True):
        R = rotation_matrix(dtype, "cpu") * (-1 if improper else 1)
        d_r = dict(data, pos=data[POSITIONS_KEY] @ R.T)
        if "cell" in d_r and d_r["cell"].abs().sum() > 0:
            d_r["cell"] = data["cell"] @ R.T
        out_r = eqt(d_r)
        assert_equivariant(out0["total_energy"], out_r["total_energy"], **tol)
        assert_equivariant(out0["atomic_energy"], out_r["atomic_energy"], **tol)
        assert_equivariant(out0["forces"] @ R.T, out_r["forces"], **tol)
        if system == "mp":
            s_exp = R @ out0[STRESS_KEY] @ R.T
            assert_equivariant(s_exp.reshape(-1, 9), out_r[STRESS_KEY].reshape(-1, 9), **tol)

    shift = torch.tensor([[0.4, -0.3, 0.25], [0.0, 0.0, 0.0]], dtype=dtype)[data[BATCH_KEY]]
    out_t = eqt(dict(data, pos=data[POSITIONS_KEY] + shift))
    assert_equivariant(out0["total_energy"], out_t["total_energy"], **tol)
    assert_equivariant(out0["forces"], out_t["forces"], **tol)

    n = data[POSITIONS_KEY].shape[0]
    perm = torch.randperm(n)
    inv = torch.argsort(perm)
    d_p = dict(data)
    d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
    d_p["node_attrs"] = data["node_attrs"][perm]
    d_p[BATCH_KEY] = data[BATCH_KEY][perm]
    d_p["edge_index"] = inv[data["edge_index"]]
    out_p = eqt(d_p)
    assert_equivariant(out0["total_energy"], out_p["total_energy"], **tol)
    assert_equivariant(out0["atomic_energy"][perm], out_p["atomic_energy"], **tol)
    assert_equivariant(out0["forces"][perm], out_p["forces"], **tol)

    pert = dict(data, pos=data[POSITIONS_KEY].clone())
    idx1 = (data[BATCH_KEY] == 1).nonzero(as_tuple=True)[0][0]
    pert[POSITIONS_KEY][idx1] += torch.tensor([0.2, -0.1, 0.1], dtype=dtype)
    out_pert = eqt(pert)
    mask0 = data[BATCH_KEY] == 0
    assert_equivariant(out0["total_energy"][:1], out_pert["total_energy"][:1], **tol)
    assert_equivariant(out0["forces"][mask0], out_pert["forces"][mask0], **tol)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "cfg_kwargs",
    [
        dict(correlation=2, l_max=2, num_features=32),
        dict(correlation=3, l_max=1, num_features=16),
        dict(correlation=3, l_max=2, num_features=16, num_layers=3),
        dict(correlation=2, l_max=3, num_features=16),
    ],
)
def test_multi_settings(cfg_kwargs):
    """同一模块不同设置（correlation / max_ell / 层数）逐一验证。"""
    torch.set_default_dtype(torch.float64)
    src = load_qm9(1)[0]
    cfg = default_cfg(num_elements=4, avg_num_neighbors=5.0, **cfg_kwargs)
    cfg["atomic_numbers"] = list(
        species_for_source(src, cfg["num_elements"]).atomic_numbers
    )
    with default_dtype(torch.float64):
        ref = build_reference_model(cfg)
        eqt = build_eqt_model(cfg)
    eqt_sd, missing, unexpected = convert_and_load(ref, eqt)
    assert not unexpected
    data = fixture_data(src, cfg, torch.float64)
    ref_in = reference_input(data)
    ref.eval()
    eqt.eval()
    ref_out = ref(
        ref_in,
        training=True,
        compute_force=True,
        compute_virials=False,
        compute_stress=False,
    )
    eqt_out = convert_output(
        eqt(data),
        node_feats_layout=TransposeIrrepsLayout.from_segments(
            eqt.force_out.func.node_feats_segments, device=data["pos"].device
        ),
    )
    for k in ("energy", "forces"):
        compare_tensor(
            ref_out[k],
            eqt_out[k],
            name=k,
            representation_axes=(-1,) if k == "forces" else (),
            atol=1e-8,
            rtol=0.0,
        )
