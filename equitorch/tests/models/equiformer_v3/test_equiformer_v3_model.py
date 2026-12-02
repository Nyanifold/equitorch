"""EquiformerV3 整网冒烟测试（dict→dict，能量 + 直接力头）。"""

from __future__ import annotations

from equitorch.tests.utils.symmetry import assert_equivariant
import pytest
import torch

from equitorch.convert.models.equiformer_v2 import convert_atomic_data
from equitorch.data import load_qm9
from equitorch.data.keys import (
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)
from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel


def _default_cfg(**overrides):
    cfg = dict(
        lmax=2, mmax=1, num_channels=8, attn_hidden_channels=8,
        num_heads=2, attn_alpha_channels=4, attn_value_channels=4,
        ffn_hidden_channels=16, num_layers=1, max_num_elements=90,
        num_radial_basis=8, cutoff=4.0, edge_channels=8,
        attn_activation='sep_s2', ffn_activation='sep_s2',
        use_grid_mlp=False, norm_type='sep_layer_norm',
        attn_grid_resolution=(20, 8), ffn_grid_resolution=(20, 20),
        otf_graph=False, frame_policy='smooth',
    )
    cfg.update(overrides)
    return cfg


def _make_data(src, cfg, dtype):
    data = convert_atomic_data(src, cfg['cutoff'], dtype)
    P = torch.tensor([[0.0, 0.0, 1.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0]], dtype=dtype)
    data[POSITIONS_KEY] = data[POSITIONS_KEY] @ P.T
    data['edge_cell_shift'] = data['edge_cell_shift'] @ P.T
    pos = data[POSITIONS_KEY]
    ei = data[EDGE_INDEX_KEY]
    data[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]]
                              + data['edge_cell_shift'])
    data[EDGE_LENGTH_KEY] = data[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
    return data


def _build_model(cfg, dtype):
    # 当前测试仅使用 float32；dtype 参数保留以对齐 V2 测试工具签名。
    return EquiformerV3EnergyModel(**cfg)



@pytest.mark.model
@pytest.mark.parity
def test_forward_backward_merge_gates2():
    torch.manual_seed(0)
    dtype = torch.float32
    cfg = _default_cfg()
    cfg.update(attn_activation='sep-merge_gates2_swiglu',
               ffn_activation='sep-merge_gates2_swiglu',
               use_grid_mlp=True, norm_type='merge_layer_norm',
               use_gate_force_head=True)
    src = load_qm9(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    model = _build_model(cfg, dtype).train()
    out = model({k: v.clone() for k, v in data.items()})
    assert out[TOTAL_ENERGY_KEY].shape == (1,)
    assert out[FORCES_KEY].shape == (data[POSITIONS_KEY].shape[0], 3)
    loss = out[TOTAL_ENERGY_KEY].sum() + out[FORCES_KEY].pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters()
               if p.requires_grad)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="CUDA not available")
def test_direct_model_compile_merge_cuda():
    dtype = torch.float32
    cfg = _default_cfg()
    cfg.update(attn_activation='sep-merge_gates2_swiglu',
               ffn_activation='sep-merge_gates2_swiglu',
               use_grid_mlp=True, norm_type='merge_layer_norm',
               use_gate_force_head=True)
    src = load_qm9(num=1, dtype=dtype)[0]
    data = {k: v.cuda() for k, v in _make_data(src, cfg, dtype).items()}
    model = _build_model(cfg, dtype).cuda().train()
    c_model = torch.compile(model, fullgraph=True, dynamic=False)
    out_e = model({k: v.clone() for k, v in data.items()})
    out_c = c_model({k: v.clone() for k, v in data.items()})
    for key in (TOTAL_ENERGY_KEY, FORCES_KEY):
        assert torch.allclose(out_e[key], out_c[key], atol=1e-5)
    loss = out_c[TOTAL_ENERGY_KEY].sum() + out_c[FORCES_KEY].pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in c_model.parameters()
               if p.requires_grad)



@pytest.mark.model
@pytest.mark.parity
def test_gradient_model_forces_match_autograd():
    from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel
    torch.manual_seed(0)
    dtype = torch.float32
    cfg = _default_cfg()
    cfg.pop('frame_policy', None)
    src = load_qm9(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    model = EquiformerV3GradientModel(
        lmax=cfg['lmax'], mmax=cfg['mmax'], num_channels=cfg['num_channels'],
        attn_hidden_channels=cfg['attn_hidden_channels'],
        num_heads=cfg['num_heads'],
        attn_alpha_channels=cfg['attn_alpha_channels'],
        attn_value_channels=cfg['attn_value_channels'],
        ffn_hidden_channels=cfg['ffn_hidden_channels'],
        num_layers=cfg['num_layers'], max_num_elements=cfg['max_num_elements'],
        num_radial_basis=cfg['num_radial_basis'], cutoff=cfg['cutoff'],
        edge_channels=cfg['edge_channels'],
        attn_activation=cfg['attn_activation'],
        ffn_activation=cfg['ffn_activation'],
        use_grid_mlp=cfg['use_grid_mlp'], norm_type=cfg['norm_type'],
        attn_grid_resolution=cfg['attn_grid_resolution'],
        ffn_grid_resolution=cfg['ffn_grid_resolution'],
        frame_policy='random_detached')
    out = model({k: v.clone() for k, v in data.items()})
    assert out[TOTAL_ENERGY_KEY].shape == (1,)
    assert out[FORCES_KEY].shape == data[POSITIONS_KEY].shape

    # 与 energy_model + 手动 autograd 比较力
    d = {k: v.clone() for k, v in data.items()}
    d.pop(EDGE_VECTORS_KEY, None)
    d[POSITIONS_KEY] = d[POSITIONS_KEY].requires_grad_(True)
    e = model.force_out.func(d)[TOTAL_ENERGY_KEY].sum()
    f = -torch.autograd.grad(e, d[POSITIONS_KEY], create_graph=True)[0]
    assert torch.allclose(out[FORCES_KEY], f, atol=1e-5)

    loss = out[TOTAL_ENERGY_KEY].sum() + out[FORCES_KEY].pow(2).mean()
    loss.backward()



@pytest.mark.model
@pytest.mark.parity
def test_direct_stress_head_shape_and_backward():
    from equitorch.data import load_mp
    from equitorch.data.keys import STRESS_KEY
    torch.manual_seed(0)
    dtype = torch.float32
    cfg = _default_cfg()
    cfg['regress_stress'] = True
    src = load_mp(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    model = _build_model(cfg, dtype).train()
    out = model({k: v.clone() for k, v in data.items()})
    assert out[STRESS_KEY].shape == (1, 9)
    assert torch.isfinite(out[STRESS_KEY]).all()
    loss = (out[TOTAL_ENERGY_KEY].sum() + out[FORCES_KEY].pow(2).mean()
            + out[STRESS_KEY].pow(2).mean())
    loss.backward()
    assert all(p.grad is not None for p in model.parameters()
               if p.requires_grad)



@pytest.mark.model
@pytest.mark.parity
def test_otf_graph_forward():
    torch.manual_seed(0)
    dtype = torch.float32
    cfg = _default_cfg()
    cfg['otf_graph'] = True
    src = load_qm9(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    # 去掉预构图；模型应自己建图。
    data.pop(EDGE_INDEX_KEY, None)
    data.pop(EDGE_VECTORS_KEY, None)
    data.pop(EDGE_LENGTH_KEY, None)
    data.pop('edge_cell_shift', None)
    model = _build_model(cfg, dtype).eval()
    out_data = {k: v.clone() for k, v in data.items()}
    out = model(out_data)
    assert out[TOTAL_ENERGY_KEY].shape == (1,)
    assert out[FORCES_KEY].shape == data[POSITIONS_KEY].shape
    assert EDGE_INDEX_KEY in out_data

@pytest.mark.model
@pytest.mark.parity
def test_forward_backward_shapes():
    torch.manual_seed(0)
    dtype = torch.float32
    cfg = _default_cfg()
    src = load_qm9(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    model = _build_model(cfg, dtype).train()
    out = model({k: v.clone() for k, v in data.items()})
    assert out[TOTAL_ENERGY_KEY].shape == (1,)
    assert out[FORCES_KEY].shape == (data[POSITIONS_KEY].shape[0], 3)
    loss = out[TOTAL_ENERGY_KEY].sum() + out[FORCES_KEY].pow(2).mean()
    loss.backward()
    assert all(p.grad is not None for p in model.parameters()
               if p.requires_grad)


@pytest.mark.model
@pytest.mark.parity
def test_direct_model_translation_invariance():
    torch.manual_seed(0)
    dtype = torch.float32
    cfg = _default_cfg()
    src = load_qm9(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    model = _build_model(cfg, dtype).eval()

    def energy(d):
        return model({k: v.clone() for k, v in d.items()})[TOTAL_ENERGY_KEY]

    e0 = energy(data)
    d_t = {k: v.clone() for k, v in data.items()}
    d_t[POSITIONS_KEY] = data[POSITIONS_KEY] + torch.randn(3) * 0.5
    e_t = energy(d_t)
    assert_equivariant(e0, e_t, rtol=0.0001, atol=1e-06)


@pytest.mark.model
@pytest.mark.parity
def test_direct_model_rotation_equivariance():
    torch.manual_seed(123)
    dtype = torch.float32
    cfg = _default_cfg()
    src = load_qm9(num=1, dtype=dtype)[0]
    data = _make_data(src, cfg, dtype)
    model = _build_model(cfg, dtype).eval()

    torch.manual_seed(42)
    A = torch.randn(3, 3)
    Q, _ = torch.linalg.qr(A)
    det = torch.det(Q)
    Q[:, 2] *= torch.where(det < 0, -1.0, 1.0)

    out0 = model({k: v.clone() for k, v in data.items()})
    d_r = {k: v.clone() for k, v in data.items()}
    d_r[POSITIONS_KEY] = data[POSITIONS_KEY] @ Q.T
    pos = d_r[POSITIONS_KEY]
    ei = d_r[EDGE_INDEX_KEY]
    d_r[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]]
                             + d_r['edge_cell_shift'])
    d_r[EDGE_LENGTH_KEY] = d_r[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
    out_r = model(d_r)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], rtol=0.0001, atol=1e-06)
    assert_equivariant(out0[FORCES_KEY] @ Q.T, out_r[FORCES_KEY], rtol=0.0001, atol=1e-05)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(),
                    reason="CUDA not available")
def test_direct_model_compile_cuda():
    dtype = torch.float32
    cfg = _default_cfg()
    src = load_qm9(num=1, dtype=dtype)[0]
    data = {k: v.cuda() for k, v in _make_data(src, cfg, dtype).items()}
    model = _build_model(cfg, dtype).cuda().train()
    c_model = torch.compile(model, fullgraph=True, dynamic=False)
    out_e = model({k: v.clone() for k, v in data.items()})
    out_c = c_model({k: v.clone() for k, v in data.items()})
    for key in (TOTAL_ENERGY_KEY, FORCES_KEY):
        assert torch.allclose(out_e[key], out_c[key], atol=1e-5)
    loss = out_c[TOTAL_ENERGY_KEY].sum()
    loss.backward()
    assert all(p.grad is not None for p in c_model.parameters()
               if p.requires_grad)


def _ev3_batched_inputs(system: str, cutoff: float, dtype: torch.dtype):
    from equitorch.data import load_mp

    if system == "qm9":
        frames = load_qm9(num=2, dtype=dtype)
    else:
        mp = load_mp(num=4, dtype=dtype)
        frames = [mp[2], mp[3]]
    assert frames[0][POSITIONS_KEY].shape[0] != frames[1][POSITIONS_KEY].shape[0]
    data = convert_atomic_data(frames, cutoff, dtype)
    # Use canonical coordinates natively with smooth frame_policy
    data.pop(EDGE_VECTORS_KEY, None)
    data.pop(EDGE_LENGTH_KEY, None)
    data.pop("edge_cell_shift", None)
    return data


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("system", ["qm9", "mp"])
def test_direct_model_batched_equivariance(dtype, system):
    """EquiformerV3EnergyModel (direct forces + stress) B=2 等变与跨图独立性。"""
    from equitorch.data.keys import BATCH_KEY, STRESS_KEY
    from equitorch.tests.utils.allegro import default_dtype
    from equitorch.tests.utils.symmetry import rotation_matrix

    torch.manual_seed(210)
    cfg = _default_cfg(
        lmax=2,
        mmax=1,
        regress_forces=True,
        regress_stress=True,
        direct_prediction=True,
        attn_activation="gate",
        ffn_activation="gate",
        use_gate_force_head=True,
        frame_policy="smooth",
        lattice_dtype=None,
    )
    with default_dtype(dtype):
        model = EquiformerV3EnergyModel(**cfg).eval()
    data = _ev3_batched_inputs(system, cfg["cutoff"], dtype)
    tol = (
        dict(rtol=1e-10, atol=1e-12)
        if dtype == torch.float64
        else dict(rtol=2e-5, atol=2e-5)
    )
    out0 = model({k: v.clone() for k, v in data.items()})

    # SO(3) rotation (pos + cell)
    R = rotation_matrix(dtype, "cpu")
    d_r = {k: v.clone() for k, v in data.items()}
    d_r[POSITIONS_KEY] = data[POSITIONS_KEY] @ R.T
    d_r["cell"] = data["cell"] @ R.T
    out_r = model(d_r)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], **tol)
    assert_equivariant(out0[FORCES_KEY] @ R.T, out_r[FORCES_KEY], **tol)
    s_exp = (R @ out0[STRESS_KEY].reshape(-1, 3, 3) @ R.T).reshape(-1, 9)
    assert_equivariant(s_exp, out_r[STRESS_KEY], **tol)

    # Per-graph independent translation invariance
    shift = torch.tensor([[0.4, -0.3, 0.25], [0.0, 0.0, 0.0]], dtype=dtype)[data[BATCH_KEY]]
    d_t = {k: v.clone() for k, v in data.items()}
    d_t[POSITIONS_KEY] = data[POSITIONS_KEY] + shift
    out_t = model(d_t)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_t[TOTAL_ENERGY_KEY], **tol)
    assert_equivariant(out0[FORCES_KEY], out_t[FORCES_KEY], **tol)
    assert_equivariant(out0[STRESS_KEY], out_t[STRESS_KEY], **tol)

    # Cross-graph permutation equivariance
    n = data[POSITIONS_KEY].shape[0]
    perm = torch.randperm(n)
    inv = torch.argsort(perm)
    d_p = {k: v.clone() for k, v in data.items()}
    d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
    d_p["atomic_numbers"] = data["atomic_numbers"][perm]
    d_p[BATCH_KEY] = data[BATCH_KEY][perm]
    d_p[EDGE_INDEX_KEY] = inv[data[EDGE_INDEX_KEY]]
    out_p = model(d_p)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], **tol)
    assert_equivariant(out0[FORCES_KEY][perm], out_p[FORCES_KEY], **tol)
    assert_equivariant(out0[STRESS_KEY], out_p[STRESS_KEY], **tol)

    # Graph isolation
    d_pert = {k: v.clone() for k, v in data.items()}
    idx1 = (data[BATCH_KEY] == 1).nonzero(as_tuple=True)[0][0]
    d_pert[POSITIONS_KEY][idx1] += torch.tensor([0.2, -0.1, 0.15], dtype=dtype)
    out_pert = model(d_pert)
    mask0 = data[BATCH_KEY] == 0
    assert_equivariant(out0[TOTAL_ENERGY_KEY][:1], out_pert[TOTAL_ENERGY_KEY][:1], **tol)
    assert_equivariant(out0[FORCES_KEY][mask0], out_pert[FORCES_KEY][mask0], **tol)
    assert_equivariant(out0[STRESS_KEY][:1], out_pert[STRESS_KEY][:1], **tol)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("system", ["qm9", "mp"])
def test_gradient_model_batched_equivariance(dtype, system):
    """EquiformerV3GradientModel（含保守力/应力/位力头）B=2 等变与跨图独立性。"""
    from equitorch.data.keys import BATCH_KEY, STRESS_KEY, VIRIAL_KEY
    from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel
    from equitorch.tests.utils.allegro import default_dtype
    from equitorch.tests.utils.symmetry import rotation_matrix

    torch.manual_seed(212)
    cfg = _default_cfg(
        lmax=2,
        mmax=1,
        regress_forces=True,
        regress_stress=True,
        attn_activation="gate",
        ffn_activation="gate",
        frame_policy="smooth",
        lattice_dtype=None,
    )
    with default_dtype(dtype):
        model = EquiformerV3GradientModel(**cfg).eval()
    data = _ev3_batched_inputs(system, cfg["cutoff"], dtype)
    tol = (
        dict(rtol=1e-10, atol=1e-12)
        if dtype == torch.float64
        else dict(rtol=2e-5, atol=2e-5)
    )
    out0 = model({k: v.clone() for k, v in data.items()})

    R = rotation_matrix(dtype, "cpu")
    d_r = {k: v.clone() for k, v in data.items()}
    d_r[POSITIONS_KEY] = data[POSITIONS_KEY] @ R.T
    d_r["cell"] = data["cell"] @ R.T
    out_r = model(d_r)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], **tol)
    assert_equivariant(out0[FORCES_KEY] @ R.T, out_r[FORCES_KEY], **tol)
    v_exp = (R @ out0[VIRIAL_KEY] @ R.T).reshape(-1, 9)
    assert_equivariant(v_exp, out_r[VIRIAL_KEY].reshape(-1, 9), **tol)
    if system == "mp":
        s_exp = (R @ out0[STRESS_KEY] @ R.T).reshape(-1, 9)
        assert_equivariant(s_exp, out_r[STRESS_KEY].reshape(-1, 9), **tol)

    shift = torch.tensor([[0.45, -0.35, 0.2], [0.0, 0.0, 0.0]], dtype=dtype)[data[BATCH_KEY]]
    d_t = {k: v.clone() for k, v in data.items()}
    d_t[POSITIONS_KEY] = data[POSITIONS_KEY] + shift
    out_t = model(d_t)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_t[TOTAL_ENERGY_KEY], **tol)
    assert_equivariant(out0[FORCES_KEY], out_t[FORCES_KEY], **tol)
    if system == "mp":
        assert_equivariant(out0[STRESS_KEY].reshape(-1, 9), out_t[STRESS_KEY].reshape(-1, 9), **tol)

    n = data[POSITIONS_KEY].shape[0]
    perm = torch.randperm(n)
    inv = torch.argsort(perm)
    d_p = {k: v.clone() for k, v in data.items()}
    d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
    d_p["atomic_numbers"] = data["atomic_numbers"][perm]
    d_p[BATCH_KEY] = data[BATCH_KEY][perm]
    d_p[EDGE_INDEX_KEY] = inv[data[EDGE_INDEX_KEY]]
    out_p = model(d_p)
    assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], **tol)
    assert_equivariant(out0[FORCES_KEY][perm], out_p[FORCES_KEY], **tol)
    if system == "mp":
        assert_equivariant(out0[STRESS_KEY].reshape(-1, 9), out_p[STRESS_KEY].reshape(-1, 9), **tol)

    d_pert = {k: v.clone() for k, v in data.items()}
    idx1 = (data[BATCH_KEY] == 1).nonzero(as_tuple=True)[0][0]
    d_pert[POSITIONS_KEY][idx1] += torch.tensor([0.2, -0.1, 0.1], dtype=dtype)
    out_pert = model(d_pert)
    mask0 = data[BATCH_KEY] == 0
    assert_equivariant(out0[TOTAL_ENERGY_KEY][:1], out_pert[TOTAL_ENERGY_KEY][:1], **tol)
    assert_equivariant(out0[FORCES_KEY][mask0], out_pert[FORCES_KEY][mask0], **tol)
