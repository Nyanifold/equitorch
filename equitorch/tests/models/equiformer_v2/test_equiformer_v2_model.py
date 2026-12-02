"""EquiformerV2 整网测试：与参考 EV2 模块组装模型的前向/反向/二阶对拍。

参考侧通过 importlib 加载 references/equiformer_v2 原始模块并手工组装
（ocpmodels 未安装，不能直接 import EquiformerV2_OC20）。
测试覆盖：QM9 分子 + MP 晶体 × fp32/fp64，前向能量/力、dE/dpos、HVP。
"""

from __future__ import annotations

from equitorch.tests.utils.symmetry import assert_equivariant
import sys

import pytest
import torch

from equitorch.data import load_mp, load_qm9
from equitorch.data.keys import (
    BATCH_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)
from equitorch.tests.utils import equiformer_v2 as te

_SYSTEMS = [
    pytest.param("qm9", id="molecule"),
    pytest.param("mp", id="crystal"),
]


def _build_pair(cfg, dtype):
    with te.default_dtype(dtype):
        ref = te.build_reference_model(cfg)
        eqt = te.build_eqt_model(cfg)
    missing, unexpected = te.convert_and_load(ref, eqt)
    return ref, eqt, missing, unexpected


def _run_seeded(m, data, seed=0):
    torch.manual_seed(seed)
    d = {k: v.clone() for k, v in data.items()}
    # 由本次克隆的 pos 重算边向量/长度，保持对原 pos 的梯度连接
    pos = d[POSITIONS_KEY]
    ei = d[EDGE_INDEX_KEY]
    d[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]]
                           + d['edge_cell_shift'])
    d[EDGE_LENGTH_KEY] = d[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
    return m(d)


def _run_eqt_seeded(m, data, seed=0):
    """smooth Wigner 路径用：e3nn 坐标 -> equitorch 坐标（行向量 v_our = v_e3nn @ P.T）。"""
    torch.manual_seed(seed)
    d = {k: v.clone() for k, v in data.items()}
    P = torch.tensor([[0.0, 0.0, 1.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0]], dtype=d[POSITIONS_KEY].dtype,
                     device=d[POSITIONS_KEY].device)
    d[POSITIONS_KEY] = -(d[POSITIONS_KEY] @ P.T)
    d['edge_cell_shift'] = -(d['edge_cell_shift'] @ P.T)
    pos = d[POSITIONS_KEY]
    ei = d[EDGE_INDEX_KEY]
    d[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]]
                           + d['edge_cell_shift'])
    d[EDGE_LENGTH_KEY] = d[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
    return m(d)



def _sh_to_euc(f):
    """SH (y,z,x) -> 欧氏 (x,y,z)。"""
    return torch.stack([f[:, 2], f[:, 0], f[:, 1]], dim=1)


def _make_eqt_frame_data(src, cfg, dtype):
    """构造 smooth 路径使用的 equitorch 坐标系数据。"""
    data = te.fixture_data(src, cfg, dtype)
    d = {k: v.clone() for k, v in data.items()}
    P = torch.tensor([[0.0, 0.0, 1.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 1.0, 0.0]], dtype=d[POSITIONS_KEY].dtype,
                     device=d[POSITIONS_KEY].device)
    d[POSITIONS_KEY] = d[POSITIONS_KEY] @ P.T
    d['edge_cell_shift'] = d['edge_cell_shift'] @ P.T
    pos = d[POSITIONS_KEY]
    ei = d[EDGE_INDEX_KEY]
    d[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]] + d['edge_cell_shift'])
    d[EDGE_LENGTH_KEY] = d[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
    return d


class TestEV2Network:
    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        assert "_ref_ev2_e2e.transformer_block" in sys.modules, (
            "SELF-CHECK FAILED: reference EV2 transformer_block not loaded"
        )

    @pytest.mark.model
    def test_convert_no_truly_missing_weights(self):
        cfg = te.default_cfg()
        ref, eqt, missing, unexpected = _build_pair(cfg, torch.float32)
        assert unexpected == []
        assert not missing, "All constants require explicit reconstruction records"
    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("kind", _SYSTEMS)
    def test_forward_backward_hvp(self, kind, dtype):
        cfg = te.default_cfg()
        ref, eqt, missing, unexpected = _build_pair(cfg, dtype)
        assert unexpected == []
        src = (load_qm9 if kind == "qm9" else load_mp)(num=1, dtype=dtype)[0]
        data = te.fixture_data(src, cfg, dtype)
        data[POSITIONS_KEY] = data[POSITIONS_KEY].requires_grad_(True)
        ref.train()
        eqt.train()
        fwd_tol, hvp_tol = te.tolerances(dtype)

        # 前向（seed 复位，保证参考/equitorch 生成同一个 edge_rot_mat）
        ref_out = _run_seeded(ref, data, seed=0)
        eqt_out = _run_seeded(eqt, data, seed=0)

        n = data[POSITIONS_KEY].shape[0]
        for key in (TOTAL_ENERGY_KEY, FORCES_KEY):
            a, b = ref_out[key], eqt_out[key]
            if key == TOTAL_ENERGY_KEY:
                a, b = a / n, b / n
            assert torch.allclose(a, b, **fwd_tol), (
                f"{kind} (fp{dtype}): {key} 与参考不一致 "
                f"maxdiff={(a - b).abs().max().item():.3e}"
            )

        # 反向 dE/dpos
        def grad_of(m):
            out = _run_seeded(m, data, seed=0)
            return torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), data[POSITIONS_KEY]
            )[0]

        g_ref, g_eqt = grad_of(ref), grad_of(eqt)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol), (
            f"{kind} (fp{dtype}): dE/dpos 与参考不一致"
        )

        # 二阶 HVP
        v = torch.randn_like(data[POSITIONS_KEY])

        def hvp_of(m):
            out = _run_seeded(m, data, seed=0)
            g = torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), data[POSITIONS_KEY],
                create_graph=True,
            )[0]
            return torch.autograd.grad((g * v).sum(), data[POSITIONS_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref), hvp_of(eqt)
        assert not torch.isnan(hv_eqt).any(), f"{kind} (fp{dtype}): equitorch HVP 含 NaN"
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol), (
            f"{kind} (fp{dtype}): HVP 与参考不一致"
        )

    @pytest.mark.model
    def test_smooth_frame_policy_scale2_consistency(self):
        """smooth frame（scale=2）与 random_detached frame 的内部值一致性。"""
        dtype = torch.float64
        cfg = te.default_cfg()
        with te.default_dtype(dtype):
            cfg2 = dict(cfg)
            cfg2['s2_grid_scale'] = 2
            detached = te.build_eqt_model(cfg2)   # random_detached frame，scale=2
            cfg3 = dict(cfg2)
            cfg3['frame_policy'] = 'smooth'
            smooth = te.build_eqt_model(cfg3)   # smooth 路径，scale=2
        te._copy_common(detached, smooth, set())  # 只复制同形参数
        src = load_qm9(num=1, dtype=dtype)[0]
        data = te.fixture_data(src, cfg, dtype)
        detached.train()
        smooth.train()
        ref_out = _run_seeded(detached, data, seed=0)
        eqt_out = _run_eqt_seeded(smooth, data, seed=0)
        n = data[POSITIONS_KEY].shape[0]
        # 内部一致性：能量应达到 fp64 精度；力允许 1e-6（SO2/S2 数值底）。
        ediff = (ref_out[TOTAL_ENERGY_KEY] / n
                 - eqt_out[TOTAL_ENERGY_KEY] / n).abs().max().item()
        ref_f = _sh_to_euc(ref_out[FORCES_KEY])  # random_detached 输出使用来源向量坐标
        fdiff = (ref_f - eqt_out[FORCES_KEY]).abs().max().item()
        assert ediff < 1e-8, f"smooth path energy diff {ediff:.3e}"
        assert fdiff < 1e-5, f"smooth path force diff {fdiff:.3e}"

    @pytest.mark.model
    def test_smooth_model_translation_invariance(self):
        """smooth 生产路径：平移不变性。"""
        dtype = torch.float32
        cfg = te.default_cfg()
        cfg['frame_policy'] = 'smooth'
        cfg['s2_grid_scale'] = 2
        model = te.build_eqt_model(cfg).eval()
        src = load_qm9(num=1, dtype=dtype)[0]
        data = _make_eqt_frame_data(src, cfg, dtype)

        def energy(d):
            return model({k: v.clone() for k, v in d.items()})[TOTAL_ENERGY_KEY]

        e0 = energy(data)
        d_t = {k: v.clone() for k, v in data.items()}
        d_t[POSITIONS_KEY] = data[POSITIONS_KEY] + torch.randn(3) * 0.5
        e_t = energy(d_t)
        assert_equivariant(e0, e_t, rtol=0.0001, atol=1e-06)

    @pytest.mark.model
    def test_smooth_model_permutation_equivariance(self):
        """smooth 生产路径：置换等变性。"""
        dtype = torch.float32
        cfg = te.default_cfg()
        cfg['frame_policy'] = 'smooth'
        cfg['s2_grid_scale'] = 2
        model = te.build_eqt_model(cfg).eval()
        src = load_qm9(num=1, dtype=dtype)[0]
        data = _make_eqt_frame_data(src, cfg, dtype)
        n = data[POSITIONS_KEY].shape[0]
        perm = torch.randperm(n)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n)

        out0 = model({k: v.clone() for k, v in data.items()})
        d_p = {k: v.clone() for k, v in data.items()}
        d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
        d_p['atomic_numbers'] = data['atomic_numbers'][perm]
        d_p[EDGE_INDEX_KEY] = inv[data[EDGE_INDEX_KEY]]
        pos = d_p[POSITIONS_KEY]
        ei = d_p[EDGE_INDEX_KEY]
        d_p[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]]
                                 + d_p['edge_cell_shift'])
        d_p[EDGE_LENGTH_KEY] = d_p[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
        out_p = model(d_p)
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], rtol=0.0001, atol=1e-06)
        assert_equivariant(out0[FORCES_KEY][perm], out_p[FORCES_KEY], rtol=0.0001, atol=1e-05)

    @pytest.mark.model
    def test_smooth_model_rotation_equivariance(self):
        """smooth 生产路径：SO(3) 旋转等变性。"""
        dtype = torch.float32
        cfg = te.default_cfg()
        cfg['frame_policy'] = 'smooth'
        cfg['s2_grid_scale'] = 2
        torch.manual_seed(123)
        model = te.build_eqt_model(cfg).eval()
        src = load_qm9(num=1, dtype=dtype)[0]
        data = _make_eqt_frame_data(src, cfg, dtype)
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
    def test_smooth_model_compile_cuda(self):
        """smooth 生产路径：CUDA compile 前向+反向一致性。"""
        dtype = torch.float32
        cfg = te.default_cfg()
        cfg['frame_policy'] = 'smooth'
        cfg['s2_grid_scale'] = 2
        self._assert_compile_forward_backward(cfg, dtype)

    @pytest.mark.model
    @pytest.mark.compile
    @pytest.mark.parametrize("overrides", [
        {"num_layers": 2},
        {"use_m_share_rad": True},
        {"use_gate_act": True},
        {"use_grid_mlp": True},
    ], ids=["layers2", "m_share_rad", "gate_act", "grid_mlp"])
    def test_smooth_model_compile_variants_cuda(self, overrides):
        """smooth 生产路径：非默认 cfg 变体的 CUDA compile 前向+反向。"""
        dtype = torch.float32
        cfg = te.default_cfg()
        cfg.update(overrides)
        cfg['frame_policy'] = 'smooth'
        cfg['s2_grid_scale'] = 2
        self._assert_compile_forward_backward(cfg, dtype)

    def _assert_compile_forward_backward(self, cfg, dtype):
        model = te.build_eqt_model(cfg).cuda().train()
        src = load_qm9(num=1, dtype=dtype)[0]
        data = {k: v.cuda()
                for k, v in _make_eqt_frame_data(src, cfg, dtype).items()}
        c_model = torch.compile(model, fullgraph=True, dynamic=False)
        out_e = model({k: v.clone() for k, v in data.items()})
        out_c = c_model({k: v.clone() for k, v in data.items()})
        for key in (TOTAL_ENERGY_KEY, FORCES_KEY):
            assert torch.allclose(out_e[key], out_c[key], atol=1e-5)
        loss = out_c[TOTAL_ENERGY_KEY].sum()
        loss.backward()
        assert all(p.grad is not None for p in c_model.parameters()
                   if p.requires_grad)

    @pytest.mark.model
    def test_verify_conversion(self):
        cfg = te.default_cfg()
        ref, eqt, _, _ = _build_pair(cfg, torch.float32)
        src = load_qm9(num=1, dtype=torch.float32)[0]
        data = te.fixture_data(src, cfg, torch.float32)
        errs = te.verify_conversion(ref, eqt, data)
        assert set(errs.comparisons) >= {TOTAL_ENERGY_KEY, FORCES_KEY}
        assert errs.passed
        assert {'forward', 'input_gradients', 'input_hvp'} <= errs.scope
        assert 'parameter_gradients' in errs.not_checked

    @pytest.mark.model
    @pytest.mark.equivariance
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("system", ["qm9", "mp"])
    def test_smooth_model_batched_equivariance(self, system, dtype):
        """smooth 路径 B >= 2 异构多图批（含周期晶胞）：旋转/平移/跨图置换与独立性。"""
        from equitorch.tests.utils.symmetry import rotation_matrix

        torch.manual_seed(208)
        cfg = te.default_cfg()
        cfg["frame_policy"] = "smooth"
        cfg["use_gate_act"] = True
        cfg["use_sep_s2_act"] = False
        with te.default_dtype(dtype):
            model = te.build_eqt_model(cfg).eval()
        if system == "qm9":
            frames = load_qm9(num=2, dtype=dtype)
        else:
            mp = load_mp(num=4, dtype=dtype)
            frames = [mp[0], mp[3]]
        assert frames[0][POSITIONS_KEY].shape[0] != frames[1][POSITIONS_KEY].shape[0]
        data = te.convert_atomic_data(frames, cfg["cutoff"], dtype)

        def recompute_geometry(d):
            out = {k: v.clone() for k, v in d.items()}
            pos = out[POSITIONS_KEY]
            ei = out[EDGE_INDEX_KEY]
            if "unit_shifts" in out and "cell" in out:
                shifts = torch.einsum(
                    "ei,eij->ej",
                    out["unit_shifts"].to(out["cell"].dtype),
                    out["cell"][out[BATCH_KEY][ei[0]]],
                )
            else:
                shifts = out["edge_cell_shift"]
            out["edge_cell_shift"] = shifts
            out[EDGE_VECTORS_KEY] = pos[ei[1]] - pos[ei[0]] + shifts
            out[EDGE_LENGTH_KEY] = out[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
            return out

        tol = (
            dict(rtol=1e-10, atol=1e-12)
            if dtype == torch.float64
            else dict(rtol=2e-5, atol=2e-5)
        )
        base_in = recompute_geometry(data)
        out0 = model(dict(base_in))

        # SO(3) rotation (positions + unit cells)
        R = rotation_matrix(dtype, "cpu")
        d_r = dict(base_in, pos=base_in[POSITIONS_KEY] @ R.T, cell=base_in["cell"] @ R.T)
        out_r = model(recompute_geometry(d_r))
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY] @ R.T, out_r[FORCES_KEY], **tol)

        # Per-graph independent translation invariance
        shift = torch.tensor([[0.45, -0.35, 0.25], [0.0, 0.0, 0.0]], dtype=dtype)[
            base_in[BATCH_KEY]
        ]
        out_t = model(recompute_geometry(dict(base_in, pos=base_in[POSITIONS_KEY] + shift)))
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_t[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY], out_t[FORCES_KEY], **tol)

        # Cross-graph permutation equivariance
        n = base_in[POSITIONS_KEY].shape[0]
        perm = torch.randperm(n)
        inv = torch.argsort(perm)
        d_p = dict(base_in)
        d_p[POSITIONS_KEY] = base_in[POSITIONS_KEY][perm]
        d_p["atomic_numbers"] = base_in["atomic_numbers"][perm]
        d_p[BATCH_KEY] = base_in[BATCH_KEY][perm]
        d_p[EDGE_INDEX_KEY] = inv[base_in[EDGE_INDEX_KEY]]
        out_p = model(recompute_geometry(d_p))
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY][perm], out_p[FORCES_KEY], **tol)

        # Graph isolation: perturbing graph 1 leaves graph 0 unchanged
        d_pert = dict(base_in, pos=base_in[POSITIONS_KEY].clone())
        idx1 = (base_in[BATCH_KEY] == 1).nonzero(as_tuple=True)[0][0]
        d_pert[POSITIONS_KEY][idx1] += torch.tensor([0.2, -0.15, 0.1], dtype=dtype)
        out_pert = model(recompute_geometry(d_pert))
        mask0 = base_in[BATCH_KEY] == 0
        assert_equivariant(out0[TOTAL_ENERGY_KEY][:1], out_pert[TOTAL_ENERGY_KEY][:1], **tol)
        assert_equivariant(out0[FORCES_KEY][mask0], out_pert[FORCES_KEY][mask0], **tol)
