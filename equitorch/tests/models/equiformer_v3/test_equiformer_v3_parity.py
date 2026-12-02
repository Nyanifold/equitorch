"""EquiformerV3 整网对拍测试（参考手工组装模型 vs equitorch 模型）。

参考模型使用未修改的原始模块组装，覆盖 QM9 + MP × fp32/fp64。
能量为不变量，力及位置梯度/HVP保留Cartesian向量轴；来源detached frame的
迁移一致性与其坐标物理协变性分开声明。比较保留mean与worst-vector L2。
"""

from __future__ import annotations

import sys

import pytest
import torch

from equitorch.data import load_mp, load_qm9
from equitorch.data.keys import (
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)
from equitorch.tests.utils import equiformer_v3 as te
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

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
    pos = d[POSITIONS_KEY]
    ei = d[EDGE_INDEX_KEY]
    d[EDGE_VECTORS_KEY] = (pos[ei[1]] - pos[ei[0]]
                           + d['edge_cell_shift'])
    d[EDGE_LENGTH_KEY] = d[EDGE_VECTORS_KEY].norm(dim=-1, keepdim=True)
    return m(d)


class TestEV3Parity:
    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        assert "_ref_ev3_e2e.transformer_block" in sys.modules, (
            "SELF-CHECK FAILED: reference EV3 transformer_block not loaded"
        )

    @pytest.mark.model
    @pytest.mark.parity
    def test_convert_no_truly_missing_weights(self):
        cfg = te.default_cfg()
        ref, eqt, missing, unexpected = _build_pair(cfg, torch.float32)
        assert unexpected == []
        assert not missing, "All fixed plans must be explicitly accounted for"
    @pytest.mark.model
    @pytest.mark.parity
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

        ref_out = _run_seeded(ref, data, seed=0)
        eqt_out = _run_seeded(eqt, data, seed=0)

        n = data[POSITIONS_KEY].shape[0]
        for key in (TOTAL_ENERGY_KEY, FORCES_KEY):
            a, b = ref_out[key], eqt_out[key]
            if key == TOTAL_ENERGY_KEY:
                a, b = a / n, b / n
            _compare(a, b, f"{kind} {key}",
                     representation_axes=(-1,) if key == FORCES_KEY else ())

        def grad_of(m):
            out = _run_seeded(m, data, seed=0)
            return torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), data[POSITIONS_KEY])[0]

        g_ref, g_eqt = grad_of(ref), grad_of(eqt)
        _compare(g_ref, g_eqt, f"{kind} position gradient", representation_axes=(-1,))

        v = torch.randn_like(data[POSITIONS_KEY])

        def hvp_of(m):
            out = _run_seeded(m, data, seed=0)
            g = torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), data[POSITIONS_KEY],
                create_graph=True)[0]
            return torch.autograd.grad((g * v).sum(), data[POSITIONS_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref), hvp_of(eqt)
        _compare(hv_ref, hv_eqt, f"{kind} position HVP", second=True,
                 representation_axes=(-1,))


    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("overrides", [
        {"use_add_merge": True, "use_rad_l_parametrization": True},
        {"use_add_merge": False, "use_rad_l_parametrization": False},
    ], ids=["add_merge", "m_radial"])
    def test_forward_backward_variants(self, overrides):
        dtype = torch.float32
        cfg = te.default_cfg()
        cfg.update(overrides)
        ref, eqt, missing, unexpected = _build_pair(cfg, dtype)
        assert unexpected == []
        src = load_qm9(num=1, dtype=dtype)[0]
        data = te.fixture_data(src, cfg, dtype)
        data[POSITIONS_KEY] = data[POSITIONS_KEY].requires_grad_(True)
        ref.train()
        eqt.train()

        ref_out = _run_seeded(ref, data, seed=0)
        eqt_out = _run_seeded(eqt, data, seed=0)
        n = data[POSITIONS_KEY].shape[0]
        for key in (TOTAL_ENERGY_KEY, FORCES_KEY):
            a, b = ref_out[key], eqt_out[key]
            if key == TOTAL_ENERGY_KEY:
                a, b = a / n, b / n
            _compare(a, b, f"{overrides} {key}",
                     representation_axes=(-1,) if key == FORCES_KEY else ())

        def grad_of(m):
            out = _run_seeded(m, data, seed=0)
            return torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), data[POSITIONS_KEY])[0]

        g_ref, g_eqt = grad_of(ref), grad_of(eqt)
        _compare(g_ref, g_eqt, f"{overrides} position gradient", representation_axes=(-1,))

    @pytest.mark.model
    @pytest.mark.parity
    def test_verify_conversion(self):
        cfg = te.default_cfg()
        ref, eqt, missing, unexpected = _build_pair(cfg, torch.float32)
        assert unexpected == []
        src = load_qm9(num=1, dtype=torch.float32)[0]
        data = te.fixture_data(src, cfg, torch.float32)
        errs = te.verify_conversion(ref, eqt, data)
        assert set(errs.comparisons) >= {TOTAL_ENERGY_KEY, FORCES_KEY}
        assert errs.passed
        assert {'forward', 'input_gradients', 'input_hvp'} <= errs.scope
        assert 'parameter_gradients' in errs.not_checked
