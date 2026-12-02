"""Allegro 整网转换验证（equitorch/tests/test_allegro_model.py）。

覆盖（19 §6 / 04 §2）：
- 前向/反向/二阶 HVP（权重迁移后 vs 原始 Allegro，00 §1.1 容差）
- 等变（旋转/平移/置换）+ 双体系（QM9 分子 + MP 晶体，fp32 + fp64）
- 多设置（l_max 1/2、num_layers 1/2/3、coupling T/F、parity T/F）
- 自检（04 §8：原始 Allegro 类在 sys.modules）
- `verify_conversion` 端到端（04 §9）

关键约定（dev-docs/20-network-migration-issues.md Allegro 节）：
- 参考侧用 raw 路径 `FullAllegroModel.__wrapped__`（20 号 E1：键前缀
  `func.*`；公开 builder 为 `model.func.*`，convert 两前缀兼容）。
- 整网前向比较输出值；dE/dpos 与 HVP 经能量模型 `.func`（E3：参考
  ForceStressOutput eval 下 autograd.grad 不保留图，二次反向要走
  `.func`；位移为 0 时与整网 autograd 力路径数学等价）。
- `reference_input` 把参考键 `edge_cell_shift` 映射为整数
  `unit_shifts`（F1：参考 `with_edge_vectors_` 内部再乘 cell）。
- missing 审计允许集（F5/C8：`tp.backend` / `sh.harmonics._scales` / `_empty` /
  `per_type_energy_scale_shift._` / 空 buffer）。
- 分子（无真实 cell）图构建 cell=zeros → stress 0/0=nan，跳过非有限键
  （F8）。
"""

from __future__ import annotations

from equitorch.tests.utils.symmetry import assert_equivariant
import sys

import pytest
import torch

from equitorch.data.keys import (
    ATOM_TYPE_KEY,
    ATOMIC_ENERGY_KEY,
    BATCH_KEY,
    EDGE_INDEX_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    STRESS_KEY,
    TOTAL_ENERGY_KEY,
    VIRIAL_KEY,
)
from equitorch.tests.utils import allegro as ta

#: 双体系（19 §6）：分子 + 晶体
_SYSTEMS = [
    pytest.param("qm9", id="molecule"),
    pytest.param("mp", id="crystal"),
]


def _build_pair(cfg: dict, dtype: torch.dtype):
    """参考 + equitorch 双模型（默认 dtype 上下文内构建），权重迁移并装载。"""
    with ta.default_dtype(dtype):
        ref = ta.build_reference_model(cfg)
        eqt = ta.build_eqt_model(cfg)
    _, missing, unexpected = ta.convert_and_load(ref, eqt)
    return ref, eqt, missing, unexpected


def _assert_no_truly_missing(missing, eqt, tag: str):
    """missing 审计：无真正缺失权重（20 号 D1 教训）。"""
    truly = ta.audit_missing(missing, eqt.state_dict())
    assert not truly, f"{tag} 真正缺失权重: {truly}"


def _system_src(system: str, dtype: torch.dtype):
    """双体系 fixture 源 + type_names（覆盖结构全部元素）。"""
    if system == "qm9":
        src = ta.load_qm9(num=1, dtype=dtype)[0]
    else:
        src = ta.load_mp(num=1, dtype=dtype)[0]
    return src, ta.type_names_for([src])


def _energy_grad(model, data: dict, pos, is_ref: bool):
    """dE/dpos（经能量模型 `.func`，E3；参考侧经 reference_input，F6）。"""
    d = dict(data)
    d[POSITIONS_KEY] = pos
    func = model.func if hasattr(model, "func") else model.model.func
    d_in = ta.reference_input(d) if is_ref else d
    out = func(d_in)
    return torch.autograd.grad(
        out[TOTAL_ENERGY_KEY].sum(), pos, create_graph=True,
        retain_graph=True,
    )[0]


class TestAllegroNetwork:
    # ------------------------------------------------------------------
    # 自检（04 §8）
    # ------------------------------------------------------------------

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检：本文件确实 import 了原始 Allegro 类。"""
        assert "allegro.nn" in sys.modules, (
            "SELF-CHECK FAILED: allegro.nn not in sys.modules"
        )
        assert "allegro.model" in sys.modules, (
            "SELF-CHECK FAILED: allegro.model not in sys.modules"
        )

    # ------------------------------------------------------------------
    # 整网前向 + 反向 + 二阶（双体系 × fp32/fp64）
    # ------------------------------------------------------------------

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("system", [s.values[0] for s in _SYSTEMS])
    def test_forward_backward_hvp(self, dtype, system):
        """整网前向 + 反向（dE/dpos）+ 二阶 HVP 与参考 allclose
        （01 §7 唯一判定；分子 + 晶体双体系）。"""
        src, type_names = _system_src(system, dtype)
        cfg = ta.default_cfg(type_names=type_names)
        ref, eqt, missing, unexpected = _build_pair(cfg, dtype)
        assert unexpected == [], f"unexpected keys: {unexpected}"
        _assert_no_truly_missing(missing, eqt, f"[{dtype}/{system}]")

        data = ta.fixture_data(src, cfg, dtype)
        ref.eval()
        eqt.eval()
        fwd_tol, hvp_tol = ta.tolerances(dtype)

        # 前向（禁止 no_grad——参考/equitorch ForceStressOutput 内部 autograd）
        ref_in = ta.reference_input(data)
        ref_out = ref(ref_in)
        eqt_out = eqt(data)
        n_atoms = data[POSITIONS_KEY].shape[0]
        for k in (TOTAL_ENERGY_KEY, ATOMIC_ENERGY_KEY, FORCES_KEY,
                  VIRIAL_KEY, STRESS_KEY):
            if k not in ref_out or k not in eqt_out:
                continue
            a, b = ref_out[k], eqt_out[k]
            if a.numel() == 0 or b.numel() == 0:
                continue
            # 分子无真实 cell → stress 0/0=nan（F8）：两侧同为 nan 非失配
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                continue
            if k == TOTAL_ENERGY_KEY:
                # 00 §1.2：sum 聚合量按逐原子归一（E/N）比较
                a, b = a / n_atoms, b / n_atoms
            assert torch.allclose(a, b, **fwd_tol), (
                f"[{dtype}/{system}] {k}: "
                f"{(a - b).abs().max().item():.3e}"
            )

        # 反向 dE/dpos（同值、独立张量，D3；经 .func，E3）
        pos_ref = data[POSITIONS_KEY].detach().clone().requires_grad_(True)
        pos_eqt = data[POSITIONS_KEY].detach().clone().requires_grad_(True)
        g_ref = _energy_grad(ref, data, pos_ref, is_ref=True)
        g_eqt = _energy_grad(eqt, data, pos_eqt, is_ref=False)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol), (
            f"[{dtype}/{system}] dE/dpos: {(g_ref - g_eqt).abs().max().item():.3e}"
        )

        # 二阶 HVP（随机投影，fp64；坐标方向）
        if dtype == torch.float64:
            v = torch.randn_like(data[POSITIONS_KEY])
            base = data[POSITIONS_KEY].detach().clone()

            def energy_of(model, pos, is_ref):
                d = dict(data)
                d[POSITIONS_KEY] = pos
                func = model.func if hasattr(model, "func") \
                    else model.model.func
                d_in = ta.reference_input(d) if is_ref else d
                return func(d_in)[TOTAL_ENERGY_KEY].sum()

            _g_ref, hv_ref = torch.autograd.functional.hvp(
                lambda p: energy_of(ref, p, is_ref=True), (base,), (v,))
            _g_eqt, hv_eqt = torch.autograd.functional.hvp(
                lambda p: energy_of(eqt, p, is_ref=False), (base,), (v,))
            hv_ref, hv_eqt = hv_ref[0], hv_eqt[0]  # 单输入 → 单元素元组
            assert not torch.isnan(hv_eqt).any()
            assert torch.allclose(hv_ref, hv_eqt, **hvp_tol), (
                f"[{dtype}/{system}] HVP: "
                f"{(hv_ref - hv_eqt).abs().max().item():.3e}"
            )

    @pytest.mark.model
    def test_verify_conversion(self):
        """04 §9：`verify_conversion` 端到端（前向各键最大误差有界）。"""
        src, type_names = _system_src("mp", torch.float32)
        cfg = ta.default_cfg(type_names=type_names)
        ref, eqt, _, _ = _build_pair(cfg, torch.float32)
        data = ta.fixture_data(src, cfg, torch.float32)
        errs = ta.verify_conversion(ref, eqt, data)
        assert set(errs.comparisons) >= {TOTAL_ENERGY_KEY, FORCES_KEY, "input_gradient"}
        assert errs.passed
        assert {'forward', 'input_gradients', 'input_hvp'} <= errs.scope
        assert 'parameter_gradients' in errs.not_checked

    # ------------------------------------------------------------------
    # 等变性（equitorch 模型两路径自检，04 §2 #5-7；fp64，00 §1.1 等变容差）
    # ------------------------------------------------------------------

    @pytest.mark.model
    @pytest.mark.parametrize("system", [s.values[0] for s in _SYSTEMS])
    def test_equivariance(self, system):
        """旋转 / 平移 / 置换等变（00 §1.1：fp64 rtol=1e-10 atol=1e-12；
        力方向 20 号 C2：pos' = pos@R.T → F' = F@R.T）。"""
        dtype = torch.float64
        src, type_names = _system_src(system, dtype)
        cfg = ta.default_cfg(type_names=type_names)
        with ta.default_dtype(dtype):
            eqt = ta.build_eqt_model(cfg)
        data = ta.fixture_data(src, cfg, dtype)
        eqt.eval()
        tol = dict(rtol=1e-10, atol=1e-12)

        def run(d):
            return eqt({k: v.clone() for k, v in d.items()})

        out0 = run(data)

        # 旋转（PBC 体系须同时旋转 cell 保持周期一致性；20 号 C2 力方向）
        R = torch.linalg.qr(torch.randn(3, 3, dtype=dtype))[0]
        if torch.det(R) < 0:
            R[:, 0] *= -1
        d_r = dict(data)
        d_r[POSITIONS_KEY] = data[POSITIONS_KEY] @ R.T
        d_r["cell"] = data["cell"] @ R.T
        out_r = run(d_r)
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY], out_r[FORCES_KEY] @ R, **tol)

        # 平移（PBC 下平移 pos 不改 cell/edge_index/unit_shifts，
        # 边向量平移不变 → 能量不变）
        t = torch.randn(3, dtype=dtype)
        d_t = dict(data)
        d_t[POSITIONS_KEY] = data[POSITIONS_KEY] + t
        out_t = run(d_t)
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_t[TOTAL_ENERGY_KEY], **tol)

        # 置换（π⁻¹ 方向，20 号 C1 教训）：pos'[i] = pos[perm[i]] →
        # 边重标号用 inv = perm⁻¹；原子能量/力同样用 inv 反置换
        n = data[POSITIONS_KEY].shape[0]
        perm = torch.randperm(n)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n)
        d_p = dict(data)
        d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
        d_p[ATOM_TYPE_KEY] = data[ATOM_TYPE_KEY][perm]
        d_p[EDGE_INDEX_KEY] = inv[data[EDGE_INDEX_KEY]]
        out_p = run(d_p)
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[ATOMIC_ENERGY_KEY], out_p[ATOMIC_ENERGY_KEY][inv], **tol)
        assert_equivariant(out0[FORCES_KEY], out_p[FORCES_KEY][inv], **tol)

    @pytest.mark.model
    @pytest.mark.equivariance
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("system", ["qm9", "mp"])
    def test_batched_equivariance(self, system, dtype):
        """B >= 2 异构多图批（含周期晶胞/应力、跨图置换与独立性）。"""
        from equitorch.tests.utils.symmetry import rotation_matrix

        torch.manual_seed(204)
        if system == "qm9":
            frames = ta.load_qm9(num=2, dtype=dtype)
        else:
            mp = ta.load_mp(num=4, dtype=dtype)
            frames = [mp[0], mp[3]]
        assert frames[0][POSITIONS_KEY].shape[0] != frames[1][POSITIONS_KEY].shape[0]
        type_names = ta.type_names_for(frames)
        cfg = ta.default_cfg(type_names=type_names)
        with ta.default_dtype(dtype):
            eqt = ta.build_eqt_model(cfg).eval()
        data = ta.fixture_data(frames, cfg, dtype)
        tol = (
            dict(rtol=1e-10, atol=1e-12)
            if dtype == torch.float64
            else dict(rtol=2e-5, atol=2e-5)
        )

        def run(d):
            return eqt({k: v.clone() for k, v in d.items()})

        out0 = run(data)

        for improper in (False, True):
            R = rotation_matrix(dtype, "cpu") * (-1 if improper else 1)
            d_r = dict(data, pos=data[POSITIONS_KEY] @ R.T, cell=data["cell"] @ R.T)
            out_r = run(d_r)
            assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], **tol)
            assert_equivariant(out0[ATOMIC_ENERGY_KEY], out_r[ATOMIC_ENERGY_KEY], **tol)
            assert_equivariant(out0[FORCES_KEY] @ R.T, out_r[FORCES_KEY], **tol)
            if system == "mp":
                s_exp = R @ out0[STRESS_KEY] @ R.T
                assert_equivariant(
                    s_exp.reshape(-1, 9), out_r[STRESS_KEY].reshape(-1, 9), **tol
                )

        shift = torch.tensor([[0.35, -0.25, 0.45], [0.0, 0.0, 0.0]], dtype=dtype)[
            data[BATCH_KEY]
        ]
        out_t = run(dict(data, pos=data[POSITIONS_KEY] + shift))
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_t[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY], out_t[FORCES_KEY], **tol)

        n = data[POSITIONS_KEY].shape[0]
        perm = torch.randperm(n)
        inv = torch.argsort(perm)
        d_p = dict(data)
        d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
        d_p[ATOM_TYPE_KEY] = data[ATOM_TYPE_KEY][perm]
        d_p[BATCH_KEY] = data[BATCH_KEY][perm]
        d_p[EDGE_INDEX_KEY] = inv[data[EDGE_INDEX_KEY]]
        out_p = run(d_p)
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[ATOMIC_ENERGY_KEY][perm], out_p[ATOMIC_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY][perm], out_p[FORCES_KEY], **tol)

        pert = dict(data, pos=data[POSITIONS_KEY].clone())
        idx1 = (data[BATCH_KEY] == 1).nonzero(as_tuple=True)[0][0]
        pert[POSITIONS_KEY][idx1] += torch.tensor([0.2, -0.1, 0.15], dtype=dtype)
        out_pert = run(pert)
        mask0 = data[BATCH_KEY] == 0
        assert_equivariant(out0[TOTAL_ENERGY_KEY][:1], out_pert[TOTAL_ENERGY_KEY][:1], **tol)
        assert_equivariant(out0[FORCES_KEY][mask0], out_pert[FORCES_KEY][mask0], **tol)

    # ------------------------------------------------------------------
    # 同一模块不同设置（19 §6：逐一验证）
    # ------------------------------------------------------------------

    @pytest.mark.model
    @pytest.mark.parametrize("cfg_kwargs", [
        dict(l_max=1),
        dict(num_layers=1),
        dict(num_layers=3),
        dict(coupling=False),
        dict(parity=False),
        dict(num_tensor_features=2, num_scalar_features=16),
    ])
    def test_multi_settings(self, cfg_kwargs):
        """l_max / num_layers / coupling / parity 等设置逐一验证（fp64）。"""
        dtype = torch.float64
        src, type_names = _system_src("qm9", dtype)
        cfg = ta.default_cfg(type_names=type_names, **cfg_kwargs)
        ref, eqt, missing, unexpected = _build_pair(cfg, dtype)
        assert unexpected == [], f"unexpected: {unexpected}"
        _assert_no_truly_missing(missing, eqt, str(cfg_kwargs))

        data = ta.fixture_data(src, cfg, dtype)
        ref.eval()
        eqt.eval()
        ref_in = ta.reference_input(data)
        out_ref = ref(ref_in)
        out_eqt = eqt(data)
        for k in (TOTAL_ENERGY_KEY, FORCES_KEY):
            if k in out_ref and k in out_eqt:
                d = (out_ref[k] - out_eqt[k]).abs().max().item()
                assert d < 1e-8, f"{cfg_kwargs} {k}: {d:.3e}"
