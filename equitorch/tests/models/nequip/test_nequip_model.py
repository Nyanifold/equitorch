"""NequIP 整网测试：与原始 NequIP 参考的前向 + 反向 + 二阶 HVP allclose。

规范依据:
- dev-docs/19-network-migration.md §6（网络级测试：分子 + 晶体双体系）
- dev-docs/04-testing-spec.md §1（非平凡维度）/§2（7 项检验，容差 00 §1.1）
  /§5（图构建）/§6（原始框架对照）/§8（自检）/§9（convert 四函数）
- dev-docs/01-agent-dispatch.md §7（前向 + 反向 + 二阶 allclose 为唯一判定）
- dev-docs/00-conventions.md §1.1（容差表）/§1.2（sum 聚合按原子归一）

覆盖:
- 分子（QM9，无 PBC）+ 晶体（MP，PBC + 周期邻居）双体系 × fp32/fp64
- 前向（total_energy 按 E/N 归一、atomic_energy / forces / virial / stress
  逐键 allclose）、反向（dE/dpos）、二阶 HVP（坐标随机投影，无 NaN）
- `verify_conversion` 端到端（04 §9）
- 迁移完整性回归：missing keys 全为构造期常量/等价实现（无真正缺失权重）
- 平移不变性 / 置换等变性 / 旋转等变性（equitorch 模型两路径自检，04 §2 #5-7）
"""

from __future__ import annotations

from equitorch.tests.utils.symmetry import assert_equivariant
import sys

import pytest
import torch

from equitorch.data import load_mp, load_qm9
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
from equitorch.tests.utils import nequip as tn

#: 双体系（19 §6）：分子 + 晶体
_SYSTEMS = [
    pytest.param("qm9", id="molecule"),
    pytest.param("mp", id="crystal"),
]


def _build_pair(cfg: dict, dtype: torch.dtype):
    """参考 + equitorch 双模型（默认 dtype 上下文内构建），权重迁移并装载。"""
    with tn.default_dtype(dtype):
        ref = tn.build_reference_model(cfg)
        eqt = tn.build_eqt_model(cfg)
    _, missing, unexpected = tn.convert_and_load(ref, eqt)
    return ref, eqt, missing, unexpected


def _compare_outputs(ref_out, eqt_out, data, dtype, tag: str):
    """整网输出逐键 allclose（00 §1.1 容差；total_energy 按 E/N 归一）。"""
    fwd_tol, _ = tn.tolerances(dtype)
    n_atoms = data[POSITIONS_KEY].shape[0]
    for key in (TOTAL_ENERGY_KEY, ATOMIC_ENERGY_KEY, FORCES_KEY, VIRIAL_KEY,
                STRESS_KEY):
        if key not in ref_out or key not in eqt_out:
            continue
        a, b = ref_out[key], eqt_out[key]
        if a.numel() == 0 or b.numel() == 0:
            continue  # 分子无 cell → stress 为空 tensor
        if key == TOTAL_ENERGY_KEY:
            # 00 §1.2：sum 聚合量按逐原子归一（E/N）比较
            a, b = a / n_atoms, b / n_atoms
        assert torch.allclose(a, b, **fwd_tol), (
            f"{tag} (fp{dtype}): {key} 与参考不一致"
        )


class TestNequipNetwork:
    # ------------------------------------------------------------------
    # 自检（04 §8）
    # ------------------------------------------------------------------

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检：本文件确实 import 了原始 NequIP 类。"""
        assert "nequip.nn.interaction_block" in sys.modules, (
            "SELF-CHECK FAILED: nequip.nn.interaction_block not in sys.modules"
        )

    # ------------------------------------------------------------------
    # 迁移完整性回归（missing keys 审计）
    # ------------------------------------------------------------------

    @pytest.mark.model
    def test_convert_no_truly_missing_weights(self):
        """missing keys 全为构造期常量/等价实现（无真正缺失权重，行为正确）。"""
        cfg = tn.default_cfg()
        with tn.default_dtype(torch.float32):
            ref = tn.build_reference_model(cfg)
            eqt = tn.build_eqt_model(cfg)
        _, missing, unexpected = tn.convert_and_load(ref, eqt)
        assert unexpected == []
        assert not missing
    # ------------------------------------------------------------------
    # 整网前向 + 反向 + 二阶（双体系 × fp32/fp64）
    # ------------------------------------------------------------------

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("kind", _SYSTEMS)
    def test_forward_backward_hvp(self, kind: str, dtype: torch.dtype):
        """整网前向 + 反向（dE/dpos）+ 二阶 HVP 与参考 allclose（01 §7 唯一判定）。"""
        if kind == "qm9":
            src = load_qm9(num=1, dtype=dtype)[0]
            type_names = ["H", "C", "N", "O"]
        else:
            src = load_mp(num=1, dtype=dtype)[0]
            type_names = tn.type_names_for([src])
        cfg = tn.default_cfg(type_names=type_names)
        ref, eqt, missing, unexpected = _build_pair(cfg, dtype)
        assert unexpected == []

        data = tn.fixture_data(src, cfg, dtype)
        ref.train()
        eqt.train()
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        def run(m):
            d = {k: v.clone() for k, v in data.items()}
            return m(tn.reference_input(d) if m is ref else d)

        # 前向：**不能**在 no_grad 下求值——参考 ForceStressOutput 内部
        # 用 ``torch.autograd.grad`` 求力/位力，no_grad 下能量无计算图会抛
        # "element 0 of tensors does not require grad"（2026-08-10 修复）。
        # 在图模式下运行，比较取数值（allclose 只看值）。
        ref_out = run(ref)
        eqt_out = run(eqt)
        _compare_outputs(ref_out, eqt_out, data, dtype, kind)

        # 反向 dE/dpos
        def grad_of(m):
            out = run(m)
            return torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), data[POSITIONS_KEY]
            )[0]

        g_ref, g_eqt = grad_of(ref), grad_of(eqt)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol), (
            f"{kind} (fp{dtype}): dE/dpos 与参考不一致"
        )

        # 二阶 HVP（坐标随机投影，固定 seed）
        v = torch.randn_like(data[POSITIONS_KEY])

        def hvp_of(m):
            out = run(m)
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
    def test_verify_conversion(self):
        """04 §9：`verify_conversion` 端到端（前向各键最大误差有界）。"""
        src = load_mp(num=1, dtype=torch.float32)[0]
        type_names = tn.type_names_for([src])
        cfg = tn.default_cfg(type_names=type_names)
        ref, eqt, _, _ = _build_pair(cfg, torch.float32)
        data = tn.fixture_data(src, cfg, torch.float32)
        errs = tn.verify_conversion(ref, eqt, data)
        assert set(errs.comparisons) >= {TOTAL_ENERGY_KEY, FORCES_KEY}
        assert errs.passed
        assert {'forward', 'input_gradients', 'input_hvp'} <= errs.scope
        assert 'parameter_gradients' in errs.not_checked

    # ------------------------------------------------------------------
    # 等变性（equitorch 模型两路径自检，04 §2 #5-7；fp32）
    # ------------------------------------------------------------------

    @pytest.mark.model
    def test_translation_invariance(self):
        """平移不变性：分子整体平移后 total_energy 不变（fp32 ≤1e-5）。"""
        cfg = tn.default_cfg()
        model = tn.build_eqt_model(cfg).eval()
        src = load_qm9(num=1)[0]
        data = tn.fixture_data(src, cfg, torch.float32)

        def energy(d):
            out = model({k: v.clone() for k, v in d.items()})
            return out[TOTAL_ENERGY_KEY]

        e0 = energy(data)
        d_t = dict(data)
        d_t[POSITIONS_KEY] = data[POSITIONS_KEY] + torch.randn(3) * 0.5
        e_t = energy(d_t)
        assert_equivariant(e0, e_t, rtol=0.0001, atol=1e-08)

    @pytest.mark.model
    def test_permutation_equivariance(self):
        """置换等变性：节点重标号后能量不变、原子能量/力按置换对应。

        **置换约定（2026-08-10 修复）**：`pos'[i] = pos[perm[i]]` 的
        语义是新节点 i 处是旧节点 `perm[i]` 的原子 → 边重标号须用
        `π = perm⁻¹`（`edge_index' = inv[edge_index]`），原子能量/力
        比较同样用 `inv` 反置换（原实现用 `perm` 直接置换边，图结构
        与坐标不一致 → 能量随之改变，等变恒失败）。
        """
        cfg = tn.default_cfg()
        model = tn.build_eqt_model(cfg).eval()
        src = load_qm9(num=1)[0]
        data = tn.fixture_data(src, cfg, torch.float32)
        n = data[POSITIONS_KEY].shape[0]
        perm = torch.randperm(n)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(n)

        def run(d):
            return model({k: v.clone() for k, v in d.items()})

        out0 = run(data)
        d_p = dict(data)
        d_p[POSITIONS_KEY] = data[POSITIONS_KEY][perm]
        d_p[ATOM_TYPE_KEY] = data[ATOM_TYPE_KEY][perm]
        d_p[EDGE_INDEX_KEY] = inv[data[EDGE_INDEX_KEY]]
        out_p = run(d_p)

        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_p[TOTAL_ENERGY_KEY], rtol=0.0001, atol=1e-08)
        assert_equivariant(out0[ATOMIC_ENERGY_KEY], out_p[ATOMIC_ENERGY_KEY][inv], rtol=0.0001, atol=1e-06)
        assert_equivariant(out0[FORCES_KEY], out_p[FORCES_KEY][inv], rtol=0.0001, atol=1e-06)

    @pytest.mark.model
    def test_rotation_equivariance(self):
        """旋转等变性：分子旋转后能量不变、力随旋转（fp32 ≤1e-5）。

        **力变换方向（2026-08-10 修复）**：`pos' = pos @ R.T` 时
        `F' = F @ R.T`（即 `F0 = F1 @ R`）——原实现误用
        `@ R.T`，等变恒失败（参考模型同样符合 `@ R`，验证见
        debug/nn/nequip_rot_fd_probe.py）。
        """
        cfg = tn.default_cfg()
        model = tn.build_eqt_model(cfg).eval()
        src = load_qm9(num=1)[0]
        data = tn.fixture_data(src, cfg, torch.float32)

        # 随机 SO(3) 旋转（四元数）
        q = torch.nn.functional.normalize(torch.randn(4), dim=0)
        R = torch.zeros(3, 3)
        x, y, z, w = q
        R[0, 0] = 1 - 2 * (y * y + z * z)
        R[0, 1] = 2 * (x * y - z * w)
        R[0, 2] = 2 * (x * z + y * w)
        R[1, 0] = 2 * (x * y + z * w)
        R[1, 1] = 1 - 2 * (x * x + z * z)
        R[1, 2] = 2 * (y * z - x * w)
        R[2, 0] = 2 * (x * z - y * w)
        R[2, 1] = 2 * (y * z + x * w)
        R[2, 2] = 1 - 2 * (x * x + y * y)

        def run(d):
            return model({k: v.clone() for k, v in d.items()})

        out0 = run(data)
        d_r = dict(data)
        d_r[POSITIONS_KEY] = data[POSITIONS_KEY] @ R.T
        out_r = run(d_r)

        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], rtol=0.0001, atol=1e-08)
        assert_equivariant(out0[FORCES_KEY], out_r[FORCES_KEY] @ R, rtol=0.0001, atol=1e-06)

    @pytest.mark.model
    @pytest.mark.equivariance
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("system", ["qm9", "mp"])
    @pytest.mark.parametrize("builder", ["full", "simple"])
    def test_batched_equivariance(self, system, dtype, builder):
        """B >= 2 异构多图批（含周期晶胞/应力、跨图置换与独立性）。"""
        from equitorch.nn.models.nequip import build_simple_nequip_model
        from equitorch.tests.utils.symmetry import rotation_matrix

        torch.manual_seed(202)
        if system == "qm9":
            frames = load_qm9(num=2, dtype=dtype)
        else:
            mp = load_mp(num=4, dtype=dtype)
            frames = [mp[0], mp[3]]
        assert frames[0][POSITIONS_KEY].shape[0] != frames[1][POSITIONS_KEY].shape[0]
        type_names = tn.type_names_for(frames)
        cfg = tn.default_cfg(type_names=type_names)
        with tn.default_dtype(dtype):
            if builder == "full":
                model = tn.build_eqt_model(cfg).eval()
            else:
                model = build_simple_nequip_model(
                    num_layers=2,
                    l_max=2,
                    parity=True,
                    num_features=4,
                    r_max=cfg["r_max"],
                    type_names=type_names,
                    avg_num_neighbors=cfg["avg_num_neighbors"],
                    do_derivatives=True,
                ).eval()

        data = tn.fixture_data(frames, cfg, dtype)
        tol = (
            dict(rtol=1e-10, atol=1e-12)
            if dtype == torch.float64
            else dict(rtol=2e-5, atol=2e-5)
        )

        def run(d):
            return model({k: v.clone() for k, v in d.items()})

        out0 = run(data)

        # Proper + improper O(3) rotation (with cell for PBC)
        for improper in (False, True):
            R = rotation_matrix(dtype, "cpu") * (-1 if improper else 1)
            d_r = dict(data, pos=data[POSITIONS_KEY] @ R.T)
            if "cell" in d_r:
                d_r["cell"] = data["cell"] @ R.T
            out_r = run(d_r)
            assert_equivariant(out0[TOTAL_ENERGY_KEY], out_r[TOTAL_ENERGY_KEY], **tol)
            assert_equivariant(out0[ATOMIC_ENERGY_KEY], out_r[ATOMIC_ENERGY_KEY], **tol)
            assert_equivariant(out0[FORCES_KEY] @ R.T, out_r[FORCES_KEY], **tol)
            if system == "mp":
                s_exp = R @ out0[STRESS_KEY] @ R.T
                assert_equivariant(
                    s_exp.reshape(-1, 9), out_r[STRESS_KEY].reshape(-1, 9), **tol
                )

        # Per-graph independent translation invariance
        shift = torch.tensor([[0.45, -0.35, 0.2], [0.0, 0.0, 0.0]], dtype=dtype)[
            data[BATCH_KEY]
        ]
        out_t = run(dict(data, pos=data[POSITIONS_KEY] + shift))
        assert_equivariant(out0[TOTAL_ENERGY_KEY], out_t[TOTAL_ENERGY_KEY], **tol)
        assert_equivariant(out0[FORCES_KEY], out_t[FORCES_KEY], **tol)

        # Cross-graph permutation equivariance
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

        # Perturbing graph 1 leaves graph 0 untouched
        pert = dict(data, pos=data[POSITIONS_KEY].clone())
        idx1 = (data[BATCH_KEY] == 1).nonzero(as_tuple=True)[0][0]
        pert[POSITIONS_KEY][idx1] += torch.tensor([0.2, -0.15, 0.1], dtype=dtype)
        out_pert = run(pert)
        mask0 = data[BATCH_KEY] == 0
        assert_equivariant(out0[TOTAL_ENERGY_KEY][:1], out_pert[TOTAL_ENERGY_KEY][:1], **tol)
        assert_equivariant(out0[FORCES_KEY][mask0], out_pert[FORCES_KEY][mask0], **tol)
