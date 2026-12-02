"""Allegro 关键层层级对拍：equitorch 层 vs 原始 Allegro 类（04 §6 强制原始对照）。

规范依据: dev-docs/19-network-migration.md §6（测试文件镜像层文件、四验证；
2026-08-10：同一模块不同设置都要验证；20 号 D1：层测试必须断言 missing
不含真实权重）、dev-docs/04-testing-spec.md §1（非平凡维度）/§2（前向/
反向/二阶 HVP）/§6（原始实现对照）/§8（自检）、dev-docs/00-conventions.md
§1.1（容差）。

覆盖层（equitorch/nn/allegro/ 镜像）:
- `PerClassSpline`（tensor 接口；逐类样条径向嵌入）
- `MakeWeightedChannels`（tensor 接口；参考 strided `(E, C, D)` ↔
  equitorch ir_mul `(E, D, C)`，20 号 B 布局约定）
- `ProductTypeEmbedding`（dict→dict；键名族：参考 `edge_type_flat` /
  equitorch `edge_type`，20 号 E3）
- `TwoBodyBesselScalarEmbed` / `TwoBodySplineScalarEmbed`（dict→dict；
  需 `norm_length` 输入；参考键 `normed_edge_lengths`）
- `TwoBodySphericalHarmonicTensorEmbed`（dict→dict；SH 帧对齐
  `(2,0,1)`，20 号 Allegro A7）
- `Contracter`（tensor 接口；权重迁移用 convert `ContracterConversionPlan`
  规则——20 号 C1/C2/E2：eqt_w[:, perm]=ref_w·scale，perm/scale 以参考侧
  块序为权威；coupling T/F × 单/双 parity）
- `Allegro_Module`（dict→dict 等变层；内部模块直接构造，数据提供
  edge_attrs/edge_features/edge_embedding/edge_index/pos/atom_types）
- `EdgewiseReduce`（dict→dict；scatter + 邻居数归一化 + ×1/√2）

每层：权重迁移后前向 + 反向 + 二阶 HVP 与参考 allclose（00 §1.1 容差），
fp32 + fp64；非平凡维度 N≥2、C≥2、lmax≥1。
"""

from __future__ import annotations

import sys

import pytest
import torch
import torch.nn as nn

from equitorch.tests.utils import allegro as ta
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

from equitorch.tests.utils.allegro_layers_helpers import (
    _transfer_allegro as _transfer_allegro,
)

TYPE_NAMES = ["H", "O"]
NUM_TYPES = len(TYPE_NAMES)
N, E = 6, 15  # 节点 / 边（04 §1：N ≥ 2）
S_IN, S, C = 4, 8, 6  # 两体标量嵌入维 / num_scalar_features / num_tensor_features


# ---------------------------------------------------------------------------
# 测试脚手架
# ---------------------------------------------------------------------------


def _block_pairs(irreps) -> list:
    """Irreps 对象 → [(l, p), ...]（按对象自身块序）。"""
    return [(ir.l, ir.p) for _, ir in irreps]


def _data_blocks(E_, pairs, C_=None, dtype=torch.float64, seed=0):
    """为每个 (l, p) 块生成随机数据（供两侧按各自块序装配）。

    C_=None → (E, 2l+1)；否则 (E, 2l+1, C_)。固定 seed（04 §2 随机投影
    固定 seed）。
    """
    g = torch.Generator().manual_seed(seed)
    blocks = {}
    for ll, p in pairs:
        if C_ is None:
            blocks[(ll, p)] = torch.randn(E_, 2 * ll + 1, dtype=dtype, generator=g)
        else:
            blocks[(ll, p)] = torch.randn(E_, 2 * ll + 1, C_, dtype=dtype, generator=g)
    return blocks


def _assemble(blocks, order) -> torch.Tensor:
    """按给定块序拼接特征（order = [(l, p), ...]）。"""
    parts = [blocks[(ll, p)] for (ll, p) in order]
    return torch.cat(parts, dim=-1 if parts[0].dim() == 2 else 1)


def _reorder_blocks(x: torch.Tensor, from_pairs: list, to_pairs: list) -> torch.Tensor:
    """`(..., D, C)` 从 `from_pairs` 块序重排到 `to_pairs` 块序。

    块序差异（20 号 C3/D2：双 parity 时参考 e<o / equitorch o<e）下的梯度/
    HVP 对拍边界转换（仅转置不够——块数据顺序也不同）。
    """
    offs: dict = {}
    s = 0
    for ll, p in from_pairs:
        offs[(ll, p)] = s
        s += 2 * ll + 1
    parts = [
        x[..., offs[(ll, p)] : offs[(ll, p)] + 2 * ll + 1, :] for (ll, p) in to_pairs
    ]
    return torch.cat(parts, dim=-2)


def _direct_transfer(
    ref: nn.Module, eqt: nn.Module, skip_ref_keys=(), allow_missing=()
):
    """state_dict 1:1 直拷迁移（非持久 buffer 不进 state_dict，构造一致即可）。

    Args:
        ref: 参考层。
        equitorch: equitorch 层。
        skip_ref_keys: 参考侧可跳过（不迁移）的键（如 e3nn `w3j` 常数，
            equitorch 由 TP 后端重算）。
        allow_missing: equitorch 侧允许缺失（missing）的键 token（如
            `sh.harmonics._scales` 归一化常数）。

    Returns:
        None（迁移 + 审计断言完成）。

    Note:
        断言 missing 不含真正权重（20 号 D1：只查 unexpected == [] 会让
        "权重根本没装"静默通过）。
    """
    from equitorch.convert.base.session import ConversionSession

    session = ConversionSession(ref, eqt)
    session.common()
    for key, value in ref.state_dict().items():
        if key in eqt.state_dict() and not session.has_mapping(key):
            session.add(key, key)
    session.finish(
        source_constant=lambda key: (
            "Declared fixed reference state" if key in skip_ref_keys else None
        ),
        target_constant=lambda key: (
            "Declared target fixed mathematical state"
            if any(token in key for token in allow_missing)
            else None
        ),
    )


def _migrate_contracter(ref_tp, eqt_tp) -> dict[str, torch.Tensor]:
    """Use the executable current conversion for the standalone source module."""
    assert ta.convert_contracter(ref_tp, eqt_tp).complete
    return {"weights": eqt_tp.weights.detach().clone()}


def _grad_hvp(out_ref_fn, out_eqt_fn, x_ref, x_eqt, fwd_tol, hvp_tol, tag):
    """反向 + 二阶 HVP 对拍（输出标量函数 = out_fn(x).pow(2).sum()）。

    Args:
        out_ref_fn / out_eqt_fn: `() -> Tensor` 各自输出的闭包（x 已
            requires_grad）。
        x_ref / x_eqt: 对拍输入（同值、独立张量，D3）。
        fwd_tol / hvp_tol: 00 §1.1 一阶/二阶容差 dict。
        tag: 报错标签。
    """
    g_ref = torch.autograd.grad(out_ref_fn().pow(2).sum(), x_ref)[0]
    g_eqt = torch.autograd.grad(out_eqt_fn().pow(2).sum(), x_eqt)[0]
    assert torch.allclose(g_ref, g_eqt, **fwd_tol), (
        f"{tag} 反向不一致 (fp{x_ref.dtype})"
    )

    v = torch.randn_like(x_ref)

    def hvp_of(fn, x):
        out = fn()
        g = torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)[0]
        return torch.autograd.grad((g * v).sum(), x)[0]

    hv_ref, hv_eqt = hvp_of(out_ref_fn, x_ref), hvp_of(out_eqt_fn, x_eqt)
    assert not torch.isnan(hv_eqt).any(), f"{tag} equitorch HVP 含 NaN"
    assert torch.allclose(hv_ref, hv_eqt, **hvp_tol), (
        f"{tag} HVP 不一致 (fp{x_ref.dtype})"
    )


# ---------------------------------------------------------------------------
# PerClassSpline（tensor 接口）
# ---------------------------------------------------------------------------


class TestPerClassSpline:
    """逐类样条径向嵌入对拍（C15 逐类型样条；x 为归一化距离 (E, 1)）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules
        assert "allegro.nn.spline" in sys.modules

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize(
        "cfg",
        [
            dict(num_splines=16, spline_span=12),
            dict(num_splines=8, spline_span=4),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, cfg, dtype):
        """前向 + 反向 + 二阶 HVP 与参考 allclose（00 §1.1 容差）。"""
        with ta.default_dtype(dtype):
            ref = ta.RefPerClassSpline(
                NUM_TYPES * NUM_TYPES,
                16,
                cfg["num_splines"],
                cfg["spline_span"],
                dtype=dtype,
            )
            eqt = ta.EqtPerClassSpline(
                NUM_TYPES * NUM_TYPES,
                16,
                cfg["num_splines"],
                cfg["spline_span"],
            )
        _direct_transfer(ref, eqt)
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(0)
        x_ref = torch.rand(E, 1, dtype=dtype, generator=g).requires_grad_(True)
        x_eqt = x_ref.detach().clone().requires_grad_(True)
        classes = torch.tensor(
            [0, 3, 1, 2, 0, 1, 2, 3, 1, 0, 3, 2, 0, 1, 2], dtype=torch.long
        )

        out_ref = ref(x_ref, classes)
        out_eqt = eqt(x_eqt, classes)
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"PerClassSpline{cfg} 前向不一致"
        )

        def rfn():
            return ref(x_ref, classes)

        def efn():
            return eqt(x_eqt, classes)

        _grad_hvp(rfn, efn, x_ref, x_eqt, fwd_tol, hvp_tol, "PerClassSpline")


# ---------------------------------------------------------------------------
# MakeWeightedChannels（tensor 接口；布局转置）
# ---------------------------------------------------------------------------


class TestMakeWeightedChannels:
    """逐 irrep 块加权通道层对拍（参考 strided (E, C, D) ↔ equitorch (E, D, C)）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules
        assert "allegro.nn._strided._channels" in sys.modules

    IRREPS = "1x0e + 1x1o + 1x2e"  # D = 1+3+5 = 9

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("weight_individual_irreps", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, weight_individual_irreps, dtype):
        """前向 + 反向 + 二阶 HVP（含 shared-weight 分支，19 §6 多设置）。"""
        import e3nn.o3 as e3o3

        with ta.default_dtype(dtype):
            ref = ta.RefMakeWeightedChannels(
                e3o3.Irreps(TestMakeWeightedChannels.IRREPS),
                4,
                weight_individual_irreps=weight_individual_irreps,
            )
            eqt = ta.EqtMakeWeightedChannels(
                TestMakeWeightedChannels.IRREPS,
                4,
                weight_individual_irreps=weight_individual_irreps,
            )
        _direct_transfer(ref, eqt)
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(1)
        attr_ref = torch.randn(E, 9, dtype=dtype, generator=g).requires_grad_(True)
        attr_eqt = attr_ref.detach().clone().requires_grad_(True)
        w_ref = torch.randn(
            E, ref.weight_numel, dtype=dtype, generator=torch.Generator().manual_seed(2)
        ).requires_grad_(True)
        w_eqt = w_ref.detach().clone().requires_grad_(True)

        out_ref = ref(attr_ref, w_ref).transpose(1, 2)  # (E, D, C)
        out_eqt = eqt(attr_eqt, w_eqt)
        assert out_ref.shape == out_eqt.shape
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"MakeWeightedChannels(indiv={weight_individual_irreps}) 前向不一致"
        )

        # 反向（对 edge_attr 与 weights；单次 autograd.grad 取全部输入）
        grads_r = torch.autograd.grad(
            out_ref.pow(2).sum(), [attr_ref, w_ref], retain_graph=True
        )
        grads_e = torch.autograd.grad(
            out_eqt.pow(2).sum(), [attr_eqt, w_eqt], retain_graph=True
        )
        assert torch.allclose(grads_r[0], grads_e[0], **fwd_tol), (
            "MWC grad(attr) 不一致"
        )
        assert torch.allclose(grads_r[1], grads_e[1], **fwd_tol), (
            "MWC grad(weights) 不一致"
        )

        v = torch.randn_like(attr_ref)

        def hvp_of(fn, x):
            out = fn()
            g = torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)[0]
            return torch.autograd.grad((g * v).sum(), x)[0]

        hv_ref = hvp_of(lambda: ref(attr_ref, w_ref).transpose(1, 2), attr_ref)
        hv_eqt = hvp_of(lambda: eqt(attr_eqt, w_eqt), attr_eqt)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol), "MWC HVP 不一致"


# ---------------------------------------------------------------------------
# ProductTypeEmbedding（dict → dict）
# ---------------------------------------------------------------------------


class TestProductTypeEmbedding:
    """类型乘积嵌入对拍（参考键 `edge_type_flat` ↔ equitorch `edge_type`，
    20 号 E3；输入/输出同键 `edge_embedding` 原位覆盖）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("forward_weight_init", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, forward_weight_init, dtype):
        """前向 + 反向 + 二阶 HVP（含 forward_weight_init 两分支）。"""
        with ta.default_dtype(dtype):
            ref = ta.RefProductTypeEmbedding(
                TYPE_NAMES,
                16,
                forward_weight_init=forward_weight_init,
                irreps_in={"edge_embedding": "8x0e"},
            )
            eqt = ta.EqtProductTypeEmbedding(
                TYPE_NAMES,
                16,
                forward_weight_init=forward_weight_init,
                irreps_in={"edge_embedding": "8x0e"},
            )
        _direct_transfer(ref, eqt)
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(3)
        emb_ref = torch.randn(E, 8, dtype=dtype, generator=g).requires_grad_(True)
        emb_eqt = emb_ref.detach().clone().requires_grad_(True)
        atom_types = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        edge_index = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
                [1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 5, 3, 0],
            ],
            dtype=torch.long,
        )
        d_ref = {
            "edge_embedding": emb_ref,
            "atom_types": atom_types,
            "edge_index": edge_index,
        }
        d_eqt = {
            "edge_embedding": emb_eqt,
            "atom_types": atom_types,
            "edge_index": edge_index,
        }

        def rfn():
            d = dict(d_ref)
            out = ref(d)
            assert out is d, "参考 forward 应返回同一 dict"
            return out["edge_embedding"]

        def efn():
            d = dict(d_eqt)
            out = eqt(d)
            assert out is d, "equitorch forward 应返回同一 dict"
            return out["edge_embedding"]

        d_ref_run = dict(d_ref)
        d_eqt_run = dict(d_eqt)
        out_ref = ref(d_ref_run)["edge_embedding"]
        out_eqt = eqt(d_eqt_run)["edge_embedding"]
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            "ProductTypeEmbedding 前向不一致"
        )
        # 边类型逐位一致（两侧各自键名；20 号 E3 键名族）
        assert torch.equal(d_eqt_run["edge_type"], d_ref_run["edge_type_flat"])
        _grad_hvp(rfn, efn, emb_ref, emb_eqt, fwd_tol, hvp_tol, "ProductTypeEmbedding")


# ---------------------------------------------------------------------------
# TwoBodyBesselScalarEmbed / TwoBodySplineScalarEmbed（dict → dict）
# ---------------------------------------------------------------------------


class TestTwoBodyBesselScalarEmbed:
    """两体 Bessel 标量嵌入对拍（参考键 `normed_edge_lengths` ↔ equitorch
    `norm_length`；equitorch 扩展参数 `r_max` 还原真实距离，20 号 A6）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize(
        "cfg",
        [
            dict(num_bessels=8, polynomial_cutoff_p=6),
            dict(num_bessels=4, polynomial_cutoff_p=4),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, cfg, dtype):
        """前向 + 反向 + 二阶 HVP（多 Bessel 数/截断阶设置）。"""
        r_max = 4.0
        with ta.default_dtype(dtype):
            ref = ta.RefTwoBodyBesselScalarEmbed(
                TYPE_NAMES,
                num_bessels=cfg["num_bessels"],
                polynomial_cutoff_p=cfg["polynomial_cutoff_p"],
                module_output_dim=16,
                irreps_in={"norm_length": "1x0e"},
            )
            eqt = ta.EqtTwoBodyBesselScalarEmbed(
                TYPE_NAMES,
                num_bessels=cfg["num_bessels"],
                polynomial_cutoff_p=cfg["polynomial_cutoff_p"],
                module_output_dim=16,
                r_max=r_max,
            )
        _direct_transfer(ref, eqt)
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(4)
        norm_ref = (
            torch.rand(E, 1, dtype=dtype, generator=g) * 0.95 + 0.05
        ).requires_grad_(True)  # (0.05, 1.0] 内避免 cutoff 全零
        norm_eqt = norm_ref.detach().clone().requires_grad_(True)
        atom_types = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        edge_index = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
                [1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 5, 3, 0],
            ],
            dtype=torch.long,
        )
        d_ref = {
            "normed_edge_lengths": norm_ref,
            "atom_types": atom_types,
            "edge_index": edge_index,
        }
        d_eqt = {
            "norm_length": norm_eqt,
            "atom_types": atom_types,
            "edge_index": edge_index,
        }

        def rfn():
            return ref(dict(d_ref))["edge_embedding"]

        def efn():
            return eqt(dict(d_eqt))["edge_embedding"]

        out_ref = rfn()
        out_eqt = efn()
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"TwoBodyBesselScalarEmbed{cfg} 前向不一致"
        )
        _grad_hvp(
            rfn, efn, norm_ref, norm_eqt, fwd_tol, hvp_tol, "TwoBodyBesselScalarEmbed"
        )


class TestTwoBodySplineScalarEmbed:
    """两体样条标量嵌入对拍（按边类型对查样条表；需 norm_length 输入）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize(
        "cfg",
        [
            dict(num_splines=16, spline_span=12),
            dict(num_splines=8, spline_span=6),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, cfg, dtype):
        """前向 + 反向 + 二阶 HVP（多样条数/重叠设置）。"""
        with ta.default_dtype(dtype):
            ref = ta.RefTwoBodySplineScalarEmbed(
                TYPE_NAMES,
                module_output_dim=16,
                num_splines=cfg["num_splines"],
                spline_span=cfg["spline_span"],
            )
            eqt = ta.EqtTwoBodySplineScalarEmbed(
                TYPE_NAMES,
                module_output_dim=16,
                num_splines=cfg["num_splines"],
                spline_span=cfg["spline_span"],
            )
        _direct_transfer(ref, eqt)
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(5)
        norm_ref = (
            torch.rand(E, 1, dtype=dtype, generator=g) * 0.95 + 0.05
        ).requires_grad_(True)
        norm_eqt = norm_ref.detach().clone().requires_grad_(True)
        atom_types = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        edge_index = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
                [1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 5, 3, 0],
            ],
            dtype=torch.long,
        )
        d_ref = {
            "normed_edge_lengths": norm_ref,
            "atom_types": atom_types,
            "edge_index": edge_index,
        }
        d_eqt = {
            "norm_length": norm_eqt,
            "atom_types": atom_types,
            "edge_index": edge_index,
        }

        def rfn():
            return ref(dict(d_ref))["edge_embedding"]

        def efn():
            return eqt(dict(d_eqt))["edge_embedding"]

        out_ref = rfn()
        out_eqt = efn()
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"TwoBodySplineScalarEmbed{cfg} 前向不一致"
        )
        _grad_hvp(
            rfn, efn, norm_ref, norm_eqt, fwd_tol, hvp_tol, "TwoBodySplineScalarEmbed"
        )


# ---------------------------------------------------------------------------
# TwoBodySphericalHarmonicTensorEmbed（dict → dict）
# ---------------------------------------------------------------------------


class TestTwoBodySphericalHarmonicTensorEmbed:
    """两体张量嵌入对拍（SH 帧对齐 `(2,0,1)`，20 号 A7；输出
    edge_features 参考 strided (E, C, D) ↔ equitorch (E, D, C)）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize(
        "cfg",
        [
            dict(lmax=2, edge_sh_normalization="component", indiv=True),
            dict(lmax=1, edge_sh_normalization="component", indiv=True),
            dict(lmax=2, edge_sh_normalization="norm", indiv=False),
        ],
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, cfg, dtype):
        """前向 + 反向 + 二阶 HVP（lmax/normalization/逐块权重设置，19 §6）。"""
        with ta.default_dtype(dtype):
            ref = ta.RefTwoBodySphericalHarmonicTensorEmbed(
                cfg["lmax"],
                4,
                irreps_in={"edge_embedding": "16x0e"},
                edge_sh_normalization=cfg["edge_sh_normalization"],
                edge_sh_normalize=True,
                weight_individual_irreps=cfg["indiv"],
            )
            eqt = ta.EqtTwoBodySphericalHarmonicTensorEmbed(
                cfg["lmax"],
                4,
                irreps_in={"edge_embedding": "16x0e"},
                edge_sh_normalization=cfg["edge_sh_normalization"],
                edge_sh_normalize=True,
                weight_individual_irreps=cfg["indiv"],
            )
        _direct_transfer(ref, eqt, allow_missing=("sh.harmonics._scales",))
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(6)
        emb_ref = torch.randn(E, 16, dtype=dtype, generator=g).requires_grad_(True)
        emb_eqt = emb_ref.detach().clone().requires_grad_(True)
        pos = torch.randn(N, 3, dtype=dtype, generator=torch.Generator().manual_seed(7))
        edge_index = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
                [1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 5, 3, 0],
            ],
            dtype=torch.long,
        )
        d_ref = {"edge_embedding": emb_ref, "pos": pos, "edge_index": edge_index}
        d_eqt = {"edge_embedding": emb_eqt, "pos": pos, "edge_index": edge_index}

        def rfn_all():
            d = dict(d_ref)
            ref(d)
            return d

        def efn_all():
            d = dict(d_eqt)
            eqt(d)
            return d

        d_ref_out = rfn_all()
        d_eqt_out = efn_all()

        def rfn():
            return rfn_all()["edge_features"]  # 每次重算（_grad_hvp 需新图）

        def efn():
            return efn_all()["edge_features"]

        out_ref = d_ref_out["edge_features"].transpose(1, 2)  # (E, C, D)→(E, D, C)
        out_eqt = d_eqt_out["edge_features"]
        assert out_ref.shape == out_eqt.shape
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"TwoBodySphericalHarmonicTensorEmbed{cfg} edge_features 前向不一致"
        )
        # edge_attrs（无 channel 维，两侧同形）
        assert torch.allclose(
            d_ref_out["edge_attrs"], d_eqt_out["edge_attrs"], **fwd_tol
        ), f"TwoBodySphericalHarmonicTensorEmbed{cfg} edge_attrs 前向不一致"
        _grad_hvp(
            rfn,
            efn,
            emb_ref,
            emb_eqt,
            fwd_tol,
            hvp_tol,
            "TwoBodySphericalHarmonicTensorEmbed",
        )


# ---------------------------------------------------------------------------
# Contracter（tensor 接口；权重迁移 + 布局转置）
# ---------------------------------------------------------------------------


class TestContracter:
    """Contracter（strided 张量积）对拍：权重经 `ContracterConversionPlan`
    迁移（20 号 C1/C2/E2：perm/scale 以参考侧块序为权威）；布局转置
    参考 (E, C, D) ↔ equitorch (E, D, C)（19 §1.8）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules
        assert "allegro.nn._strided._contract" in sys.modules

    # (name, in1, in2, out)——参考块序（e3nn 输入序）：单 parity SH /
    # 双 parity allowed（E2 错位用例：层间 TP in1=双 parity）。
    CONFIGS = [
        ("sh2", "1x0e + 1x1o + 1x2e", "1x0e + 1x1o + 1x2e", "1x0e + 1x1o + 1x2e"),
        (
            "dualparity",
            "1x0e + 1x0o + 1x1e + 1x1o + 1x2e + 1x2o",
            "1x0e + 1x1o + 1x2e",
            "1x0e + 1x1o + 1x2e",
        ),
    ]

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("name,in1,in2,out", CONFIGS)
    @pytest.mark.parametrize("coupling", [True, False])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, name, in1, in2, out, coupling, dtype):
        """前向 + 反向 + 二阶 HVP（coupling T/F × 单/双 parity）。"""
        import e3nn.o3 as e3o3

        mul = 4  # 04 §1：C ≥ 2
        with ta.default_dtype(dtype):
            ref = ta.RefContracter(
                e3o3.Irreps(in1),
                e3o3.Irreps(in2),
                e3o3.Irreps(out),
                mul,
                path_channel_coupling=coupling,
            )
            eqt = ta.EqtContracter(
                in1,
                in2,
                out,
                mul,
                path_channel_coupling=coupling,
            )
        # 权重迁移（ContracterConversionPlan 以参考侧块序为权威，E2）
        mig = _migrate_contracter(ref, eqt)
        esd = dict(eqt.state_dict())
        missing, unexpected = eqt.load_state_dict(mig, strict=False)
        assert unexpected == []
        # 20 号 C8：coupling=False 时 ``tp.weights`` 为空 buffer（不迁移）
        truly = [
            m
            for m in missing
            if "tp.backend" not in m
            and m != "w3j"
            and not (m in esd and esd[m].numel() == 0)
        ]
        assert not truly, f"真正缺失权重: {truly}"

        fwd_tol, hvp_tol = ta.tolerances(dtype)
        # x1 按各侧块序装配（双 parity 时 ref e<o / equitorch o<e，20 号 C3/D2：
        # 只转置同值会两侧读到不同块数据）；x2（SH）两序一致。
        ref_pairs1 = _block_pairs(ref.irreps_in1)
        eqt_pairs1 = _block_pairs(eqt.irreps_in1)
        ref_pairs2 = _block_pairs(ref.irreps_in2)
        eqt_pairs2 = _block_pairs(eqt.irreps_in2)

        def _make(seed, E_, ref_pairs, eqt_pairs):
            """逐 (l,p) 块随机 (E_, dim_l, C) → (ref strided, equitorch ir_mul)。"""
            g = torch.Generator().manual_seed(seed)
            blocks = {}
            for ll, p in ref_pairs:
                blocks[(ll, p)] = torch.randn(
                    E_, 2 * ll + 1, mul, dtype=dtype, generator=g
                )
            ref_t = torch.cat(
                [blocks[(ll, p)].transpose(1, 2) for (ll, p) in ref_pairs],
                dim=2,
            ).contiguous()  # (…, C, D) 参考块序
            eqt_t = torch.cat(
                [blocks[(ll, p)] for (ll, p) in eqt_pairs],
                dim=1,
            )  # (…, D, C) equitorch 块序
            return ref_t, eqt_t

        x1_ref, x1_eqt = _make(10, E, ref_pairs1, eqt_pairs1)
        x2_ref, x2_eqt = _make(11, N, ref_pairs2, eqt_pairs2)
        x1_ref = x1_ref.requires_grad_(True)
        x2_ref = x2_ref.requires_grad_(True)
        x1_eqt = x1_eqt.requires_grad_(True)
        x2_eqt = x2_eqt.requires_grad_(True)
        idxs = torch.tensor(
            [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
            dtype=torch.long,
        )

        def rfn():
            return ref(x1_ref, x2_ref, idxs)

        def efn():
            return eqt(x1_eqt, x2_eqt, idxs)

        # 输出块序：本配置 out 为 SH（两序一致），仅布局转置
        assert _block_pairs(ref.irreps_out) == _block_pairs(eqt.irreps_out)
        out_ref = rfn().transpose(1, 2)  # (E, C, Do) → (E, Do, C)
        out_eqt = efn()
        assert out_ref.shape == out_eqt.shape
        _compare(
            out_ref, out_eqt, f"Contracter {name} forward", representation_axes=(-2,)
        )

        # 反向（输入梯度；参考 strided 转回 equitorch ir_mul + 块序重排——
        # 双 parity 时参考 e<o / equitorch o<e；单次 autograd.grad 一次取全部
        # 输入，retain_graph 供后续权重梯度 backward）
        grads_r = torch.autograd.grad(
            out_ref.pow(2).sum(), [x1_ref, x2_ref], retain_graph=True
        )
        grads_e = torch.autograd.grad(
            out_eqt.pow(2).sum(), [x1_eqt, x2_eqt], retain_graph=True
        )
        g1r = _reorder_blocks(grads_r[0].transpose(1, 2), ref_pairs1, eqt_pairs1)
        _compare(
            g1r,
            grads_e[0],
            "Contracter first input gradient",
            representation_axes=(-2,),
        )
        g2r = _reorder_blocks(grads_r[1].transpose(1, 2), ref_pairs2, eqt_pairs2)
        _compare(
            g2r,
            grads_e[1],
            "Contracter second input gradient",
            representation_axes=(-2,),
        )

        # 二阶 HVP（对 x1；重算前向；方向 v 按各侧块序装配，同值）
        gv = torch.Generator().manual_seed(12)
        v_blocks = {}
        for ll, p in ref_pairs1:
            v_blocks[(ll, p)] = torch.randn(
                E, 2 * ll + 1, mul, dtype=dtype, generator=gv
            )
        v_ref = torch.cat(
            [v_blocks[(ll, p)].transpose(1, 2) for (ll, p) in ref_pairs1],
            dim=2,
        ).contiguous()  # (E, C, D1) 参考空间
        v_eqt = torch.cat(
            [v_blocks[(ll, p)] for (ll, p) in eqt_pairs1],
            dim=1,
        )  # (E, D1, C) equitorch 空间

        def hvp_of(fn, x, v):
            out = fn()
            g = torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)[0]
            return torch.autograd.grad((g * v).sum(), x)[0]

        hv_ref = hvp_of(rfn, x1_ref, v_ref).transpose(1, 2)
        hv_ref = _reorder_blocks(hv_ref, ref_pairs1, eqt_pairs1)
        hv_eqt = hvp_of(efn, x1_eqt, v_eqt)
        _compare(
            hv_ref, hv_eqt, "Contracter HVP", second=True, representation_axes=(-2,)
        )


# ---------------------------------------------------------------------------
# Allegro_Module（dict → dict 等变层）
# ---------------------------------------------------------------------------


class TestAllegroModule:
    """`Allegro_Module` 层对拍（内部模块直接构造；数据提供
    edge_attrs/edge_features/edge_embedding/edge_index/pos/atom_types）。
    覆盖 19 §6 多设置：num_layers 1/2/3、coupling T/F、
    weight_individual_irreps T/F、双 parity allowed（20 号 E2 层间 TP
    错位用例）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules

    # (name, num_layers, sh, allowed_str, coupling, wii, avg, type_names)
    CONFIGS = [
        (
            "L2_lmax2_parity",
            2,
            "1x0e + 1x1o + 1x2e",
            "1x0e + 1x0o + 1x1e + 1x1o + 1x2e + 1x2o",
            True,
            True,
            10.0,
            None,
        ),
        ("L1_lmax1", 1, "1x0e + 1x1o", "1x0e + 1x1o", True, True, 10.0, None),
        (
            "L3_lmax2_parity",
            3,
            "1x0e + 1x1o + 1x2e",
            "1x0e + 1x0o + 1x1e + 1x1o + 1x2e + 1x2o",
            True,
            True,
            10.0,
            None,
        ),
        (
            "L2_nocoupling",
            2,
            "1x0e + 1x1o + 1x2e",
            "1x0e + 1x1o + 1x2e",
            False,
            True,
            10.0,
            None,
        ),
        (
            "L2_sharedw",
            2,
            "1x0e + 1x1o + 1x2e",
            "1x0e + 1x1o + 1x2e",
            True,
            False,
            10.0,
            None,
        ),
        (
            "L2_typemap",
            2,
            "1x0e + 1x1o + 1x2e",
            "1x0e + 1x1o + 1x2e",
            True,
            True,
            {"H": 8.0, "O": 12.0},
            TYPE_NAMES,
        ),
    ]

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize(
        "name,num_layers,sh,allowed,coupling,wii,avg,type_names", CONFIGS
    )
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(
        self, name, num_layers, sh, allowed, coupling, wii, avg, type_names, dtype
    ):
        """前向 + 反向 + 二阶 HVP（多设置逐一验证，19 §6）。"""
        import e3nn.o3 as e3o3

        irreps_in = {
            "edge_attrs": sh,
            "edge_features": sh,
            "edge_embedding": f"{S_IN}x0e",
        }
        kw = dict(
            num_layers=num_layers,
            num_scalar_features=S,
            num_tensor_features=C,
            tensor_track_allowed_irreps=allowed,
            avg_num_neighbors=avg,
            type_names=type_names,
            tp_path_channel_coupling=coupling,
            weight_individual_irreps=wii,
        )
        with ta.default_dtype(dtype):
            ref = ta.RefAllegroModule(
                **kw,
                irreps_in={k: e3o3.Irreps(v) for k, v in irreps_in.items()},
            )
            eqt = ta.EqtAllegroModule(**kw, irreps_in=irreps_in)
        _transfer_allegro(ref, eqt, coupling)

        fwd_tol, hvp_tol = ta.tolerances(dtype)
        # 数据：SH 自然 parity 块序两侧一致（l 升序）；参考 edge_features
        # 为 strided (E, C, D) 连续张量（20 号 C6/D2：非连续视图参考拒绝）
        basis_pairs = _block_pairs(e3o3.Irreps(sh))
        basis_blocks = _data_blocks(E, basis_pairs, dtype=dtype, seed=20)
        feat_blocks = _data_blocks(E, basis_pairs, C_=C, dtype=dtype, seed=21)
        emb_ref = torch.randn(
            E,
            S_IN,
            dtype=dtype,
            generator=torch.Generator().manual_seed(22),
        ).requires_grad_(True)
        emb_eqt = emb_ref.detach().clone().requires_grad_(True)
        ei = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
                [1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 5, 3, 0],
            ],
            dtype=torch.long,
        )
        pos = torch.randn(N, 3, dtype=dtype)
        atom_types = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)

        attrs_ref = _assemble(basis_blocks, basis_pairs).requires_grad_(True)
        feats_ref = (
            _assemble(feat_blocks, basis_pairs)
            .transpose(1, 2)
            .contiguous()
            .requires_grad_(True)
        )
        attrs_eqt = _assemble(basis_blocks, basis_pairs).requires_grad_(True)
        feats_eqt = _assemble(feat_blocks, basis_pairs).requires_grad_(True)
        d_ref = {
            "edge_index": ei,
            "pos": pos,
            "atom_types": atom_types,
            "edge_attrs": attrs_ref,
            "edge_features": feats_ref,
            "edge_embedding": emb_ref,
        }
        d_eqt = {
            "edge_index": ei,
            "pos": pos,
            "atom_types": atom_types,
            "edge_attrs": attrs_eqt,
            "edge_features": feats_eqt,
            "edge_embedding": emb_eqt,
        }

        def rfn():
            d = dict(d_ref)
            ref(d)
            return d["edge_features"]  # scalar_out_field（覆盖输入键）

        def efn():
            d = dict(d_eqt)
            eqt(d)
            return d["edge_features"]

        out_ref = rfn()
        out_eqt = efn()
        assert out_ref.shape == out_eqt.shape, (
            f"{name}: 输出形状 {out_ref.shape} vs {out_eqt.shape}"
        )
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"Allegro_Module({name}) 前向不一致"
        )

        # 反向：输入梯度（单次 autograd.grad 一次取全部输入，retain_graph
        # 供权重梯度 backward）
        grads_r = torch.autograd.grad(
            out_ref.pow(2).sum(), [attrs_ref, feats_ref, emb_ref], retain_graph=True
        )
        grads_e = torch.autograd.grad(
            out_eqt.pow(2).sum(), [attrs_eqt, feats_eqt, emb_eqt], retain_graph=True
        )
        _compare(
            grads_r[0],
            grads_e[0],
            f"{name} grad(edge_attrs)",
            representation_axes=(-1,),
        )
        # 参考 edge_features 梯度为 strided (E, C, D)，转回 equitorch ir_mul
        _compare(
            grads_r[1].transpose(1, 2),
            grads_e[1],
            f"{name} grad(edge_features)",
            representation_axes=(-2,),
        )
        _compare(
            grads_r[2],
            grads_e[2],
            f"{name} grad(edge_embedding)",
            representation_axes=(),
        )

        # 权重梯度（backward 填充 .grad；first_layer/latents 直拷；TP 经
        # Source coordinates use the transpose Jacobian of the parameter map.
        out_ref.pow(2).sum().backward()
        out_eqt.pow(2).sum().backward()
        rg = ref.first_layer_env_embed_projection.mlp[0].weight.grad
        eg = eqt.first_layer_env_embed_projection.mlp[0].weight.grad
        _compare(
            rg,
            eg,
            f"{name} grad(first_layer.weight)",
            representation_axes=tuple(range(rg.ndim)),
        )
        for i, (rl, el) in enumerate(zip(ref.latents, eqt.latents)):
            rg, eg = rl.mlp[0].weight.grad, el.mlp[0].weight.grad
            _compare(
                rg,
                eg,
                f"{name} grad(latent{i}.weight)",
                representation_axes=tuple(range(rg.ndim)),
            )
        for i, (rtp, etp) in enumerate(zip(ref.tps, eqt.tps)):
            rg = rtp.weights.grad
            eg = etp.weights.grad
            plan = ta.ContracterConversionPlan(rtp, etp)
            indices = torch.tensor(plan.source_indices, device=rg.device)
            pulled = (
                torch.zeros_like(rg.reshape_as(eg))
                .index_add(-1, indices, eg * eg.new_tensor(plan.scales))
                .reshape_as(rg)
            )
            _compare(
                rg,
                pulled,
                f"{name} grad(tp{i}.weights)",
                representation_axes=tuple(range(rg.ndim)),
            )

        # 二阶 HVP（对 edge_embedding 输入；重算前向）
        v = torch.randn_like(emb_ref)

        def hvp_of(fn, x):
            out = fn()
            g = torch.autograd.grad(out.pow(2).sum(), x, create_graph=True)[0]
            return torch.autograd.grad((g * v).sum(), x)[0]

        hv_ref = hvp_of(rfn, emb_ref)
        hv_eqt = hvp_of(efn, emb_eqt)
        assert not torch.isnan(hv_eqt).any(), f"{name} equitorch HVP 含 NaN"
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol), f"{name} HVP 不一致"


# ---------------------------------------------------------------------------
# EdgewiseReduce（dict → dict）
# ---------------------------------------------------------------------------


class TestEdgewiseReduce:
    """边→原子能量读出对拍（scatter 按中心节点 + 邻居数归一化 + ×1/√2）。"""

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "allegro.nn" in sys.modules

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("avg", [10.0, {"H": 8.0, "O": 12.0}])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, avg, dtype):
        """前向 + 反向 + 二阶 HVP（float / 逐类型归一化常数，19 §6）。"""
        with ta.default_dtype(dtype):
            ref = ta.RefEdgewiseReduce(
                field="edge_energy",
                out_field="atomic_energy",
                avg_num_neighbors=avg,
                type_names=TYPE_NAMES,
            )
            eqt = ta.EqtEdgewiseReduce(
                field="edge_energy",
                out_field="atomic_energy",
                avg_num_neighbors=avg,
                type_names=TYPE_NAMES,
            )
        # 无参数（norm_const 非持久 buffer，两侧构造一致）——无需迁移
        fwd_tol, hvp_tol = ta.tolerances(dtype)
        g = torch.Generator().manual_seed(30)
        eeng_ref = torch.randn(E, 1, dtype=dtype, generator=g).requires_grad_(True)
        eeng_eqt = eeng_ref.detach().clone().requires_grad_(True)
        ei = torch.tensor(
            [
                [0, 1, 2, 3, 4, 5, 0, 1, 2, 3, 4, 5, 0, 1, 2],
                [1, 2, 3, 4, 5, 0, 2, 3, 4, 5, 0, 1, 5, 3, 0],
            ],
            dtype=torch.long,
        )
        pos = torch.randn(N, 3, dtype=dtype)
        atom_types = torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long)
        d_ref = {
            "edge_energy": eeng_ref,
            "edge_index": ei,
            "pos": pos,
            "atom_types": atom_types,
        }
        d_eqt = {
            "edge_energy": eeng_eqt,
            "edge_index": ei,
            "pos": pos,
            "atom_types": atom_types,
        }

        def rfn():
            return ref(dict(d_ref))["atomic_energy"]

        def efn():
            return eqt(dict(d_eqt))["atomic_energy"]

        out_ref = rfn()
        out_eqt = efn()
        assert out_ref.shape == out_eqt.shape
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"EdgewiseReduce(avg={avg}) 前向不一致"
        )
        _grad_hvp(rfn, efn, eeng_ref, eeng_eqt, fwd_tol, hvp_tol, "EdgewiseReduce")
