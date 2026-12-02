"""NequIP 关键层层级对拍：equitorch 层 vs 原始 NequIP 类（04 §6 强制原始对照）。

规范依据: dev-docs/19-network-migration.md §6（测试文件镜像层文件、四验证）、
dev-docs/04-testing-spec.md §1（非平凡维度）/§2（前向/反向/二阶 HVP）/
§6（原始实现对照）/§8（自检）、dev-docs/00-conventions.md §1.1（容差）。

覆盖层（equitorch/nn/nequip/ 镜像）:
- `InteractionBlock`（TP 散射 + 自连接 + 归一化；rich irreps 含 l≥1/parity）
- `ConvNetLayer`（Gate 组合非线性）
- `ForceStressOutput`（autograd 力/位力/应力包装；非批量无 cell + 批量
  含 cell 双路径）

每层：权重经 `convert_weights` 迁移（04 §9）→ 前向 + 反向 + 二阶 HVP
与参考 allclose（00 §1.1 容差）。非平凡维度：N≥2、C=16≥2、lmax=1、
fp32 + fp64。
"""

from __future__ import annotations

import math
import sys

import pytest
import torch
import torch.nn as nn
from equitorch.irreps import ChanneledIrreps, Irreps

from equitorch.data import load_mp, load_qm9
from equitorch.data.keys import (
    EDGE_ATTRS_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_INDEX_KEY,
    NODE_ATTRS_KEY,
    NODE_FEATURES_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
    BATCH_KEY,
    CELL_KEY,
    PBC_KEY,
)
from equitorch.nn.readouts.gradient import ForceStressOutput as EqtForceStressOutput
from equitorch.nn.models.nequip import (
    ConvNetLayer as EqtConvNetLayer,
    InteractionBlock as EqtInteractionBlock,
)
from equitorch.tests.utils import nequip as tn


# ---------------------------------------------------------------------------
# 测试脚手架
# ---------------------------------------------------------------------------


def _channeled_inputs(irreps, channels):
    return dict(
        irreps,
        node_features=ChanneledIrreps.from_actual(
            Irreps(irreps[NODE_FEATURES_KEY]), channels
        ),
    )


class _Prefix(nn.Module):
    """按给定键名包装子模块（构造 `model.func.layer0_convnet.conv` 前缀，
    使单层 state_dict 键与 `convert_weights` 期望路径一致）。"""

    def __init__(self, modules: dict):
        super().__init__()
        for name, m in modules.items():
            self.add_module(name, m)


def _wrap_layer(layer: nn.Module, conv_nested: bool) -> nn.Module:
    """单层 → `model.func.layer0_convnet[.conv]` 三层包装。

    Args:
        layer: 被测层（equitorch 或参考）。
        conv_nested: 层内部是否已含 `conv` 子模块（ConvNetLayer=True，
            InteractionBlock=False）。

    Returns:
        包装模块（state_dict 键带 `model.func.layer0_convnet[.conv]` 前缀）。
    """
    layer0 = _Prefix({"conv": layer}) if conv_nested else layer
    return _Prefix({"model": _Prefix({"func": _Prefix({"layer0_convnet": layer0})})})


def _transfer(ref_layer: nn.Module, eqt_layer: nn.Module, conv_nested: bool):
    """单层模块转换：所有状态和实际指令映射须完整覆盖。"""
    ref_wrap = _wrap_layer(ref_layer, conv_nested)
    eqt_wrap = _wrap_layer(eqt_layer, conv_nested)
    report=tn.convert_weights(ref_wrap,eqt_wrap)
    report.require_complete()
    missing=[]
    # 迁移后 equitorch 层与参考层参数一致（除构造期常量 buffer）
    return eqt_wrap, missing


def _embedding_inputs(cfg: dict, src: dict, dtype: torch.dtype) -> dict:
    """参考嵌入管线输出（单一事实来源，04 §6）：node_features / node_attrs /
    edge_attrs / edge_embedding / edge_index / 图几何键。

    用**原始 NequIP** 嵌入模块（NodeTypeEmbed / SphericalHarmonicEdgeAttrs /
    EdgeLengthNormalizer / BesselEdgeLengthEncoding / ApplyFactor）生成。

    Args:
        cfg: 模型配置。
        src: fixture 结构。
        dtype: 输出 dtype。

    Returns:
        dict: 含层输入键的完整数据 dict。
    """
    with tn.default_dtype(dtype):
        type_embed = tn.RefNodeTypeEmbed(
            type_names=cfg["type_names"],
            num_features=cfg["type_embed_num_features"],
        )
        spharm = tn.RefSphericalHarmonicEdgeAttrs(
            irreps_edge_sh=cfg["irreps_edge_sh"],
            irreps_in=type_embed.irreps_out,
        )
        edge_norm = tn.RefEdgeLengthNormalizer(
            r_max=cfg["r_max"],
            type_names=cfg["type_names"],
            per_edge_type_cutoff=None,
            irreps_in=spharm.irreps_out,
        )
        bessel = tn.RefBesselEdgeLengthEncoding(
            num_bessels=cfg["num_bessels"],
            trainable=False,
            cutoff=tn.RefPolynomialCutoff(cfg["polynomial_cutoff_p"]),
            edge_invariant_field="edge_embedding",
            irreps_in=edge_norm.irreps_out,
        )
        factor = tn.RefApplyFactor(
            in_field="edge_embedding",
            factor=(2 * math.pi) / (cfg["r_max"] ** 2),
            irreps_in=bessel.irreps_out,
        )
        model = tn.RefSequentialGraphNetwork(
            {
                "type_embed": type_embed,
                "spharm": spharm,
                "edge_norm": edge_norm,
                "bessel_encode": bessel,
                "factor": factor,
            }
        )
    graph = tn.fixture_data(src, cfg, dtype)
    return model(tn.reference_input(graph))


def _layer_pair(cfg, src, dtype, conv_nested, ref_builder, eqt_builder):
    """构建 (参考层, equitorch 层, 输入 dict) —— 层输入由参考嵌入管线生成。"""
    emb = _embedding_inputs(cfg, src, dtype)
    with tn.default_dtype(dtype):
        ref_layer = ref_builder()
        eqt_layer = eqt_builder()
    eqt_wrap, _missing = _transfer(ref_layer, eqt_layer, conv_nested)
    return ref_layer, eqt_layer, emb


class TestInteractionBlock:
    """InteractionBlock 层对拍（rich irreps：l≥1 + 双 parity + 自连接）。

    **块序约定（2026-08-10）**：特征 irreps 字符串按 equitorch/e3nn sort 的
    (l, p) 升序（o<e）写出，参考（e3nn 保留输入序）与 equitorch（构造即排序）
    块序 1:1 对齐；`node_features` 输入/输出为同一扁平张量，经
    `TransposeIrrepsLayout`（equitorch ir_mul ↔ e3nn mul_ir）在比较边界转换
    （00 §2.1/§2.5：e3nn mul_ir 与 equitorch ir_mul 块内轴序相反）。
    """

    CFG = dict(
        irreps_in={
            NODE_FEATURES_KEY: "16x0o + 16x0e + 16x1o + 16x1e",
            EDGE_ATTRS_KEY: "1x0e + 1x1o",
            EDGE_EMBEDDING_KEY: "8x0e",
            NODE_ATTRS_KEY: "16x0e",
        },
        irreps_out="16x0o + 16x0e + 16x1o + 16x1e",
        radial_mlp_depth=1,
        radial_mlp_width=16,
        use_sc=True,
        is_first_layer=False,
        type_names=["H", "C", "N", "O"],
        avg_num_neighbors=10.0,
    )

    @staticmethod
    def _eqt():
        return EqtInteractionBlock(
            irreps_in=_channeled_inputs(TestInteractionBlock.CFG["irreps_in"], 16),
            irreps_out=ChanneledIrreps.from_actual(Irreps(TestInteractionBlock.CFG["irreps_out"]), 16),
            radial_mlp_depth=TestInteractionBlock.CFG["radial_mlp_depth"],
            radial_mlp_width=TestInteractionBlock.CFG["radial_mlp_width"],
            use_sc=TestInteractionBlock.CFG["use_sc"],
            is_first_layer=TestInteractionBlock.CFG["is_first_layer"],
            type_names=TestInteractionBlock.CFG["type_names"],
            avg_num_neighbors=TestInteractionBlock.CFG["avg_num_neighbors"],
        )

    @staticmethod
    def _ref():
        import e3nn.o3 as e3o3

        return tn.RefInteractionBlock(
            irreps_in={
                k: e3o3.Irreps(str(v))
                for k, v in TestInteractionBlock.CFG["irreps_in"].items()
            },
            irreps_out=e3o3.Irreps(TestInteractionBlock.CFG["irreps_out"]),
            radial_mlp_depth=TestInteractionBlock.CFG["radial_mlp_depth"],
            radial_mlp_width=TestInteractionBlock.CFG["radial_mlp_width"],
            use_sc=TestInteractionBlock.CFG["use_sc"],
            is_first_layer=TestInteractionBlock.CFG["is_first_layer"],
            type_names=TestInteractionBlock.CFG["type_names"],
            avg_num_neighbors=TestInteractionBlock.CFG["avg_num_neighbors"],
        )

    # ------------------------------------------------------------------

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "nequip.nn.interaction_block" in sys.modules

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, dtype):
        """前向 + 反向 + 二阶 HVP 与参考 allclose（00 §1.1 容差）。"""
        cfg = tn.default_cfg(num_features=16)
        src = load_qm9(num=1, dtype=dtype)[0]
        emb = _embedding_inputs(cfg, src, dtype)

        with tn.default_dtype(dtype):
            ref_layer = self._ref()
            eqt_layer = self._eqt()
        # conv_nested=True：包装为 ``model.func.layer0_convnet.conv.*``，
        # 与 ``convert_weights`` 的硬编码前缀一致（权重真正装载）。
        eqt_wrap, _ = _transfer(ref_layer, eqt_layer, conv_nested=True)

        N = emb[POSITIONS_KEY].shape[0]
        d_in = 2 * 16 + 2 * 16 * 3  # 16x0o(16)+16x0e(16)+16x1o(48)+16x1e(48)=128
        base = {
            POSITIONS_KEY: emb[POSITIONS_KEY].detach(),  # 参考 num_nodes 需要
            NODE_FEATURES_KEY: torch.randn(
                N, d_in, dtype=dtype, generator=torch.Generator().manual_seed(0)
            ).requires_grad_(True),
            NODE_ATTRS_KEY: emb[NODE_ATTRS_KEY].detach(),
            EDGE_ATTRS_KEY: emb[EDGE_ATTRS_KEY].detach(),
            EDGE_EMBEDDING_KEY: emb[EDGE_EMBEDDING_KEY].detach(),
            EDGE_INDEX_KEY: emb[EDGE_INDEX_KEY],
        }
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        # 比较边界布局转换：参考为 e3nn mul_ir、equitorch 为 ir_mul（00 §2.1/
        # §2.5）。**输入与输出都要转换**：TP 的 CG 耦合 m 轴，同一扁平
        # 张量在两种布局下代表不同特征（块内 (m, mul) 轴序相反）——
        # equitorch 侧输入先转 ir_mul、输出转回 mul_ir 后与参考比较。
        # 2026-08-14（equitorch 同 l 时 e<o）：参考内部 GraphModuleMixin sort
        # 恒 o<e、equitorch 构造 e<o——node_features 双 parity 时两侧块序不同，
        # 输入/输出边界再按各侧块序重排（20 号 D2；仅布局转置不够）。
        from equitorch.irreps.layout import TransposeIrrepsLayout
        from equitorch.tests.utils import reorder_irreps_blocks

        layout_in = TransposeIrrepsLayout(eqt_layer.feature_irreps_in)
        layout_out = TransposeIrrepsLayout(eqt_layer.feature_irreps_out)
        ref_blocks_in = ref_layer.linear_1.irreps_in
        ref_blocks_out = ref_layer.linear_2.irreps_out
        eqt_blocks_in = eqt_layer.feature_irreps_in
        eqt_blocks_out = eqt_layer.feature_irreps_out

        def run(m, d):
            dd = {k: v.clone() for k, v in d.items()}
            if m is eqt_layer:
                x = reorder_irreps_blocks(
                    dd[NODE_FEATURES_KEY], ref_blocks_in, eqt_blocks_in)
                dd[NODE_FEATURES_KEY] = layout_in.mul_ir_to_ir_mul(x)
            out = m(dd)
            y = out[NODE_FEATURES_KEY]
            if m is eqt_layer:
                y = reorder_irreps_blocks(
                    layout_out.ir_mul_to_mul_ir(y),
                    eqt_blocks_out, ref_blocks_out)
            return y

        out_ref = run(ref_layer, base)
        out_eqt = run(eqt_layer, base)
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"InteractionBlock 前向不一致 (fp{dtype})"
        )

        # 反向 dL/d(node_features)
        def grad_of(m):
            out = run(m, base)
            return torch.autograd.grad(out.pow(2).sum(), base[NODE_FEATURES_KEY])[0]

        g_ref, g_eqt = grad_of(ref_layer), grad_of(eqt_layer)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol)

        # 二阶 HVP
        v = torch.randn_like(base[NODE_FEATURES_KEY])

        def hvp_of(m):
            out = run(m, base)
            g = torch.autograd.grad(
                out.pow(2).sum(), base[NODE_FEATURES_KEY], create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), base[NODE_FEATURES_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref_layer), hvp_of(eqt_layer)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)


class TestConvNetLayer:
    """ConvNetLayer（gate 非线性）层对拍（首层构型：scalars + gates + gated）。"""

    CFG = dict(
        irreps_in={
            NODE_FEATURES_KEY: "16x0e",
            EDGE_ATTRS_KEY: "1x0e + 1x1o",
            EDGE_EMBEDDING_KEY: "8x0e",
            NODE_ATTRS_KEY: "16x0e",
        },
        feature_irreps_hidden="16x0o + 16x0e + 16x1o + 16x1e",
        nonlinearity_type="gate",
    )

    @staticmethod
    def _eqt():
        return EqtConvNetLayer(
            irreps_in=_channeled_inputs(TestConvNetLayer.CFG["irreps_in"], 16),
            feature_irreps_hidden=ChanneledIrreps.from_actual(
                Irreps(TestConvNetLayer.CFG["feature_irreps_hidden"]), 16
            ),
            convolution_kwargs={
                "radial_mlp_depth": 1,
                "radial_mlp_width": 16,
                "use_sc": False,
                "is_first_layer": True,
                "avg_num_neighbors": 10.0,
                "type_names": ["H", "C", "N", "O"],
            },
            resnet=False,
            nonlinearity_type=TestConvNetLayer.CFG["nonlinearity_type"],
        )

    @staticmethod
    def _ref():
        import e3nn.o3 as e3o3

        return tn.RefConvNetLayer(
            irreps_in={
                k: e3o3.Irreps(str(v))
                for k, v in TestConvNetLayer.CFG["irreps_in"].items()
            },
            feature_irreps_hidden=e3o3.Irreps(
                TestConvNetLayer.CFG["feature_irreps_hidden"]
            ),
            convolution_kwargs={
                "radial_mlp_depth": 1,
                "radial_mlp_width": 16,
                "use_sc": False,
                "is_first_layer": True,
                "avg_num_neighbors": 10.0,
                "type_names": ["H", "C", "N", "O"],
            },
            resnet=False,
            nonlinearity_type=TestConvNetLayer.CFG["nonlinearity_type"],
        )

    # ------------------------------------------------------------------

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "nequip.nn.interaction_block" in sys.modules

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, dtype):
        """前向 + 反向 + 二阶 HVP 与参考 allclose（含 gate 非线性路径）。"""
        cfg = tn.default_cfg(num_features=16)
        src = load_qm9(num=1, dtype=dtype)[0]
        emb = _embedding_inputs(cfg, src, dtype)

        with tn.default_dtype(dtype):
            ref_layer = self._ref()
            eqt_layer = self._eqt()
        # ConvNetLayer 自身含 ``conv`` 子模块（InteractionBlock），无需额外
        # 包装一层 ``conv`` —— conv_nested=False 使 state_dict 键恰为
        # ``model.func.layer0_convnet.conv.*``，与 convert_weights 前缀一致。
        _ = _transfer(ref_layer, eqt_layer, conv_nested=False)

        base = {k: (v.detach() if k != NODE_FEATURES_KEY else v)
                for k, v in emb.items()}
        # node_features 为可微输入（层输入对拍对象）
        base = {
            k: (v.requires_grad_(True) if k == NODE_FEATURES_KEY else v)
            for k, v in base.items()
        }
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        # 比较边界布局转换（输出含 16x1o 块：参考 mul_ir ↔ equitorch ir_mul；
        # 输入 node_features 为标量 16x0e，布局无关，仅输出需转换）。
        from equitorch.irreps.layout import TransposeIrrepsLayout

        layout_out = TransposeIrrepsLayout(eqt_layer.feature_irreps_out)

        def run(m, d):
            out = m({k: v.clone() for k, v in d.items()})
            y = out[NODE_FEATURES_KEY]
            if m is eqt_layer:
                y = layout_out.ir_mul_to_mul_ir(y)
            return y

        out_ref = run(ref_layer, base)
        out_eqt = run(eqt_layer, base)
        assert out_ref.shape == out_eqt.shape
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"ConvNetLayer 前向不一致 (fp{dtype})"
        )

        def grad_of(m):
            out = run(m, base)
            return torch.autograd.grad(out.pow(2).sum(), base[NODE_FEATURES_KEY])[0]

        g_ref, g_eqt = grad_of(ref_layer), grad_of(eqt_layer)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol)

        v = torch.randn_like(base[NODE_FEATURES_KEY])

        def hvp_of(m):
            out = run(m, base)
            g = torch.autograd.grad(
                out.pow(2).sum(), base[NODE_FEATURES_KEY], create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), base[NODE_FEATURES_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref_layer), hvp_of(eqt_layer)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)


class TestInteractionBlockNaturalParity:
    """InteractionBlock 对拍：自然 parity 配置（每 l 单 parity，无同 l 双 parity，
    19 §6 不同设置验证；参考 parity=False 语义 = l 偶→e、l 奇→o）。"""

    CFG = dict(
        irreps_in={
            NODE_FEATURES_KEY: "16x0e + 16x1o",
            EDGE_ATTRS_KEY: "1x0e + 1x1o",
            EDGE_EMBEDDING_KEY: "8x0e",
            NODE_ATTRS_KEY: "16x0e",
        },
        irreps_out="16x0e + 16x1o",
        radial_mlp_depth=1,
        radial_mlp_width=16,
        use_sc=True,
        is_first_layer=False,
        type_names=["H", "C", "N", "O"],
        avg_num_neighbors=10.0,
    )

    @staticmethod
    def _eqt():
        return EqtInteractionBlock(
            irreps_in=_channeled_inputs(TestInteractionBlockNaturalParity.CFG["irreps_in"], 16),
            irreps_out=ChanneledIrreps.from_actual(Irreps(TestInteractionBlockNaturalParity.CFG["irreps_out"]), 16),
            radial_mlp_depth=1,
            radial_mlp_width=16,
            use_sc=True,
            is_first_layer=False,
            type_names=TestInteractionBlockNaturalParity.CFG["type_names"],
            avg_num_neighbors=10.0,
        )

    @staticmethod
    def _ref():
        import e3nn.o3 as e3o3

        return tn.RefInteractionBlock(
            irreps_in={
                k: e3o3.Irreps(str(v))
                for k, v in TestInteractionBlockNaturalParity.CFG["irreps_in"].items()
            },
            irreps_out=e3o3.Irreps(TestInteractionBlockNaturalParity.CFG["irreps_out"]),
            radial_mlp_depth=1,
            radial_mlp_width=16,
            use_sc=True,
            is_first_layer=False,
            type_names=TestInteractionBlockNaturalParity.CFG["type_names"],
            avg_num_neighbors=10.0,
        )

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "nequip.nn.interaction_block" in sys.modules

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, dtype):
        """前向 + 反向 + 二阶 HVP 与参考 allclose（自然 parity 配置）。"""
        cfg = tn.default_cfg(num_features=16)
        src = load_qm9(num=1, dtype=dtype)[0]
        emb = _embedding_inputs(cfg, src, dtype)

        with tn.default_dtype(dtype):
            ref_layer = self._ref()
            eqt_layer = self._eqt()
        eqt_wrap, _ = _transfer(ref_layer, eqt_layer, conv_nested=True)

        N = emb[POSITIONS_KEY].shape[0]
        d_in = 16 + 48  # 16x0e + 16x1o
        base = {
            POSITIONS_KEY: emb[POSITIONS_KEY].detach(),
            NODE_FEATURES_KEY: torch.randn(
                N, d_in, dtype=dtype, generator=torch.Generator().manual_seed(0)
            ).requires_grad_(True),
            NODE_ATTRS_KEY: emb[NODE_ATTRS_KEY].detach(),
            EDGE_ATTRS_KEY: emb[EDGE_ATTRS_KEY].detach(),
            EDGE_EMBEDDING_KEY: emb[EDGE_EMBEDDING_KEY].detach(),
            EDGE_INDEX_KEY: emb[EDGE_INDEX_KEY],
        }
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        from equitorch.irreps.layout import TransposeIrrepsLayout

        layout_in = TransposeIrrepsLayout(eqt_layer.feature_irreps_in)
        layout_out = TransposeIrrepsLayout(eqt_layer.feature_irreps_out)

        def run(m, d):
            dd = {k: v.clone() for k, v in d.items()}
            if m is eqt_layer:
                dd[NODE_FEATURES_KEY] = layout_in.mul_ir_to_ir_mul(
                    dd[NODE_FEATURES_KEY]
                )
            out = m(dd)
            y = out[NODE_FEATURES_KEY]
            if m is eqt_layer:
                y = layout_out.ir_mul_to_mul_ir(y)
            return y

        out_ref = run(ref_layer, base)
        out_eqt = run(eqt_layer, base)
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"InteractionBlock(自然 parity) 前向不一致 (fp{dtype})"
        )

        def grad_of(m):
            out = run(m, base)
            return torch.autograd.grad(out.pow(2).sum(), base[NODE_FEATURES_KEY])[0]

        g_ref, g_eqt = grad_of(ref_layer), grad_of(eqt_layer)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol)

        v = torch.randn_like(base[NODE_FEATURES_KEY])

        def hvp_of(m):
            out = run(m, base)
            g = torch.autograd.grad(
                out.pow(2).sum(), base[NODE_FEATURES_KEY], create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), base[NODE_FEATURES_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref_layer), hvp_of(eqt_layer)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)


class TestConvNetLayerNorm:
    """ConvNetLayer 对拍：`nonlinearity_type='norm'` 路径（_NormActivation，
    19 §6 不同设置验证）。"""

    CFG = dict(
        irreps_in={
            NODE_FEATURES_KEY: "16x0e",
            EDGE_ATTRS_KEY: "1x0e + 1x1o",
            EDGE_EMBEDDING_KEY: "8x0e",
            NODE_ATTRS_KEY: "16x0e",
        },
        feature_irreps_hidden="16x0o + 16x0e + 16x1o + 16x1e",
        nonlinearity_type="norm",
    )

    @staticmethod
    def _eqt():
        return EqtConvNetLayer(
            irreps_in=_channeled_inputs(TestConvNetLayerNorm.CFG["irreps_in"], 16),
            feature_irreps_hidden=ChanneledIrreps.from_actual(
                Irreps(TestConvNetLayerNorm.CFG["feature_irreps_hidden"]), 16
            ),
            convolution_kwargs={
                "radial_mlp_depth": 1,
                "radial_mlp_width": 16,
                "use_sc": False,
                "is_first_layer": True,
                "avg_num_neighbors": 10.0,
                "type_names": ["H", "C", "N", "O"],
            },
            resnet=False,
            nonlinearity_type=TestConvNetLayerNorm.CFG["nonlinearity_type"],
        )

    @staticmethod
    def _ref():
        import e3nn.o3 as e3o3

        return tn.RefConvNetLayer(
            irreps_in={
                k: e3o3.Irreps(str(v))
                for k, v in TestConvNetLayerNorm.CFG["irreps_in"].items()
            },
            feature_irreps_hidden=e3o3.Irreps(
                TestConvNetLayerNorm.CFG["feature_irreps_hidden"]
            ),
            convolution_kwargs={
                "radial_mlp_depth": 1,
                "radial_mlp_width": 16,
                "use_sc": False,
                "is_first_layer": True,
                "avg_num_neighbors": 10.0,
                "type_names": ["H", "C", "N", "O"],
            },
            resnet=False,
            nonlinearity_type=TestConvNetLayerNorm.CFG["nonlinearity_type"],
        )

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "nequip.nn.interaction_block" in sys.modules

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, dtype):
        """前向 + 反向 + 二阶 HVP 与参考 allclose（norm 非线性路径）。"""
        cfg = tn.default_cfg(num_features=16)
        src = load_qm9(num=1, dtype=dtype)[0]
        emb = _embedding_inputs(cfg, src, dtype)

        with tn.default_dtype(dtype):
            ref_layer = self._ref()
            eqt_layer = self._eqt()
        _ = _transfer(ref_layer, eqt_layer, conv_nested=False)

        base = {k: (v.detach() if k != NODE_FEATURES_KEY else v)
                for k, v in emb.items()}
        base = {
            k: (v.requires_grad_(True) if k == NODE_FEATURES_KEY else v)
            for k, v in base.items()
        }
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        from equitorch.irreps.layout import TransposeIrrepsLayout

        layout_out = TransposeIrrepsLayout(eqt_layer.feature_irreps_out)

        def run(m, d):
            out = m({k: v.clone() for k, v in d.items()})
            y = out[NODE_FEATURES_KEY]
            if m is eqt_layer:
                y = layout_out.ir_mul_to_mul_ir(y)
            return y

        out_ref = run(ref_layer, base)
        out_eqt = run(eqt_layer, base)
        assert out_ref.shape == out_eqt.shape
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"ConvNetLayer(norm) 前向不一致 (fp{dtype})"
        )

        def grad_of(m):
            out = run(m, base)
            return torch.autograd.grad(out.pow(2).sum(), base[NODE_FEATURES_KEY])[0]

        g_ref, g_eqt = grad_of(ref_layer), grad_of(eqt_layer)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol)

        v = torch.randn_like(base[NODE_FEATURES_KEY])

        def hvp_of(m):
            out = run(m, base)
            g = torch.autograd.grad(
                out.pow(2).sum(), base[NODE_FEATURES_KEY], create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), base[NODE_FEATURES_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref_layer), hvp_of(eqt_layer)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)


class TestConvNetLayerResnet:
    """ConvNetLayer 对拍：`resnet=True`（输出 irreps == 输入 → 残差激活；
    非首层 + 双 parity 输入，覆盖 gate 段序与 mid 合并的 rich 构型）。"""

    CFG = dict(
        irreps_in={
            NODE_FEATURES_KEY: "16x0o + 16x0e + 16x1o + 16x1e",
            EDGE_ATTRS_KEY: "1x0e + 1x1o",
            EDGE_EMBEDDING_KEY: "8x0e",
            NODE_ATTRS_KEY: "16x0e",
        },
        feature_irreps_hidden="16x0o + 16x0e + 16x1o + 16x1e",
        nonlinearity_type="gate",
    )

    @staticmethod
    def _eqt():
        return EqtConvNetLayer(
            irreps_in=_channeled_inputs(TestConvNetLayerResnet.CFG["irreps_in"], 16),
            feature_irreps_hidden=ChanneledIrreps.from_actual(
                Irreps(TestConvNetLayerResnet.CFG["feature_irreps_hidden"]), 16
            ),
            convolution_kwargs={
                "radial_mlp_depth": 1,
                "radial_mlp_width": 16,
                "use_sc": False,
                "is_first_layer": False,
                "avg_num_neighbors": 10.0,
                "type_names": ["H", "C", "N", "O"],
            },
            resnet=True,
            nonlinearity_type=TestConvNetLayerResnet.CFG["nonlinearity_type"],
        )

    @staticmethod
    def _ref():
        import e3nn.o3 as e3o3

        return tn.RefConvNetLayer(
            irreps_in={
                k: e3o3.Irreps(str(v))
                for k, v in TestConvNetLayerResnet.CFG["irreps_in"].items()
            },
            feature_irreps_hidden=e3o3.Irreps(
                TestConvNetLayerResnet.CFG["feature_irreps_hidden"]
            ),
            convolution_kwargs={
                "radial_mlp_depth": 1,
                "radial_mlp_width": 16,
                "use_sc": False,
                "is_first_layer": False,
                "avg_num_neighbors": 10.0,
                "type_names": ["H", "C", "N", "O"],
            },
            resnet=True,
            nonlinearity_type=TestConvNetLayerResnet.CFG["nonlinearity_type"],
        )

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "nequip.nn.interaction_block" in sys.modules

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_forward_backward_hvp(self, dtype):
        """前向 + 反向 + 二阶 HVP 与参考 allclose（resnet + 双 parity 非首层）。"""
        cfg = tn.default_cfg(num_features=16)
        src = load_qm9(num=1, dtype=dtype)[0]
        emb = _embedding_inputs(cfg, src, dtype)

        with tn.default_dtype(dtype):
            ref_layer = self._ref()
            eqt_layer = self._eqt()
        _ = _transfer(ref_layer, eqt_layer, conv_nested=False)

        N = emb[POSITIONS_KEY].shape[0]
        d_in = 128  # 16x0o + 16x0e + 16x1o + 16x1e
        x_flat = torch.randn(
            N, d_in, dtype=dtype, generator=torch.Generator().manual_seed(0)
        )
        base = {
            POSITIONS_KEY: emb[POSITIONS_KEY].detach(),
            NODE_FEATURES_KEY: x_flat.requires_grad_(True),
            NODE_ATTRS_KEY: emb[NODE_ATTRS_KEY].detach(),
            EDGE_ATTRS_KEY: emb[EDGE_ATTRS_KEY].detach(),
            EDGE_EMBEDDING_KEY: emb[EDGE_EMBEDDING_KEY].detach(),
            EDGE_INDEX_KEY: emb[EDGE_INDEX_KEY],
        }
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        from equitorch.irreps.layout import TransposeIrrepsLayout
        from equitorch.irreps.o3 import Irreps as _EquIrreps
        from equitorch.tests.utils import reorder_irreps_blocks

        # ConvNetLayer 无 feature_irreps_in：输入 irreps 取配置
        layout_in = TransposeIrrepsLayout(
            _EquIrreps(TestConvNetLayerResnet.CFG["irreps_in"][NODE_FEATURES_KEY])
        )
        layout_out = TransposeIrrepsLayout(eqt_layer.feature_irreps_out)
        # 2026-08-14（equitorch e<o vs 参考 o<e）：resnet 双 parity 输入/输出
        # 块序不同——比较边界按各侧块序重排（同 TestInteractionBlock）。
        eqt_blocks_in = _EquIrreps(
            TestConvNetLayerResnet.CFG["irreps_in"][NODE_FEATURES_KEY]
        )
        ref_blocks_in = ref_layer.irreps_in[NODE_FEATURES_KEY]
        eqt_blocks_out = eqt_layer.feature_irreps_out
        ref_blocks_out = ref_layer.irreps_out[NODE_FEATURES_KEY]

        def run(m, d):
            dd = {k: v.clone() for k, v in d.items()}
            if m is eqt_layer:
                x = reorder_irreps_blocks(
                    dd[NODE_FEATURES_KEY], ref_blocks_in, eqt_blocks_in)
                dd[NODE_FEATURES_KEY] = layout_in.mul_ir_to_ir_mul(x)
            out = m(dd)
            y = out[NODE_FEATURES_KEY]
            if m is eqt_layer:
                y = reorder_irreps_blocks(
                    layout_out.ir_mul_to_mul_ir(y),
                    eqt_blocks_out, ref_blocks_out)
            return y

        out_ref = run(ref_layer, base)
        out_eqt = run(eqt_layer, base)
        assert out_ref.shape == out_eqt.shape
        assert torch.allclose(out_ref, out_eqt, **fwd_tol), (
            f"ConvNetLayer(resnet) 前向不一致 (fp{dtype})"
        )

        def grad_of(m):
            out = run(m, base)
            return torch.autograd.grad(out.pow(2).sum(), base[NODE_FEATURES_KEY])[0]

        g_ref, g_eqt = grad_of(ref_layer), grad_of(eqt_layer)
        assert torch.allclose(g_ref, g_eqt, **fwd_tol)

        v = torch.randn_like(base[NODE_FEATURES_KEY])

        def hvp_of(m):
            out = run(m, base)
            g = torch.autograd.grad(
                out.pow(2).sum(), base[NODE_FEATURES_KEY], create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), base[NODE_FEATURES_KEY])[0]

        hv_ref, hv_eqt = hvp_of(ref_layer), hvp_of(eqt_layer)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)


class _ScalarEnergy(nn.Module):
    """pos → total_energy 的简单标量能量（非线性，力/位力/HVP 非平凡）。

    同一实例同时喂给参考与 equitorch 的 ForceStressOutput（被测对象是包装层）。
    参考类要求 `func.irreps_in/irreps_out`（GraphModuleMixin 契约）。
    支持非批量（无 batch 键）与批量（有 batch 键）两种输入路径。
    """

    def __init__(self):
        super().__init__()
        import e3nn.o3 as e3o3

        self.irreps_in = {POSITIONS_KEY: e3o3.Irreps("1o")}
        self.irreps_out = {TOTAL_ENERGY_KEY: e3o3.Irreps("0e")}

    def forward(self, data: dict) -> dict:
        """写 `total_energy`（逐帧）：$E = \\sum_i pos_i \\cdot \\sin(1.3 pos_i)$。"""
        pos = data[POSITIONS_KEY]
        e = (pos * torch.sin(pos * 1.3)).sum(dim=-1, keepdim=True)  # (N, 1)
        if BATCH_KEY in data:
            batch = data[BATCH_KEY]
            num_frames = int(batch.max().item()) + 1
            out = torch.zeros(num_frames, 1, dtype=pos.dtype, device=pos.device)
            out.scatter_add_(0, batch.unsqueeze(-1), e)
        else:
            out = e.sum(dim=0, keepdim=True)
        data[TOTAL_ENERGY_KEY] = out
        return data


class TestForceStressOutput:
    """ForceStressOutput 层对拍：autograd 力/位力/应力（04 §2 前向/反向/二阶）。"""

    @pytest.mark.model
    def test_self_check_uses_original_class(self):
        """04 §8 自检。"""
        assert "nequip.nn.grad_output" in sys.modules

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_unbatched_no_cell(self, dtype):
        """非批量 + 无 cell 路径：total_energy / forces / virial 与参考一致。"""
        func = _ScalarEnergy()
        with tn.default_dtype(dtype):
            ref_wrap = tn.RefForceStressOutput(func, do_derivatives=True)
            eqt_wrap = EqtForceStressOutput(func, do_derivatives=True)

        mol = load_qm9(num=1, dtype=dtype)[0]
        pos = mol[POSITIONS_KEY].detach().requires_grad_(True)
        base = {POSITIONS_KEY: pos}
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        def run(m):
            d = {k: v.clone() for k, v in base.items()}
            return m(d)

        ref_out = run(ref_wrap)
        eqt_out = run(eqt_wrap)
        for k in (TOTAL_ENERGY_KEY, "forces", "virial"):
            assert torch.allclose(ref_out[k], eqt_out[k], **fwd_tol), (
                f"ForceStressOutput {k} 不一致 (fp{dtype}, unbatched)"
            )

        # 反向 + 二阶 HVP（对 pos）
        v = torch.randn_like(pos)

        def hvp_of(m):
            out = run(m)
            g = torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), pos, create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), pos)[0]

        hv_ref, hv_eqt = hvp_of(ref_wrap), hvp_of(eqt_wrap)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)

    @pytest.mark.model
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    def test_batched_with_cell(self, dtype):
        """批量 + 含 cell 路径（B=2 晶体）：能量/力/位力/应力一致。"""
        func = _ScalarEnergy()
        with tn.default_dtype(dtype):
            ref_wrap = tn.RefForceStressOutput(func, do_derivatives=True)
            eqt_wrap = EqtForceStressOutput(func, do_derivatives=True)

        crys = load_mp(num=2, dtype=dtype)
        pos = torch.cat([s[POSITIONS_KEY] for s in crys]).detach().requires_grad_(True)
        batch = torch.cat(
            [
                torch.zeros(len(crys[0][POSITIONS_KEY]), dtype=torch.long),
                torch.ones(len(crys[1][POSITIONS_KEY]), dtype=torch.long),
            ]
        )
        cell = torch.stack([s[CELL_KEY] for s in crys])
        pbc = torch.stack([s[PBC_KEY] for s in crys])
        # 参考 batched 路径经 ``num_atoms`` 键确定帧数（AtomicDataDict.num_frames）
        num_atoms = torch.tensor(
            [len(s[POSITIONS_KEY]) for s in crys], dtype=torch.long
        )
        base = {
            POSITIONS_KEY: pos,
            BATCH_KEY: batch,
            CELL_KEY: cell,
            PBC_KEY: pbc,
            "num_atoms": num_atoms,
            "ptr": torch.cat((num_atoms.new_zeros(1), num_atoms.cumsum(0))),
        }
        fwd_tol, hvp_tol = tn.tolerances(dtype)

        def run(m):
            return m({k: v.clone() for k, v in base.items()})

        ref_out = run(ref_wrap)
        eqt_out = run(eqt_wrap)
        for k in (TOTAL_ENERGY_KEY, "forces", "virial", "stress"):
            assert torch.allclose(ref_out[k], eqt_out[k], **fwd_tol), (
                f"ForceStressOutput {k} 不一致 (fp{dtype}, batched)"
            )

        v = torch.randn_like(pos)

        def hvp_of(m):
            out = run(m)
            g = torch.autograd.grad(
                out[TOTAL_ENERGY_KEY].sum(), pos, create_graph=True
            )[0]
            return torch.autograd.grad((g * v).sum(), pos)[0]

        hv_ref, hv_eqt = hvp_of(ref_wrap), hvp_of(eqt_wrap)
        assert not torch.isnan(hv_eqt).any()
        assert torch.allclose(hv_ref, hv_eqt, **hvp_tol)


class TestIrrepsScaleShift:
    """IrrepsScaleShift：先平移（减，仅 0e/0）后缩放（除，逐 mul），键名规则。"""

    # 2026-08-14：equitorch 同 l 时 e<o——排序后 = 3x0e + 2x0o + 1x1o
    # （块序：0e[0:3], 0o[3:5], 1o[5:8]）
    IR = "3x0e + 2x0o + 1x1o"

    @staticmethod
    def _make(per_type=False, scale_shared=False, **kw):
        from equitorch.nn.normalization import IrrepsScaleShift
        base = dict(
            shift_irreps={"feat": TestIrrepsScaleShift.IR},
            scale_irreps={"feat": TestIrrepsScaleShift.IR},
            scale_prefix="scaled_",
            per_type=per_type,
            scale_shared=scale_shared,
        )
        base.update(kw)
        return IrrepsScaleShift(**base)

    @pytest.mark.model
    def test_shift_shape_only_0e(self):
        """shift 形状 = 0e/0 总 mul（3x0e，不含 0o）；scale 形状 = 总 mul（6）。"""
        m = self._make(
            shifts={"feat": torch.tensor([1., 2., 3.])},
            scales={"feat": torch.tensor([2., 4., 8., 1., 2., 3.])},
        )
        assert m._shift_mul["feat"] == 3
        assert m._scale_mul["feat"] == 6

    @pytest.mark.model
    def test_shift_then_scale(self):
        """0e 先平移后缩放；0o/1o 只缩放（逐 mul）。"""
        m = self._make(
            shifts={"feat": torch.tensor([1., 2., 3.])},
            scales={"feat": torch.tensor([2., 4., 8., 1., 2., 3.])},
        )
        # 块序 e<o：0e[0:3]（先平移后缩放）、0o[3:5]（只缩放）、1o[5:8]
        x = torch.tensor([[10., 11., 12., 20., 21., 30., 31., 32.]])
        out = m({"feat": x})
        exp = torch.tensor([
            (10 - 1) / 2, (11 - 2) / 4, (12 - 3) / 8,  # 0e（先平移后缩放）
            20 / 1, 21 / 2,                       # 0o（只缩放）
            30 / 3, 31 / 3, 32 / 3,               # 1o（只缩放）
        ])
        assert torch.allclose(out["scaled_feat"], exp.double())

    @pytest.mark.model
    def test_scale_shared(self):
        """scale_shared=True：跨 irreps 共享单个 scale。"""
        m = self._make(
            scale_shared=True,
            scales={"feat": torch.tensor([2.0])},
        )
        x = torch.tensor([[20., 21., 10., 11., 12., 30., 31., 32.]])
        out = m({"feat": x})
        assert torch.allclose(out["scaled_feat"], (x / 2.0).double())

    @pytest.mark.model
    def test_no_0e_shift_raises(self):
        """shift_irreps 无 0e/0 块 → 显式报错。"""
        import pytest
        with pytest.raises(ValueError, match="无 0e/0"):
            self._make(
                shift_irreps={"feat": "2x0o + 1x1o"},
                scale_irreps={"feat": "2x0o + 1x1o"},
            )
