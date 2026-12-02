"""MACE 基础块/层对拍（equitorch/tests/test_mace_layers.py）。

覆盖（19 §7.0 自底向上 + 04 §2）：
- L1 嵌入/径向/读出（LinearNodeEmbeddingBlock / RadialEmbeddingBlock /
  LinearReadoutBlock / NonLinearReadoutBlock / AtomicEnergiesBlock）
- L2 conv_tp（逐指令子 TP + 合并 + scatter）
- L4 InteractionBlock（linear_up / conv_tp / linear / skip_tp）
- L5 GatedEquivariantBlock（两种配置）
- 自检（04 §8）
"""

from __future__ import annotations

import sys

import pytest
import torch

from equitorch.irreps.layout import TransposeIrrepsLayout
from equitorch.irreps import ChanneledIrreps, IrrepsReshape
from equitorch.irreps.o3 import Irreps
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import reorder_irreps_blocks
from equitorch.nn.models.mace.blocks import (
    AtomicEnergiesBlock as EqtAtomicEnergies,
    GatedEquivariantBlock as EqtGate,
)

from equitorch.tests.utils.mace import (
    RefAtomicEnergiesBlock,
    RefGatedEquivariantBlock,
    build_eqt_model,
    build_reference_model,
    convert_and_load,
    default_cfg,
    default_dtype,
    fixture_data,
    reference_input,
)


@pytest.mark.model
def test_self_check_uses_original_class():
    """04 §8 自检。"""
    assert "mace.modules.blocks" in sys.modules
    assert "mace.modules.gate" in sys.modules


def _tol(dtype):
    return dict(rtol=1e-8, atol=1e-10) if dtype == torch.float64 else \
        dict(rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------------------
# L1 嵌入 / 径向 / 读出
# ---------------------------------------------------------------------------

@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_node_embedding(dtype):
    """LinearNodeEmbeddingBlock：权重迁移后 one-hot → 标量一致。"""
    torch.set_default_dtype(dtype)
    cfg = default_cfg(num_elements=4, num_layers=2, l_max=2, num_features=32,
                      correlation=3, avg_num_neighbors=5.0)
    with default_dtype(dtype):
        ref = build_reference_model(cfg)
        eqt = build_eqt_model(cfg)
    convert_and_load(ref, eqt)
    with torch.no_grad():
        x = torch.eye(4, dtype=dtype)
        y_ref = ref.node_embedding(x)
        y_eqt = eqt.force_out.func.node_embedding(x)
    assert torch.allclose(y_ref, y_eqt, **_tol(dtype)), (
        (y_ref - y_eqt).abs().max().item()
    )


@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_radial_embedding(dtype):
    """RadialEmbeddingBlock：Bessel × 多项式截断一致（含 apply_cutoff 语义）。"""
    torch.set_default_dtype(dtype)
    cfg = default_cfg(num_elements=4, num_layers=2, l_max=2, num_features=32,
                      correlation=3, avg_num_neighbors=5.0)
    with default_dtype(dtype):
        ref = build_reference_model(cfg)
        eqt = build_eqt_model(cfg)
    convert_and_load(ref, eqt)
    torch.manual_seed(0)
    with torch.no_grad():
        lengths = torch.rand(11, 1, dtype=dtype) * cfg["r_max"]
        na = torch.eye(4, dtype=dtype)[:11]
        ei = torch.randint(0, 11, (2, 13))
        ref_feats, ref_cut = ref.radial_embedding(
            lengths, na, ei, ref.atomic_numbers
        )
        eqt_feats, eqt_cut = eqt.force_out.func.radial_embedding(
            lengths, na, ei, eqt.force_out.func.atomic_numbers
        )
    assert ref_cut is None and eqt_cut is None, "apply_cutoff=True 应返回 None"
    assert torch.allclose(ref_feats, eqt_feats, **_tol(dtype)), (
        (ref_feats - eqt_feats).abs().max().item()
    )


@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.float64])
def test_readout_blocks(dtype):
    """LinearReadoutBlock / NonLinearReadoutBlock 权重迁移后一致。"""
    torch.set_default_dtype(dtype)
    cfg = default_cfg(num_elements=4, num_layers=2, l_max=2, num_features=32,
                      correlation=3, avg_num_neighbors=5.0)
    with default_dtype(dtype):
        ref = build_reference_model(cfg)
        eqt = build_eqt_model(cfg)
    convert_and_load(ref, eqt)
    with torch.no_grad():
        x = torch.randn(9, 288, dtype=dtype)
        # LinearReadoutBlock（readouts.0）
        y_ref = ref.readouts[0](x, None)
        y_eqt = eqt.force_out.func.readouts[0](x, None)
        assert torch.allclose(y_ref, y_eqt, **_tol(dtype))
        # NonLinearReadoutBlock（readouts.1：scalar-only）
        x1 = torch.randn(9, 32, dtype=dtype)
        y_ref = ref.readouts[1](x1, None)
        y_eqt = eqt.force_out.func.readouts[1](x1, None)
        assert torch.allclose(y_ref, y_eqt, **_tol(dtype))
    # AtomicEnergiesBlock（参考按 atleast_2d(...).T 取列 → 需 flat [E]）
    torch.manual_seed(7)
    ae = torch.randn(4, dtype=dtype)
    ra = RefAtomicEnergiesBlock(ae)
    ea = EqtAtomicEnergies(ae)
    y_ref = ra(torch.eye(4, dtype=dtype))
    y_eqt = ea(torch.eye(4, dtype=dtype))
    assert torch.allclose(y_ref, y_eqt, **_tol(dtype))


# ---------------------------------------------------------------------------
# L5 GatedEquivariantBlock
# ---------------------------------------------------------------------------

@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("cfg", [
    dict(irreps_scalars="16x0e + 8x0o", act_scalars=["silu", "tanh"],
         irreps_gates="16x0e", act_gates=["sigmoid"], irreps_gated="16x1o"),
    dict(irreps_scalars="32x0e", act_scalars=["silu"],
         irreps_gates="24x0e + 8x0e", act_gates=["sigmoid"],
         irreps_gated="24x1o + 8x2e"),
])
def test_gated_equivariant_block(dtype, cfg):
    """GatedEquivariantBlock：与参考 gate.py 逐位一致（两种配置）。"""
    import torch.nn.functional as F

    from equitorch.irreps.o3 import _parse_irrep_str

    def _blocks(s):
        blocks = []
        for part in str(s).split("+"):
            part = part.strip()
            if not part:
                continue
            m, ir_s = part.split("x", 1)
            blocks.append((int(m), _parse_irrep_str(ir_s)))
        return blocks

    def _tagged(cfg, segs, e_first):
        """段序 segs（[(key, tag)]）拼接后按 (l, ±p) 稳定排序的子块列表。

        参考侧：段序 scalars+gates+gated、排序 o<e；equitorch 侧：段序
        gates+scalars+gated（2026-08-14 约定）、排序 e<o。tag 区分同
        (l, p) 的 scalars/gates 来源（0e 合并段内顺序两侧相反，重排
        需子块级互换）。
        """
        raw = []
        for key, tag in segs:
            for mul, ir in _blocks(cfg[key]):
                pk = -ir.p if (e_first and ir.p is not None) else (
                    ir.p if ir.p is not None else 2)
                raw.append((mul, (ir.l, ir.p), tag, pk))
        order = sorted(range(len(raw)), key=lambda i: (raw[i][1][0], raw[i][3]))
        return [(raw[i][0], raw[i][1], raw[i][2]) for i in order]

    acts = {
        "silu": F.silu, "tanh": F.tanh, "sigmoid": F.sigmoid,
    }
    cfg_ref = {
        "irreps_scalars": cfg["irreps_scalars"],
        "act_scalars": [acts[a] for a in cfg["act_scalars"]],
        "irreps_gates": cfg["irreps_gates"],
        "act_gates": [acts[a] for a in cfg["act_gates"]],
        "irreps_gated": cfg["irreps_gated"],
    }
    torch.set_default_dtype(dtype)
    torch.manual_seed(0)
    ref = RefGatedEquivariantBlock(**cfg_ref, layout="mul_ir")
    eqt = EqtGate(**cfg_ref)
    x = torch.randn(5, ref.irreps_in.dim, dtype=dtype)
    lay = TransposeIrrepsLayout(eqt.irreps_in)
    # 2026-08-14（equitorch 同 l 时 e<o，段序 gates 在前）：参考内部 sort 恒
    # o<e 且段序 scalars+gates+gated；equitorch 构造 e<o 且段序 gates 在前——
    # 输入边界按子块级重排（(l,p) 块 + 0e 段内 scalars/gates 来源互换，
    # 20 号 D2）；顺序：先重排（参考序 → equitorch 序）再布局转换。
    ref_sub = _tagged(cfg, [("irreps_scalars", "scalars"),
                            ("irreps_gates", "gates"),
                            ("irreps_gated", "gated")], e_first=False)
    eqt_sub = _tagged(cfg, [("irreps_gates", "gates"),
                            ("irreps_scalars", "scalars"),
                            ("irreps_gated", "gated")], e_first=True)
    x_eqt = lay.mul_ir_to_ir_mul(
        reorder_irreps_blocks(x, ref_sub, eqt_sub))
    y_ref = ref(x)
    y_eqt = eqt(x_eqt)
    # 输出边界：equitorch 输出（scalars e<o 序 + gated）→ 参考实际输出序
    # （参考 scalars 段按 o<e 切片序 + gated——与 irreps_out 声明序无关，
    # 2026-08-14 实测）；重排在布局转换之后。
    lay_out = TransposeIrrepsLayout(eqt.irreps_out)
    y_eqt_irmul = lay_out.ir_mul_to_mul_ir(y_eqt)
    eqt_out_sub = _tagged(cfg, [("irreps_scalars", "scalars"),
                                ("irreps_gated", "gated")], e_first=True)
    ref_out_sub = _tagged(cfg, [("irreps_scalars", "scalars"),
                                ("irreps_gated", "gated")], e_first=False)
    y_eqt_ref = reorder_irreps_blocks(y_eqt_irmul, eqt_out_sub, ref_out_sub)
    assert torch.allclose(y_ref, y_eqt_ref, **_tol(dtype)), (
        (y_ref - y_eqt_ref).abs().max().item()
    )


# ---------------------------------------------------------------------------
# L2/L4 conv_tp + InteractionBlock（整网内层对比）
# ---------------------------------------------------------------------------

@pytest.mark.model
@pytest.mark.parametrize("dtype", [torch.float64])
def test_interaction_block_layer(dtype):
    """InteractionBlock（conv_tp + linear_up + linear + skip_tp）逐层一致。

    经整网权重迁移后，抽取首层交互块输出与参考对比（布局经
    TransposeIrrepsLayout 转换）。
    """
    torch.set_default_dtype(dtype)
    cfg = default_cfg(num_elements=4, num_layers=2, l_max=2, num_features=32,
                      correlation=3, avg_num_neighbors=5.0)
    with default_dtype(dtype):
        ref = build_reference_model(cfg)
        eqt = build_eqt_model(cfg)
    convert_and_load(ref, eqt)
    src = fixture_data(load_qm9_1(), cfg, dtype)
    ref_in = reference_input(src)
    with torch.no_grad():
        node_attrs = src["node_attrs"]
        nf = ref.node_embedding(ref_in["node_attrs"])
        vec = (ref_in["positions"][ref_in["edge_index"][1]]
               - ref_in["positions"][ref_in["edge_index"][0]]
               + ref_in["shifts"])
        lens = torch.linalg.norm(vec, dim=-1, keepdim=True)
        ea = ref.spherical_harmonics(vec)
        ef, cut = ref.radial_embedding(
            lens, node_attrs, ref_in["edge_index"], ref.atomic_numbers
        )
        nf1, sc1 = ref.interactions[0](
            node_attrs=node_attrs, node_feats=nf, edge_attrs=ea,
            edge_feats=ef, edge_index=ref_in["edge_index"], cutoff=cut
        )
        eq_nf = eqt.force_out.func.node_embedding(node_attrs)
        eq_ea = eqt.force_out.func.spherical_harmonics(vec)
        eq_ef, _ = eqt.force_out.func.radial_embedding(
            lens, node_attrs, src["edge_index"], eqt.force_out.func.atomic_numbers
        )
        d0 = dict(node_attrs=node_attrs, node_features=eq_nf,
                  edge_attrs=eq_ea, edge_embedding=eq_ef,
                  edge_index=src["edge_index"], edge_cutoff=None)
        d0 = eqt.force_out.func.interactions[0](d0)
        eq_sc1 = d0.pop("node_features_sc")
        hid_ir = Irreps([(32, i) for _, i in Irreps("1x0e+1x1o+1x2e")])
        lay = TransposeIrrepsLayout(hid_ir)
        channels = IrrepsReshape(ChanneledIrreps("1x0e+1x1o+1x2e", 32))
        # 参考 (B, C, Σd) → mul_ir flat
        blocks = [(0, 1), (1, 4), (4, 9)]
        ref_flat = torch.cat(
            [nf1[:, :, s:e].reshape(nf1.shape[0], -1) for s, e in blocks], dim=1
        )
        _compare(
            channels.to_channels(lay.mul_ir_to_ir_mul(ref_flat)),
            channels.to_channels(d0["node_features"]),
            "interaction0 message", representation_axes=(-2,),
        )
        _compare(
            channels.to_channels(lay.mul_ir_to_ir_mul(sc1)),
            channels.to_channels(eq_sc1),
            "interaction0 sc", representation_axes=(-2,),
        )
        # EPB0（SC + linear + 残差）
        nf2 = ref.products[0](node_feats=nf1, sc=sc1, node_attrs=node_attrs)
        eq_nf2 = eqt.force_out.func.products[0](d0["node_features"], eq_sc1, node_attrs)
        _compare(
            channels.to_channels(lay.mul_ir_to_ir_mul(nf2)),
            channels.to_channels(eq_nf2),
            "EPB0 out", representation_axes=(-2,),
        )


def load_qm9_1():
    from equitorch.data.fixtures import load_qm9

    return load_qm9(1)[0]
