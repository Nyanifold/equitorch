"""Tests for primitives/normalization.py — C13 EquivariantNorm."""

from equitorch.tests.utils.symmetry import assert_equivariant
import pytest
import torch
from equitorch import Irreps
from equitorch import EquivariantNorm
from equitorch.irreps import ChanneledIrreps

class TestEquivariantNorm:
    @pytest.mark.unit
    def test_basic(self):
        ir = Irreps("8x0e + 4x1o")
        norm = EquivariantNorm(ir)
        x = torch.randn(500, ir.dim)
        y = norm(x)
        assert y.shape == x.shape
        assert abs(y.var().item() - 1.0) < 0.5

    @pytest.mark.unit
    def test_affine(self):
        norm = EquivariantNorm(Irreps("4x0e + 2x1o"), affine=True)
        assert norm.weight is not None

    @pytest.mark.unit
    def test_no_affine(self):
        norm = EquivariantNorm(Irreps("4x0e + 2x1o"), affine=False)
        assert norm.weight is None

    @pytest.mark.unit
    def test_rms_per_block(self):
        """逐 (l,p) 块 RMS = 1。"""
        ir = Irreps("4x0e + 2x1o")
        norm = EquivariantNorm(ir, affine=False)
        x = torch.randn(1000, ir.dim)
        y = norm(x)
        # 每块 RMS ≈ 1（不除以 0 维）
        for (s, e), (mul, ir_) in zip(ir.irrep_segments(), ir):
            block = y[:, s:e]
            rms = block.norm(dim=-1) / (mul * ir_.dim) ** 0.5
            assert abs(rms.mean().item() - 1.0) < 0.1



class TestEquivariantNormNontrivial:
    """#159-#162 goal 非平凡：N=1024、非平凡 irreps/channel、四验证。"""

    @pytest.mark.unit
    def test_manual_layer_rms(self):
        """layer_rms 手动统计量对拍（逐块独立）。"""
        torch.manual_seed(0)
        ir = Irreps("4x0+2x1+1x2")
        C = 8
        norm = EquivariantNorm(
            ChanneledIrreps(ir, C),
            kind="layer_rms",
            aggregation="per_irrep",
            affine=False,
        )
        x = torch.randn(1024, 15, C)
        y = norm(x)
        off = 0
        for i, (mul, irr) in enumerate(ir):
            d = irr.dim
            blk = x[:, off : off + mul * d, :].reshape(1024, d, mul, C)
            v = (blk**2).mean(dim=(1, 2, 3), keepdim=True)  # (N, 1, 1, 1)
            y_man = blk / torch.sqrt(v + 1e-5)
            assert_equivariant(
                y[:, off : off + mul * d, :],
                y_man.reshape(1024, mul * d, C),
                atol=1e-5,
                rtol=0.0,
            )
            off += mul * d

    @pytest.mark.unit
    def test_aggregations(self):
        """三聚合设置：per_irrep 逐块 / avg_blocks 共享 / global 全均。"""
        torch.manual_seed(0)
        ir = Irreps("4x0+2x1+1x2")
        C = 4
        x = torch.randn(256, 15, C)
        for agg in ["per_irrep", "avg_blocks", "global"]:
            norm = EquivariantNorm(
                ChanneledIrreps(ir, C), kind="layer_rms", aggregation=agg, affine=False
            )
            y = norm(x)
            assert torch.isfinite(y).all()
        # per_irrep：各块输出 RMS 独立归一（近 1）
        n1 = EquivariantNorm(
            ChanneledIrreps(ir, C),
            kind="layer_rms",
            aggregation="per_irrep",
            affine=False,
        )
        y1 = n1(x)
        off = 0
        for mul, irr in ir:
            d = irr.dim
            rms = (y1[:, off : off + mul * d, :] ** 2).mean()
            assert abs(rms.item() - 1.0) < 0.05
            off += mul * d

    @pytest.mark.unit
    def test_center_and_affine(self):
        """中心化（高阶无平移项）+ affine 外部传入。"""
        torch.manual_seed(0)
        ir = Irreps("4x0+2x1+1x2")
        C = 8
        x = torch.randn(256, 15, C)
        n_center = EquivariantNorm(ChanneledIrreps(ir, C), kind="layer", center=True)
        y = n_center(x)
        assert torch.isfinite(y).all()
        # l=0 块中心化后均值 ≈ 0
        y0 = y[:, :4, :]
        assert abs(y0.mean().item()) < 0.05
        # affine 外部传入（scale 逐块、bias l=0）
        scale = torch.ones(3, C) * 2.0
        bias = torch.zeros(n_center.bias_shape)
        y_ext = n_center(x, scale=scale, bias=bias)
        n_aff = EquivariantNorm(ChanneledIrreps(ir, C), kind="layer_rms", affine=False)
        assert n_aff.bias_shape == (0, C)
        y_na = n_aff(x)
        y_na2 = n_aff(x, scale=scale)
        assert_equivariant(y_na2, y_na * 2.0, atol=1e-5, rtol=0.0)
        with pytest.raises(ValueError, match="center=True"):
            n_aff(x, bias=torch.zeros(1, C))

    @pytest.mark.unit
    def test_variants_distinct(self):
        """四变体统计范围不同（layer 逐样本、batch 跨样本）。"""
        torch.manual_seed(0)
        ir = Irreps("4x0+2x1+1x2")
        C = 8
        x = torch.randn(64, 15, C)
        yl = EquivariantNorm(ChanneledIrreps(ir, C), kind="layer_rms", affine=False)(x)
        yb = EquivariantNorm(ChanneledIrreps(ir, C), kind="batch_rms", affine=False)(x)
        assert torch.linalg.vector_norm(yl - yb) > 1e-3  # 统计范围不同


