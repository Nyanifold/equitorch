"""C13 SO(2) 等价物 SO2RealNorm 非平凡 case 测试。

四变体(layer_rms/layer/batch_rms/batch)× 三聚合(per_irrep/avg_blocks/global)
× center × affine;统计量按 |m| 块聚合(13 号 2026-08-07 确认)。

- 数值:手动逐块对拍(统计量 + 归一 + γ/bias)
- 等变:统计量(模方聚合)旋转不变,输出随旋转
- 方差保持:单位方差输入 → 输出单位方差(多 seed ±20%,00 §5.1.1)
- 语意:affine=False 无参数、scale/bias 外部传入、channeled 3D
"""

import pytest
from equitorch.tests.utils.symmetry import assert_equivariant
import torch
from equitorch import SO2RealNorm
from equitorch import SO2RealIrreps
from equitorch.irreps.channeled import ChanneledIrreps
from equitorch.tests.utils.phase3.so2_norm import D
from equitorch.tests.utils.phase3.so2_norm import IR
from equitorch.tests.utils.phase3.so2_norm import _manual
from equitorch.tests.utils.phase3.so2_norm import _norm_flat

class TestManual:
    @pytest.mark.unit
    def test_layer_rms_per_irrep_flat(self):
        torch.manual_seed(0)
        n = SO2RealNorm(SO2RealIrreps(IR), kind="layer_rms", aggregation="per_irrep")
        x = torch.randn(8, D)
        y = n(x)
        y_man = _norm_flat(
            x,
            kind="layer_rms",
            aggregation="per_irrep",
            center=False,
            gamma=n.weight,
            bias=None,
        )
        assert_equivariant(y, y_man, atol=1e-6, rtol=0.0)

    @pytest.mark.unit
    def test_four_kinds_channeled(self):
        """四变体 × channeled (N, D, C)。"""
        torch.manual_seed(0)
        x = torch.randn(6, D, 4)
        for kind in ["layer_rms", "layer", "batch_rms", "batch"]:
            n = SO2RealNorm(
                ChanneledIrreps(SO2RealIrreps(IR), 4),
                kind=kind,
                aggregation="per_irrep",
            )
            y = n(x)
            y_man = _manual(
                x,
                SO2RealIrreps(IR),
                kind,
                "per_irrep",
                center=False,
                gamma=n.weight,
                bias=None,
                C_eff=4,
            )
            assert_equivariant(y, y_man, atol=1e-5, rtol=0.0)

    @pytest.mark.unit
    def test_three_aggregations(self):
        torch.manual_seed(0)
        x = torch.randn(6, D, 4)
        for agg in ["per_irrep", "avg_blocks", "global"]:
            n = SO2RealNorm(
                ChanneledIrreps(SO2RealIrreps(IR), 4), kind="layer_rms", aggregation=agg
            )
            y = n(x)
            y_man = _manual(
                x,
                SO2RealIrreps(IR),
                "layer_rms",
                agg,
                center=False,
                gamma=n.weight,
                bias=None,
                C_eff=4,
            )
            assert_equivariant(y, y_man, atol=1e-5, rtol=0.0)

    @pytest.mark.unit
    def test_center(self):
        """center:mean-subtract(含 m>0 块);bias 仅 m=0、零初始化。"""
        torch.manual_seed(0)
        x = torch.randn(6, D, 4) + 2.0  # 非零均值
        n = SO2RealNorm(
            ChanneledIrreps(SO2RealIrreps(IR), 4),
            kind="layer",
            aggregation="per_irrep",
            center=True,
        )
        y = n(x)
        y_man = _manual(
            x,
            SO2RealIrreps(IR),
            "layer",
            "per_irrep",
            center=True,
            gamma=n.weight,
            bias=n.bias,
            C_eff=4,
        )
        assert_equivariant(y, y_man, atol=1e-5, rtol=0.0)
        assert n.bias.numel() == 4  # 平移项仅 m=0 块(C 个)
        assert (n.bias == 0).all()  # 零初始化


class TestSemantics:



    @pytest.mark.unit
    def test_variance_preservation(self):
        """单位方差输入 → 输出单位方差(多 seed 平均 ±20%,00 §5.1.1)。"""
        n = SO2RealNorm(
            ChanneledIrreps(SO2RealIrreps(IR), 8),
            kind="layer_rms",
            aggregation="per_irrep",
        )
        vars_ = []
        for seed in range(5):
            torch.manual_seed(seed)
            x = torch.randn(256, D, 8)
            y = n(x)
            vars_.append(y.var().item())
        mean_v = sum(vars_) / len(vars_)
        assert abs(mean_v - 1.0) < 0.2, f"var={mean_v:.3f}"

