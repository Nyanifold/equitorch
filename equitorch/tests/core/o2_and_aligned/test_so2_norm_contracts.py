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

class TestSemantics:
    @pytest.mark.contract
    def test_affine_false_no_params(self):
        n = SO2RealNorm(SO2RealIrreps(IR), affine=False)
        assert len(list(n.parameters())) == 0
        x = torch.randn(4, D)
        y = n(x)
        y_man = _norm_flat(
            x,
            kind="layer_rms",
            aggregation="per_irrep",
            center=False,
            gamma=None,
            bias=None,
        )
        assert_equivariant(y, y_man, atol=1e-6, rtol=0.0)

    @pytest.mark.contract
    def test_external_scale_bias(self):
        """forward(x, scale=..., bias=...) 覆盖内部参数(C01 精神)。"""
        torch.manual_seed(0)
        n = SO2RealNorm(
            ChanneledIrreps(SO2RealIrreps(IR), 4), kind="layer", center=True
        )
        x = torch.randn(6, D, 4)
        scale = torch.randn(n.weight.shape)
        bias = torch.randn(n.bias_shape)
        y = n(x, scale=scale, bias=bias)
        y_man = _manual(
            x,
            SO2RealIrreps(IR),
            "layer",
            "per_irrep",
            center=True,
            gamma=scale,
            bias=bias,
            C_eff=4,
        )
        assert_equivariant(y, y_man, atol=1e-5, rtol=0.0)

    @pytest.mark.contract
    def test_explicit_channel_contract(self):
        import pytest

        n = SO2RealNorm(SO2RealIrreps("4x0+4x1+4x2"))
        assert n.num_channels == 1
        with pytest.raises(ValueError, match="trailing shape"):
            n(torch.randn(4, 20, 4))
        declared = SO2RealNorm(ChanneledIrreps(SO2RealIrreps("4x0+4x1+4x2"), 4))
        assert declared(torch.randn(4, 20, 4)).shape == (4, 20, 4)


