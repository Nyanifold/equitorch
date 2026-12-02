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
from equitorch.tests.utils.phase3.so2_norm import _rotate

class TestEquivariance:
    @pytest.mark.equivariance
    def test_rotation_invariant(self):
        """SO(2) 旋转两路径:统计量(模方聚合)旋转不变 → 输出随旋转。"""
        torch.manual_seed(3)
        n = SO2RealNorm(ChanneledIrreps(SO2RealIrreps(IR), 4), kind="layer_rms")
        x = torch.randn(8, D, 4)
        for phi in [0.3, 1.1, 2.7, 5.6]:
            path1 = _rotate(n(x), phi)
            path2 = n(_rotate(x, phi))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

