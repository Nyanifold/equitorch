"""Tests for SphericalHarmonics（l_max 构造，2026-08-10 用户确认接口）。"""

import torch
import pytest
from equitorch import SphericalHarmonics

class TestSphericalHarmonicsNumerical:
    """#143 数值验证（N=1024 非平凡、归一化三选一）。"""



    @pytest.mark.parity
    def test_vs_e3nn(self):
        """对拍 e3nn（yzx 传参）：逐 l 块直接相等。"""
        from e3nn.o3 import spherical_harmonics as e3nn_sh
        torch.manual_seed(0)
        r = torch.randn(200, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        r_yzx = r[:, [1, 2, 0]]  # e3nn convention: feed (y,z,x)
        sh = SphericalHarmonics(l_max=4, normalization='component')
        y_ours = sh(r)
        for l in range(5):
            y_e3nn = e3nn_sh(l, r_yzx, normalize=True,
                             normalization='component')
            d = (y_ours[..., l * l: l * l + 2 * l + 1] - y_e3nn).abs().max()
            assert d < 1e-4, f"l={l}: diff={d:.2e}"

