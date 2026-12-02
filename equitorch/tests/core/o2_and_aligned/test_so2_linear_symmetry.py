"""C03 SO2Linear 非平凡 case 四验证。

非平凡（goal 精神）：N=1024、mul_m0=3、muls_m=(4,2,1)（模拟
SO3→SO2 转换贡献 mul_m = Σ_{l≥|m|}μ_l）、C_in=C_out=128。

- 数值（#122）：手动逐块对拍 + 交叉二阶有限差分 + 方差保持（含 m≥1 1/√2）
- 语意（#123）：m 块间零耦合、bias 仅 m0、每副本独立、weight_numel、1/√2 语义、
  外部权重、m=0 跨 mul 混合自由
- 等变（#124）：SO(2) 旋转两路径（块内 2×2 旋转、m0 不变）
- 对拍（#125）：EquiformerV2 SO2_Linear + DPA-4 SO2Linear 原始类
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
import math
from equitorch.tests.utils.phase3.so2_linear import D
from equitorch.tests.utils.phase3.so2_linear import MULS_M
from equitorch.tests.utils.phase3.so2_linear import MUL_M0
from equitorch.tests.utils.phase3.so2_linear import _build

class TestSO2NontrivialEquivariance:
    """#124 等变：SO(2) 旋转两路径。

    z(φ) 作用：m=0 块不变；m≥1 块 (c, s) 对乘 2×2 旋转
    [[cos mφ, −sin mφ], [sin mφ, cos mφ]]（逐 mul、逐通道）。
    """

    @staticmethod
    def _rotate(x, muls_m, phi):
        """逐 m 块作用 z(φ)（块内 (2, mul, C) 展平：前 mul 行 c、后 mul 行 s）。"""
        out = []
        off = MUL_M0
        # m0 不变
        out.append(x[:, :MUL_M0, :])
        for m, mul in enumerate(muls_m, start=1):
            blk = x[:, off:off + 2 * mul, :]
            x_c, x_s = blk[:, :mul, :], blk[:, mul:, :]
            c, s = math.cos(m * phi), math.sin(m * phi)
            y_c = c * x_c - s * x_s
            y_s = s * x_c + c * x_s
            out.append(torch.cat([y_c, y_s], dim=1))
            off += 2 * mul
        return torch.cat(out, dim=1)

    @pytest.mark.equivariance
    def test_equivariance(self):
        lin = _build(C_in=16, C_out=16, seed=3)
        x = torch.randn(8, D, 16)
        for phi in [0.3, 1.1, 2.7, 5.6]:
            path1 = self._rotate(lin(x), MULS_M, phi)
            path2 = lin(self._rotate(x, MULS_M, phi))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

