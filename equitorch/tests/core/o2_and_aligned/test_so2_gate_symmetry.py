"""C10 SO(2) Gate 两模式(2026-08-07 确认)非平凡 case 测试。

- mode='real'(模式 2):逐 (mul) 一个标量、广播 dim(m) 分量 — N_g = Σμ_m
- mode='complex'(模式 1):逐复分量 — N_g = Σ μ_m·dim(m);m=0 块 μ₀ 偶数
  以便配对;φ_C 逐实分量(φ(Re)+iφ(Im));复乘
  (a+ib)(x_c+ix_s) = (a·x_c − b·x_s, a·x_s + b·x_c)
- 数值:手动逐块对拍 + 交叉二阶有限差分
- 语意:两模式标量数、构造/forward 校验、channeled 布局(通道最末)
- 等变:SO(2) 旋转两路径(块内 2×2 旋转、m=0 不变)
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
from equitorch.tests.utils.phase3.so2_gate import D
from equitorch.tests.utils.phase3.so2_gate import D_C
from equitorch.tests.utils.phase3.so2_gate import MULS_C
from equitorch.tests.utils.phase3.so2_gate import _build
from equitorch.tests.utils.phase3.so2_gate import _rotate

class TestRealMode:
    """mode='real':逐 mul 一个标量广播 dim(m) 分量。"""







    @pytest.mark.equivariance
    def test_equivariance(self):
        gate = _build(mode='real', act=torch.sigmoid, seed=3)
        x = torch.randn(8, D)
        g = torch.randn(8, 9)
        for phi in [0.3, 1.1, 2.7, 5.6]:
            path1 = _rotate(gate(x, g), phi)
            path2 = gate(_rotate(x, phi), g)
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)


class TestComplexMode:
    """mode='complex':逐复分量乘,N_g = Σ μ_m·dim(m) = D。"""






    @pytest.mark.equivariance
    def test_equivariance(self):
        """复乘与相移可交换:φ_C(g)·x 旋转后 = 旋转后 φ_C(g)·x。"""
        gate = _build(mode='complex', irreps='4x0 + 4x1 + 2x2',
                      act=torch.sigmoid, seed=3)
        x = torch.randn(8, D_C)
        g = torch.randn(8, D_C)
        for phi in [0.3, 1.1, 2.7, 5.6]:
            path1 = _rotate(gate(x, g), phi, muls=MULS_C)
            path2 = gate(_rotate(x, phi, muls=MULS_C), g)
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

