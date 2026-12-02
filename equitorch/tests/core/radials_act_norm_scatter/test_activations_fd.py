"""Tests for primitives/activations.py — C10 Gate, C12 ScalarActivation, SwiGLU."""

import torch
import pytest
from equitorch import Gate as EqtGate

class TestFiniteDifference:
    """Gate 有限差分数值对拍（一阶 + 二阶）。"""

    @pytest.mark.higher_ad
    def test_gate_gradient_check(self):
        """Gate 对 gated 线性 → 二阶对 gates（交叉 Hessian）。

        ∂²/∂gated² ≡ 0（gate 值不依赖 gated）；∂²/∂gated∂gates ≠ 0。
        """
        from equitorch.tests.utils import finite_difference_check
        gate = EqtGate(torch.sigmoid, '4x0e + 2x1o + 8x2e')
        gated = torch.randn(3, 50)
        gates = torch.randn(3, 14)
        finite_difference_check(gate, gated, gates, second_target='x2',
                                name="Gate", verbose=True)

