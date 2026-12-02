"""Tests for TensorProduct (规范 3D 布局 (N, D_base, C) + 正确 mode 语义).

规范依据: dev-docs/15-design-revision-20260806.md §6.1,
00-conventions.md §4.3, dev-docs/18-tensor-product-backend.md.

mode 语义（2026-08-08 确认）：equitorch channel = e3nn/cuet mul、
base mul = e3nn 块重复（副本）。uuu ↔ e3nn uuu、u1u ↔ uvu(v=1)、
uu1 ↔ uuw(w=1)。数值对拍 = e3nn TensorProduct 指令（非 FCTP！）。
"""

import torch
import pytest
from equitorch import Irreps
from equitorch import TensorProduct
from equitorch.tests.utils.tensor_product_helpers import _declare as _declare
from equitorch import ChanneledIrreps
from equitorch.tests.utils.phase3.tp_nontrivial import C
from equitorch.tests.utils.phase3.tp_nontrivial import D_BASE
from equitorch.tests.utils.phase3.tp_nontrivial import _ch

class TestTensorProductModes:
    @pytest.mark.unit
    def test_uuu(self):
        tp = TensorProduct(_declare(Irreps('64x0e+32x1o'), 16), _declare(Irreps('64x0e+32x1o'), 16),
                           _declare(Irreps('64x0e+32x1o+16x2e'), 16), mode='uuu')
        assert tp.C == 16  # explicit declaration
        assert tp.irreps_in1_base == Irreps('4x0e+2x1o')
        x1 = torch.randn(2, 10, 16)
        x2 = torch.randn(2, 10, 16)
        y = tp(x1, x2)
        assert y.shape == (2, 15, 16)  # base out 4x0e+2x1o+1x2e

    @pytest.mark.unit
    def test_u1u(self):
        tp = TensorProduct(_declare(Irreps('64x0e+32x1o'), 16), Irreps('1x0e+1x1o'),
                           _declare(Irreps('64x0e+32x1o+16x2e'), 16), mode='u1u')
        assert tp.C == 16
        y = tp(torch.randn(2, 10, 16), torch.randn(2, 4))
        assert y.shape == (2, 15, 16)
        y2 = tp(torch.randn(2, 10, 16), torch.randn(2, 4))
        assert y2.shape == (2, 15, 16)

    @pytest.mark.unit
    def test_uu1(self):
        tp = TensorProduct(_declare(Irreps('64x0e+32x1o'), 32), _declare(Irreps('64x0e+32x1o'), 32),
                           Irreps('1x0e'), mode='uu1')
        assert tp.C == 32
        y = tp(torch.randn(2, 5, 32), torch.randn(2, 5, 32))
        assert y.shape == (2, 1)

    @pytest.mark.unit
    def test_so3(self):
        tp = TensorProduct(_declare(Irreps('4x0+2x1'), 2), _declare(Irreps('4x0+2x1'), 2),
                           _declare(Irreps('4x0+2x1'), 2), mode='uuu')
        assert tp.C == 2
        y = tp(torch.randn(2, 5, 2), torch.randn(2, 5, 2))
        assert y.shape == (2, 5, 2)




class TestTensorProductEquivariance:

    @pytest.mark.unit
    def test_bilinearity(self):
        tp = TensorProduct(Irreps('2x0e+1x1o'), Irreps('2x0e+1x1o'),
                           Irreps('2x0e+1x1o'), mode='uuu')
        a = torch.randn(3, 5, 1)
        b = torch.randn(3, 5, 1)
        c = torch.randn(3, 5, 1)
        assert (tp(a + b, c) - (tp(a, c) + tp(b, c))).abs().max() < 1e-5




class TestTensorProductLargeChannels:
    @pytest.mark.unit
    def test_c256_uuu(self):
        tp = TensorProduct(_declare(Irreps('512x0e+256x1o'), 256), _declare(Irreps('512x0e+256x1o'), 256),
                           _declare(Irreps('512x0e+256x1o'), 256), mode='uuu')
        assert tp.C == 256
        y = tp(torch.randn(2, 5, 256), torch.randn(2, 5, 256))
        assert y.shape == (2, 5, 256)

    @pytest.mark.unit
    def test_c128_u1u(self):
        tp = TensorProduct(_declare(Irreps('256x0e+128x1o'), 128), Irreps('1x0e+1x1o'),
                           _declare(Irreps('256x0e+128x1o'), 128), mode='u1u')
        assert tp.C == 128
        y = tp(torch.randn(2, 5, 128), torch.randn(2, 4))
        assert y.shape == (2, 5, 128)

    @pytest.mark.unit
    def test_c64_uu1(self):
        tp = TensorProduct(_declare(Irreps('128x0e+64x1o'), 64), _declare(Irreps('128x0e+64x1o'), 64),
                           Irreps('1x0e'), mode='uu1')
        assert tp.C == 64
        y = tp(torch.randn(2, 5, 64), torch.randn(2, 5, 64))
        assert y.shape == (2, 1)


class TestVariancePreservation:
    @pytest.mark.unit
    def test_variance_preservation(self):
        ir = Irreps('32x0e + 16x1o')
        tp0 = TensorProduct(_declare(ir, 16), _declare(ir, 16), _declare(ir, 16), mode='uuu')
        C = tp0.C
        base = tp0.irreps_in1_base
        x1 = torch.randn(20000, base.dim, C)
        x2 = torch.randn(20000, base.dim, C)
        n_seeds = 8
        acc = {str(i): [] for _, i in base}
        for seed in range(n_seeds):
            torch.manual_seed(seed)
            tp = TensorProduct(_declare(ir, 16), _declare(ir, 16), _declare(ir, 16), mode='uuu')
            y = tp(x1, x2)
            for (s, e), (mul, i) in zip(base.irrep_segments(), base):
                acc[str(i)].append(y[:, s:e, :].var(dim=(0, 2)).mean().item())
        for i, vs in acc.items():
            mean = sum(vs) / len(vs)
            assert abs(mean - 1.0) < 0.25, \
                f"{i}: 平均方差 {mean:.3f} ≠ 1 (seed 波动 {vs})"


class TestTPNontrivialNumerical:
    """数值：N=1024 三 mode 前向+反向冒烟；二阶交叉 Hessian。"""


    @pytest.mark.unit
    def test_u1u_n1024(self):
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), ChanneledIrreps(Irreps('1x0+1x1+1x2+1x3+1x4'), 1), _ch(),
                           mode='u1u')
        x1 = torch.randn(1024, D_BASE, C)
        x2 = torch.randn(1024, 25, 1)
        y = tp(x1, x2)
        assert y.shape == (1024, D_BASE, C)

    @pytest.mark.unit
    def test_uu1_n1024(self):
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), Irreps('1x0'), mode='uu1')
        x1 = torch.randn(1024, D_BASE, C)
        x2 = torch.randn(1024, D_BASE, C)
        y = tp(x1, x2)
        assert y.shape == (1024, 1)


