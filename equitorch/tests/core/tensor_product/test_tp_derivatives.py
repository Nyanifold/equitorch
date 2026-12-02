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
from equitorch.tests.utils.phase3.tp_nontrivial import C
from equitorch.tests.utils.phase3.tp_nontrivial import D_BASE
from equitorch.tests.utils.phase3.tp_nontrivial import _ch

class TestTensorProductEquivariance:


    @pytest.mark.higher_ad
    def test_gradient(self):
        tp = TensorProduct(Irreps('2x0e+1x1o'), Irreps('2x0e+1x1o'),
                           Irreps('2x0e+1x1o'), mode='uuu')
        x1 = torch.randn(2, 5, 1, requires_grad=True)
        x2 = torch.randn(2, 5, 1, requires_grad=True)
        y = tp(x1, x2)
        y.sum().backward()
        assert x1.grad is not None and x2.grad is not None

    @pytest.mark.higher_ad
    def test_second_order(self):
        tp = TensorProduct(Irreps('2x0e+1x1o'), Irreps('2x0e+1x1o'),
                           Irreps('2x0e+1x1o'), mode='uuu')
        x1 = torch.randn(2, 5, 1, requires_grad=True)
        x2 = torch.randn(2, 5, 1, requires_grad=True)
        y = tp(x1, x2)
        g1 = torch.autograd.grad(y.sum(), x1, create_graph=True)[0]
        v = torch.randn_like(g1)
        cross = torch.autograd.grad((g1 * v).sum(), x2,
                                    create_graph=True)[0]
        assert not torch.isnan(cross).any()
        assert cross.abs().max() > 0, "交叉 Hessian 应为非零"


class TestFiniteDifference:
    @pytest.mark.higher_ad
    def test_tp_gradient_check(self):
        from equitorch.tests.utils import finite_difference_check
        ir = Irreps('4x0e + 2x1o')
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(Irreps('8x0e+2x1o'), 2), mode='uuu')
        assert tp.C == 2
        x1 = torch.randn(3, 5, 2)
        x2 = torch.randn(3, 5, 2)
        finite_difference_check(
            lambda x, x2: tp(x, x2).reshape(3, -1), x1, x2,
            second_target='x2', name="TP", verbose=True)


class TestTPNontrivialNumerical:
    """数值：N=1024 三 mode 前向+反向冒烟；二阶交叉 Hessian。"""

    @pytest.mark.higher_ad
    def test_uuu_n1024_forward_backward(self):
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu')
        x1 = torch.randn(1024, D_BASE, C, requires_grad=True)
        x2 = torch.randn(1024, D_BASE, C)
        y = tp(x1, x2)
        assert y.shape == (1024, D_BASE, C)
        g = torch.autograd.grad(y.sum(), x1)[0]
        assert g.shape == x1.shape
        assert torch.isfinite(g).all()



    @pytest.mark.higher_ad
    def test_second_order(self):
        """交叉二阶：∂((∂L/∂x1)·u)/∂w 有限差分（TP 对 (x,w) 双线性）。"""
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu')
        w0 = tp.weights.detach().clone()
        x1 = torch.randn(8, D_BASE, C).requires_grad_(True)
        x2 = torch.randn(8, D_BASE, C)
        g = torch.autograd.grad(tp(x1, x2).sum(), x1, create_graph=True)[0]
        u = torch.randn_like(x1)
        u = u / u.norm()
        hw = torch.autograd.grad((g * u).sum(), tp.weights,
                                 retain_graph=True)[0]
        eps = 3e-3
        v = torch.randn_like(w0)
        v = v / v.norm()

        def g_at(tw):
            with torch.no_grad():
                tp.weights.copy_(tw)
            xd = x1.detach().requires_grad_(True)
            return torch.autograd.grad(tp(xd, x2).sum(), xd)[0]

        gp, gm = g_at(w0 + eps * v), g_at(w0 - eps * v)
        fd = ((gp - gm) / (2 * eps) * u).sum().item()
        hv = (hw * v).sum().item()
        rel = abs(hv - fd) / max(abs(fd), 1e-3)
        assert rel < 0.1, f"交叉二阶 rel={rel:.2e}"

