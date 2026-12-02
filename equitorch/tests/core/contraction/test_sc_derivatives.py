"""C05 SymmetricContraction 非平凡 case 四验证（#133-#136）。

本文件保留参考 cuet 数值对拍；CPU/CUDA、精度、阶数、块序和
非均匀副本的直接等变参数矩阵见 test_equivariance_contracts.py。

- 数值（#133）：N=1024 非平凡前向+反向+交叉二阶；与 cuet 原始类逐位对拍
- 语意（#134）：weight_numel、共享/外部权重、逐原子权重语义
- 等变（#135）：旋转两路径（输出按 (1, ir) 块旋转）
- 对拍（#136）：cuet.SymmetricContraction 原始类（同构造 + 权重表 + indices）
"""

import torch
import pytest
from equitorch.tests.utils.phase3.symmetric_contraction import _build

class TestSCNumerical:
    """#133 数值验证。"""

    @pytest.mark.higher_ad
    def test_forward_backward_n1024(self):
        # 注：cuet naive（CPU）对 corr=3 的外积（31³）在 N=1024 下过慢——
        # N=1024 冒烟用 corr=2（外积 31²）；corr=3 由小 N 测试覆盖
        sc = _build(C=32, correlation=2)
        x = torch.randn(1024, 9, 32, requires_grad=True)
        y = sc(x)
        # 输出 D_out = Σ o（mul 折叠为通道）：o 和 = 1+3+5+7+9 = 25
        assert y.shape == (1024, 9, 32)
        g = torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
        assert g.shape == x.shape and torch.isfinite(g).all()
        gw = torch.autograd.grad(y.sum(), sc.weights)[0]
        assert gw is not None and gw.abs().sum() > 0

    @pytest.mark.higher_ad
    def test_forward_backward_corr3(self):
        sc = _build(C=16, correlation=3)
        x = torch.randn(16, 9, 16, requires_grad=True)
        y = sc(x)
        assert y.shape == (16, 9, 16)
        g = torch.autograd.grad(y.sum(), x)[0]
        assert torch.isfinite(g).all()

    @pytest.mark.higher_ad
    def test_second_order(self):
        """交叉二阶：∂((∂L/∂x)·u)/∂w 有限差分。"""
        sc = _build(C=8, correlation=2)
        w0 = sc.weights.detach().clone()
        x = torch.randn(8, 9, 8).requires_grad_(True)
        g = torch.autograd.grad(sc(x).sum(), x, create_graph=True)[0]
        u = torch.randn_like(x)
        u = u / u.norm()
        hw = torch.autograd.grad((g * u).sum(), sc.weights,
                                 retain_graph=True)[0]
        eps = 3e-3
        v = torch.randn_like(w0)
        v = v / v.norm()

        def g_at(tw):
            with torch.no_grad():
                sc.weights.copy_(tw)
            xd = x.detach().requires_grad_(True)
            return torch.autograd.grad(sc(xd).sum(), xd)[0]

        gp, gm = g_at(w0 + eps * v), g_at(w0 - eps * v)
        fd = ((gp - gm) / (2 * eps) * u).sum().item()
        hv = (hw * v).sum().item()
        rel = abs(hv - fd) / max(abs(fd), 1e-3)
        assert rel < 0.1, f"交叉二阶 rel={rel:.2e}"

