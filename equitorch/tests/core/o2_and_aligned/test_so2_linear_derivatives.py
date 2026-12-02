"""C03 SO2Linear 非平凡 case 四验证。

非平凡（goal 精神）：N=1024、mul_m0=3、muls_m=(4,2,1)（模拟
SO3→SO2 转换贡献 mul_m = Σ_{l≥|m|}μ_l）、C_in=C_out=128。

- 数值（#122）：手动逐块对拍 + 交叉二阶有限差分 + 方差保持（含 m≥1 1/√2）
- 语意（#123）：m 块间零耦合、bias 仅 m0、每副本独立、weight_numel、1/√2 语义、
  外部权重、m=0 跨 mul 混合自由
- 等变（#124）：SO(2) 旋转两路径（块内 2×2 旋转、m0 不变）
- 对拍（#125）：EquiformerV2 SO2_Linear + DPA-4 SO2Linear 原始类
"""

import torch
import pytest
from equitorch.tests.utils.phase3.so2_linear import D
from equitorch.tests.utils.phase3.so2_linear import _build
from equitorch.tests.utils.phase3.so2_linear import _manual_forward

class TestSO2NontrivialNumerical:
    """#122 数值验证。"""


    @pytest.mark.higher_ad
    def test_gradient(self):
        lin = _build(C_in=32, C_out=32)
        x = torch.randn(32, D, 32).requires_grad_(True)
        g = torch.autograd.grad(lin(x).sum(), x)[0]
        g_man = torch.autograd.grad(_manual_forward(
            lin, x, C_in=32, C_out=32).sum(), x)[0]
        assert (g - g_man).abs().max() < 1e-5

    @pytest.mark.higher_ad
    def test_second_order(self):
        """交叉二阶：∂((∂L/∂x)·u)/∂w 有限差分（y=xW 双线性）。"""
        lin = _build(C_in=16, C_out=16)
        w0 = lin.weights.detach().clone()
        x = torch.randn(64, D, 16).requires_grad_(True)
        g = torch.autograd.grad(lin(x).sum(), x, create_graph=True)[0]
        u = torch.randn_like(x)
        u = u / u.norm()
        hw = torch.autograd.grad((g * u).sum(), lin.weights,
                                 retain_graph=True)[0]
        eps = 3e-3
        v = torch.randn_like(w0)
        v = v / v.norm()

        def g_at(tw):
            with torch.no_grad():
                lin.weights.copy_(tw)
            xd = x.detach().requires_grad_(True)
            return torch.autograd.grad(lin(xd).sum(), xd)[0]

        gp, gm = g_at(w0 + eps * v), g_at(w0 - eps * v)
        fd = ((gp - gm) / (2 * eps) * u).sum().item()
        hv = (hw * v).sum().item()
        rel = abs(hv - fd) / max(abs(fd), 1e-3)
        assert rel < 0.1, f"交叉二阶 rel={rel:.2e}"


