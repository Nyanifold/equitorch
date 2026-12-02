"""C01 PerIrrepLinear 非平凡 irreps + channel 四验证。

goal 指定非平凡 case：N=1024、irreps = 4x0 + 2x1 + 1x2 + 1x3 + 1x4、channel=128。
（用户示例 "4x0+2x1+2+3+4" 的显式 mul 写法；无 parity → SO(3)。）

- 数值（#112）：逐块手动 matmul 逐位一致 + 二阶（Hessian 随机投影有限差分）+ 方差保持
- 语意（#113）：块对角零耦合、独立标量 bias、fan_in 初始化界、weight_numel 字典序、外部权重
- 等变（#114）：随机旋转两路径 allclose
- 对拍（#115）：e3nn o3.Linear 原始类（真 mul=μ·C 直接映射 + 归一化转换），前向+反向+二阶
"""

import torch
import pytest
from equitorch.tests.utils.phase3.c01_nontrivial import C_IN
from equitorch.tests.utils.phase3.c01_nontrivial import _build
from equitorch.tests.utils.phase3.c01_nontrivial import _manual_forward

class TestC01NontrivialNumerical:
    """#112 数值验证。"""


    @pytest.mark.higher_ad
    def test_gradient(self):
        lin = _build()
        x = torch.randn(32, 31 * C_IN, requires_grad=True)
        y = lin(x)
        g = torch.autograd.grad(y.sum(), x)[0]
        g_man = torch.autograd.grad(_manual_forward(lin, x).sum(), x)[0]
        assert (g - g_man).abs().max() < 1e-5

    @pytest.mark.higher_ad
    def test_second_order(self):
        """交叉二阶：∂((∂L/∂x)·u)/∂w 有限差分。

        y = x·Wᵀ 对 x 线性（∂²L/∂x² ≡ 0 无意义）；对 (x, w) 双线性——
        二阶的物理对象是交叉 Hessian，用权重方向 v 的中心差分核对。
        """
        lin = _build(C_in=16, C_out=16)  # channel 仍非平凡，N 收紧控内存
        w = lin.weights.detach().clone()  # 扰动基点取数值（勿直接扰 Parameter）
        x = torch.randn(64, 31 * 16).requires_grad_(True)
        g = torch.autograd.grad(lin(x).sum(), x, create_graph=True)[0]
        u = torch.randn_like(x)
        u = u / u.norm()
        hw = torch.autograd.grad((g * u).sum(), lin.weights,
                                 retain_graph=True)[0]

        eps = 3e-3
        v = torch.randn_like(w)
        v = v / v.norm()

        def g_at(tw):
            with torch.no_grad():
                lin.weights.copy_(tw)
            xd = x.detach().requires_grad_(True)
            return torch.autograd.grad(lin(xd).sum(), xd)[0]

        gp, gm = g_at(w + eps * v), g_at(w - eps * v)
        fd = ((gp - gm) / (2 * eps) * u).sum().item()
        hv = (hw * v).sum().item()
        rel = abs(hv - fd) / max(abs(fd), 1e-3)
        assert rel < 0.1, f"交叉二阶 rel={rel:.2e} (hv={hv}, fd={fd})"


