# ruff: noqa: E741 - l is the documented angular momentum index
"""Tests for primitives/rotation.py — RepresentationMatrix/Action, 边对齐。

WignerD（Cayley-Klein）测试见同目录 test_wigner_d_*.py。
几何向量及其协向量按 Cartesian 旋转；表示系数按 m 轴旋转，矩阵作用于两个
表示指标，副本/通道不变。截断仅保留局部 SO(2) 域；矩阵差使用完整 Frobenius
或 packed L2，向量差使用逐样本 L2，禁止分量 abs 最大值代替表示范数。
"""

import pytest
from equitorch.tests.utils.symmetry import assert_equivariant
import math
import torch
from equitorch import Irreps
from equitorch import PerIrrepLinear
from equitorch import TensorProduct
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction

class TestEquivariance:
    """表示作用等变性（与 our SH 基一致）。"""

    @pytest.mark.equivariance
    def test_sh_equivariance(self):
        from equitorch.tests.utils import sh_all

        sh = sh_all(3)
        rep = RepresentationMatrix(sh.irreps_out)
        act = RepresentationAction(sh.irreps_out)
        alpha = torch.tensor([0.7])
        beta = torch.tensor([1.2])
        gamma = torch.tensor([0.3])
        D = rep.from_eulers(alpha, beta, gamma).squeeze(0)
        a, b, g = alpha.item(), beta.item(), gamma.item()
        Rz_a = torch.tensor(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
        )
        Ry_b = torch.tensor(
            [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
        )
        Rz_g = torch.tensor(
            [[math.cos(g), -math.sin(g), 0], [math.sin(g), math.cos(g), 0], [0, 0, 1]]
        )
        R = Rz_a @ Ry_b @ Rz_g
        r = torch.randn(20, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        assert_equivariant(act(sh(r), rep=D), sh(r @ R.T), atol=0.0002, rtol=0.0)

    @pytest.mark.equivariance
    def test_tp_equivariance(self):
        ir_in = Irreps("4x0e+2x1o")
        ir_out = Irreps("4x0e+2x1o+1x2e")
        tp = TensorProduct(ir_in, ir_in, ir_out, mode="uuu")
        base_in = tp.irreps_in1_base
        base_out = tp.irreps_out_base
        a = torch.tensor([0.7])
        b = torch.tensor([1.2])
        g = torch.tensor([0.3])
        D_in = RepresentationMatrix(base_in).from_eulers(a, b, g).squeeze(0)
        D_out = RepresentationMatrix(base_out).from_eulers(a, b, g).squeeze(0)
        act_in = RepresentationAction((base_in, 1))
        act_out = RepresentationAction((base_out, 1))
        x1 = torch.randn(3, base_in.dim, 1)
        x2 = torch.randn(3, base_in.dim, 1)
        path1 = act_out(tp(x1, x2), rep=D_out)
        path2 = tp(act_in(x1, rep=D_in), act_in(x2, rep=D_in))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

    @pytest.mark.equivariance
    def test_linear_equivariance(self):
        ir_in = Irreps("8x0e+4x1o")
        ir_out = Irreps("4x0e+2x1o")
        lin = PerIrrepLinear(ir_in, ir_out)
        a = torch.tensor([0.7])
        b = torch.tensor([1.2])
        g = torch.tensor([0.3])
        D_in = RepresentationMatrix(ir_in).from_eulers(a, b, g).squeeze(0)
        D_out = RepresentationMatrix(ir_out).from_eulers(a, b, g).squeeze(0)
        act_in = RepresentationAction(ir_in)
        act_out = RepresentationAction(ir_out)
        x = torch.randn(3, ir_in.dim)
        path1 = act_out(lin(x), rep=D_out)
        path2 = lin(act_in(x, rep=D_in))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

