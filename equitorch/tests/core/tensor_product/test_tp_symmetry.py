"""Tests for TensorProduct (规范 3D 布局 (N, D_base, C) + 正确 mode 语义).

规范依据: dev-docs/15-design-revision-20260806.md §6.1,
00-conventions.md §4.3, dev-docs/18-tensor-product-backend.md.

mode 语义（2026-08-08 确认）：equitorch channel = e3nn/cuet mul、
base mul = e3nn 块重复（副本）。uuu ↔ e3nn uuu、u1u ↔ uvu(v=1)、
uu1 ↔ uuw(w=1)。数值对拍 = e3nn TensorProduct 指令（非 FCTP！）。
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import math
import torch
import pytest
from equitorch import Irreps
from equitorch import TensorProduct
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction
from equitorch.tests.utils.tensor_product_helpers import _declare as _declare
from equitorch import ChanneledIrreps
from equitorch import FullTensorProduct
from equitorch.tests.utils.phase3.tp_nontrivial import C
from equitorch.tests.utils.phase3.tp_nontrivial import D_BASE
from equitorch.tests.utils.phase3.tp_nontrivial import IR
from equitorch.tests.utils.phase3.tp_nontrivial import _ch
from equitorch.tests.utils.phase3.tp_nontrivial import _rot_blocks_ang
from equitorch.tests.utils.phase3.tp_nontrivial import _rotate
from equitorch.tests.utils.phase3.tp_nontrivial import _rotate_fulltp

class TestTensorProductEquivariance:
    @pytest.mark.equivariance
    def test_equivariance(self):
        ir_in = Irreps('4x0e+2x1o')
        ir_out = Irreps('4x0e+2x1o+1x2e')
        tp = TensorProduct(ir_in, ir_in, ir_out, mode='uuu')
        base_in = tp.irreps_in1_base
        base_out = tp.irreps_out_base
        a = torch.tensor([0.7]); b = torch.tensor([1.2]); g = torch.tensor([0.3])
        D_in = RepresentationMatrix(base_in).from_eulers(a, b, g).squeeze(0)
        D_out = RepresentationMatrix(base_out).from_eulers(a, b, g).squeeze(0)
        act_in = RepresentationAction((base_in, 1))
        act_out = RepresentationAction((base_out, 1))
        x1 = torch.randn(3, base_in.dim, 1)
        x2 = torch.randn(3, base_in.dim, 1)
        path1 = act_out(tp(x1, x2), rep=D_out)
        path2 = tp(act_in(x1, rep=D_in), act_in(x2, rep=D_in))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)





class TestTPNontrivialEquivariance:
    """等变：随机旋转两路径（三 mode + FullTP）。"""

    @pytest.mark.equivariance
    def test_uuu(self):
        torch.manual_seed(0)
        tp = TensorProduct(_ch(), _ch(), _ch(), mode='uuu')
        ir_b = Irreps(IR)
        x1 = torch.randn(4, D_BASE, C)
        x2 = torch.randn(4, D_BASE, C)
        torch.manual_seed(7)
        for _ in range(3):
            ang = torch.rand(3) * 2 * math.pi
            D1 = _rot_blocks_ang(ir_b, ang)
            D2 = _rot_blocks_ang(ir_b, ang)
            Do = _rot_blocks_ang(ir_b, ang)
            path1 = _rotate(tp(x1, x2), ir_b, C, Do)
            path2 = tp(_rotate(x1, ir_b, C, D1), _rotate(x2, ir_b, C, D2))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

    @pytest.mark.equivariance
    def test_u1u(self):
        torch.manual_seed(1)
        ir_b = Irreps(IR)
        tp = TensorProduct(_ch(), ChanneledIrreps(Irreps('1x0+1x1+1x2+1x3+1x4'), 1), _ch(),
                           mode='u1u')
        x1 = torch.randn(4, D_BASE, C)
        x2 = torch.randn(4, 25, 1)
        torch.manual_seed(7)
        for _ in range(3):
            ang = torch.rand(3) * 2 * math.pi
            D1 = _rot_blocks_ang(ir_b, ang)
            D2 = _rot_blocks_ang(ir_b, ang)
            Do = _rot_blocks_ang(ir_b, ang)
            path1 = _rotate(tp(x1, x2), ir_b, C, Do)
            # x2 无 channel 维（u1u in2，mul 全 1）→ 旋转用 in2 irreps + C=1
            ir_b2 = Irreps('1x0+1x1+1x2+1x3+1x4')
            path2 = tp(_rotate(x1, ir_b, C, D1),
                       _rotate(x2, ir_b2, 1, D2))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

    @pytest.mark.equivariance
    def test_uu1(self):
        torch.manual_seed(2)
        ir_b = Irreps(IR)
        tp = TensorProduct(_ch(), _ch(), Irreps('1x0'), mode='uu1')
        x1 = torch.randn(4, D_BASE, C)
        x2 = torch.randn(4, D_BASE, C)
        torch.manual_seed(7)
        for _ in range(3):
            ang = torch.rand(3) * 2 * math.pi
            D1 = _rot_blocks_ang(ir_b, ang)
            D2 = _rot_blocks_ang(ir_b, ang)
            path1 = tp(x1, x2)  # 输出 0e 标量，旋转不变
            path2 = tp(_rotate(x1, ir_b, C, D1),
                       _rotate(x2, ir_b, C, D2))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

    @pytest.mark.equivariance
    def test_full_uuu(self):
        torch.manual_seed(3)
        ir_b = Irreps(IR)
        # FullTP 显式声明 base μ 与 C=128
        ir_t = Irreps('512x0+256x1+128x2+128x3+128x4')
        ftp = FullTensorProduct(_ch(), _ch(), mode='uuu')
        x1 = torch.randn(4, D_BASE, C)
        x2 = torch.randn(4, D_BASE, C)
        torch.manual_seed(7)
        for _ in range(3):
            ang = torch.rand(3) * 2 * math.pi
            D1 = _rot_blocks_ang(ir_b, ang)
            D2 = _rot_blocks_ang(ir_b, ang)
            Do = _rot_blocks_ang(ftp.irreps_out_base, ang)
            # FTP 输出为段序（每 (path, I, J) 一段 (d, C)）——按段旋转
            path1 = _rotate_fulltp(ftp(x1, x2), ftp, Do)
            path2 = ftp(_rotate(x1, ir_b, C, D1), _rotate(x2, ir_b, C, D2))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

