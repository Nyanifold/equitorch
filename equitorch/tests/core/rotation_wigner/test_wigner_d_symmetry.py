"""Tests for primitives/wigner_d.py — WignerD（Cayley-Klein 摊平 D_flat）。"""

from equitorch.tests.utils.symmetry import assert_equivariant
import math
import torch
import pytest
from equitorch.core.rotation import _eulers_to_quaternion
from equitorch.core.wigner_d import WignerD
from equitorch.tests.utils.phase3.wigner_d import _flat_apply

class TestWignerDFlat:
    """摊平 D_flat 格式（§2.0）。"""





    @pytest.mark.equivariance
    def test_equivariance(self):
        """逐 l 块：D_l·Y_l(r) = Y_l(R·r)。"""
        from equitorch.tests.utils import sh_all
        sh = sh_all(3)
        calc = WignerD(lmax=3)
        alpha = torch.tensor([0.7]); beta = torch.tensor([1.2])
        gamma = torch.tensor([0.3])
        q = _eulers_to_quaternion(alpha, beta, gamma)
        D_flat = calc(q).squeeze(0)

        a, b, g = alpha.item(), beta.item(), gamma.item()
        Rz_a = torch.tensor([[math.cos(a), -math.sin(a), 0],
                             [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        Ry_b = torch.tensor([[math.cos(b), 0, math.sin(b)],
                             [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        Rz_g = torch.tensor([[math.cos(g), -math.sin(g), 0],
                             [math.sin(g), math.cos(g), 0], [0, 0, 1]])
        R = Rz_a @ Ry_b @ Rz_g

        r = torch.randn(10, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        y = sh(r)
        y_rot = sh(r @ R.T)

        off = 0
        for l in range(4):
            d = 2 * l + 1
            D_l = D_flat[off:off+d*d].reshape(d, d)
            s, e = l*l, (l+1)*(l+1)
            assert_equivariant(y[:, s:e] @ D_l.T, y_rot[:, s:e], atol=0.0002, rtol=0.0)
            off += d*d




class TestHighOrder:
    """高阶内容：lmax=6 等变性、fp64 数值对拍。"""

    @pytest.mark.equivariance
    def test_lmax6_equivariance(self):
        """l_max=6 全 l 块 D·Y = Y(R·r)。"""
        from equitorch.tests.utils import sh_all
        sh = sh_all(6)
        calc = WignerD(lmax=6)
        alpha = torch.rand(1) * 2 * math.pi
        beta = torch.rand(1) * math.pi
        gamma = torch.rand(1) * 2 * math.pi
        q = _eulers_to_quaternion(alpha, beta, gamma)
        D_flat = calc(q).squeeze(0)

        a, b, g = alpha.item(), beta.item(), gamma.item()
        Rz_a = torch.tensor([[math.cos(a), -math.sin(a), 0],
                             [math.sin(a), math.cos(a), 0], [0, 0, 1]])
        Ry_b = torch.tensor([[math.cos(b), 0, math.sin(b)],
                             [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        Rz_g = torch.tensor([[math.cos(g), -math.sin(g), 0],
                             [math.sin(g), math.cos(g), 0], [0, 0, 1]])
        R = Rz_a @ Ry_b @ Rz_g

        r = torch.randn(30, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        y = sh(r)
        y_rot = sh(r @ R.T)

        off = 0
        for l in range(7):
            d = 2 * l + 1
            blk = D_flat[off:off+d*d].reshape(d, d)
            s, e = l*l, (l+1)*(l+1)
            assert_equivariant(y[:, s:e] @ blk.T, y_rot[:, s:e],
                               atol=2e-4, rtol=0)
            off += d*d



class TestWignerDNontrivial:
    """#147 goal 非平凡：N=1024 多四元数批量 + 多 l + 数值/语意/等变/对拍。"""



    @pytest.mark.equivariance
    def test_equivariance_batch(self):
        """D·Y = Y(R·r) 批量多旋转（l=0..4）。"""
        from equitorch.tests.utils import sh_all
        sh = sh_all(4)
        calc = WignerD(lmax=4)
        r = torch.randn(128, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        q = torch.randn(128, 4)
        q = q / q.norm(dim=-1, keepdim=True)
        # 四元数 → 旋转矩阵（作用 r）
        w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
        R = torch.stack([
            torch.stack([1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y)], -1),
            torch.stack([2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x)], -1),
            torch.stack([2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y)], -1),
        ], dim=-2)
        D = calc(q)
        path1 = _flat_apply(D, sh(r))
        path2 = sh(torch.einsum('bij,bj->bi', R, r))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

