"""C01 PerIrrepLinear 非平凡 irreps + channel 四验证。

goal 指定非平凡 case：N=1024、irreps = 4x0 + 2x1 + 1x2 + 1x3 + 1x4、channel=128。
（用户示例 "4x0+2x1+2+3+4" 的显式 mul 写法；无 parity → SO(3)。）

- 数值（#112）：逐块手动 matmul 逐位一致 + 二阶（Hessian 随机投影有限差分）+ 方差保持
- 语意（#113）：块对角零耦合、独立标量 bias、fan_in 初始化界、weight_numel 字典序、外部权重
- 等变（#114）：随机旋转两路径 allclose
- 对拍（#115）：e3nn o3.Linear 原始类（真 mul=μ·C 直接映射 + 归一化转换），前向+反向+二阶
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
import math
from equitorch import Irreps
from equitorch import PerIrrepLinear
from equitorch.core.rotation import RepresentationMatrix
from equitorch.core.rotation import RepresentationAction
from equitorch.tests.utils.phase3.c01_nontrivial import IR_IN
from equitorch.tests.utils.phase3.c01_nontrivial import IR_OUT
from equitorch.tests.utils.phase3.c01_nontrivial import _build

class TestC01NontrivialEquivariance:
    """#114 等变验证：D_out·lin(x) == lin(D_in·x)。

    channeled 输入下旋转 = 逐块 kron(D_l, I_D)（m 维转、channel 维不动）。
    """

    @staticmethod
    def _rotate(x, irreps, C, D_blocks):
        """逐块作用 channeled 输入：块内 (N, d, μC) × D_l (d, d)。"""
        N = x.shape[0]
        out = []
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            blk = x[:, off:off + mul * C * d].reshape(N, d, mul * C)
            D = D_blocks[str(ir)]
            blk = torch.einsum('nmd,lm->nld', blk, D)
            out.append(blk.reshape(N, mul * C * d))
            off += mul * C * d
        return torch.cat(out, dim=1)

    @staticmethod
    def _D_blocks(irreps):
        """逐 (l,p) 核心块 (d,d) dict。

        RepresentationMatrix 输出摊平格式 (Σ d²,)（每 (l,p) 一块 d² 段，
        不含 mul——内部按 mul 展开）；段 reshape (d,d) 即 D_l。
        """
        full = RepresentationMatrix(irreps).from_eulers(
            torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3])
        ).squeeze(0)
        D = {}
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            D[str(ir)] = full[off:off + d * d].reshape(d, d)
            off += d * d
        return D

    @pytest.mark.equivariance
    def test_equivariance_so3(self):
        ir_in = Irreps(IR_IN)
        ir_out = Irreps(IR_OUT)
        lin = _build(C_in=16, C_out=16, seed=3)
        # 手动按块构建块对角 D（kron(I_D, D_l)），与 ChanneledIrreps 输入匹配
        D = self._D_blocks(ir_in)
        D_out = self._D_blocks(ir_out)
        x = torch.randn(8, 31 * 16)
        path1 = self._rotate(lin(x), ir_out, 16, D_out)
        path2 = lin(self._rotate(x, ir_in, 16, D))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

    @pytest.mark.equivariance
    def test_equivariance_batch_rotations(self):
        """多组随机欧拉角。"""
        ir_in = Irreps(IR_IN)
        ir_out = Irreps(IR_OUT)
        lin = _build(C_in=16, C_out=16, seed=5)
        x = torch.randn(4, 31 * 16)
        torch.manual_seed(7)
        for _ in range(5):
            ang = torch.rand(3) * 2 * math.pi
            D_in = {}
            off = 0
            full = RepresentationMatrix(ir_in).from_eulers(*ang).squeeze(0)
            for mul, ir in ir_in:
                d = ir.dim
                D_in[str(ir)] = full[off:off + d * d].reshape(d, d)
                off += d * d
            D_out = {}
            off = 0
            full = RepresentationMatrix(ir_out).from_eulers(*ang).squeeze(0)
            for mul, ir in ir_out:
                d = ir.dim
                D_out[str(ir)] = full[off:off + d * d].reshape(d, d)
                off += d * d
            path1 = self._rotate(lin(x), ir_out, 16, D_out)
            path2 = lin(self._rotate(x, ir_in, 16, D_in))
            assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)


class TestPerIrrepLinearEquivariance:
    @pytest.mark.equivariance
    def test_equivariance(self):
        ir_in = Irreps('8x0e + 4x1o')
        ir_out = Irreps('4x0e + 2x1o')
        lin = PerIrrepLinear(ir_in, ir_out)
        a = torch.tensor([0.7]); b = torch.tensor([1.2]); g = torch.tensor([0.3])
        D_in = RepresentationMatrix(ir_in).from_eulers(a, b, g).squeeze(0)
        D_out = RepresentationMatrix(ir_out).from_eulers(a, b, g).squeeze(0)
        act_in = RepresentationAction(ir_in)
        act_out = RepresentationAction(ir_out)
        x = torch.randn(3, ir_in.dim)
        path1 = act_out(lin(x), rep=D_out)
        path2 = lin(act_in(x, rep=D_in))
        assert_equivariant(path1, path2, atol=0.0002, rtol=0.0)

