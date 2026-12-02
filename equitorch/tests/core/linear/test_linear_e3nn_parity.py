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
from equitorch import Irreps
from equitorch import ChanneledIrreps
from equitorch import PerIrrepLinear
from equitorch.tests.utils.phase3.c01_nontrivial import IR_IN
from equitorch.tests.utils.phase3.c01_nontrivial import IR_OUT

class TestC01NontrivialVsE3nn:
    """#115 对拍：e3nn o3.Linear 原始类（import references/e3nn）。

    映射（channeled 情形）：equitorch 真 mul D = μ·C = e3nn mul' = μ·C——
    e3nn Linear('(4·128)x0 + ...') 逐 m 共享权重形状 (mul'_out, mul'_in)
    与 equitorch 块 (D_out, D_in) 一致，直接搬运 + 归一化转换。
    e3nn 归一化在 forward（1/√Σmul'_in），equitorch 在初始化 → equitorch 权重 = e3nn/√(Σμ_in·C)。
    bias：equitorch 和 e3nn 都是完整 (μ_out·C,) 逐真 mul 参数。
    """

    @staticmethod
    def _eqt_irreps(s, C):
        # equitorch 无 parity（SO3）→ e3nn 算全 e（13 号 C07 约定）
        return '+'.join(f'{int(m)*C}x{l}e' for m, l in
                        (p.split('x') for p in s.replace(' ', '').split('+')))

    @pytest.mark.parity
    def test_forward_backward_channeled(self):
        import e3nn.o3
        C = 32
        ir_in = Irreps(IR_IN)
        ir_out = Irreps(IR_OUT)
        lin = PerIrrepLinear(ChanneledIrreps(IR_IN, C),
                             ChanneledIrreps(IR_OUT, C))
        e3_ir_in = self._eqt_irreps(IR_IN, C)   # 真 mul = μ·C
        e3_ir_out = self._eqt_irreps(IR_OUT, C)
        ref = e3nn.o3.Linear(e3_ir_in, e3_ir_out)

        # 权重映射：e3nn randn ÷ √(Σμ_in·C) → equitorch 块（absorb forward 归一化）
        with torch.no_grad():
            off = 0
            for mul_out, ir in ir_out:
                mul_in = ir_in.get_mul(ir.l, ir.p)
                D_out, D_in = mul_out * C, mul_in * C
                s, e = lin.weight_offsets[str(ir)]
                blk = lin.weights[s:e].reshape(D_out, D_in)
                ref_w = ref.weight[off:off + D_out * D_in].reshape(
                    D_in, D_out)
                blk.copy_(ref_w.T / (mul_in * C) ** 0.5)
                off += D_out * D_in
            # bias：equitorch (μ_out·C,) → e3nn (μ_out·C,)，一对一。
            if lin.bias is not None:
                ref.bias.zero_()
                for t in range(ref.bias.shape[0]):
                    ref.bias[t] = lin.bias[t]

        N = 16
        x = torch.randn(N, ir_in.dim * C, requires_grad=True)
        y = lin(x)
        # e3nn mul_ir 布局 ↔ equitorch channel-mixed：逐块 (dim, D) ↔ (D, dim)
        x_ref = self._to_mul_ir(x, ir_in, C, N)
        y_ref = self._to_ir_mul(ref(x_ref), ir_out, C, N)
        assert (y - y_ref).abs().max() < 1e-5, (y - y_ref).abs().max()

        # 反向（create_graph 供交叉二阶）
        g = torch.autograd.grad(y.sum(), x, create_graph=True)[0]
        g_ref = self._to_ir_mul(
            torch.autograd.grad(y_ref.sum(), x_ref, retain_graph=True)[0],
            ir_in, C, N)
        assert (g - g_ref).abs().max() < 1e-5

        # 交叉二阶（∂L/∂x·u 对权重）：y=xW 对 x 线性（单输入二阶恒零），
        # 二阶对象 = ∂²L/∂x∂w；equitorch 块与 e3nn 权重映射：blk = ref_wᵀ/c, c=√(μ_in·C)
        # → ∂L/∂blk = c·(∂L/∂ref_w)ᵀ 逐块成立。
        u = torch.randn_like(x)
        u = u / u.norm()
        gw = torch.autograd.grad(
            (g * u).sum(), lin.weights, retain_graph=True)[0]
        g_ref_cg = torch.autograd.grad(
            y_ref.sum(), x_ref, create_graph=True)[0]
        gw_ref = torch.autograd.grad(
            (g_ref_cg * self._to_mul_ir(u, ir_in, C, N)).sum(),
            ref.weight)[0]
        # 逐块比较（含归一化因子 c）
        off = off2 = 0
        for mul_out, ir in ir_out:
            mul_in = ir_in.get_mul(ir.l, ir.p)
            D_out, D_in = mul_out * C, mul_in * C
            c = (mul_in * C) ** 0.5
            blk = gw[off:off + D_out * D_in].reshape(D_out, D_in)
            ref_blk = gw_ref[off2:off2 + D_out * D_in].reshape(
                D_in, D_out)
            diff = (blk - c * ref_blk.T).abs().max()
            assert diff < 1e-4, f"l={ir.l}: 交叉二阶 diff={diff}"
            off += D_out * D_in
            off2 += D_out * D_in

    @staticmethod
    def _to_mul_ir(x, irreps, C, N):
        """equitorch channel-mixed (dim, μC) → e3nn mul_ir (μC, dim)。"""
        out = []
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            blk = x[:, off:off + mul * C * d].reshape(N, d, mul * C)
            out.append(blk.permute(0, 2, 1).reshape(N, mul * C * d))
            off += mul * C * d
        return torch.cat(out, dim=1)

    @staticmethod
    def _to_ir_mul(x, irreps, C, N):
        """e3nn mul_ir → equitorch channel-mixed。"""
        out = []
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            blk = x[:, off:off + mul * C * d].reshape(N, mul * C, d)
            out.append(blk.permute(0, 2, 1).reshape(N, d * mul * C))
            off += mul * C * d
        return torch.cat(out, dim=1)


class TestC01VsE3nn:
    """C01 数值对拍：e3nn Linear 原始类（布局转换 + 归一化转换）。"""

    @pytest.mark.parity
    def test_forward_backward(self):
        import e3nn.o3
        torch.manual_seed(0)
        ir_in = Irreps('4x0e + 2x1o')
        ir_out = Irreps('2x0e + 1x1o')
        lin = PerIrrepLinear(ir_in, ir_out)
        ref = e3nn.o3.Linear('4x0e+2x1o', '2x0e+1x1o')

        def to_mul_ir(x, irreps, N):
            out = []
            off = 0
            for mul, ir in irreps:
                d = ir.dim
                blk = x[:, off:off + mul * d].reshape(N, d, mul).permute(0, 2, 1)
                out.append(blk.reshape(N, mul * d))
                off += mul * d
            return torch.cat(out, dim=1)

        def to_ir_mul(x, irreps, N):
            out = []
            off = 0
            for mul, ir in irreps:
                d = ir.dim
                blk = x[:, off:off + mul * d].reshape(N, mul, d).permute(0, 2, 1)
                out.append(blk.reshape(N, d * mul))
                off += mul * d
            return torch.cat(out, dim=1)

        # 权重映射：e3nn randn × (1/√Σmul_in) → 我们的块（吸收其前向归一化）
        with torch.no_grad():
            off = 0
            for mul_out, ir in ir_out:
                mul_in = ir_in.get_mul(ir.l, ir.p)
                s, e = lin.weight_offsets[str(ir)]
                blk = lin.weights[s:e].reshape(mul_out, mul_in)
                ref_w = ref.weight[off:off + mul_out * mul_in].reshape(
                    mul_in, mul_out)
                blk.copy_(ref_w.T / (mul_in ** 0.5))
                off += mul_out * mul_in

        N = 5
        x = torch.randn(N, ir_in.dim, requires_grad=True)
        y = lin(x)
        x_ref = to_mul_ir(x.detach().clone().requires_grad_(True), ir_in, N)
        y_ref = to_ir_mul(ref(x_ref), ir_out, N)
        assert (y - y_ref).abs().max() < 1e-6
        g = torch.autograd.grad(y.sum(), x)[0]
        g_ref = to_ir_mul(torch.autograd.grad(y_ref.sum(), x_ref)[0],
                          ir_in, N)
        assert (g - g_ref).abs().max() < 1e-6


class TestPerIrrepsBilinear:
    """PerIrrepsBilinear：0e 第二输入双线性（e3nn FCTP 等价）。"""



    @pytest.mark.parity
    def test_vs_e3nn_fctp(self):
        """权重搬运 + 归一化 vs e3nn FCTP 前向/反向（对拍）。"""
        import e3nn.o3
        from equitorch.core.linears import PerIrrepsBilinear
        torch.manual_seed(0)
        ir_in = '16x0o+16x0e+16x1o+16x1e'
        ir_attr = '16x0e'
        ir_out = '16x0o+16x0e+16x1o+16x1e'
        fctp = e3nn.o3.FullyConnectedTensorProduct(ir_in, ir_attr, ir_out)
        bil = PerIrrepsBilinear(ir_in, ir_attr, ir_out,
                                 channel_normalize=True)
        ir_in_e = e3nn.o3.Irreps(ir_in)
        ir_out_e = e3nn.o3.Irreps(ir_out)
        mul_attr = 16
        # 权重搬运：(mul_in·mul_attr, mul_out) → (mul_out, mul_in, mul_attr)
        eqt_w = []
        off = 0
        for mul_out, ir_out_b in ir_out_e:
            mul_in = ir_in_e.count((ir_out_b.l, ir_out_b.p))
            blk = fctp.weight.detach()[off:off + mul_in * mul_attr * mul_out]
            eqt_w.append(blk.view(mul_in, mul_attr, mul_out)
                         .permute(2, 0, 1).reshape(-1))
            off += mul_in * mul_attr * mul_out
        with torch.no_grad():
            bil.weights.copy_(torch.cat(eqt_w))

        def _ir_mul_to_mul_ir(x, irreps, N):
            out = []
            off = 0
            for mul, ir in irreps:
                d = 2 * ir.l + 1
                blk = x[:, off:off + mul * d].reshape(N, d, mul).permute(0, 2, 1)
                out.append(blk.reshape(N, mul * d))
                off += mul * d
            return torch.cat(out, dim=1)

        def _mul_ir_to_ir_mul(x, irreps, N):
            out = []
            off = 0
            for mul, ir in irreps:
                d = 2 * ir.l + 1
                blk = x[:, off:off + mul * d].reshape(N, mul, d).permute(0, 2, 1)
                out.append(blk.reshape(N, mul * d))
                off += mul * d
            return torch.cat(out, dim=1)

        N = 5
        x_ir = torch.randn(N, 128, requires_grad=True)
        a = torch.randn(N, 16, requires_grad=True)
        y_ref = fctp(_ir_mul_to_mul_ir(x_ir, ir_in_e, N), a)
        y_eqt = bil(x_ir, a)
        y_ref_ir = _mul_ir_to_ir_mul(y_ref, ir_out_e, N)
        assert torch.allclose(y_ref_ir, y_eqt, atol=1e-5, rtol=1e-5)

        g = torch.randn_like(y_eqt)
        g_ref = torch.autograd.grad(
            (y_ref_ir * g).sum(), x_ir, retain_graph=True)[0]
        g_eqt = torch.autograd.grad((y_eqt * g).sum(), x_ir)[0]
        assert torch.allclose(g_ref, g_eqt, atol=1e-5, rtol=1e-5)


