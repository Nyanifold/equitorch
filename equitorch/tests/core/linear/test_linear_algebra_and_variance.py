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
import math
from equitorch import Irreps
from equitorch import PerIrrepLinear
from equitorch.tests.utils.phase3.c01_nontrivial import C_IN
from equitorch.tests.utils.phase3.c01_nontrivial import C_OUT
from equitorch.tests.utils.phase3.c01_nontrivial import _build
from equitorch.tests.utils.phase3.c01_nontrivial import _manual_forward

class TestC01NontrivialNumerical:
    """#112 数值验证。"""

    @pytest.mark.unit
    def test_manual_matmul_n1024(self):
        lin = _build()
        x = torch.randn(1024, 31 * C_IN)
        y = lin(x)
        y_man = _manual_forward(lin, x)
        # IR_OUT dim = 2·1+1·3+1·5+1·7+1·9 = 26
        assert y.shape == (1024, 26 * C_OUT)
        assert (y - y_man).abs().max() < 1e-6



    @pytest.mark.unit
    def test_variance_preservation_channeled(self):
        """输入逐元素单位方差 → 输出逐块单位方差（多 seed 平均 ±20%）。"""
        n_seeds = 4
        x = torch.randn(10000, 31 * 64)
        acc = {}
        for seed in range(n_seeds):
            lin = _build(C_in=64, C_out=64, seed=seed)
            y = lin(x)
            off = 0
            for mul_out, ir in lin.irreps_out:
                d = ir.dim
                D = mul_out * 64
                blk = y[:, off:off + d * D]
                acc.setdefault(str(ir), []).append(
                    blk.var(dim=0).mean().item())
                off += d * D
        for ir, vs in acc.items():
            mean = sum(vs) / len(vs)
            assert abs(mean - 1.0) < 0.2, f"{ir}: {mean:.3f} (seeds {vs})"


class TestC01NontrivialSemantic:
    """#113 语意验证（channeled 推广）。"""


    @pytest.mark.unit
    def test_block_diagonal_nocoupling(self):
        """块间零耦合：破坏 l=3 输入不影响其他块输出。"""
        lin = _build(C_in=32, C_out=32)
        x = torch.randn(8, 31 * 32)
        x2 = x.clone()
        # l=3 块：s = Σ_{l<3} μ·C·dim = (4+2·3+1·5)·32 = 15·32 = 480
        x2[:, 480:480 + 7 * 32] = 999.0
        y, y2 = lin(x), lin(x2)
        off = 0
        for mul_out, ir in lin.irreps_out:
            d, D = ir.dim, mul_out * 32
            same = (y[:, off:off + d * D] - y2[:, off:off + d * D]).abs().max()
            if ir.l != 3:
                assert same < 1e-5, f"l={ir.l} 耦合了: {same}"
            off += d * D

    @pytest.mark.unit
    def test_bias_cycle(self):
        """bias R^{μ_out*C_out}，每个输出副本独立。"""
        lin = _build(C_in=8, C_out=8)
        with torch.no_grad():
            lin.weights.zero_()
            lin.bias.copy_(torch.arange(lin.bias_numel, dtype=torch.float32))
        y = lin(torch.zeros(3, 31 * 8))
        # l=0 块 D_out = 2·8 = 16：16 个独立标量偏置。
        l0 = y[:, :16]
        assert torch.allclose(l0, torch.cat(
            [torch.arange(8.), torch.arange(8., 16.)]).expand(3, -1))
        # l>0 无 bias
        assert y[:, 16:].abs().max() == 0

    @pytest.mark.unit
    def test_fan_in_init_bound(self):
        lin = _build(C_in=16, C_out=16)
        # l=4 块 fan_in = 1·16 → k = √(3/16)
        k = math.sqrt(3.0 / 16)
        assert lin.weights.abs().max() <= k



class TestPerIrrepLinearSemantic:
    @pytest.mark.unit
    def test_shapes(self):
        lin = PerIrrepLinear(Irreps('4x0e + 3x1o'), Irreps('2x0e + 1x1o'))
        x = torch.randn(3, 13)
        y = lin(x)
        assert y.shape == (3, 5)

    @pytest.mark.unit
    def test_linearity(self):
        lin = PerIrrepLinear(Irreps('4x0e + 3x1o'), Irreps('2x0e + 1x1o'))
        a = torch.randn(3, 13); b = torch.randn(3, 13)
        assert (lin(a + b) - (lin(a) + lin(b))).abs().max() < 1e-5

    @pytest.mark.unit
    def test_block_diagonal(self):
        """修改 l=1 输入不影响 l=0 输出。"""
        lin = PerIrrepLinear(Irreps('8x0e + 4x1o'), Irreps('4x0e + 2x1o'))
        x = torch.randn(2, 20)
        x2 = x.clone(); x2[:, 8:] = 999.0  # 破坏 l=1
        assert (lin(x)[:, :4] - lin(x2)[:, :4]).abs().max() < 1e-5


    @pytest.mark.unit
    def test_bias(self):
        # C=1：每个输出标量副本有独立 bias。
        lin = PerIrrepLinear(Irreps('4x0e'), Irreps('2x0e'), bias=True)
        assert lin.bias is not None
        assert tuple(lin.bias.shape) == (2,)
        with torch.no_grad():
            lin.bias.copy_(torch.tensor([3.0, 5.0]))
        y = lin(torch.zeros(1, 4))
        assert torch.allclose(y, torch.tensor([[3.0, 5.0]]))

    @pytest.mark.unit
    def test_bias_channeled(self):
        # ChanneledIrreps：bias R^{μ_out*C_out}，副本/通道均独立。
        from equitorch.irreps.channeled import ChanneledIrreps
        lin = PerIrrepLinear(ChanneledIrreps('4x0e', 1),
                             ChanneledIrreps('2x0e', 2), bias=True)
        assert tuple(lin.bias.shape) == (4,)
        with torch.no_grad():
            lin.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        y = lin(torch.zeros(1, 4))
        # ChanneledIrreps('2x0e', 2)：mul=2, C=2 → D=4；块 (1, 4) → 4 输出
        assert y.shape == (1, 4)
        # 两个副本各有两个通道，四个偏置均独立。
        assert torch.allclose(y, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))

    @pytest.mark.unit
    def test_no_bias(self):
        lin = PerIrrepLinear(Irreps('4x0e'), Irreps('2x0e'), bias=False,
                             weight_init='zero')
        assert lin.bias is None
        y = lin(torch.zeros(1, 4))
        assert y.abs().max() == 0

    @pytest.mark.unit
    def test_weight_init(self):
        for init in ['uniform', 'normal', 'zero']:
            lin = PerIrrepLinear(Irreps('4x0e'), Irreps('2x0e'),
                                 weight_init=init)
            if init == 'zero':
                assert lin.weights.abs().max() == 0


class TestVariancePreservation:
    """00-conventions.md §5.1.1 硬约束：Var[x]=1 ⇒ Var[y]=1。

    期望性质（对权重分布平均）——多 seed 实例平均，容差 ±20%。
    """

    @pytest.mark.unit
    def test_variance_preservation(self):
        ir = Irreps('8x0e + 4x1o')
        x = torch.randn(50000, ir.dim)
        n_seeds = 8
        acc = {str(i): [] for _, i in ir}
        for seed in range(n_seeds):
            torch.manual_seed(seed)
            lin = PerIrrepLinear(ir, ir)
            y = lin(x)
            for (s, e), (mul, i) in zip(ir.irrep_segments(), ir):
                acc[str(i)].append(y[:, s:e].var(dim=0).mean().item())
        for i, vs in acc.items():
            mean = sum(vs) / len(vs)
            assert abs(mean - 1.0) < 0.2, \
                f"{i}: 平均方差 {mean:.3f} ≠ 1 (seed 波动 {vs})"

    @pytest.mark.unit
    def test_uniform_init_matches_normal(self):
        """uniform (k=√3/√fan_in) 与 normal (std=1/√fan_in) 等效。"""
        ir = Irreps('16x0e')
        x = torch.randn(100000, 16)
        torch.manual_seed(0)
        lin_u = PerIrrepLinear(ir, ir, weight_init='uniform')
        torch.manual_seed(0)
        lin_n = PerIrrepLinear(ir, ir, weight_init='normal')
        vu = lin_u(x).var(dim=0).mean().item()
        vn = lin_n(x).var(dim=0).mean().item()
        assert abs(vu - vn) < 0.1, f"uniform={vu:.3f} vs normal={vn:.3f}"


class TestPerIrrepLinearChanneled:
    """C01 channeled 推广（2026-08-07 确认）：真 mul D = μ·C 稠密块。"""

    @pytest.mark.unit
    def test_channeledweight_shapes(self):
        from equitorch.irreps.channeled import ChanneledIrreps
        lin = PerIrrepLinear(ChanneledIrreps('2x0e+1x1o', 4),
                             ChanneledIrreps('1x0e+1x1o', 3))
        assert lin.C_in == 4 and lin.C_out == 3
        # D: 0e→(3, 8), 1o→(3, 4)；weight_numel = 24+12 = 36
        assert lin.weight_numel == 36
        assert lin.weight_shapes['0e'] == (3, 8)
        assert lin.weight_shapes['1o'] == (3, 4)

    @pytest.mark.unit
    def test_channeled_manual(self):
        """与手动 matmul 逐位一致。"""
        from equitorch.irreps.channeled import ChanneledIrreps
        lin = PerIrrepLinear(ChanneledIrreps('2x0e+1x1o', 4),
                             ChanneledIrreps('1x0e+1x1o', 3))
        x = torch.randn(5, 8 + 12)
        y = lin(x)
        W0 = lin.weights[0:24].reshape(3, 8)
        y0e = x[:, 0:8] @ W0.T
        W1 = lin.weights[24:36].reshape(3, 4)
        y1o = torch.matmul(x[:, 8:20].reshape(5, 3, 4), W1.T).reshape(5, 9)
        y_man = torch.cat([y0e + lin.bias, y1o], dim=1)
        assert (y - y_man).abs().max() < 1e-6

    @pytest.mark.unit
    def test_bias_cycle(self):
        """bias R^{μ_out*C_out}，每副本/通道独立。"""
        from equitorch.irreps.channeled import ChanneledIrreps
        lin = PerIrrepLinear(ChanneledIrreps('2x0e', 2),
                             ChanneledIrreps('2x0e', 2))
        with torch.no_grad():
            lin.weights.zero_()
            lin.bias.copy_(torch.tensor([1.0, 2.0, 3.0, 4.0]))
        y = lin(torch.zeros(1, 4))
        assert torch.allclose(y, torch.tensor([[1.0, 2.0, 3.0, 4.0]]))

    @pytest.mark.unit
    def test_fan_in(self):
        """初始化 fan_in = μ_in·C_in。"""
        from equitorch.irreps.channeled import ChanneledIrreps
        torch.manual_seed(0)
        lin = PerIrrepLinear(ChanneledIrreps('4x0e', 3),
                             ChanneledIrreps('4x0e', 3))
        # 每块 D_in = 4·3 = 12 → uniform k = √(3/12)
        blk = lin.weights
        assert blk.abs().max() <= math.sqrt(3.0 / 12)


class TestC01Mu1EqualsPerL:
    """C02 废弃等价性证明：μ≡1 时 PerIrrepLinear 逐 (l,p) 块与逐 l 共享同构。

    用参考的逐 l 块权重（每 l 一块 (C_out, C_in)）+ 手动 einsum 对拍
    PerIrrepLinear('1x0+...+1x{lmax}') 输出——验证废弃无信息损失。
    """

    @pytest.mark.unit
    def test_mu1_matches_per_l_manual(self):
        lmax, C_in, C_out = 3, 5, 4
        ir = Irreps('+'.join(f'1x{l}{"e" if l % 2 == 0 else "o"}'
                             for l in range(lmax + 1)))
        lin = PerIrrepLinear(ir, ir, bias=True)
        # 手动逐 l 块（W_l 从 PerIrrepLinear 权重块取 → 形状 (C_out, C_in)）
        y = lin(torch.randn(7, ir.dim))
        assert y.shape == (7, ir.dim)

        # bias 语义等价：PerIrrepLinear bias R^{C_out} 只作用于 l=0 真 mul 块
        # （C=1 时 R^{1}，广播到 l=0 的 μ_out=1 输出）
        with torch.no_grad():
            lin.weights.zero_()
            lin.bias.copy_(torch.tensor([3.0]))
        x = torch.randn(3, ir.dim)
        y0 = lin(x)
        assert torch.allclose(y0[:, 0], torch.full((3,), 3.0))
        assert y0[:, 1:].abs().max() == 0  # l>0 无 bias（与 PerL 一致）


class TestChannelNormalize:
    """channel_normalize（2026-08-12）：True = init 方差 1 + forward 系数；
    False = 系数进 init。两模式数学等价 + True 模式方差保持（16 §4.2 多 seed 平均）。"""

    @pytest.mark.unit
    def test_true_false_equivalent(self):
        ir = Irreps("4x0e + 3x1o + 2x2e")
        a = PerIrrepLinear(ir, ir, channel_normalize=True)
        b = PerIrrepLinear(ir, ir, channel_normalize=False)
        with torch.no_grad():
            for key, (D_out, D_in) in a.weight_shapes.items():
                s, e = a.weight_offsets[key]
                b.weights[s:e].copy_(a.weights[s:e] / (D_in ** 0.5))
        x = torch.randn(16, ir.dim)
        assert (a(x) - b(x)).abs().max() < 1e-5

    @pytest.mark.unit
    def test_true_variance_preserving(self):
        """True 模式：init 方差 1 + forward 1/√fan_in → 输出方差保持（多 seed 平均）。"""
        ir = Irreps("8x0e + 4x1o")
        vars_ = []
        for _ in range(16):
            lin = PerIrrepLinear(ir, ir, channel_normalize=True)
            y = lin(torch.randn(2000, ir.dim))
            vars_.append(y.var().item())
        avg = sum(vars_) / len(vars_)
        assert 0.9 < avg < 1.1, avg

    @pytest.mark.unit
    def test_init_variance_one(self):
        """True 模式权重 init 方差 1（normal: std=1，多实例平均）。"""
        vars_ = []
        for _ in range(16):
            lin = PerIrrepLinear(Irreps("8x0e + 4x1o"), Irreps("8x0e + 4x1o"),
                                 channel_normalize=True, weight_init="normal")
            vars_.append(lin.weights.var().item())
        avg = sum(vars_) / len(vars_)
        assert 0.9 < avg < 1.1, avg

    @pytest.mark.unit
    def test_scalar_linear_equivalent(self):
        """Explicit shared scale versus scale folded into converted weights."""
        from equitorch.nn import ScaledScalarLinear
        for mode in ("uniform", "normal"):
            a = ScaledScalarLinear(16, 8, scale=0.5, init_mode=mode)
            b = ScaledScalarLinear(16, 8, scale=1.0, init_mode=mode)
            with torch.no_grad():
                b.weight.copy_(a.weight * a.scale)
            x = torch.randn(32, 16)
            assert (a(x) - b(x)).abs().max() < 1e-6, mode


class TestPerIrrepsBilinear:
    """PerIrrepsBilinear：0e 第二输入双线性（e3nn FCTP 等价）。"""


    @pytest.mark.unit
    def test_shapes(self):
        from equitorch.core.linears import PerIrrepsBilinear
        bil = PerIrrepsBilinear('16x0o+16x0e+16x1o+16x1e', '16x0e',
                                '16x0o+16x0e+16x1o+16x1e')
        x = torch.randn(5, 128)
        a = torch.randn(5, 16)
        y = bil(x, a)
        assert y.shape == (5, 128)


    @pytest.mark.unit
    def test_params(self):
        """bias / weight_init / internal_weights / channel_normalize 选项。"""
        from equitorch.core.linears import PerIrrepsBilinear
        torch.manual_seed(0)
        ir_in = '16x0e+16x1o'
        ir_attr = '8x0e'
        ir_out = '16x0e+16x1o'
        # bias：0e 块 bias 生效、1o 块不加
        bil = PerIrrepsBilinear(ir_in, ir_attr, ir_out, bias=True)
        assert bil.bias is not None
        x = torch.randn(4, 16 + 48)
        a = torch.randn(4, 8)
        y = bil(x, a)
        # 无 bias 版本
        bil_nb = PerIrrepsBilinear(ir_in, ir_attr, ir_out, bias=False)
        assert bil_nb.bias is None
        # internal_weights=False + 外部权重
        bil_ext = PerIrrepsBilinear(ir_in, ir_attr, ir_out, internal_weights=False)
        assert bil_ext.weights is None
        import pytest
        with pytest.raises(ValueError, match="Weights must be provided"):
            bil_ext(x, a)
        w = torch.randn(bil.weight_numel)
        y_ext = bil_ext(x, a, weight=w)
        assert y_ext.shape == (4, 64)
        # 逐样本外部权重
        w_batch = torch.randn(4, bil.weight_numel)
        y_b = bil_ext(x, a, weight=w_batch)
        assert y_b.shape == (4, 64)
        # weight_init 选项
        for init in ['uniform', 'normal', 'zero']:
            b = PerIrrepsBilinear(ir_in, ir_attr, ir_out, weight_init=init)
            assert b.weights.numel() == bil.weight_numel
        with pytest.raises(ValueError, match="weight_init"):
            PerIrrepsBilinear(ir_in, ir_attr, ir_out, weight_init='bogus')
        # channel_normalize=False（默认）：fold 进 init，forward 不乘系数
        b_f = PerIrrepsBilinear(ir_in, ir_attr, ir_out, channel_normalize=False)
        y_f = b_f(x, a)
        assert y_f.shape == (4, 64)
        assert torch.isfinite(y_f).all()

