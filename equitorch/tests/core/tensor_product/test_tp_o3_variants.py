"""O3 三配置验证（2026-08-10）：混合 parity 原语支持补全。

背景：parity 编码 2026-08-10 改为与 e3nn 一致（+1=e / -1=o，l 升序）；
2026-08-14 用户确认同 l 时 **e<o**（e 在前，与 e3nn 保留输入序一致、
与 e3nn `Irreps.sort()` 相反）。本文件补全双 parity 块序覆盖。

三种配置（对每个支持 O3 的原语）：
- A: `16x0e + 16x0o + 16x1e + 16x1o` — 同 l 混合 parity（e<o 规范序）
- B: `16x0o + 16x0e + 16x1o + 16x1e` — 显式交错书写（解析后与 A 同构）
- C: `16x0 + 16x1 + 16x2` — 纯 SO3（p=None）

每个原语 × 适用配置：构造 + 前向/反向 + 二阶（HVP）+ O(3) 等变
（旋转 + 反演两路径，mean(batch,channel) 后 2-norm）+ 与 e3nn 真 parity
对拍（不再用全 e 规避）。

验证标准（04 号文档 §2）：等变维度禁止 abs(diff)，比较用 2-norm；
fp32/fp64 双精度。

发现的 bug（2026-08-10 修复，详见 dev-docs/logs/）：
1. SphericalHarmonics parity 公式 p_in·(-1)^l → p_in^l（e3nn 源码校验
   p != input_p**l；O(3) 反演等变要求 p_out = p_in^l）
2. WignerD irreps 块序 set 去重 → 双 parity 同 l 时 D_flat 块数错位
   （每 (l,p) 一块）
3. PerIrrepLinear bias 只作用第一个 l=0 块 → 所有 l=0 块（0o/0e）
4. _matrix_to_quaternion Shepperd bug 冻结 → 正确实现 + O(3) proper 部分
   （det=-1 时 h = -R）
"""

from equitorch.tests.utils.tensor_product_helpers import _declare

from equitorch.irreps import ChanneledIrreps, SO2RealIrreps
import math

import pytest
import torch
import torch.nn as nn
from equitorch.tests.utils.symmetry import assert_equivariant

from equitorch import (
    ChanneledIrreps,
    EquivariantNorm,
    FullTensorProduct,
    Gate,
    Irreps,
    PerIrrepLinear,
    RepresentationAction,
    RepresentationMatrix,
    SO2ToSO3,
    SO3ToSO2,
    ScalarActivation,
    Separable,
    SphericalHarmonics,
    SplitIrreps,
    SwiGLU,
    TensorDot,
    TensorNorm,
    TensorProduct,
    ToEuc,
    FromEuc,
)
from equitorch.core.wigner_d import WignerD

# ---------------------------------------------------------------------------
# 三配置
# ---------------------------------------------------------------------------

CFG_A = '16x0e + 16x0o + 16x1e + 16x1o'   # 同 l 混合 parity（e<o 规范序）
CFG_B = '16x0o + 16x0e + 16x1o + 16x1e'   # 显式交错书写（解析后同 A）
CFG_C = '16x0 + 16x1 + 16x2'              # 纯 SO3

PARITY_CONFIGS = {'A': CFG_A, 'B': CFG_B}
ALL_CONFIGS = {'A': CFG_A, 'B': CFG_B, 'C': CFG_C}

DTYPES = [torch.float32, torch.float64]
# 等变 2-norm 容差（mean(batch,channel) 后）：fp32 / fp64
EQ_TOL = {torch.float32: 2e-4, torch.float64: 1e-10}
# TP/FullTP 的 fp64 容差放宽：e3nn uuu 后端 _w3j_* CG 缓冲为 fp32
# （实测 .venv e3nn 0.6.0），fp64 下 l≥1 块精度地板 ~1e-8——等变仍以
# fp32 精度成立（04 §2 fp32 1e-5 达标），fp64 为上限检查。
TP_EQ_TOL = {torch.float32: 2e-4, torch.float64: 1e-6}


# ---------------------------------------------------------------------------
# 共享工具
# ---------------------------------------------------------------------------

def _o3_blocks(irreps, ang=(0.7, 1.2, 0.3), invert=False, dtype=None):
    """逐 (l,p) (d,d) 表示块 dict（RepresentationMatrix 摊平格式）。

    invert=True 时 odd 块乘 -1（O(3) det=-1 元：ρ = p·D^l(R)）。
    dtype 非 None 时块转为该 dtype（fp64 等变测试用）。
    """
    a, b, g = ang
    ang_t = tuple(torch.tensor([t], dtype=dtype) if dtype is not None
                  else torch.tensor([t]) for t in (a, b, g))
    full = RepresentationMatrix(irreps).from_eulers(*ang_t).squeeze(0)
    D = {}
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = full[off:off + d * d].reshape(d, d)
        if invert and ir.p == -1:
            blk = -blk
        D[str(ir)] = blk
        off += d * d
    return D


def _rotate(x, irreps, C, D_blocks):
    """特征 O(3) 变换：m 维转、channel 不动。

    支持两种输入布局（与被测模块一致）：
    - 2D `(N, D·C)`：channel-mixed 扁平（PerIrrepLinear 类），块长 mul·C·d；
    - 3D `(N, D, C)`：规范 3D（TP/TensorDot/EquivariantNorm 类），块长 mul·d。
    """
    N = x.shape[0]
    out = []
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        if x.ndim == 3:
            blk = x[:, off:off + mul * d, :].reshape(N, d, mul * C)
            blk = torch.einsum('nmd,lm->nld', blk, D_blocks[str(ir)])
            out.append(blk.reshape(N, mul * d, C))
            off += mul * d
        else:
            blk = x[:, off:off + mul * C * d].reshape(N, d, mul * C)
            blk = torch.einsum('nmd,lm->nld', blk, D_blocks[str(ir)])
            out.append(blk.reshape(N, mul * C * d))
            off += mul * C * d
    return torch.cat(out, dim=1)


def _eq_norm(a, b):
    """mean(batch, channel) 后对等变维 2-norm（禁 abs(diff)）。"""
    d = a - b
    if d.ndim == 2:          # (N, D)
        d = d.mean(0)
    elif d.ndim == 3:        # (N, D, C)
        d = d.mean((0, 2))
    else:
        raise ValueError(f"ndim {d.ndim}")
    return d.norm(p=2)


def _assert_equiv(path1, path2, dtype, name=''):
    """两路径 2-norm 比较（relative，尺度归一）。"""
    diff = _eq_norm(path1, path2)
    scale = _eq_norm(path2, torch.zeros_like(path2))
    rel = diff / (scale + 1e-12)
    tol = EQ_TOL[dtype]
    assert_equivariant(path1, path2, atol=tol, rtol=tol)
    return rel


def _assert_equiv_tol(path1, path2, dtype, tol, name=''):
    """带显式容差的两路径比较（TP/FullTP 用 TP_EQ_TOL，见模块注释）。"""
    diff = _eq_norm(path1, path2)
    scale = _eq_norm(path2, torch.zeros_like(path2))
    rel = diff / (scale + 1e-12)
    assert_equivariant(path1, path2, atol=tol, rtol=tol)
    return rel


def _check_finite_and_shape(y, shape, name=''):
    assert tuple(y.shape) == tuple(shape), (
        f"{name}: shape {tuple(y.shape)} != {tuple(shape)}")
    assert torch.isfinite(y).all(), f"{name}: non-finite"


# ---------------------------------------------------------------------------
# 配置 B 解析（显式交错书写 → 规范序）
# ---------------------------------------------------------------------------

class TestConfigParse:
    @pytest.mark.equivariance
    def test_B_parses_to_A_canonical(self):
        a = Irreps(CFG_A)
        b = Irreps(CFG_B)
        assert str(b) == str(a)
        assert [str(ir) for _, ir in b] == ['0e', '0o', '1e', '1o']
        assert [str(ir) for _, ir in Irreps(CFG_C)] == ['0', '1', '2']

    @pytest.mark.equivariance
    def test_B_module_same_as_A(self):
        """同权重下，由 B 字符串构造的模块与 A 输出一致（块序同构）。"""
        torch.manual_seed(0)
        lin_a = PerIrrepLinear(Irreps(CFG_A), Irreps('8x0e+8x0o+8x1e+8x1o'))
        lin_b = PerIrrepLinear(Irreps(CFG_B), Irreps('8x0o+8x0e+8x1o+8x1e'))
        with torch.no_grad():
            lin_b.weights.copy_(lin_a.weights)
            lin_b.bias.copy_(lin_a.bias)
        x = torch.randn(4, Irreps(CFG_A).dim)
        assert (lin_a(x) - lin_b(x)).abs().max() < 1e-6


# ---------------------------------------------------------------------------
# PerIrrepLinear（重点：双 parity 权重块序 + bias 全 l0 块）
# ---------------------------------------------------------------------------

def _manual_linear(lin, x):
    """逐 (l,p) 块手动 matmul（bias 仅 0e/None 标量块）。"""
    N = x.shape[0]
    irreps_in, irreps_out = lin.irreps_in, lin.irreps_out
    out = []
    for mul_out, ir in irreps_out:
        mul_in = irreps_in.get_mul(ir.l, ir.p)
        d = ir.dim
        D_out, D_in = mul_out * lin.C_out, mul_in * lin.C_in
        w = lin.weights[lin.weight_offsets[str(ir)][0]:
                        lin.weight_offsets[str(ir)][1]].reshape(D_out, D_in)
        # 输入块 flat 起（(l,p) 定位）
        s = 0
        for mul_i, iri in irreps_in:
            if (iri.l, iri.p) == (ir.l, ir.p):
                break
            s += mul_i * lin.C_in * iri.dim
        xb = x[:, s:s + mul_in * lin.C_in * d].reshape(N, d, D_in)
        yb = torch.matmul(xb, w.T).reshape(N, d * D_out)
        if (ir.l == 0 and lin.bias is not None
                and (ir.p is None or ir.p == 1)):
            yb = yb + lin.bias
        out.append(yb)
    return torch.cat(out, dim=1)


class TestPerIrrepLinear:
    @pytest.mark.equivariance
    def test_construct_all_configs(self):
        for name, s in ALL_CONFIGS.items():
            lin = PerIrrepLinear(Irreps(s), Irreps(s))
            assert lin.weight_numel > 0
            # 双 parity 时权重块序按 (l,p)（e<o：0e,0o,1e,1o，2026-08-14）
            if name == 'A':
                assert list(lin.weight_shapes) == ['0e', '0o', '1e', '1o']

    @pytest.mark.equivariance
    def test_manual_matmul_parity(self):
        """前向逐位对拍手动 matmul（双 parity 块序）。"""
        torch.manual_seed(0)
        lin = PerIrrepLinear(Irreps(CFG_A), Irreps('8x0e+8x0o+8x1e+8x1o'))
        x = torch.randn(5, Irreps(CFG_A).dim)
        y = lin(x)
        y_man = _manual_linear(lin, x)
        assert (y - y_man).abs().max() < 1e-5

    @pytest.mark.equivariance
    def test_manual_matmul_channeled_parity(self):
        torch.manual_seed(0)
        lin = PerIrrepLinear(ChanneledIrreps(CFG_A, 4),
                             ChanneledIrreps('8x0e+8x0o+8x1e+8x1o', 4))
        x = torch.randn(4, Irreps(CFG_A).dim * 4)
        assert (lin(x) - _manual_linear(lin, x)).abs().max() < 1e-5

    @pytest.mark.equivariance
    def test_gradient_parity(self):
        torch.manual_seed(0)
        lin = PerIrrepLinear(Irreps(CFG_A), Irreps('8x0e+8x0o+8x1e+8x1o'))
        x = torch.randn(4, Irreps(CFG_A).dim, requires_grad=True)
        g = torch.autograd.grad(lin(x).sum(), x)[0]
        g_man = torch.autograd.grad(_manual_linear(lin, x).sum(), x)[0]
        assert (g - g_man).abs().max() < 1e-5

    @pytest.mark.equivariance
    def test_bias_only_even_scalar(self):
        """bias 仅 0e 标量块（0o 加 bias 破坏反演等变；2026-08-10 修复）。"""
        torch.manual_seed(0)
        lin = PerIrrepLinear(Irreps('4x0o + 4x0e'), Irreps('4x0o + 4x0e'))
        with torch.no_grad():
            lin.weights.zero_()
            lin.bias.copy_(torch.tensor([3.0]))
        y = lin(torch.zeros(2, 8))
        # 2026-08-14：e<o——0e 块（第一个）加 bias，0o 块（第二个）无 bias
        assert torch.allclose(y[:, :4], torch.full((2, 4), 3.0))
        assert y[:, 4:].abs().max() == 0
        # SO3（p=None）标量块也加 bias
        lin2 = PerIrrepLinear(Irreps('4x0'), Irreps('4x0'))
        with torch.no_grad():
            lin2.weights.zero_()
            lin2.bias.copy_(torch.tensor([2.0]))
        assert torch.allclose(lin2(torch.zeros(1, 4)),
                              torch.full((1, 4), 2.0))

    @pytest.mark.equivariance
    def test_second_order_cross(self):
        """交叉二阶 ∂²L/∂x∂w 有限差分（权重方向 v）。"""
        torch.manual_seed(0)
        lin = PerIrrepLinear(ChanneledIrreps(CFG_A, 4),
                             ChanneledIrreps('8x0e+8x0o+8x1e+8x1o', 4))
        w0 = lin.weights.detach().clone()
        x = torch.randn(8, Irreps(CFG_A).dim * 4).requires_grad_(True)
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
        assert rel < 0.1, f"交叉二阶 rel={rel:.2e} (hv={hv}, fd={fd})"

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_equivariance_o3(self, dtype, name):
        """O(3) 等变：旋转 + 反演两路径（channel-mixed 扁平布局）。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        ir_in = Irreps(s)
        ir_out = Irreps('8x0e+8x0o+8x1e+8x1o' if name == 'A' else '8x0+8x1')
        C = 4
        lin = PerIrrepLinear(ChanneledIrreps(s, C),
                             ChanneledIrreps(str(ir_out), C)).to(dtype)
        x = torch.randn(4, ir_in.dim * C, dtype=dtype)
        for invert in (False, True):
            D_in = _o3_blocks(ir_in, invert=invert, dtype=dtype)
            D_out = _o3_blocks(ir_out, invert=invert, dtype=dtype)
            path1 = _rotate(lin(x), ir_out, C, D_out)
            path2 = lin(_rotate(x, ir_in, C, D_in))
            _assert_equiv(path1, path2, dtype,
                          f"PerIrrepLinear[{name}].invert={invert}")

    @pytest.mark.equivariance
    def test_vs_e3nn_true_parity(self):
        """对拍 e3nn o3.Linear（真 parity，不再全 e）。

        权重逐 (l,p) 块搬运：e3nn 归一化在 forward（1/√mul_in）→
        equitorch 块 = e3nn 块ᵀ/√mul_in；布局 ir_mul ↔ mul_ir。
        """
        import e3nn.o3
        torch.manual_seed(0)
        ir_in = Irreps(CFG_A)
        ir_out = Irreps('8x0e+8x0o+8x1e+8x1o')
        lin = PerIrrepLinear(ir_in, ir_out)
        # ⚠️ e3nn 构造不自动排序——必须传 equitorch 规范序字符串（o<e）
        ref = e3nn.o3.Linear(str(ir_in).replace(' ', ''),
                             str(ir_out).replace(' ', ''),
                             biases=True)  # biases=True：仅 0e 标量块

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

        with torch.no_grad():
            off = 0
            for mul_out, ir in ir_out:
                mul_in = ir_in.get_mul(ir.l, ir.p)
                s, e = lin.weight_offsets[str(ir)]
                blk = lin.weights[s:e].reshape(mul_out, mul_in)
                ref_w = ref.weight[off:off + mul_out * mul_in].reshape(
                    mul_in, mul_out)
                blk.copy_(ref_w.T / mul_in ** 0.5)
                off += mul_out * mul_in
            # bias：e3nn (8,)（0e 块 mul 8）逐输出 = equitorch (1,) 广播
            if lin.bias is not None:
                lin.bias.copy_(torch.tensor([0.7]))
                assert ref.bias.numel() == 8
                ref.bias.copy_(lin.bias)

        N = 6
        x = torch.randn(N, ir_in.dim, requires_grad=True)
        y = lin(x)
        x_ref = to_mul_ir(x.detach().clone().requires_grad_(True), ir_in, N)
        y_ref = to_ir_mul(ref(x_ref), ir_out, N)
        assert (y - y_ref).abs().max() < 1e-5, (y - y_ref).abs().max()
        g = torch.autograd.grad(y.sum(), x)[0]
        g_ref = to_ir_mul(torch.autograd.grad(y_ref.sum(), x_ref)[0], ir_in, N)
        assert (g - g_ref).abs().max() < 1e-5


# ---------------------------------------------------------------------------
# TensorProduct / FullTensorProduct（O3 CG parity 选择 p3 = p1·p2）
# ---------------------------------------------------------------------------

def _e3nn_tp_ref(base1, base2, base3, C, mode, base_paths):
    """e3nn TensorProduct 参考（真 parity 字符串，指令段序与 equitorch 一致）。"""
    import e3nn.o3
    expand2 = mode != 'uvu'
    expand3 = mode != 'uuw'

    def _s(ir):
        return str(ir) if ir.p is not None else f'{ir.l}e'

    s1 = '+'.join([f'{C}x{_s(ir)}' for mul, ir in base1 for _ in range(mul)])
    s2 = '+'.join([f'{C}x{_s(ir)}' for mul, ir in base2
                   for _ in range(mul)]) if expand2 else \
        '+'.join([f'1x{_s(ir)}' for _, ir in base2])
    s3 = '+'.join([f'{C}x{_s(ir)}' for mul, ir in base3
                   for _ in range(mul)]) if expand3 else \
        '+'.join([f'1x{_s(ir)}' for _, ir in base3])

    def _segs(base, expand):
        if not expand:
            return [(a, 0) for a in range(len(base))]
        return [(a, i) for a, (mul, ir) in enumerate(base)
                for i in range(mul)]

    segs1 = _segs(base1, True)
    segs2 = _segs(base2, expand2)
    segs3 = _segs(base3, expand3)
    path_set = set(base_paths)
    instr = []
    for I, (a1, _) in enumerate(segs1):
        for J, (a2, _) in enumerate(segs2):
            for K, (a3, _) in enumerate(segs3):
                if (a1, a2, a3) in path_set:
                    instr.append((I, J, K, mode, True))
    return e3nn.o3.TensorProduct(
        e3nn.o3.Irreps(s1), e3nn.o3.Irreps(s2), e3nn.o3.Irreps(s3),
        instr, irrep_normalization="component", path_normalization="element",
        shared_weights=True, internal_weights=False)


def _eqt_to_e3nn(x, base, C, N):
    """equitorch (N, D_base, C) → e3nn mul_ir（副本展开序 (i, r, m)）。"""
    out = []
    off = 0
    for mul, ir in base:
        d = ir.dim
        blk = x[:, off:off + mul * d, :].reshape(N, d, mul, C)
        blk = blk.permute(0, 2, 3, 1)
        out.append(blk.reshape(N, mul * C * d))
        off += mul * d
    return torch.cat(out, dim=1)


def _e3nn_to_eqt(x, base, C, N):
    out = []
    off = 0
    for mul, ir in base:
        d = ir.dim
        blk = x[:, off:off + mul * C * d].reshape(N, mul, C, d)
        blk = blk.permute(0, 3, 1, 2)
        out.append(blk.reshape(N, mul * d, C))
        off += mul * C * d
    return torch.cat(out, dim=1)


# 小 C 真 parity 配置（e3nn 段级指令可控规模）：base mul=1、C=2
P_IR = '2x0e + 2x0o + 2x1e + 2x1o'


class TestTensorProduct:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_construct_all_configs(self, name):
        s = ALL_CONFIGS[name]
        torch.manual_seed(0)
        tp = TensorProduct(_declare(Irreps(s), 16), _declare(Irreps(s), 16), _declare(Irreps(s), 16), mode='uuu')
        assert tp.C == 16
        assert tp.weight_numel > 0
        b = tp.irreps_in1_base
        x1 = torch.randn(3, b.dim, tp.C)
        x2 = torch.randn(3, b.dim, tp.C)
        y = tp(x1, x2)
        assert y.shape == x1.shape

    @pytest.mark.equivariance
    def test_cg_parity_selection(self):
        """O3 parity 选择：p3 = p1·p2（路径集合校验）。"""
        from equitorch.irreps.tensor_product import cg_couplings
        e = Irreps('1x0e')[0][1]
        o = Irreps('1x0o')[0][1]
        e1 = Irreps('1x1e')[0][1]
        o1 = Irreps('1x1o')[0][1]
        assert [str(x) for x in cg_couplings(e, e)] == ['0e']
        assert [str(x) for x in cg_couplings(e, o)] == ['0o']
        # l=1 ⊗ l=1 → l=0,1,2；parity 逐 l 为 p1·p2
        assert [str(x) for x in cg_couplings(e1, e1)] == ['0e', '1e', '2e']
        assert [str(x) for x in cg_couplings(e1, o1)] == ['0o', '1o', '2o']
        assert [str(x) for x in cg_couplings(o1, e1)] == ['0o', '1o', '2o']
        assert [str(x) for x in cg_couplings(o1, o1)] == ['0e', '1e', '2e']

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_equivariance_o3(self, dtype, name):
        """O(3) 等变（旋转 + 反演）：TP 输出块按 p3=p1·p2 变换。"""
        torch.manual_seed(0)
        C = 2 if name == 'A' else 4
        # 真 parity 用小 mul（C=2）；SO3 用 C=4 控制指令规模
        tp_ir = '2x0e+2x0o+2x1e+2x1o' if name == 'A' else '4x0+4x1+4x2'
        tp = TensorProduct(_declare(Irreps(tp_ir), C), _declare(Irreps(tp_ir), C), _declare(Irreps(tp_ir), C),
                           mode='uuu').to(dtype)
        ir_base = tp.irreps_in1_base
        x1 = torch.randn(4, ir_base.dim, C, dtype=dtype)
        x2 = torch.randn(4, ir_base.dim, C, dtype=dtype)
        for invert in (False, True):
            D = _o3_blocks(ir_base, invert=invert, dtype=dtype)
            path1 = _rotate(tp(x1, x2), ir_base, C, D)
            path2 = tp(_rotate(x1, ir_base, C, D), _rotate(x2, ir_base, C, D))
            _assert_equiv_tol(path1, path2, dtype, TP_EQ_TOL[dtype],
                              f"TensorProduct[{name}].invert={invert}")

    @pytest.mark.equivariance
    def test_vs_e3nn_true_parity_uuu(self):
        """对拍 e3nn（真 parity）：uuu 全默认 paths（小 C）。"""
        torch.manual_seed(0)
        ir = Irreps(P_IR)
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(ir, 2), mode='uuu')
        b = tp.irreps_in1_base
        ref = _e3nn_tp_ref(b, b, b, 2, 'uuu', tp.paths)
        assert ref.weight_numel == tp.backend.weight_numel
        N = 4
        x1 = torch.randn(N, b.dim, 2)
        x2 = torch.randn(N, b.dim, 2)
        y = tp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b, 2, N), _eqt_to_e3nn(x2, b, 2, N),
                    tp.weights.t().reshape(-1))
        assert_equivariant(y,_e3nn_to_eqt(y_ref,b,2,N),atol=2e-6,rtol=0)

    @pytest.mark.equivariance
    def test_vs_e3nn_true_parity_u1u_uu1(self):
        """对拍 e3nn（真 parity）：u1u（uvu）与 uu1（uuw）paths 子集。"""
        torch.manual_seed(0)
        in1 = Irreps(P_IR)
        in2 = Irreps('1x0o + 1x1o')
        out1 = Irreps(P_IR)
        # u1u：paths（base 块序 0e,0o,1e,1o）
        p_u1u = [(0, 0, 1), (1, 1, 2), (3, 0, 2), (2, 1, 1)]
        tp = TensorProduct(_declare(in1, 2), _declare(in2, 1), _declare(out1, 2), mode='u1u', paths=p_u1u)
        b1, b2 = tp.irreps_in1_base, tp.irreps_in2_base
        ref = _e3nn_tp_ref(b1, b2, b1, 2, 'uvu', p_u1u)
        N = 4
        x1 = torch.randn(N, b1.dim, 2)
        x2 = torch.randn(N, b2.dim)  # u1u in2 无 channel
        y = tp(x1, x2[..., None])
        y_ref = ref(_eqt_to_e3nn(x1, b1, 2, N), x2,
                    tp.weights.t().reshape(-1))
        assert_equivariant(y,_e3nn_to_eqt(y_ref,b1,2,N),atol=2e-6,rtol=0)

        # uu1：out 单通道 0o（合法耦合：0o⊗0e、1o⊗1e）
        out3 = Irreps('1x0o')
        p_uu1 = [(1, 0, 0), (3, 2, 0)]
        tp2 = TensorProduct(_declare(in1, 2), _declare(in1, 2), out3, mode='uu1', paths=p_uu1)
        ref2 = _e3nn_tp_ref(b1, b1, Irreps('1x0o'), 2, 'uuw', p_uu1)
        y2 = tp2(x1, x1)
        y2_ref = ref2(_eqt_to_e3nn(x1, b1, 2, N), _eqt_to_e3nn(x1, b1, 2, N),
                      tp2.weights.t().reshape(-1))
        assert_equivariant(y2,y2_ref,atol=2e-6,rtol=0)

    @pytest.mark.equivariance
    def test_second_order_cross(self):
        """交叉二阶 ∂²L/∂x1∂w 有限差分（真 parity 配置）。"""
        torch.manual_seed(0)
        ir = Irreps(P_IR)
        tp = TensorProduct(_declare(ir, 2), _declare(ir, 2), _declare(ir, 2), mode='uuu')
        w0 = tp.weights.detach().clone()
        x1 = torch.randn(6, tp.irreps_in1_base.dim, tp.C).requires_grad_(True)
        x2 = torch.randn(6, tp.irreps_in2_base.dim, tp.C)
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
        assert rel < 0.1, f"TP 交叉二阶 rel={rel:.2e}"


class TestFullTensorProduct:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_equivariance_o3(self, dtype, name):
        """FullTP（无权重）O(3) 等变：输出段按段 parity 变换。"""
        torch.manual_seed(0)
        ir_t = '4x0e+4x0o+4x1e+4x1o' if name == 'A' else '8x0+4x1+4x2'
        ftp = FullTensorProduct(_declare(Irreps(ir_t), 4), _declare(Irreps(ir_t), 4),
                                mode='uuu').to(dtype)
        C = ftp.C
        b1 = ftp.irreps_in1_base
        x1 = torch.randn(4, b1.dim, C, dtype=dtype)
        x2 = torch.randn(4, b1.dim, C, dtype=dtype)
        for invert in (False, True):
            D = _o3_blocks(b1, invert=invert, dtype=dtype)
            # 输出 = ir_mul 合并布局（06 §1）：按 irreps_out 块旋转
            Dout = _o3_blocks(ftp.irreps_out, invert=invert, dtype=dtype)
            path1 = _rotate_blocks(ftp(x1, x2), ftp.irreps_out, C, Dout)
            path2 = ftp(_rotate(x1, b1, C, D), _rotate(x2, b1, C, D))
            _assert_equiv_tol(path1, path2, dtype, TP_EQ_TOL[dtype],
                              f"FullTensorProduct[{name}].invert={invert}")

    @pytest.mark.equivariance
    def test_vs_e3nn_true_parity(self):
        """对拍 e3nn NequIP 式逐段指令（真 parity，无权重）。"""
        import e3nn.o3
        from equitorch.irreps.tensor_product import cg_couplings
        torch.manual_seed(0)
        ir_t = Irreps(P_IR)
        ftp = FullTensorProduct(_declare(ir_t, 2), _declare(ir_t, 2), mode='uuu')
        C = ftp.C
        b1 = ftp.irreps_in1_base
        s1 = '+'.join([f'{C}x{ir}' for mul, ir in b1 for _ in range(mul)])
        ir1 = e3nn.o3.Irreps(s1)
        # 指令从 _expand_paths 动态构造（段序 = FullTP (l,p) 有序，2026-08-12）
        instr = []
        out_ir = []
        for (I, J, K, ir_out, _) in ftp._expand_paths:
            instr.append((I, J, K, 'uuu', False))
            out_ir.append(ir_out)
        out_e = e3nn.o3.Irreps('+'.join(f'{C}x{irC}' for irC in out_ir))
        ref = e3nn.o3.TensorProduct(ir1, ir1, out_e, instr,
                                    irrep_normalization="component",
                                    path_normalization="element",
                                    shared_weights=True, internal_weights=True)
        out_dims = [path.irreps[2].dim for path in ftp.plan.copy_paths]
        assert len(out_ir) == len(out_dims)
        assert sum(out_dims) == ftp.irreps_out.dim
        N = 4
        x1 = torch.randn(N, b1.dim, C)
        x2 = torch.randn(N, b1.dim, C)
        y = ftp(x1, x2)
        y_ref = ref(_eqt_to_e3nn(x1, b1, C, N), _eqt_to_e3nn(x2, b1, C, N))
        # 输出 = ir_mul 合并布局：e3nn 段序输出组内合并后与 y 比较
        seg_out = []
        off = 0
        for d in out_dims:
            seg_out.append(y_ref[:, off:off + C * d].reshape(N, C, d)
                           .permute(0, 2, 1))
            off += C * d
        y_ref_merged = torch.cat(seg_out, dim=1)[:, ftp._merge_expand, :]
        assert_equivariant(y,y_ref_merged,atol=2e-6,rtol=0)


def _rotate_blocks(x, irreps, C, D_blocks):
    """ir_mul 合并布局（块 (mul, ir)，块内 (m, sub) 展平）逐块旋转。"""
    N = x.shape[0]
    out = []
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = x[:, off:off + mul * d, :].reshape(N, d, mul, C)
        blk = torch.einsum('nmsc,lm->nlsc', blk, D_blocks[str(ir)])
        out.append(blk.reshape(N, mul * d, C))
        off += mul * d
    return torch.cat(out, dim=1)


def _rotate_segments(x, ir_list, C, D_blocks):
    """FullTP 段序输出（每段 (d, C)）逐段旋转。"""
    N = x.shape[0]
    out = []
    off = 0
    for ir in ir_list:
        d = ir.dim
        blk = x[:, off:off + d, :].reshape(N, d, C)
        blk = torch.einsum('nmd,lm->nld', blk, D_blocks[str(ir)])
        out.append(blk.reshape(N, d, C))
        off += d
    return torch.cat(out, dim=1)


# ---------------------------------------------------------------------------
# TensorDot / TensorNorm（无权重 0e 自耦合，O(3) 不变输出）
# ---------------------------------------------------------------------------

class TestTensorDotTensorNorm:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_manual(self, name):
        """逐块模方收缩手动对拍（3D 布局 (N, D, C)）。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 3
        for cls, divided in ((TensorDot, False), (TensorNorm, True)):
            td = cls(ChanneledIrreps(s, C))
            x = torch.randn(4, Irreps(s).dim, C)
            y = td(x) if divided else td(x, x)
            assert y.shape == (4, td.K, C)
            # 手动：逐 (l,p) 块 Σ_m x²（块内 (m, i, r)）
            off = 0
            outs = []
            for mul, ir in Irreps(s):
                d = ir.dim
                blk = x[:, off:off + mul * d, :].reshape(4, d, mul, C)
                z = (blk ** 2).sum(dim=1).reshape(4, mul, C)
                if divided:
                    z = z / math.sqrt(2 * ir.l + 1)
                outs.append(z)
                off += mul * d
            y_man = torch.cat(outs, dim=1)
            assert (y - y_man).abs().max() < 1e-5

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_o3_invariance(self, dtype, name):
        """输出为标量（0e 自耦合）→ O(3) 不变（旋转/反演输入输出不变）。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 3
        td = TensorNorm(ChanneledIrreps(s, C)).to(dtype)
        ir = Irreps(s)
        x = torch.randn(4, ir.dim, C, dtype=dtype)
        y = td(x)
        for invert in (False, True):
            D = _o3_blocks(ir, invert=invert, dtype=dtype)
            y2 = td(_rotate(x, ir, C, D))
            _assert_equiv(y2, y, dtype,
                          f"TensorNorm[{name}].invert={invert}")

    @pytest.mark.equivariance
    def test_gradient_fd(self):
        """反向有限差分（TensorDot 非线性于 x）。"""
        from equitorch.tests.utils import finite_difference_check
        torch.manual_seed(0)
        td = TensorDot(ChanneledIrreps(CFG_A, 3))
        x = torch.randn(5, Irreps(CFG_A).dim, 3)
        finite_difference_check(lambda a, _: td(a, a), x, tol=0.1,
                                name='TensorDot')


# ---------------------------------------------------------------------------
# Gate / ScalarActivation / SwiGLU
# ---------------------------------------------------------------------------

class TestGate:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_manual(self, name):
        """逐 (mul, channel) 门乘手动对拍（true-mul 3D 布局，D=Σμ·d）。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 4
        gate = Gate(torch.sigmoid, ChanneledIrreps(s, C))
        ir = Irreps(s)
        # 门数 = Σ 真 mul；gated (N, D_true, C)，gates (N, Σμ, C)
        num_g = sum(m for m, _ in ir)
        gated = torch.randn(4, ir.dim, C)
        gates = torch.randn(4, num_g, C)
        y = gate(gated, gates)
        off = 0
        goff = 0
        outs = []
        for mul, irr in ir:
            d = irr.dim
            gv = torch.sigmoid(gates[:, goff:goff + mul, :])
            blk = gated[:, off:off + mul * d, :].reshape(4, d, mul, C)
            yb = (blk * gv.unsqueeze(-3)).reshape(4, mul * d, C)
            outs.append(yb)
            off += mul * d
            goff += mul
        y_man = torch.cat(outs, dim=1)
        assert (y - y_man).abs().max() < 1e-5

    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_manual_base_mul_layout(self, name):
        """base-mul 3D 布局（TP 输出约定）：D=Σ(mul/C)·d、门数=Σ(mul/C)。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 4

        ir = Irreps(s)
        bmul = [m // C for m, _ in ir]
        base = Irreps([(m, irrep) for m, (_, irrep) in zip(bmul, ir)])
        gate = Gate(torch.sigmoid, ChanneledIrreps(base, C))
        D_base = sum(b * irr.dim for b, (_, irr) in zip(bmul, ir))
        gated = torch.randn(4, D_base, C)
        gates = torch.randn(4, sum(bmul), C)
        y = gate(gated, gates)
        off = 0
        goff = 0
        outs = []
        for b, (mul, irr) in zip(bmul, ir):
            d = irr.dim
            gv = torch.sigmoid(gates[:, goff:goff + b, :])
            blk = gated[:, off:off + b * d, :].reshape(4, d, b, C)
            yb = (blk * gv.unsqueeze(-3)).reshape(4, b * d, C)
            outs.append(yb)
            off += b * d
            goff += b
        assert (y - torch.cat(outs, dim=1)).abs().max() < 1e-5

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_equivariance_o3(self, dtype, name):
        """Gate 逐通道标量乘 → 与任意 O(3) 线性作用交换。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 4
        ir = Irreps(s)
        gate = Gate(torch.sigmoid, ChanneledIrreps(s, C)).to(dtype)
        gated = torch.randn(4, ir.dim, C, dtype=dtype)
        gates = torch.randn(4, sum(m for m, _ in ir), C, dtype=dtype)
        for invert in (False, True):
            D = _o3_blocks(ir, invert=invert, dtype=dtype)
            path1 = _rotate(gate(gated, gates), ir, C, D)
            path2 = gate(_rotate(gated, ir, C, D), gates)
            _assert_equiv(path1, path2, dtype,
                          f"Gate[{name}].invert={invert}")

    @pytest.mark.equivariance
    def test_gradient_fd(self):
        from equitorch.tests.utils import finite_difference_check
        torch.manual_seed(0)
        gate = Gate(torch.sigmoid, ChanneledIrreps(CFG_A, 4))
        ir = Irreps(CFG_A)
        gated = torch.randn(4, ir.dim, 4)
        gates = torch.randn(4, sum(m for m, _ in ir), 4)
        finite_difference_check(lambda g2, _: gate(gated, g2), gates,
                                tol=0.1, name='Gate')

    @pytest.mark.equivariance
    def test_scalar_activation_swiglu_no_irreps(self):
        """ScalarActivation/SwiGLU 无 irreps 接口（标量逐元素）。"""
        act = ScalarActivation(torch.nn.SiLU())
        x = torch.randn(6, 10)
        assert (act(x) - torch.nn.functional.silu(x)).abs().max() < 1e-6
        sw = SwiGLU()
        x2 = torch.randn(6, 20)
        a, b = x2.chunk(2, dim=-1)
        assert (sw(x2) - torch.nn.functional.silu(a) * b).abs().max() < 1e-6


# ---------------------------------------------------------------------------
# EquivariantNorm（逐 (l,p) 块统计量）
# ---------------------------------------------------------------------------

class TestEquivariantNorm:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_per_irrep_stats(self, name):
        """layer_rms + per_irrep：每 (l,p) 块 RMS=1（3D 布局）。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 4
        norm = EquivariantNorm(ChanneledIrreps(s, C), kind='layer_rms',
                               aggregation='per_irrep', affine=False)
        x = torch.randn(6, Irreps(s).dim, C) + 2.0
        y = norm(x)
        # 逐块 RMS ≈ 1（块 (d, mul·C)）
        off = 0
        for mul, ir in Irreps(s):
            d = ir.dim
            blk = y[:, off:off + mul * d, :].reshape(6, mul * d * C)
            rms = blk.pow(2).mean(1).sqrt().mean().item()
            assert abs(rms - 1.0) < 1e-3, f"{ir}: rms={rms:.5f}"
            off += mul * d

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_equivariance_o3(self, dtype, name):
        """归一化统计量 O(3) 不变（平方统计）→ 输出同输入变换。"""
        torch.manual_seed(0)
        s = ALL_CONFIGS[name]
        C = 4
        ir = Irreps(s)
        norm = EquivariantNorm(ChanneledIrreps(s, C), kind='layer_rms',
                               aggregation='per_irrep', affine=False).to(dtype)
        x = torch.randn(5, ir.dim, C, dtype=dtype)
        for invert in (False, True):
            D = _o3_blocks(ir, invert=invert, dtype=dtype)
            path1 = _rotate(norm(x), ir, C, D)
            path2 = norm(_rotate(x, ir, C, D))
            _assert_equiv(path1, path2, dtype,
                          f"EquivariantNorm[{name}].invert={invert}")

    @pytest.mark.equivariance
    def test_gradient_fd(self):
        from equitorch.tests.utils import finite_difference_check
        torch.manual_seed(0)
        norm = EquivariantNorm(ChanneledIrreps(CFG_A, 4), kind='layer_rms',
                               aggregation='per_irrep', affine=True)
        x = torch.randn(5, Irreps(CFG_A).dim, 4)
        finite_difference_check(lambda a, _: norm(a), x, tol=0.15,
                                name='EquivariantNorm')


# ---------------------------------------------------------------------------
# SphericalHarmonics（p_out = p_in^l，O(3) 等变）
# ---------------------------------------------------------------------------

class TestSphericalHarmonicsO3:
    @pytest.mark.equivariance
    def test_parity_labels(self):
        """o3_irreps parity = (-1)^l；so3_irreps 无 parity（2026-08-10 接口：
        不允许指定 p_in）。"""
        sh = SphericalHarmonics(l_max=3)
        assert str(sh.o3_irreps) == '1x0e + 1x1o + 1x2e + 1x3o'
        assert str(sh.so3_irreps) == '1x0 + 1x1 + 1x2 + 1x3'

    @pytest.mark.equivariance
    def test_vs_e3nn_module_labels(self):
        """与 e3nn SphericalHarmonics（输入 1o 位置向量）parity 标签对拍。"""
        from e3nn.o3 import SphericalHarmonics as E3SH
        sh = SphericalHarmonics(l_max=3)
        e3 = E3SH([0, 1, 2, 3], True, "component", "1o")
        e3_parities = [ir.p for _, ir in e3.irreps_out]
        assert [ir.p for _, ir in sh.o3_irreps] == e3_parities

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    def test_equivariance_o3(self, dtype):
        """旋转 + 反演两路径（输出 parity = (-1)^l）。"""
        torch.manual_seed(0)
        sh = SphericalHarmonics(l_max=3)
        r = torch.randn(8, 3, dtype=dtype)
        r = r / r.norm(dim=-1, keepdim=True)
        ang = (0.7, 1.2, 0.3)
        a, b, g = ang
        Rz = torch.tensor([[math.cos(a), -math.sin(a), 0],
                           [math.sin(a), math.cos(a), 0],
                           [0, 0, 1]], dtype=dtype)
        Ry = torch.tensor([[math.cos(b), 0, math.sin(b)],
                           [0, 1, 0],
                           [-math.sin(b), 0, math.cos(b)]], dtype=dtype)
        Rg = torch.tensor([[math.cos(g), -math.sin(g), 0],
                           [math.sin(g), math.cos(g), 0],
                           [0, 0, 1]], dtype=dtype)
        R = Rz @ Ry @ Rg
        ang_t = (torch.tensor([a], dtype=dtype),
                 torch.tensor([b], dtype=dtype),
                 torch.tensor([g], dtype=dtype))
        y = sh(r)
        yr = sh(r @ R.T)
        for l in range(4):
            sl = slice(l * l, l * l + 2 * l + 1)
            d = 2 * l + 1
            ir = Irreps(f'1x{l}{"e" if l % 2 == 0 else "o"}')
            D = RepresentationMatrix(ir).from_eulers(
                *ang_t).squeeze(0).reshape(d, d)
            path1 = _rotate(y[..., sl], ir, 1, {str(ir[0][1]): D})
            path2 = yr[..., sl]
            _assert_equiv(path1, path2, dtype, f"SH rot l={l}")
            # 反演：Y^l(-r) = (-1)^l·Y^l(r)
            path1 = ((-1.0) ** l) * y[..., sl]
            path2 = sh(-r)[..., sl]
            _assert_equiv(path1, path2, dtype, f"SH inv l={l}")

    @pytest.mark.equivariance
    def test_vs_e3nn_values(self):
        """数值对拍 e3nn SH（component 归一，输入 odd 向量）逐 l 块。"""
        from e3nn.o3 import SphericalHarmonics as E3SH
        torch.manual_seed(0)
        r = torch.randn(100, 3)
        r = r / r.norm(dim=-1, keepdim=True)
        r_yzx = r[:, [1, 2, 0]]
        sh = SphericalHarmonics(l_max=3)
        y = sh(r)
        for l in range(4):
            e3 = E3SH([l], True, "component", "1o")
            d = (y[..., l * l: l * l + 2 * l + 1] - e3(r_yzx)).abs().max().item()
            assert d < 1e-5, f"l={l}: {d:.2e}"


# ---------------------------------------------------------------------------
# RepresentationMatrix / RepresentationAction（O3 det=-1 odd 翻转）
# ---------------------------------------------------------------------------

class TestRepresentationO3:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_dual_parity_layout(self, name):
        """D_flat 每 (l,p) 一块（双 parity 同 l 不合并）。"""
        s = ALL_CONFIGS[name]
        ir = Irreps(s)
        D = RepresentationMatrix(ir).from_eulers(
            torch.tensor([0.5]), torch.tensor([1.0]), torch.tensor([1.5]))
        expect = sum(d * d for _, irr in ir for d in [irr.dim])
        assert D.shape[-1] == expect
        # 逐块正交 + 与动作一致
        act = RepresentationAction(ir)
        x = torch.randn(3, ir.dim)
        y = act(x, rep=D.squeeze(0))
        assert y.shape == x.shape
        if name == 'A':
            # 同 l 双 parity 块值相等（D^l 相同，parity 只影响 det=-1 翻转）
            Df = D.squeeze(0)
            blk0o = Df[0:1]
            blk0e = Df[1:2]
            blk1o = Df[2:11]
            blk1e = Df[11:20]
            assert (blk0o - blk0e).abs().max() < 1e-6
            assert (blk1o - blk1e).abs().max() < 1e-6

    @pytest.mark.equivariance
    def test_from_matrix_o3(self):
        """from_matrix：det=+1 与 from_eulers 一致；det=-1 odd 块翻转。"""
        ir = Irreps(CFG_A)
        a, b, g = 0.7, 1.2, 0.3
        Rz = torch.tensor([[math.cos(a), -math.sin(a), 0],
                           [math.sin(a), math.cos(a), 0], [0, 0, 1.]])
        Ry = torch.tensor([[math.cos(b), 0, math.sin(b)],
                           [0, 1, 0], [-math.sin(b), 0, math.cos(b)]])
        Rg = torch.tensor([[math.cos(g), -math.sin(g), 0],
                           [math.sin(g), math.cos(g), 0], [0, 0, 1.]])
        Rrot = Rz @ Ry @ Rg
        D_eul = RepresentationMatrix(ir).from_eulers(
            torch.tensor([a]), torch.tensor([b]), torch.tensor([g]))
        D_mat = RepresentationMatrix(ir).from_matrix(Rrot.unsqueeze(0))
        assert (D_eul - D_mat).abs().max() < 1e-5
        # 反演：ρ(-I) = p·I 逐块
        D_inv = RepresentationMatrix(ir).from_matrix(
            -torch.eye(3).unsqueeze(0)).squeeze(0)
        blocks = []
        off = 0
        for mul, irr in ir:
            d = irr.dim
            blocks.append(torch.eye(d) * (irr.p if irr.p == -1 else 1.0))
            off += d * d
        expect = torch.cat([blk.reshape(-1) for blk in blocks])
        assert (D_inv - expect).abs().max() < 1e-5
        # 群同态：ρ(g1·g2) == ρ(g1)·ρ(g2)（g2 为反演）
        Dg1 = RepresentationMatrix(ir).from_matrix(Rrot.unsqueeze(0)).squeeze(0)
        Dg2 = RepresentationMatrix(ir).from_matrix(
            -torch.eye(3).unsqueeze(0)).squeeze(0)
        Dg1g2 = RepresentationMatrix(ir).from_matrix(
            (Rrot @ -torch.eye(3)).unsqueeze(0)).squeeze(0)
        D1 = _flat_dense(Dg1, ir)
        D2 = _flat_dense(Dg2, ir)
        D12 = _flat_dense(Dg1g2, ir)
        assert (D12 - D1 @ D2).abs().max() < 1e-5

    @pytest.mark.equivariance
    @pytest.mark.parametrize('dtype', DTYPES)
    def test_action_o3(self, dtype):
        """Call the actual Action for nontrivial channels and parity blocks."""
        torch.manual_seed(0)
        ir = Irreps(CFG_A)
        x = torch.randn(4, ir.dim, 3, dtype=dtype)
        action = RepresentationAction((ir, 3))
        for invert in (False, True):
            D = _o3_blocks(ir, invert=invert, dtype=dtype)
            flat = torch.cat([D[str(block)].reshape(-1) for _, block in ir])
            xr = action(x, rep=flat)
            _assert_equiv(xr, _rotate(x, ir, 3, D), dtype, 'Action vs explicit blocks')
            Dt = {k: v.transpose(-1, -2) for k, v in D.items()}
            flat_t = torch.cat([Dt[str(block)].reshape(-1) for _, block in ir])
            xback = action(xr, rep=flat_t)
            _assert_equiv(xback, x, dtype, f"Action[{invert}]")

    @pytest.mark.equivariance
    def test_wigner_d_dual_parity(self):
        """WignerD irreps 逐 (l,p) 块（双 parity 不合并，2026-08-10 修复）。"""
        ir = Irreps(CFG_A)
        calc = WignerD(lmax=ir.lmax, irreps=ir)
        q = torch.tensor([[1.0, 0, 0, 0]])
        D = calc(q)
        assert D.shape[-1] == sum(d * d for _, irr in ir
                                  for d in [irr.dim])
        # 恒等四元数 → 单位块对角
        Dd = _flat_dense(D.squeeze(0), ir)
        assert (Dd - torch.eye(ir.dim)).abs().max() < 1e-6
        # l=1 块 = 旋转矩阵（yzx 行序）；l=0 块恒等
        qr = torch.tensor([[0.9238795, 0.0, 0.0, 0.3826834]])  # 45° z
        D45 = calc(qr).squeeze(0)
        l1_blk = D45[2:11].reshape(3, 3)
        R45 = torch.tensor([[0.70710678, -0.70710678, 0.],
                            [0.70710678, 0.70710678, 0.], [0., 0., 1.]])
        # equitorch yzx 槽序 [y,z,x] ↔ 欧氏 [x,y,z]：R = D[[2,0,1]][:,[2,0,1]]
        assert (l1_blk[[2, 0, 1]][:, [2, 0, 1]] - R45).abs().max() < 1e-4
        assert torch.eye(1)[0, 0] == D45[0]  # 0o 块恒等


def _flat_dense(D_flat, irreps):
    """摊平 → 稠密块对角（mul 广播，ir_mul 布局）。"""
    total = irreps.dim
    D = torch.zeros(*D_flat.shape[:-1], total, total,
                    dtype=D_flat.dtype, device=D_flat.device)
    off = 0
    start = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = D_flat[..., off:off + d * d].reshape(*D_flat.shape[:-1], d, d)
        for j in range(mul):
            for m1 in range(d):
                row = start + m1 * mul + j
                for m2 in range(d):
                    col = start + m2 * mul + j
                    D[..., row, col] = blk[..., m1, m2]
        off += d * d
        start += mul * d
    return D


# ---------------------------------------------------------------------------
# SplitIrreps / Separable（(l,p) 块边界）
# ---------------------------------------------------------------------------

class TestSplitSeparable:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_split_boundaries(self, name):
        """split 边界 = 逐 (l,p) 块（排序后序）。"""
        s = ALL_CONFIGS[name]
        ir = Irreps(s)
        n_blocks = len(ir)
        split = SplitIrreps((ir, 5), [n_blocks // 2, -1])
        x = torch.randn(3, ir.dim, 5)
        parts = split(x)
        expect0 = sum(m * irr.dim for m, irr in
                      list(ir)[:n_blocks // 2])
        assert parts[0].shape == (3, expect0, 5)
        assert torch.cat(parts, dim=1).shape == x.shape
        # 与手动切片一致
        assert (parts[0] - x[:, :expect0]).abs().max() == 0

    @pytest.mark.equivariance
    def test_separable_parity(self):
        """0e allows SiLU; 0o requires an odd activation such as tanh."""
        torch.manual_seed(0)
        ir = Irreps(CFG_A)
        sep = Separable((ir, 4), [1, 1, 2],
                        [torch.nn.SiLU(), torch.nn.Tanh(), torch.nn.Identity()])
        x = torch.randn(3, ir.dim, 4)
        y = sep(x)
        first, second = ir.irrep_segments()[:2]
        torch.testing.assert_close(y[:, first[0]:first[1]],
                                   torch.nn.functional.silu(x[:, first[0]:first[1]]))
        torch.testing.assert_close(y[:, second[0]:second[1]],
                                   torch.tanh(x[:, second[0]:second[1]]))
        for invert in (False, True):
            matrices = _o3_blocks(ir, invert=invert)
            _assert_equiv(sep(_rotate(x, ir, 4, matrices)),
                          _rotate(y, ir, 4, matrices), x.dtype, 'Separable')


# ---------------------------------------------------------------------------
# SO3ToSO2 / SO2ToSO3 / ToEuc / FromEuc（parity 标签丢弃，index 重映射）
# ---------------------------------------------------------------------------

class TestSO3SO2Remap:
    @pytest.mark.equivariance
    @pytest.mark.parametrize('name', ['A', 'C'])
    def test_roundtrip_parity(self, name):
        """SO3→SO2→SO3 与 ToEuc→FromEuc 恒等（双 parity 输入，3D 布局）。"""
        s = ALL_CONFIGS[name]
        ir = Irreps(s)
        C = 3
        # SO2 侧 |m| 累计重数：m=0: Σμ_l, m=1: Σ_{l≥1}μ_l
        muls = {}
        for mul, irr in ir:
            for m in range(irr.l + 1):
                muls[m] = muls.get(m, 0) + mul
        so2_s = '+'.join(f'{v}x{k}' for k, v in sorted(muls.items()))
        from equitorch.irreps.o2 import SO2RealIrreps
        so2 = SO2RealIrreps(so2_s)
        fwd = SO3ToSO2(ChanneledIrreps(s, C), ChanneledIrreps(so2, C))
        bwd = SO2ToSO3(ChanneledIrreps(so2, C), ChanneledIrreps(s, C))
        x = torch.randn(4, ir.dim, C)
        x2 = fwd(x)
        assert x2.shape == (4, so2.dim, C)
        x3 = bwd(x2)
        assert (x3 - x).abs().max() < 1e-6
        # ToEuc/FromEuc（l=1 块分量重排）
        te = ToEuc(ChanneledIrreps(s, C))
        fe = FromEuc(ChanneledIrreps(s, C))
        assert (fe(te(x)) - x).abs().max() < 1e-6


# ---------------------------------------------------------------------------
# 标注"不适用"的原语（无 irreps / 标量 / 纯图聚合）
# ---------------------------------------------------------------------------

class TestNotApplicable:
    """以下原语不接收 Irreps（或与 parity 无关）——标注不适用，冒烟即可。"""

    @pytest.mark.equivariance
    def test_scatter_no_irreps(self):
        """ScatterSum/ScatterSoftmax：纯图聚合，(E, dim) 特征与 irreps 无关。"""
        from equitorch import ScatterSum, ScatterSoftmax
        ei = torch.tensor([[0, 1, 2], [0, 0, 1]])
        x = torch.randn(3, 16)          # 任意特征维（含 parity 特征）
        y = ScatterSum()(x, ei, num_nodes=3)
        assert y.shape == (3, 16)
        s = ScatterSoftmax()(torch.randn(3), ei, num_nodes=3)
        assert s.shape == (3,)

    @pytest.mark.equivariance
    def test_radial_cutoff_no_irreps(self):
        """RadialBasis/CutoffEnvelope 族：标量函数，无 irreps 接口。"""
        from equitorch import (RadialBasis, PolynomialCutoff,
                         C3Cutoff, CosineCutoff)
        rb = RadialBasis(6, 5.0, 'bessel_sin')
        r = torch.linspace(0.1, 5.0, 8)
        assert rb(r).shape == (8, 6)
        # 4 个 cutoff 类：纯权重函数，任意形状标量→同形状；r_max 参数可用
        for cls in (PolynomialCutoff, C3Cutoff, CosineCutoff):
            env = cls(r_max=5.0)
            w = env(r)
            assert w.shape == r.shape and torch.isfinite(w).all()
            assert w[-1].abs() < 1e-6  # r=r_cut → 0
            assert (w[0] - 1.0).abs() < 1e-3  # r→0 → 1
        # 乘法由调用方组合（纯权重）
        env = PolynomialCutoff(5.0)
        assert (rb(r) * env(r).unsqueeze(-1) - rb(r) * env(r).unsqueeze(-1)
                ).abs().max() < 1e-6

    @pytest.mark.equivariance
    def test_so2_linear_no_irreps(self):
        """SO2Linear：m 级真 mul 接口，无 (l,p) 概念。"""
        from equitorch import SO2Linear
        lin = SO2Linear(ChanneledIrreps(SO2RealIrreps([(mu, m) for m, mu in enumerate((4, *(3,))) if mu > 0]), 2), ChanneledIrreps(SO2RealIrreps([(mu, m) for m, mu in enumerate((4, *(3,))) if mu > 0]), 2))
        x = torch.randn(3, 4 + 2 * 3, 2)
        y = lin(x)
        assert y.shape == x.shape

    @pytest.mark.equivariance
    def test_gradient_output_irrelevant(self):
        """GradientOutput：力学梯度算子，无 irreps 接口（冒烟构造）。"""
        from equitorch import GradientOutput

        go = GradientOutput(keys=['pos'])
        data = {'energy': torch.randn(3, requires_grad=True),
                'pos': torch.randn(3, 3, requires_grad=True)}
        # 调用方前向（写 total_energy），再求梯度
        data['total_energy'] = data['energy'].sum() + data['pos'].sum()
        out = go(data)
        assert 'grad_pos' in out
        assert out['grad_pos'].shape == (3, 3)
