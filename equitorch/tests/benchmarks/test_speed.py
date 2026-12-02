"""Speed benchmarks — 规范：equitorch 编译最快变体 vs 参考 eager-or-compile 最快。

00-conventions.md §速度协议：10x warmup 平均，ratio = equitorch/参考 ≤ 1/0.7 ≈ 1.43。
GPU 专属（速度协议针对 GPU 后端）；无 CUDA 时跳过。
"""

from equitorch.tests.utils.tensor_product_helpers import _declare

import time
import math
import torch
import pytest
from equitorch import (Irreps, SphericalHarmonics, PerIrrepLinear,
                 TensorProduct, RadialBasis)
from equitorch.core.wigner_d import WignerD

HAS_CUDA = torch.cuda.is_available()
DEV = 'cuda' if HAS_CUDA else 'cpu'

WARMUP = 50   # fused_tp 首次调用有 kernel 编译/autotune 开销，需充分 warmup
ITERS = 100


@pytest.fixture(autouse=True)
def float32_benchmark_context():
    """Use the declared f32 protocol with an independent compiler cache."""
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float32)
    torch._dynamo.reset()
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def benchmark(fn, *args, backward=False, **kw):
    """Return average ms per call（forward 或 forward+backward）。

    04 号文档 §10：warmup 与计时均含反向（loss.sum().backward()）。
    """
    for _ in range(WARMUP):
        if HAS_CUDA:
            torch.compiler.cudagraph_mark_step_begin()
        out = fn(*args, **kw)
        if backward:
            out.sum().backward()
    if HAS_CUDA:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(ITERS):
        if HAS_CUDA:
            torch.compiler.cudagraph_mark_step_begin()
        out = fn(*args, **kw)
        if backward:
            out.sum().backward()
    if HAS_CUDA:
        torch.cuda.synchronize()
    return (time.perf_counter() - t0) / ITERS * 1000


def ratio_check(our_ms, ref_ms, name, limit=0.7):
    """ratio = our/ref。我们不比参考慢 1/0.7 ≈ 1.43 倍（<1 = 更快）。"""
    r = our_ms / ref_ms
    print(f"  {name}: equitorch={our_ms:.2f}ms, ref={ref_ms:.2f}ms, ratio={r:.2f}")
    assert r <= 1 / limit, f"{name}: ratio {r:.2f} > {1/limit:.2f}"
    return r


@pytest.mark.skipif(not HAS_CUDA, reason="speed tests are GPU-only")
class TestSpeedVsReference:
    """正式速度对比：equitorch compile / 参考最快，全部 GPU。"""

    @pytest.mark.benchmark
    @pytest.mark.compile
    def test_sh_vs_e3nn(self):
        from e3nn.o3 import spherical_harmonics as e3nn_sh
        r = torch.randn(1024, 3, device=DEV)
        r = r / r.norm(dim=-1, keepdim=True)
        # l_max 构造（2026-08-10 接口）：一次输出 l=0..4 全部块
        shs = SphericalHarmonics(l_max=4).to(DEV)

        def sh_bench():
            return shs(r)
        sh_c = torch.compile(sh_bench, mode='reduce-overhead')
        t_our = benchmark(sh_c)

        def e3nn_bench():
            return torch.cat([e3nn_sh(degree, r[:, [1, 2, 0]], normalize=True,
                                      normalization='component')
                              for degree in range(5)], dim=-1)
        t_ref = benchmark(e3nn_bench)
        ratio_check(t_our, t_ref, "SH(l_max=4, N=1024)")

    @pytest.mark.benchmark
    @pytest.mark.compile
    def test_tp_vs_e3nn(self):
        """TP 大通道大 batch：C=16/64/256 × N=1024。

        参考 = e3nn TensorProduct **uuu 指令**（副本展开，非 FCTP——
        FCTP/uvw 是 channel 耦合，语义不同，不对比）。
        """
        import e3nn.o3
        dtype = torch.float32
        cases = [
            ("TP(C=16, N=1024)",
             '64x0e+32x1o', '64x0e+32x1o', '64x0e+32x1o+16x2e', 16),
            ("TP(C=64, N=1024)",
             '256x0e+128x1o', '256x0e+128x1o', '256x0e+128x1o+64x2e', 64),
            ("TP(C=256, N=1024)",
             '256x0e+256x1o', '256x0e+256x1o', '256x0e+256x1o', 256),
        ]
        for name, s1, s2, s3, C in cases:
            tp = TensorProduct(_declare(Irreps(s1), C), _declare(Irreps(s2), C), _declare(Irreps(s3), C),
                               mode='uuu').to(device=DEV, dtype=dtype)
            assert tp.C == C, f"{name}: C={tp.C} != {C}"
            db1 = tp.irreps_in1_base.dim
            db2 = tp.irreps_in2_base.dim
            x = torch.randn(1024, db1, C, device=DEV, dtype=dtype)
            y = torch.randn(1024, db2, C, device=DEV, dtype=dtype)
            # 我们 compile 最快变体：eager 与 compile 取快（00 §7.3）
            native_times = {"eager": benchmark(tp, x, y)}
            for mode in ("default", "reduce-overhead"):
                try:
                    compiled_native = torch.compile(tp, mode=mode, fullgraph=True, dynamic=False)
                    native_times[mode] = benchmark(compiled_native, x, y)
                except Exception as error:
                    print("Native fullgraph benchmark unavailable", mode, type(error).__name__, str(error))
            t_our = min(native_times.values())
            # 语义等价参考：e3nn uuu 指令（副本展开 irreps，mul = C）
            # 副本展开用外层 tp 的 base（不能用内部重构造——C 提取不同）
            def copies(base):
                return '+'.join(f'{C}x{irr}' for mul, irr in base
                                for _ in range(mul))
            s1c = copies(tp.irreps_in1_base)
            s2c = copies(tp.irreps_in2_base)
            s3c = copies(tp.irreps_out_base)
            instr = []
            for i1, (m1, irA) in enumerate(e3nn.o3.Irreps(s1c)):
                for i2, (m2, irB) in enumerate(e3nn.o3.Irreps(s2c)):
                    for i3, (m3, irC) in enumerate(e3nn.o3.Irreps(s3c)):
                        if irC in irA * irB:
                            instr.append((i1, i2, i3, 'uuu', True))
            tp_ref = e3nn.o3.TensorProduct(
                s1c, s2c, s3c, instr,
                irrep_normalization="component",
                path_normalization="element",
                shared_weights=True, internal_weights=True).to(device=DEV, dtype=dtype)

            def to_mul_ir(xx, base):
                out = []
                off = 0
                for mul, ir in base:
                    d = ir.dim
                    blk = xx[:, off:off + mul * d, :]
                    blk = blk.reshape(1024, d, mul, C).permute(0, 2, 1, 3)
                    blk = blk.permute(0, 1, 3, 2)
                    out.append(blk.reshape(1024, mul * C * d))
                    off += mul * d
                return torch.cat(out, dim=1)

            x_ref = to_mul_ir(x, tp.irreps_in1_base)
            y_ref = to_mul_ir(y, tp.irreps_in2_base)
            reference_times = {"eager": benchmark(tp_ref, x_ref, y_ref)}
            for mode in ("default", "reduce-overhead"):
                try:
                    compiled_reference = torch.compile(tp_ref, mode=mode, fullgraph=True, dynamic=False)
                    reference_times[mode] = benchmark(compiled_reference, x_ref, y_ref)
                except Exception as error:
                    print("Reference fullgraph benchmark unavailable", mode, type(error).__name__, str(error))
            t_ref = min(reference_times.values())
            print(name, "native timings", native_times, "reference timings", reference_times)
            ratio_check(t_our, t_ref, name)

    @pytest.mark.benchmark
    @pytest.mark.compile
    def test_linear_vs_e3nn(self):
        from e3nn.o3 import Linear as e3nnLinear
        ir_in = Irreps('128x0e+64x1o+32x2e')
        ir_out = Irreps('64x0e+32x1o+16x2e')
        lin = PerIrrepLinear(ir_in, ir_out).to(DEV)
        # 2026-08-14：PerIrrepsLinear 仅逐 (l,p) 块 matmul（`_blocks` 静态
        # 表），无跨块融合空间——`mode='reduce-overhead'` 的 cudagraph 对
        # N=1024 小输入是纯启动/回放开销（实测前向 0.80ms vs 默认 0.22ms
        # vs eager 0.33ms）。00 §速度协议"编译最快变体"→ 用默认模式。
        lin_c = torch.compile(lin)
        x = torch.randn(1024, ir_in.dim, device=DEV)
        t_our = benchmark(lin_c, x)

        lin_ref = e3nnLinear('128x0e+64x1o+32x2e', '64x0e+32x1o+16x2e').to(DEV)
        t_ref = benchmark(lin_ref, x)
        ratio_check(t_our, t_ref, "Linear(N=1024)")

    @pytest.mark.benchmark
    @pytest.mark.compile
    def test_wigner_d_vs_dpa4(self):
        """WignerD vs DPA-4 WignerDCalculator（参考为 CPU numpy，故在 CPU 对比）。"""
        import sys
        sys.path.insert(0, 'references/deepmd-kit')
        from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
            WignerDCalculator as DPA4Calc)
        from equitorch.core.rotation import _eulers_to_quaternion

        calc = WignerD(lmax=3)  # CPU（参考 numpy 亦 CPU）
        calc_c = torch.compile(calc, mode='reduce-overhead')
        ref = DPA4Calc(lmax=3)

        for N in [10, 100]:
            al = torch.randn(N) * 2 * math.pi
            be = torch.rand(N) * math.pi
            ga = torch.randn(N) * 2 * math.pi
            q = _eulers_to_quaternion(al, be, ga)
            t_our = benchmark(calc_c, q)
            t_ref = benchmark(lambda: ref.call(q.numpy()))
            ratio_check(t_our, t_ref, f"WignerD(l_max=3, N={N})")

    @pytest.mark.benchmark
    def test_sh_tp_integration(self):
        """SH→TP pipeline 绝对时间（无参考，宽松预算）。"""
        feat_ir = Irreps('64x0e + 32x1o + 16x2e')
        # l_max 构造（2026-08-10 接口）：输出 0e + 1o + 2e
        shs = SphericalHarmonics(l_max=2).to(DEV)
        edge_ir = Irreps('1x0e + 1x1o + 1x2e')
        tp = TensorProduct(_declare(feat_ir, 16), edge_ir, _declare(feat_ir, 16), mode='u1u').to(DEV)
        r = torch.randn(1024, 3, device=DEV)
        r = r / r.norm(dim=-1, keepdim=True)
        x = torch.randn(1024, tp.irreps_in1_base.dim, tp.C, device=DEV)

        def pipeline():
            return tp(x, shs(r))

        t = benchmark(pipeline)
        print(f"  SH→TP pipeline(N=1024): {t:.2f}ms")
        assert t < 300

    @pytest.mark.benchmark
    def test_radial_speed(self):
        rad = RadialBasis(32, 5.0, 'bessel_sin').to(DEV)
        r = torch.rand(5000, device=DEV) * 5
        t = benchmark(rad, r)
        print(f"  Radial(bessel, 32, N=5000): {t:.2f}ms")
        assert t < 20
