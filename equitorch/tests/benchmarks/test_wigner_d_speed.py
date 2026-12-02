"""Tests for primitives/wigner_d.py — WignerD（Cayley-Klein 摊平 D_flat）。"""

import math
import torch
import pytest
from equitorch.core.rotation import _eulers_to_quaternion
from equitorch.core.wigner_d import WignerD

class TestWignerDSpeed:
    @pytest.mark.benchmark
    @pytest.mark.compile
    def test_speed(self):
        """Cayley-Klein 路径速度（vs DPA-4）。"""
        import sys, time
        sys.path.insert(0, 'references/deepmd-kit')
        from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
            WignerDCalculator as DPA4Calc)
        calc = WignerD(lmax=3)
        calc_c = torch.compile(calc, mode='reduce-overhead')
        ref = DPA4Calc(lmax=3)

        al = torch.randn(100) * 2 * math.pi
        be = torch.rand(100) * math.pi
        ga = torch.randn(100) * 2 * math.pi
        q = _eulers_to_quaternion(al, be, ga)

        for _ in range(10):
            calc_c(q)
        t0 = time.perf_counter()
        for _ in range(50):
            calc_c(q)
        t_our = (time.perf_counter() - t0) / 50 * 1000

        for _ in range(10):
            ref.call(q.numpy())
        t0 = time.perf_counter()
        for _ in range(50):
            ref.call(q.numpy())
        t_ref = (time.perf_counter() - t0) / 50 * 1000

        r = t_our / t_ref
        print(f"\n  WignerD N=100: equitorch={t_our:.2f}ms, dpa4={t_ref:.2f}ms, "
              f"ratio={r:.2f}")
        assert r <= 1.43, f"WignerD ratio {r:.2f} > 1.43"

