"""Tests for primitives/wigner_d.py — WignerD（Cayley-Klein 摊平 D_flat）。"""

import torch
import pytest
from equitorch.core.rotation import _eulers_to_quaternion
from equitorch.core.wigner_d import WignerD

class TestWignerDFlat:
    """摊平 D_flat 格式（§2.0）。"""






    @pytest.mark.parity
    def test_matches_cuet(self):
        """与 cuet.Rotation 逐基矢块对拍。"""
        import cuequivariance as cue
        import cuequivariance_torch as cuet
        alpha = torch.tensor([0.7]); beta = torch.tensor([1.2])
        gamma = torch.tensor([0.3])
        q = _eulers_to_quaternion(alpha, beta, gamma)
        calc = WignerD(lmax=3)
        D_flat = calc(q).squeeze(0)

        off = 0
        for l in range(4):
            d = 2 * l + 1
            ir = cue.Irreps('O3', f'1x{l}e')
            rot = cuet.Rotation(ir)
            I = torch.eye(d).unsqueeze(0)
            D_cuet = torch.zeros(d, d)
            for i in range(d):
                D_cuet[:, i] = rot(gamma, beta, alpha, I[..., i])[0]
            D_mine = D_flat[off:off+d*d].reshape(d, d)
            assert (D_mine - D_cuet).abs().max() < 2e-4, f"l={l}"
            off += d*d

    @pytest.mark.parity
    def test_matches_dpa4(self):
        """与 DPA-4 参考实现对拍（相位校正后应一致）。"""
        import sys
        sys.path.insert(0, 'references/deepmd-kit')
        from deepmd.dpmodel.descriptor.dpa4_nn.wignerd import (
            WignerDCalculator as DPA4Calc)
        q = _eulers_to_quaternion(
            torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3]))
        calc = WignerD(lmax=3)
        D_flat = calc(q).squeeze(0)
        ref = DPA4Calc(lmax=3)
        D_full, _ = ref.call(q.numpy())

        # 与 DPA-4 比较：相位差 S 已吸收进 U，此处逐块比对（允许 S 相位）
        off = 0
        for l in range(4):
            d = 2 * l + 1
            # DPA-4 打包布局
            if l == 0:
                D_ref = D_full[0, 0:1, 0:1]
            elif l == 1:
                D_ref = D_full[0, 1:4, 1:4]
            else:
                off_dpa = 1 + 3 + sum(2 * lp + 1 for lp in range(2, l))
                D_ref = D_full[0, off_dpa:off_dpa+d, off_dpa:off_dpa+d]
            D_mine = D_flat[off:off+d*d].reshape(d, d)
            # 相位差 → 逐元素 ±1；比 |·|
            assert (D_mine.abs() - torch.tensor(D_ref).abs()).abs().max() < 1e-4, \
                f"l={l}"
            off += d*d

