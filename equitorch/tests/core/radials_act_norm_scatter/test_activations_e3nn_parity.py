"""Tests for primitives/activations.py — C10 Gate, C12 ScalarActivation, SwiGLU."""

import torch
import pytest
from equitorch import Irreps
from equitorch import Gate as EqtGate
from equitorch.tests.utils.phase3.activations import _moment_cst

class TestGateMatchesE3nn:
    """与 e3nn Gate 数值对拍（表达性等价设置 + 布局转换 + normalize2mom 对齐）。

    e3nn EqtGate(scalars='', gates, act, gated)（scalars 空、gates 永远
    normalize2mom）与 equitorch EqtGate(gates, act, gated, normalize2mom=True)
    表达性等价：输入 [gates|gated] 布局转换（ir_mul↔mul_ir），
    输出 allclose。
    """

    @pytest.mark.parity
    def test_matches_e3nn(self):
        from e3nn.nn import Gate as E3nnGate
        from equitorch import TransposeIrrepsLayout

        torch.manual_seed(42)
        # 复杂：多 irreps、不相同 mul、多 channel（e3nn gates 块数 = gated 块数）
        cases = [
            ('4x0e + 2x1o + 8x2e', '4x0e + 2x0e + 8x0e'),
            ('2x0e + 1x1o + 4x2e + 2x3o', '2x0e + 1x0e + 4x0e + 2x0e'),
            ('8x1o + 4x2e', '8x0e + 4x0e'),
        ]
        for gated_ir, gates_ir in cases:  # 通道 = gated mul
            g_e = E3nnGate('', [], gates_ir,
                           [torch.sigmoid] * len(Irreps(gated_ir)), gated_ir)
            g_q = EqtGate(torch.sigmoid, gated_ir)

            gated = torch.randn(3, Irreps(gated_ir).dim)
            gates = torch.randn(3, Irreps(gates_ir).dim)

            # e3nn 输入 [gates | gated] mul_ir；输出转回 ir_mul
            ir_full = Irreps(f'{gates_ir} + {gated_ir}')
            layout = TransposeIrrepsLayout(ir_full)
            x_ir = torch.cat([gates, gated], dim=-1)
            y_e = g_e(layout.ir_mul_to_mul_ir(x_ir))
            y_q = g_q(gated, gates)
            layout_out = TransposeIrrepsLayout(Irreps(gated_ir))
            y_e_ir = layout_out.mul_ir_to_ir_mul(y_e)
            # 转换：e3nn 永远 normalize2mom（乘 cst）→ our = e3nn / cst
            cst = _moment_cst(torch.sigmoid)
            assert (y_e_ir / cst - y_q).abs().max() < 2e-4, f"{gated_ir}"


class TestGateNontrivial:
    """#153 goal 非平凡：N=1024、非平凡 irreps/channel、四验证。"""



    @pytest.mark.parity
    def test_vs_e3nn_gate(self):
        """对拍 e3nn Gate（表达性等价：scalars 空 + 布局转换 + cst 除法）。"""
        torch.manual_seed(0)
        ir_gated = Irreps('4x0e+2x1o+1x2e')
        gate = EqtGate(torch.sigmoid, ir_gated)
        gated = torch.randn(64, 4 + 6 + 5)
        gates = torch.randn(64, 7)
        y = gate(gated, gates)
        # e3nn：scalars 空、gates=7x0e、gated 同；act_gates=sigmoid
        from e3nn.nn import Gate as E3Gate
        e3_gate = E3Gate('', [], ' + '.join(['1x0e'] * 7),
                        [torch.sigmoid] * 7,
                        '4x0e+2x1o+1x2e')
        # e3nn 输入需 mul_ir 布局：gated 逐块 (d, mul) → (mul, d)
        gated_e = torch.cat([
            gated[:, off:off + mul * d].reshape(64, d, mul).permute(0, 2, 1)
            .reshape(64, mul * d)
            for off, (mul, irr) in [(0, (4, Irreps('1x0e')[0][1])),
                                    (4, (2, Irreps('1x1o')[0][1])),
                                    (10, (1, Irreps('1x2e')[0][1]))]
            for d in [irr.dim]], dim=1)
        y_e3 = e3_gate(torch.cat([gates, gated_e], dim=-1))
        # e3nn 对 gate 激活做 normalize2mom——转换：equitorch（纯语义，无归一）
        # = e3nn_out · (sigmoid/n2m_sigmoid)（17 号 §2.5，比值常数）
        from e3nn.math import normalize2mom
        n2m = normalize2mom(torch.sigmoid)
        z = torch.randn(100000)
        ratio = (torch.sigmoid(z) / n2m(z)).mean().item()
        # e3nn 输出 mul_ir 布局 → 逐块转置回 ir_mul（(mul, d) → (d, mul)）
        y_e3_ir = torch.cat([
            y_e3[:, off:off + mul * d].reshape(64, mul, d).permute(0, 2, 1)
            .reshape(64, mul * d)
            for off, (mul, irr) in [(0, (4, Irreps('1x0e')[0][1])),
                                    (4, (2, Irreps('1x1o')[0][1])),
                                    (10, (1, Irreps('1x2e')[0][1]))]
            for d in [irr.dim]], dim=1)
        assert (y - y_e3_ir * ratio).abs().max() < 1e-5

