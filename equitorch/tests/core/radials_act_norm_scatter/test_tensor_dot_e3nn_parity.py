"""C04 TensorDot/TensorNorm 非平凡 case 四验证（#128-#131）。

goal 非平凡 case：N=1024、irreps = 4x0+2x1+1x2+1x3+1x4、channel=128。

- 数值（#128）：手动 Σ_m x² 逐位一致 + TensorNorm=TensorDot/√(2l+1) +
  方差统计（TensorDot var=2(2l+1)、TensorNorm var=2）+ 梯度
- 语意（#129）：无参数、输出 (N,K,C)、块间独立、普通/Channeled 输入
- 等变（#130）：旋转不变（0e 标量）
- 对拍（#131）：实际 e3nn TensorProduct 的实基不变内积，仅转换 copy/channel 排布。
"""

import torch
import pytest
from equitorch import Irreps
from equitorch import TensorDot
from equitorch import TensorNorm
from equitorch.tests.utils.tensor_dot_helpers import IR as IR
from equitorch.tests.utils.tensor_dot_helpers import C as C
from equitorch.tests.utils.tensor_dot_helpers import _ch as _ch
from equitorch.tests.utils.tensor_dot_helpers import _rot as _rot
from equitorch.tests.utils.tensor_dot_helpers import _rotate as _rotate
from equitorch.tests.utils.tensor_dot_helpers import _manual as _manual
from equitorch.tests.utils.phase3.tensor_dot import D

class TestTensorDotVsE3nn:
    """Compare the actual e3nn real-basis invariant self-product.

    Real orthonormal irrep coordinates have Euclidean invariant metric. The
    component-normalized l*l->0 product is sum(x_m**2)/sqrt(2l+1), independently
    of a fixed orthogonal basis change. Only component/copy/channel storage
    needs transposing here; no signed m-reversal is a mathematical conversion.
    """

    @staticmethod
    def _eqt_to_e3nn(x, irreps, C, N):
        out = []
        off = 0
        for mul, ir in irreps:
            d = ir.dim
            blk = x[:, off:off + mul * d, :]
            blk = blk.reshape(N, d, mul, C).permute(0, 2, 1, 3)
            blk = blk.permute(0, 1, 3, 2)
            out.append(blk.reshape(N, mul * C * d))
            off += mul * d
        return torch.cat(out, dim=1)

    @pytest.mark.parity
    def test_vs_e3nn_tp(self):
        import e3nn.o3
        torch.manual_seed(0)
        C_ = 16
        ch = _ch(C_)
        td = TensorDot(ch)
        ir_b = Irreps(IR)
        # e3nn TP：真 mul = μ·C 输入段，(i,i,i,'uuu',False,1) 指令（component）
        e3_str = '+'.join(f'{mul * C_}x{ir.l}e' for mul, ir in ir_b)
        ir_e = e3nn.o3.Irreps(e3_str)
        instr = [(i, i, i, 'uuu', False, 1.0)
                 for i in range(len(ir_e))]
        out_e = e3nn.o3.Irreps(
            '+'.join(f'{mul * C_}x0e' for mul, ir in ir_b))
        # specialized_code=False：强制通用 w3j 路径（(0,0,0)/(1,1,1) 特例
        # 的归一化与通用路径不同——cross/√6 vs w3j/√3）
        ref = e3nn.o3.TensorProduct(ir_e, ir_e, out_e, instr,
                                    irrep_normalization="component",
                                    path_normalization="element",
                                    shared_weights=True,
                                    internal_weights=True,
                                    _specialized_code=False)
        N = 4
        x = torch.randn(N, D, C_)
        x_e = self._eqt_to_e3nn(x, ir_b, C_, N)
        y_ref = ref(x_e, x_e)  # (N, ΣμC)：真 mul 级块序 (a,i)
        tn = TensorNorm(ch)
        y_conv = tn(x)  # Real invariant self-product, per base copy and channel.
        # 逐块对拍：e3nn 块 == TensorNorm(x) 块（1/√dim3 链，直接相等）
        # blocks 序 = (mul, ir) 展开序（每副本一块）✓ 与 e3nn 真 mul 块序一致
        off = 0
        k = 0
        for mul, ir in ir_b:
            for i in range(mul):
                blk_ref = y_ref[:, off:off + C_]        # (N, C)
                blk_td = y_conv[:, k, :]                # (N, C)
                err = (blk_ref - blk_td).abs().max()
                assert err < 2e-4, f"l={ir.l} i={i}: {err}"
                off += C_
                k += 1

