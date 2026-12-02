"""C03 SO2Linear 非平凡 case 四验证。

非平凡（goal 精神）：N=1024、mul_m0=3、muls_m=(4,2,1)（模拟
SO3→SO2 转换贡献 mul_m = Σ_{l≥|m|}μ_l）、C_in=C_out=128。

- 数值（#122）：手动逐块对拍 + 交叉二阶有限差分 + 方差保持（含 m≥1 1/√2）
- 语意（#123）：m 块间零耦合、bias 仅 m0、每副本独立、weight_numel、1/√2 语义、
  外部权重、m=0 跨 mul 混合自由
- 等变（#124）：SO(2) 旋转两路径（块内 2×2 旋转、m0 不变）
- 对拍（#125）：EquiformerV2 SO2_Linear + DPA-4 SO2Linear 原始类
"""

from equitorch.irreps import ChanneledIrreps
from equitorch.irreps import SO2RealIrreps
import torch
import pytest
from equitorch import SO2Linear
from equitorch.tests.utils.phase3.so2_linear import _D_for

class TestSO2VsDPA4:
    """#125 对拍：DPA-4 SO2Linear 原始类（dpmodel 版）。

    references/deepmd-kit/deepmd/dpmodel/descriptor/dpa4_nn/so2.py:137。
    参考布局 m-major：m=0 块 l 槽 (lmax+1) + m≥1 块 [neg(l) | pos(l)]。
    等价映射（00 §2.4 基对 [Y^{-m}, Y^{+m}] = [−B^s, B^c]）：
      equitorch c 槽 ↔ DPA pos 槽、equitorch s 槽 ↔ −DPA neg 槽；
      复乘公式自洽：equitorch y_c = pos_out、equitorch y_s = −neg_out。
    权重 (in, out) 约定 → 转置；mlp_bias=False 避开 DPA bias 仅 l=0 槽差异
    （记录：DPA mlp_bias 只加 l=0 槽，equitorch 广播 mul_m0——转换时展开）。
    """

    @pytest.mark.parity
    def test_forward_backward(self):
        from pathlib import Path
        import numpy as np
        import sys

        ref_root = Path(__file__).resolve().parents[4] / "references" / "deepmd-kit"
        sys.path.insert(0, str(ref_root))
        from deepmd.dpmodel.descriptor.dpa4_nn.so2 import SO2Linear as DPA_SO2

        torch.manual_seed(0)
        lmax, C = 3, 8
        mul_m0 = lmax + 1
        muls_m = tuple(lmax - m + 1 for m in range(1, lmax + 1))
        lin = SO2Linear(ChanneledIrreps(SO2RealIrreps([(mu, m) for m, mu in enumerate((mul_m0, *muls_m)) if mu > 0]), C), ChanneledIrreps(SO2RealIrreps([(mu, m) for m, mu in enumerate((mul_m0, *muls_m)) if mu > 0]), C), bias=False)
        ref = DPA_SO2(lmax=lmax, mmax=lmax, in_channels=C, out_channels=C,
                      n_focus=1, mlp_bias=False, seed=0)

        # 权重搬运：weight_m0 (in,out) → W_0.T；weight_m (in, 2·out) → [W_u;W_v].T
        with torch.no_grad():
            w0 = torch.tensor(np.asarray(ref.weight_m0))
            s, e = lin.weight_offsets[0]
            lin.weights[s:e].copy_(w0.T.reshape(-1))
            for m in range(1, lmax + 1):
                wm = torch.tensor(np.asarray(ref.weight_m[m - 1]))
                num_l = lmax - m + 1
                ob = num_l * C
                # (in, 2·out) → [W_uᵀ | W_vᵀ] → equitorch [W_u; W_v] 展平
                w_eqt = torch.cat([wm[:, :ob].T, wm[:, ob:].T], dim=0)
                s, e = lin.weight_offsets[m]
                lin.weights[s:e].copy_(w_eqt.reshape(-1))

        N = 8
        D_ = _D_for(mul_m0, muls_m)
        x = torch.randn(N, D_, C, requires_grad=True)

        def m_slice(m):
            """equitorch 中 m 块 (c, s) 的行起点（mul 贡献按 l 槽序）。"""
            c_s = mul_m0 + 2 * sum(muls_m[:m - 1])
            return c_s, c_s + muls_m[m - 1]

        # 输入转换：equitorch → DPA（equitorch c → pos、equitorch s → −neg）
        x_ref = torch.zeros(N, ref.reduced_dim, C)
        x_ref[:, :mul_m0] = x[:, :mul_m0]                    # m0 槽零置换
        for m in range(1, lmax + 1):
            num_l = lmax - m + 1
            neg_start, pos_start, _ = ref._m_ranges[m - 1]
            c_s, s_s = m_slice(m)
            x_ref[:, neg_start:neg_start + num_l] = -x[:, s_s:s_s + num_l]
            x_ref[:, pos_start:pos_start + num_l] = x[:, c_s:c_s + num_l]

        y_ref = ref(x_ref.unsqueeze(1))[:, 0]  # (N, F=1, D, C) → (N, D, C)

        # 输出转换：DPA → equitorch（pos → c、−neg → s）
        y_man = torch.zeros_like(y_ref)
        y_man[:, :mul_m0] = y_ref[:, :mul_m0]
        for m in range(1, lmax + 1):
            num_l = lmax - m + 1
            neg_start, pos_start, _ = ref._m_ranges[m - 1]
            c_s, s_s = m_slice(m)
            y_man[:, c_s:c_s + num_l] = y_ref[:, pos_start:pos_start + num_l]
            y_man[:, s_s:s_s + num_l] = -y_ref[:, neg_start:neg_start + num_l]

        y = lin(x)
        diff = (y.reshape(N, D_, C) - y_man).abs().max().item()
        assert diff < 1e-5, f"DPA-4 对拍 diff={diff}"

        # 反向对拍
        g = torch.autograd.grad(y.sum(), x)[0]
        g_ref = torch.autograd.grad(y_man.sum(), x)[0]
        assert (g - g_ref).abs().max() < 1e-5

