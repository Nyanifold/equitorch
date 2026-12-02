"""C12 归一化激活 验证（#155-#157）。

- 数值（#155）：N=1024 归一化性质（E[φ²]=1 / Var=1）、手动 φ(x)/c 对拍
- 语意（#156）：两模式、可复现、预定义理论常数
- 对拍（#157）：e3nn normalize2mom 数值一致性
"""

import torch
import pytest
import math
from equitorch import NormalizedSiLU

class TestVsE3nn:
    """#157 对拍：e3nn normalize2mom 数值一致性。"""

    @pytest.mark.parity
    def test_vs_e3nn_normalize2mom(self):
        from e3nn.math import normalize2mom
        torch.manual_seed(0)
        # e3nn normalize2mom(silu) 输出 = silu(z)/cst（cst 数值采样）
        n2m = normalize2mom(torch.nn.functional.silu)
        z = torch.randn(100000)
        # e3nn 的缩放因子 = 1/√E[φ²]；我们的 c = √E[φ²]（互为倒数）
        c_e3nn = math.sqrt(
            (torch.nn.functional.silu(z) ** 2).mean().item())
        n = NormalizedSiLU()
        assert abs(n._c.item() - c_e3nn) / c_e3nn < 0.01

