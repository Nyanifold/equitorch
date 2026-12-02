"""C04 TensorDot/TensorNorm 非平凡 case 四验证（#128-#131）。

goal 非平凡 case：N=1024、irreps = 4x0+2x1+1x2+1x3+1x4、channel=128。

- 数值（#128）：手动 Σ_m x² 逐位一致 + TensorNorm=TensorDot/√(2l+1) +
  方差统计（TensorDot var=2(2l+1)、TensorNorm var=2）+ 梯度
- 语意（#129）：无参数、输出 (N,K,C)、块间独立、普通/Channeled 输入
- 等变（#130）：旋转不变（0e 标量）
- 对拍（#131）：实际 e3nn TensorProduct 的实基不变内积，仅转换 copy/channel 排布。
"""

from equitorch.tests.utils.symmetry import assert_equivariant
import torch
import pytest
import math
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

class TestTensorDotEquivariance:
    """#130 等变：0e 标量输出旋转不变。"""

    @pytest.mark.equivariance
    def test_rotation_invariant(self):
        torch.manual_seed(0)
        ir_b = Irreps(IR)
        td, tn = TensorDot(_ch(16)), TensorNorm(_ch(16))
        x = torch.randn(4, D, 16)
        torch.manual_seed(7)
        for _ in range(3):
            ang = torch.rand(3) * 2 * math.pi
            D_rot = _rot(ir_b, ang)
            xr = _rotate(x, ir_b, 16, D_rot)
            assert_equivariant(td(xr, xr), td(x, x), atol=0.0002, rtol=0.0)
            assert_equivariant(tn(xr), tn(x), atol=0.0002, rtol=0.0)

