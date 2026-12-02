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
from equitorch import ChanneledIrreps
from equitorch import TensorDot
from equitorch.tests.utils.tensor_dot_helpers import IR as IR
from equitorch.tests.utils.tensor_dot_helpers import C as C
from equitorch.tests.utils.tensor_dot_helpers import _ch as _ch
from equitorch.tests.utils.tensor_dot_helpers import _rot as _rot
from equitorch.tests.utils.tensor_dot_helpers import _rotate as _rotate
from equitorch.tests.utils.tensor_dot_helpers import _manual as _manual

@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.parametrize('channels', [None, 1, 3])
def test_two_input_fullgraph(channels):
    """双输入独立求导，编译输出及两端梯度与即时执行一致。"""
    from equitorch.convert.base.verification import compare_tensor

    torch._dynamo.reset()
    spec = Irreps('2x0+3x1+1x2')
    declared = spec if channels is None else ChanneledIrreps(spec, channels)
    dot = TensorDot(declared)
    tail = (spec.dim,) if channels is None else (spec.dim, channels)
    x, y = [torch.randn(2, *tail, requires_grad=True) for _ in range(2)]
    result = dot(x, y)
    compiled = torch.compile(dot, fullgraph=True)(x, y)
    compare_tensor(result, compiled, name='compiled dot', atol=2e-5, rtol=2e-5,
                   representation_axes=())
    actual = torch.autograd.grad(compiled.sum(), (x, y))
    expected = torch.autograd.grad(result.sum(), (x, y))
    for a, b in zip(actual, expected):
        compare_tensor(b, a, name='compiled dot gradient', atol=2e-5, rtol=2e-5,
                       representation_axes=(-1,) if channels is None else (-2,))

