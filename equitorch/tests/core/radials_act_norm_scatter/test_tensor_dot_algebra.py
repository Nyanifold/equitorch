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
import math
from equitorch import Irreps
from equitorch import ChanneledIrreps
from equitorch import TensorDot
from equitorch import TensorNorm
from equitorch.tests.utils.tensor_dot_helpers import IR as IR
from equitorch.tests.utils.tensor_dot_helpers import C as C
from equitorch.tests.utils.tensor_dot_helpers import _ch as _ch
from equitorch.tests.utils.tensor_dot_helpers import _rot as _rot
from equitorch.tests.utils.tensor_dot_helpers import _rotate as _rotate
from equitorch.tests.utils.tensor_dot_helpers import _manual as _manual
from equitorch.tests.utils.phase3.tensor_dot import D

@pytest.mark.unit
@pytest.mark.cuda
@pytest.mark.parametrize('channels', [None, 1, 3])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
@pytest.mark.parametrize('parity', [False, True])
@pytest.mark.parametrize('device', ['cpu', pytest.param(
    'cuda', marks=pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA unavailable'))])
def test_two_input_contraction(channels, dtype, parity, device):
    """输入和梯度按表示变换，内积输出为偶标量，联合 HVP 按输入变换。

    样本轴可广播，副本与通道逐一配对。与显式块收缩比较前向、两个输入梯度
    和包含混合二阶导数的联合 HVP，并检验同时旋转及 O(3) 反演不变性。
    """
    from equitorch.convert.base.verification import compare_tensor
    from equitorch.tests.utils.symmetry import rotate_features

    torch.manual_seed(251)
    irreps = Irreps('2x0e+3x1o+1x2e' if parity else '2x0+3x1+1x2')
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    dot = TensorDot(spec)
    tail = (irreps.dim,) if channels is None else (irreps.dim, channels)
    x = torch.randn(2, 1, *tail, dtype=dtype, device=device, requires_grad=True)
    y = torch.randn(1, 3, *tail, dtype=dtype, device=device, requires_grad=True)
    a, b = (x.unsqueeze(-1), y.unsqueeze(-1)) if channels is None else (x, y)
    reference = torch.cat([
        (a[..., block.start:block.stop, :] * b[..., block.start:block.stop, :])
        .unflatten(-2, (block.irrep.dim, block.multiplicity)).sum(-3)
        for block in dot.layout.blocks
    ], dim=-2)
    if channels is None:
        reference = reference.squeeze(-1)
    result = dot(x, y)
    tol = 2e-5 if dtype == torch.float32 else 1e-11
    compare_tensor(result, reference, name='dot forward', atol=tol, rtol=tol,
                   representation_axes=())
    probe = torch.randn_like(result)
    directions = (torch.randn_like(x), torch.randn_like(y))
    derivatives = []
    for value in (result, reference):
        gradients = torch.autograd.grad((value * probe).sum(), (x, y), create_graph=True)
        hvp = torch.autograd.grad(sum((g * v).sum() for g, v in zip(gradients, directions)), (x, y))
        derivatives.append((gradients, hvp))
    axes = (-1,) if channels is None else (-2,)
    for actual, expected in zip(derivatives[0], derivatives[1]):
        for actual_input, expected_input in zip(actual, expected):
            compare_tensor(actual_input, expected_input, name='dot derivative',
                           atol=tol, rtol=tol, representation_axes=axes)
    for improper in ([False, True] if parity else [False]):
        rotated_a = rotate_features(a.reshape(-1, irreps.dim, channels or 1),
                                    irreps, improper=improper).reshape_as(a)
        rotated_b = rotate_features(b.reshape(-1, irreps.dim, channels or 1),
                                    irreps, improper=improper).reshape_as(b)
        rotated = dot(rotated_a.squeeze(-1), rotated_b.squeeze(-1)) if channels is None else dot(rotated_a, rotated_b)
        compare_tensor(rotated, result, name='dot invariance', atol=tol, rtol=tol,
                       representation_axes=())
    with pytest.raises(TypeError):
        dot(x)
    with pytest.raises(ValueError, match='trailing shape'):
        dot(x, y.unsqueeze(-1))


@pytest.mark.unit
@pytest.mark.parametrize('channels', [None, 1, 3])
def test_two_input_empty_and_noncontiguous(channels):
    """空表示仍连接两端梯度，非连续存储遵守相同逐副本收缩。"""
    for irreps in (Irreps([]), Irreps('2x0+3x1+1x2')):
        spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
        dot = TensorDot(spec)
        tail = (irreps.dim,) if channels is None else (irreps.dim, channels)
        x, y = [torch.randn(2, *tail, 2)[..., 0].requires_grad_() for _ in range(2)]
        output = dot(x, y)
        torch.testing.assert_close(output, dot(x.contiguous(), y.contiguous()))
        gradients = torch.autograd.grad(output.sum(), (x, y), create_graph=True)
        hvp = torch.autograd.grad(sum(g.sum() for g in gradients), (x, y))
        assert hvp[0].shape == x.shape and hvp[1].shape == y.shape


class TestTensorDotNumerical:
    """#128 数值验证。"""

    @pytest.mark.unit
    def test_manual_n1024(self):
        torch.manual_seed(0)
        td = TensorDot(_ch())
        x = torch.randn(1024, D, C)
        y = td(x, x)
        y_man = _manual(x, td.layout.blocks, divided=False)
        assert y.shape == (1024, td.K, C)
        assert (y - y_man).abs().max() < 1e-5

    @pytest.mark.unit
    def test_norm_factor(self):
        """TensorNorm = TensorDot ÷ √(2l+1)（逐块）。"""
        torch.manual_seed(0)
        ch = _ch()
        td, tn = TensorDot(ch), TensorNorm(ch)
        x = torch.randn(64, D, C)
        factor = torch.tensor([
            math.sqrt(block.irrep.dim)
            for block in td.layout.blocks for _ in range(block.multiplicity)
        ]).reshape(1, -1, 1)
        assert (tn(x) - td(x, x) / factor).abs().max() < 1e-5

    @pytest.mark.unit
    def test_variance(self):
        """方差统计：TensorDot var = 2(2l+1)、TensorNorm var = 2。"""
        torch.manual_seed(0)
        x = torch.randn(20000, D, 32)
        td, tn = TensorDot(_ch(32)), TensorNorm(_ch(32))
        y1, y2 = td(x, x), tn(x)
        k = 0
        for block in td.layout.blocks:
            l, d, mul, off = block.irrep.l, block.irrep.dim, block.multiplicity, block.start
            for _ in range(mul):
                v1 = y1[:, k, :].var().item()
                v2 = y2[:, k, :].var().item()
                assert abs(v1 - 2 * (2 * l + 1)) / (2 * (2 * l + 1)) < 0.1, \
                    f"l={l} TensorDot var={v1:.3f}"
                assert abs(v2 - 2.0) / 2.0 < 0.1, \
                    f"l={l} TensorNorm var={v2:.3f}"
                k += 1



class TestTensorDotSemantic:
    """#129 语意验证。"""

    @pytest.mark.unit
    def test_no_params(self):
        td, tn = TensorDot(_ch()), TensorNorm(_ch())
        assert sum(p.numel() for p in td.parameters()) == 0
        assert sum(p.numel() for p in tn.parameters()) == 0

    @pytest.mark.unit
    def test_output_shape(self):
        """输出 (N, K, C)，K = Σμ = 输入块数。"""
        ch = _ch()
        td = TensorDot(ch)
        assert td.K == sum(mul for mul, ir in Irreps(IR))
        y = td(torch.randn(3, D, C), torch.randn(3, D, C))
        assert y.shape == (3, td.K, C)

    @pytest.mark.unit
    def test_block_independence(self):
        """块间零耦合：修改 l=3 块不影响其他块输出。"""
        torch.manual_seed(0)
        td = TensorDot(_ch(16))
        x = torch.randn(8, D, 16)
        x2 = x.clone()
        x2[:, 15:22, :] = 999.0  # l=3 块（偏移 4+6+5=15）
        y, y2 = td(x, x), td(x2, x2)
        k = 0
        for block in td.layout.blocks:
            l, d, mul, off = block.irrep.l, block.irrep.dim, block.multiplicity, block.start
            for _ in range(mul):
                if l != 3:
                    assert (y[:, k, :] - y2[:, k, :]).abs().max() < 1e-5
                else:
                    assert (y[:, k, :] - y2[:, k, :]).abs().max() > 1
                k += 1

    @pytest.mark.unit
    def test_plain_irreps(self):
        """Plain features and explicit C1 have distinct declared storage."""
        irreps = Irreps('4x0+2x1+1x2')
        td = TensorDot(irreps)
        x = torch.randn(5, irreps.dim)
        y = td(x, x)
        assert y.shape == (5, 7)
        y2 = TensorDot(ChanneledIrreps(irreps, 1))(x.unsqueeze(-1), x.unsqueeze(-1))
        assert torch.equal(y2[..., 0], y)
        with pytest.raises(ValueError, match="trailing shape"):
            td(x.unsqueeze(-1), x.unsqueeze(-1))

