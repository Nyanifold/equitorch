"""Product-space copy order and explicit component axes.

Each factor transforms under its declared O(3)/SO(3) representation. The
product space carries their Kronecker action; coupled coefficients carry the
direct-sum output action. Channels and leading sample axes are independent.
Input gradients/HVPs carry the dual action. Packed product errors use the full
product component norm and coupled errors retain the complete irrep axis.
Reference basis matrices are obtained by untouched e3nn FullTP forwards.
"""

import copy
import itertools

import pytest
import torch
from e3nn import o3

from equitorch import Irrep, Irreps
from equitorch.irreps import IrrepsOrderPlan
from equitorch.core import IrrepsProduct, IrrepsFactorize
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry
from torch.utils._python_dispatch import TorchDispatchMode

dtype, device = symmetry.dtype, symmetry.device


class _MatrixCalls(TorchDispatchMode):
    """记录一次前向实际分派的矩阵乘法。"""

    def __init__(self):
        super().__init__()
        self.calls = []

    def __torch_dispatch__(self, function, types, args=(), kwargs=None):
        if function.overloadpacket in (torch.ops.aten.mm, torch.ops.aten.bmm, torch.ops.aten.mv):
            self.calls.append(function)
        return function(*args, **(kwargs or {}))


def _projector(mode, dtype, device):
    """在三个向量的完整直积坐标中显式构造置换群投影。"""
    identity = torch.eye(27, dtype=dtype, device=device)
    if mode is None:
        return identity
    indices = torch.arange(27, device=device).reshape(3, 3, 3)
    projector = torch.zeros_like(identity)
    for permutation in itertools.permutations(range(3)):
        if mode == 'sym':
            coefficient = 1 / 6
        elif mode == 'alt':
            inversions = sum(permutation[i] > permutation[j] for i in range(3) for j in range(i + 1, 3))
            coefficient = (-1) ** inversions / 6
        else:
            fixed = sum(index == value for index, value in enumerate(permutation))
            character = {3: 2, 1: 0, 0: -1}[fixed]
            coefficient = character / 3
        projector += coefficient * identity[indices.permute(permutation).flatten()]
    return projector


@pytest.mark.contract
@pytest.mark.parametrize('mode', [None, 'sym', 'alt', [2, 1]])
@pytest.mark.parametrize('kind', [IrrepsProduct, IrrepsFactorize])
@pytest.mark.parametrize('channels', [None, 1, 3])
def test_single_matrix_transform_and_projected_reference(mode, kind, channels, dtype, device):
    """完整直积/耦合坐标及梯度按对应表示变换，HVP 遵守双轴变换律。

    对称投影保持同一变换律，通道及采样轴为不变量。独立置换群投影加原始
    e3nn CG 构成两步参考，比较前向、梯度及三个联合方向的 HVP。
    """
    factors = [Irrep(1, -1)] * 3
    matrix, _ = _source_matrix([Irreps([(1, factor)]) for factor in factors], dtype, device)
    projector = _projector(mode, dtype, device)
    module = kind(*factors, symmetry=mode, channeled=channels is not None, dtype=dtype).to(device)
    shape = (2, 3, 27) if channels is None else (2, 3, 27, channels)
    x = (torch.randn(shape, dtype=dtype, device=device) * 0.2).requires_grad_()
    if kind is IrrepsProduct:
        projected = _call_matrix(projector, x, channels)
        expected = _call_matrix(matrix, projected, channels)
    else:
        product = _call_matrix(matrix, x, channels, inverse=True)
        expected = _call_matrix(projector, product, channels)
    with _MatrixCalls() as execution:
        actual = module(x)
    assert len(execution.calls) == 1
    _check(expected, actual, x, -1 if channels is None else -2)
    assert set(module.state_dict()) == {'to_irreps'}
    assert module.to_irreps.shape == (27, 27)
    assert module.from_irreps.untyped_storage().data_ptr() == module.to_irreps.untyped_storage().data_ptr()
    restored = copy.deepcopy(module)
    restored.load_state_dict(module.state_dict())
    _compare(actual, restored(x), 'single-matrix reload',
             representation_axes=(-1 if channels is None else -2,))


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize('mode', [None, 'sym', 'alt', [2, 1]])
@pytest.mark.parametrize('kind', [IrrepsProduct, IrrepsFactorize])
@pytest.mark.parametrize('channeled', [False, True])
def test_projected_single_matrix_fullgraph(mode, kind, channeled, dtype):
    """投影与无投影、双向及两种布局的完整编译前向与反向。"""
    if not torch.cuda.is_available():
        pytest.skip('CUDA unavailable')
    torch._dynamo.reset()
    module = kind(*([Irrep(1, -1)] * 3), symmetry=mode, channeled=channeled, dtype=dtype).cuda()
    shape = (2, 3, 27, 3) if channeled else (2, 3, 27)
    x = torch.randn(shape, dtype=dtype, device='cuda', requires_grad=True)
    expected = module(x)
    actual = torch.compile(module, fullgraph=True)(x)
    _check(expected, module(x), x, -2 if channeled else -1)
    _compare(expected, actual, 'projected single-matrix fullgraph',
             representation_axes=(-2 if channeled else -1,))
    reference_gradient = torch.autograd.grad(expected.square().sum(), x)[0]
    gradient = torch.autograd.grad(actual.square().sum(), x)[0]
    _compare(reference_gradient, gradient, 'projected single-matrix compiled gradient',
             representation_axes=(-2 if channeled else -1,))


@pytest.mark.contract
@pytest.mark.parametrize('kind', [IrrepsProduct, IrrepsFactorize])
@pytest.mark.parametrize('channeled', [False, True])
def test_zero_rank_projection_and_empty_batch(kind, channeled, dtype, device):
    """零秩投影保留完整坐标及可微零映射，支持空批次与非连续输入。"""
    module = kind(Irrep(0, 1), Irrep(0, 1), symmetry='alt',
                  channeled=channeled, dtype=dtype).to(device)
    assert module.symmetry_dim == module.active_irreps.dim == 0
    assert module.to_irreps.shape == (1, 1)
    for batch in (0, 3):
        shape = (batch, 1, 3) if channeled else (batch, 1)
        x = torch.randn(*shape, 2, dtype=dtype, device=device)[..., 0].requires_grad_()
        with _MatrixCalls() as execution:
            output = module(x)
        assert len(execution.calls) == 1
        assert output.shape == x.shape and torch.count_nonzero(output) == 0
        gradient = torch.autograd.grad(output.square().sum(), x, create_graph=True)[0]
        hvp = torch.autograd.grad(gradient.sum(), x)[0]
        assert torch.count_nonzero(gradient) == torch.count_nonzero(hvp) == 0


def _factors(profile, parity):
    specs = (
        ["2x0e+2x1o", "1x0e+1x1o"]
        if profile == "pair"
        else ["2x1o", "1x0e+1x1o", "1x1o"]
    )
    factors = [Irreps(spec) for spec in specs]
    return (
        factors
        if parity
        else [Irreps([(mu, (ir.l, None)) for mu, ir in factor]) for factor in factors]
    )


def _source_matrix(factors, dtype, device):
    representations = [
        o3.Irreps([(mu, (ir.l, ir.p or 1)) for mu, ir in factor]) for factor in factors
    ]
    dimensions = [factor.dim for factor in factors]
    indices = torch.cartesian_prod(
        *[torch.arange(size, device=device) for size in dimensions]
    )
    inputs = []
    for axis, (factor, source) in enumerate(zip(factors, representations)):
        plan = IrrepsOrderPlan(factor, storage="mul_ir")
        canonical = torch.eye(factor.dim, dtype=dtype, device=device)[indices[:, axis]]
        inputs.append(canonical[:, plan.from_canonical])
    with default_dtype(dtype):
        layers = []
        current = representations[0]
        for factor in representations[1:]:
            layer = o3.FullTensorProduct(current, factor).to(device)
            layers.append(layer)
            current = layer.irreps_out
    with torch.no_grad():
        output = inputs[0]
        for layer, value in zip(layers, inputs[1:]):
            output = layer(output, value)
    order = IrrepsOrderPlan(
        [
            (mu, Irrep(ir.l, ir.p if factors[0].has_parity else None))
            for mu, ir in current
        ],
        storage="mul_ir",
    )
    return output[:, order.to_canonical].T.contiguous(), order.canonical_irreps


def _call_matrix(matrix, values, channels, *, inverse=False):
    transform = matrix.T if inverse else matrix
    return (
        torch.einsum("ij,...j->...i", transform, values)
        if channels is None
        else torch.einsum("ij,...jc->...ic", transform, values)
    )


def _check(a, b, x, axis):
    _compare(a, b, "actual FullTP product-basis forward", representation_axes=(axis,))
    probe = torch.randn_like(a)

    def loss(value):
        return (value.new_tensor(0.1) * (value * probe).sum()).sin() + value.new_tensor(
            0.02
        ) * value.square().sum()

    ga, gb = [
        torch.autograd.grad(loss(value), x, create_graph=True)[0] for value in (a, b)
    ]
    _compare(ga, gb, "product-basis input gradient", representation_axes=(axis,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "product-basis input HVP", second=True, representation_axes=(axis,)
        )


@pytest.mark.contract
@pytest.mark.parametrize("profile", ["pair", "triple"])
@pytest.mark.parametrize("parity", [False, True])
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_actual_fulltp_copy_order_forward_inverse_and_three_hvps(
    profile, parity, channels, dtype, device
):
    factors = _factors(profile, parity)
    source, output_irreps = _source_matrix(factors, dtype, device)
    forward = IrrepsProduct(*factors, channeled=channels is not None, dtype=dtype).to(
        device
    )
    inverse = IrrepsFactorize(*factors, channeled=channels is not None, dtype=dtype).to(
        device
    )
    assert forward.irreps_out == output_irreps
    assert len(forward.factor_order_plans) == len(factors)
    dimension = source.shape[-1]
    shape = (2, 3, dimension) if channels is None else (2, 3, dimension, channels)
    x = (torch.randn(shape, dtype=dtype, device=device) * 0.2).requires_grad_()
    axis = -1 if channels is None else -2
    expected = _call_matrix(source, x, channels)
    _check(expected, forward(x), x, axis)
    y = torch.randn_like(expected, requires_grad=True)
    _check(_call_matrix(source, y, channels, inverse=True), inverse(y), y, axis)
    _compare(
        inverse(forward(x)), x, "product-basis roundtrip", representation_axes=(axis,)
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind", [IrrepsProduct, IrrepsFactorize])
@pytest.mark.parametrize("channeled", [False, True])
def test_product_axes_reject_einsum_size_one_broadcast(kind, channeled):
    module = kind(Irreps("2x1o"), Irreps("1x1o"), channeled=channeled)
    value = torch.randn(2, 1, 3) if channeled else torch.randn(2, 1)
    with pytest.raises(ValueError, match="declared trailing shape"):
        module(value)
    with pytest.raises(ValueError, match="declared trailing shape"):
        module(torch.tensor(1.0))


@pytest.mark.contract
@pytest.mark.parametrize("kind", [IrrepsProduct, IrrepsFactorize])
@pytest.mark.parametrize("mode", [0, 1, "yes", None])
def test_product_storage_mode_is_not_selected_by_truthiness(kind, mode):
    with pytest.raises(TypeError, match="boolean storage"):
        kind(Irrep(1, 1), Irrep(1, 1), channeled=mode)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
def test_copy_order_basis_cuda_fullgraph_reload_and_materialized_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    factors = _factors("triple", True)
    source, _ = _source_matrix(factors, dtype, "cuda")
    forward = IrrepsProduct(*factors, channeled=True, dtype=dtype).cuda()
    restored = copy.deepcopy(forward)
    restored.load_state_dict(forward.state_dict())
    x = (
        torch.randn(2, 3, source.shape[1], 3, dtype=dtype, device="cuda") * 0.2
    ).requires_grad_()
    expected = _call_matrix(source, x, 3)
    actual = torch.compile(restored, fullgraph=True)(x)
    _compare(
        expected, actual, "compiled product-basis forward", representation_axes=(-2,)
    )
    probe = torch.randn_like(expected)

    def loss(value):
        return (value.new_tensor(0.1) * (value * probe).sum()).sin() + value.new_tensor(
            0.02
        ) * value.square().sum()

    ga, gb = [
        torch.autograd.grad(loss(value), x, create_graph=True)[0]
        for value in (expected, forward(x))
    ]
    _compare(ga, gb, "product-basis source gradient", representation_axes=(-2,))
    compiled_gradient = torch.autograd.grad(loss(actual), x)[0]
    _compare(
        ga,
        compiled_gradient,
        "compiled product-basis gradient",
        representation_axes=(-2,),
    )

    def materialized(value, direction):
        gradient = torch.func.grad(lambda v: loss(restored(v)))
        return torch.func.grad(lambda v: (gradient(v) * direction).sum())(value)

    compiled_hvp = torch.compile(materialized, fullgraph=True)
    for _ in range(3):
        direction = torch.randn_like(x)
        expected_hvp = torch.autograd.grad(
            (ga * direction).sum(), x, retain_graph=True
        )[0]
        _compare(
            expected_hvp,
            compiled_hvp(x.detach(), direction),
            "compiled product-basis HVP",
            second=True,
            representation_axes=(-2,),
        )
