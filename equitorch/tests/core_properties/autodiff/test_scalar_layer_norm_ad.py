"""Scalar LayerNorm preserves native primal, affine coordinates and joint AD.

All normalized features and affine parameter coordinates are invariant scalars.
Leading sample/focus axes remain independent. Joint gradients, three HVPs and
JVPs keep all affine coordinates in Frobenius norms; no parameter-axis mean is
used. The untouched PyTorch LayerNorm is the eager mathematical/kernel oracle.
Its failing compiled forward AD is not used as an oracle.
"""

import pytest
import torch
from torch.nn import functional as F

from equitorch.nn.scalar_network import ScalarLayerNorm
from equitorch.core._layer_norm import scalar_layer_norm
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _check(a, b, name, *, second=False, parameter=False):
    assert a.shape == b.shape and a.dtype == b.dtype and a.device == b.device
    if a.numel():
        _compare(
            a,
            b,
            name,
            second=second,
            representation_axes=tuple(range(a.ndim)) if parameter else (-1,),
        )
    else:
        assert b.numel() == 0


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.parametrize(
    "batch,shape,affine,bias",
    [
        ((2, 3), (5,), True, True),
        ((), (3,), True, True),
        ((2,), (3, 4), True, True),
        ((0,), (5,), True, True),
        ((2,), (1,), True, True),
        ((2,), (5,), False, False),
        ((2,), (5,), True, False),
    ],
)
def test_joint_layer_norm_eager_and_compiled_three_forward_over_reverse_hvps(
    batch, shape, affine, bias, dtype, device
):
    torch._dynamo.reset()
    torch.manual_seed(810)
    values = [torch.randn(*batch, *shape, dtype=dtype, device=device)]
    if affine:
        values.append(torch.randn(shape, dtype=dtype, device=device))
    if bias:
        values.append(torch.randn(shape, dtype=dtype, device=device))
    values = tuple(v.requires_grad_() for v in values)
    probe = torch.randn_like(values[0])

    def apply(args, native):
        operation = scalar_layer_norm if native else F.layer_norm
        return operation(
            args[0], shape, args[1] if affine else None, args[2] if bias else None, 1e-5
        )

    assert torch.equal(apply(values, False), apply(values, True))

    def loss(args, native):
        y = apply(args, native)
        return ((y * probe).sum() * y.new_tensor(0.01)).sin() + y.new_tensor(
            0.03
        ) * y.square().sum()

    def bundle(args, tangents, native):
        gradient = torch.func.grad(
            lambda *v: loss(v, native), argnums=tuple(range(len(values)))
        )
        y, dy = torch.func.jvp(lambda *v: apply(v, native), args, tangents)
        g, h = torch.func.jvp(gradient, args, tangents)
        return y, dy, g, h

    compiled = torch.compile(
        lambda args, tangents: bundle(args, tangents, True),
        fullgraph=True,
        dynamic=False,
    )
    for _ in range(3):
        tangents = tuple(torch.randn_like(v) for v in values)
        expected = bundle(values, tangents, False)
        eager = bundle(values, tangents, True)
        actual = compiled(values, tangents)
        for observed in (eager, actual):
            for index in (0, 1):
                _check(expected[index], observed[index], "scalar norm primal/JVP")
            for order in (2, 3):
                for index, (a, b) in enumerate(zip(expected[order], observed[order])):
                    _check(
                        a,
                        b,
                        "scalar norm joint gradient/HVP",
                        second=order == 3,
                        parameter=index > 0,
                    )


@pytest.mark.higher_ad
def test_scalar_layer_norm_module_state_vmap_and_parameter_aliases(dtype, device):
    original = torch.nn.LayerNorm((3, 4), dtype=dtype, device=device)
    target = ScalarLayerNorm((3, 4), dtype=dtype, device=device)
    target.load_state_dict(original.state_dict())
    assert target.extra_repr() == original.extra_repr()
    assert (
        dict(target.named_parameters()).keys()
        == dict(original.named_parameters()).keys()
    )
    assert target.weight is target.get_parameter("weight")
    x = torch.randn(2, 5, 3, 4, dtype=dtype, device=device)
    _check(original(x), target(x), "scalar norm module state")
    weights = torch.randn(2, 3, 4, dtype=dtype, device=device)
    biases = torch.randn_like(weights)
    expected = torch.vmap(lambda a, b, c: F.layer_norm(a, (3, 4), b, c))(
        x, weights, biases
    )
    actual = torch.vmap(lambda a, b, c: scalar_layer_norm(a, (3, 4), b, c))(
        x, weights, biases
    )
    _check(expected, actual, "scalar norm vmap")


def _third_derivatives(device, native, *, direction=None, displacement=0.0):
    generator = torch.Generator(device=device).manual_seed(812)
    values = tuple(
        torch.randn(shape, dtype=torch.float64, device=device, generator=generator)
        for shape in ((3, 5), (5,), (5,))
    )
    probe = torch.randn((3, 5), dtype=torch.float64, device=device, generator=generator)
    u = tuple(
        torch.randn(v.shape, dtype=v.dtype, device=device, generator=generator)
        for v in values
    )
    v = tuple(
        torch.randn(z.shape, dtype=z.dtype, device=device, generator=generator)
        for z in values
    )
    if direction is not None:
        values = tuple(a + displacement * b for a, b in zip(values, direction))
    values = tuple(a.requires_grad_() for a in values)
    y = (scalar_layer_norm if native else F.layer_norm)(
        values[0], (5,), values[1], values[2]
    )
    loss = ((y * probe).sum() * y.new_tensor(0.01)).sin() + y.new_tensor(
        0.03
    ) * y.square().sum()
    g = torch.autograd.grad(loss, values, create_graph=True)
    h = torch.autograd.grad(
        sum((a * b).sum() for a, b in zip(g, u)), values, create_graph=True
    )
    third = torch.autograd.grad(sum((a * b).sum() for a, b in zip(h, v)), values)
    return h, third, v


@pytest.mark.higher_ad
def test_native_third_derivative_matches_actual_source_hvp_finite_differences(device):
    _, actual, direction = _third_derivatives(device, True)
    step = 1e-5
    low = _third_derivatives(device, False, direction=direction, displacement=-step)[0]
    high = _third_derivatives(device, False, direction=direction, displacement=step)[0]
    for a, b, value in zip(low, high, actual):
        _check(
            (b - a) / (2 * step),
            value,
            "native third/source HVP FD",
            second=True,
            parameter=True,
        )


@pytest.mark.higher_ad
@pytest.mark.xfail(
    strict=True,
    reason="Native Torch LayerNorm third input derivative loses saved-statistic terms",
)
def test_original_torch_third_input_derivative_matches_its_hvp_finite_difference():
    _, original, direction = _third_derivatives("cpu", False)
    step = 1e-5
    low = _third_derivatives("cpu", False, direction=direction, displacement=-step)[0][
        0
    ]
    high = _third_derivatives("cpu", False, direction=direction, displacement=step)[0][
        0
    ]
    _check(
        (high - low) / (2 * step),
        original[0],
        "original native Torch third FD",
        second=True,
        parameter=True,
    )


@pytest.mark.higher_ad
@pytest.mark.cuda
@pytest.mark.parametrize("storage", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("autocast", [False, True])
def test_scalar_norm_native_first_vjp_dtype_and_autocast(storage, autocast, device):
    torch.manual_seed(811)
    x = torch.randn(4, 7, dtype=storage, device=device, requires_grad=True)
    weight = torch.randn(7, dtype=torch.float32, device=device, requires_grad=True)
    bias = torch.randn_like(weight, requires_grad=True)
    if device == "cuda" and storage == torch.bfloat16 and not autocast:
        for operation in (F.layer_norm, scalar_layer_norm):
            with pytest.raises(RuntimeError, match="scalar type"):
                operation(x, (7,), weight, bias)
        return
    with torch.autocast(device, dtype=torch.bfloat16, enabled=autocast):
        expected = F.layer_norm(x, (7,), weight, bias)
        actual = scalar_layer_norm(x, (7,), weight, bias)
    assert actual.dtype == expected.dtype and torch.equal(actual, expected)
    probe = torch.randn_like(expected)
    gradients = [
        torch.autograd.grad((out * probe).sum(), (x, weight, bias))
        for out in (expected, actual)
    ]
    assert all(torch.equal(a, b) for a, b in zip(*gradients))
