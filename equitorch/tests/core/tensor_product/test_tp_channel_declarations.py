"""TP channel declarations never alias base multiplicity or storage ranks.

Features/gradients/HVPs carry O(3)/SO(3), independent base copies and C are
invariant. External path weights and their coordinates are invariant. Actual
e3nn uuu/uvu/uuw instructions provide forward/joint derivative oracles. Errors
retain coefficient L2 after batch/channel means, parameter Frobenius otherwise.
"""

import pytest
import torch
from e3nn import o3

from equitorch import Irreps, ChanneledIrreps, TensorProduct, FullTensorProduct
from equitorch.irreps import IrrepsOrderPlan
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

dtype, device = symmetry.dtype, symmetry.device
_CASES = [("uuu", False), ("u1u", False), ("u1u", True), ("uu1", False), ("uu1", True)]


@pytest.mark.contract
@pytest.mark.parametrize("channels", [1, 3, 32])
@pytest.mark.parametrize("single_axis", [False, True])
def test_full_u1u_backend_keeps_single_channel_storage(
    channels, single_axis, dtype, device
):
    attributes = Irreps("1x0e+1x1o+1x2e")
    declared = ChanneledIrreps(attributes, 1) if single_axis else attributes
    with default_dtype(dtype):
        target = FullTensorProduct(
            ChanneledIrreps(Irreps("2x0e+2x1o"), channels), declared, mode="u1u"
        ).to(device)
    assert int(target.backend._poly.inputs[1].size) == attributes.dim
    x = torch.randn(4, 8, channels, device=device, dtype=dtype)
    angular = torch.randn(4, attributes.dim, device=device, dtype=dtype)
    value = angular.unsqueeze(-1) if single_axis else angular
    observed = []

    def inspect_input(module, inputs):
        second = inputs[1]
        observed.append((second.shape, second.untyped_storage().data_ptr()))

    handle = target.backend.register_forward_pre_hook(inspect_input)
    try:
        target(x, value)
    finally:
        handle.remove()
    assert observed == [(angular.shape, angular.untyped_storage().data_ptr())]


def _order(base, C, device):
    raw = [(C, (ir.l, ir.p)) for mu, ir in base for _ in range(mu)]
    plan = IrrepsOrderPlan.from_spec(raw, storage="mul_ir")
    return (
        # All-even O(3) labels give e3nn the same unconstrained proper-rotation
        # CG paths as an unlabelled SO(3) declaration.
        o3.Irreps(
            [
                (C, (ir.l, 1 if ir.p is None else ir.p))
                for mu, ir in base
                for _ in range(mu)
            ]
        ),
        torch.tensor(plan.from_canonical, device=device),
        torch.tensor(plan.to_canonical, device=device),
    )


@pytest.mark.contract
@pytest.mark.parametrize("mode,single_axis", _CASES)
@pytest.mark.parametrize("C", [2, 3])
@pytest.mark.parametrize("parity", [False, True])
def test_actual_tp_base_mu_and_channel_roles(
    mode, single_axis, C, parity, dtype, device
):
    torch.manual_seed(918)
    base = Irreps("2x0e+2x1o+2x2e" if parity else "2x0+2x1+2x2")
    channels = [C, 1 if mode == "u1u" else C, 1 if mode == "uu1" else C]
    specs = [ChanneledIrreps(base, ch) for ch in channels]
    if mode == "u1u" and not single_axis:
        specs[1] = base
    if mode == "uu1" and not single_axis:
        specs[2] = base
    with default_dtype(dtype):
        target = TensorProduct(*specs, mode=mode, internal_weights=False).to(device)
        orders = [_order(base, ch, device) for ch in channels]
        source = o3.TensorProduct(
            *(r[0] for r in orders),
            [
                (*path, {"uuu": "uuu", "u1u": "uvu", "uu1": "uuw"}[mode], True)
                for path in target.weight_paths
            ],
            internal_weights=False,
            shared_weights=False,
        ).to(device)
    assert target.irreps_in2_base == base and target.irreps_out_base == base
    N = 4
    a = (torch.randn(N, base.dim, C, dtype=dtype, device=device) * 0.2).requires_grad_()
    b = (
        torch.randn(N, base.dim, channels[1], dtype=dtype, device=device) * 0.2
    ).requires_grad_()
    if mode == "u1u" and not single_axis:
        b = b.squeeze(-1).detach().requires_grad_()
    w = (
        torch.randn(N, C, len(target.weight_paths), dtype=dtype, device=device) * 0.3
    ).requires_grad_()

    def reference(x, y, z):
        raw = source(
            x.flatten(1).index_select(-1, orders[0][1]),
            y.flatten(1).index_select(-1, orders[1][1]),
            z.transpose(-1, -2).flatten(1),
        )
        result = raw.index_select(-1, orders[2][2]).reshape(N, base.dim, channels[2])
        return result.squeeze(-1) if mode == "uu1" and not single_axis else result

    expected, actual = reference(a, b, w), target(a, b, w)

    def compare(x, y, name, second=False):
        if x.ndim == 2:
            x, y = x.unsqueeze(-1), y.unsqueeze(-1)
        _compare(x, y, name, second=second, representation_axes=(-2,))

    compare(expected, actual, "declared TP actual source")
    probe = torch.randn_like(expected)

    def loss(value):
        return ((value * probe).sum() / 10).sin() + 0.03 * value.square().sum()

    vars = (a, b, w)
    ga = torch.autograd.grad(loss(expected), vars, create_graph=True)
    gb = torch.autograd.grad(loss(actual), vars, create_graph=True)
    for i, (x, y) in enumerate(zip(ga, gb)):
        if i < 2:
            compare(x, y, "declared TP input gradient")
        else:
            _compare(
                x,
                y,
                "declared TP external weight gradient",
                representation_axes=(-2, -1),
            )
    for _ in range(3):
        tangents = tuple(torch.randn_like(v) * 0.1 for v in vars)
        ha, hb = [
            torch.autograd.grad(
                sum((g * t).sum() for g, t in zip(grad, tangents)),
                vars,
                retain_graph=True,
            )
            for grad in (ga, gb)
        ]
        for i, (x, y) in enumerate(zip(ha, hb)):
            if i < 2:
                compare(x, y, "declared TP input joint 3HVP", True)
            else:
                _compare(
                    x,
                    y,
                    "declared TP weight joint 3HVP",
                    second=True,
                    representation_axes=(-2, -1),
                )
    if mode == "u1u":
        with pytest.raises(ValueError, match="second input"):
            target(a, b.squeeze(-1) if single_axis else b.unsqueeze(-1), w)


@pytest.mark.contract
@pytest.mark.parametrize("kind", [TensorProduct, FullTensorProduct])
def test_plain_mu_does_not_select_channels(kind):
    base = Irreps("2x0e+2x1o")
    model = kind(base, base, base) if kind is TensorProduct else kind(base, base)
    assert model.C == 1 and model.irreps_in1_base == base
    if kind is TensorProduct:
        with pytest.raises(ValueError, match="channels"):
            kind(ChanneledIrreps(base, 2), base, ChanneledIrreps(base, 2))
    else:
        with pytest.raises(ValueError, match="channels"):
            kind(ChanneledIrreps(base, 2), base)


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_illegal_operand_channels_reject_before_backend(mode):
    base = Irreps("2x0e+2x1o")
    specs = [ChanneledIrreps(base, 2)] * 3
    if mode == "uuu":
        specs[2] = ChanneledIrreps(base, 3)
    with pytest.raises(ValueError, match="channels"):
        TensorProduct(*specs, mode=mode)


@pytest.mark.contract
@pytest.mark.parametrize("mode,single_axis", _CASES)
def test_declared_single_channel_empty_batch(mode, single_axis, dtype, device):
    base = Irreps("2x0e+2x1o")
    specs = [
        ChanneledIrreps(base, 2),
        ChanneledIrreps(base, 1 if mode == "u1u" else 2),
        ChanneledIrreps(base, 1 if mode == "uu1" else 2),
    ]
    if mode == "u1u" and not single_axis:
        specs[1] = base
    if mode == "uu1" and not single_axis:
        specs[2] = base
    target = TensorProduct(*specs, mode=mode, internal_weights=False).to(
        dtype=dtype, device=device
    )
    a = torch.empty(0, base.dim, 2, dtype=dtype, device=device, requires_grad=True)
    b = torch.empty(
        (0, base.dim)
        if mode == "u1u" and not single_axis
        else (0, base.dim, 1 if mode == "u1u" else 2),
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    w = torch.empty(
        0, 2, len(target.weight_paths), dtype=dtype, device=device, requires_grad=True
    )
    y = target(a, b, w)
    assert y.shape == (
        (0, base.dim)
        if mode == "uu1" and not single_axis
        else (0, base.dim, 1 if mode == "uu1" else 2)
    )
    g = torch.autograd.grad(y.sum(), (a, b, w), create_graph=True)
    h = torch.autograd.grad(sum(v.square().sum() for v in g), (a, b, w))
    assert all(v.numel() == 0 for v in (*g, *h))


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("mode,single_axis", _CASES)
def test_declared_tp_fullgraph_gradients(mode, single_axis, dtype):
    torch.manual_seed(788)
    base = Irreps("2x0e+2x1o")
    specs = [
        ChanneledIrreps(base, 2),
        ChanneledIrreps(base, 1 if mode == "u1u" else 2),
        ChanneledIrreps(base, 1 if mode == "uu1" else 2),
    ]
    if mode == "u1u" and not single_axis:
        specs[1] = base
    if mode == "uu1" and not single_axis:
        specs[2] = base
    target = TensorProduct(*specs, mode=mode, internal_weights=False).to(
        dtype=dtype, device="cuda"
    )
    a = (torch.randn(4, base.dim, 2, dtype=dtype, device="cuda") * 0.2).requires_grad_()
    b = (
        torch.randn(
            (4, base.dim)
            if mode == "u1u" and not single_axis
            else (4, base.dim, 1 if mode == "u1u" else 2),
            dtype=dtype,
            device="cuda",
        )
        * 0.2
    ).requires_grad_()
    w = (
        torch.randn(4, 2, len(target.weight_paths), dtype=dtype, device="cuda") * 0.3
    ).requires_grad_()
    torch._dynamo.reset()
    compiled = torch.compile(target, fullgraph=True, dynamic=False)
    compiled(a, b, w)
    expected, actual = target(a, b, w), compiled(a, b, w)
    _compare(
        expected,
        actual,
        "declared TP fullgraph",
        representation_axes=(-2,) if expected.ndim == 3 else (-1,),
    )
    ga = torch.autograd.grad(expected.square().sum(), (a, b, w))
    gb = torch.autograd.grad(actual.square().sum(), (a, b, w))
    for i, (x, y) in enumerate(zip(ga, gb)):
        _compare(
            x,
            y,
            "declared TP compiled gradient",
            representation_axes=(-2, -1) if i == 2 else (-2,) if x.ndim == 3 else (-1,),
        )
