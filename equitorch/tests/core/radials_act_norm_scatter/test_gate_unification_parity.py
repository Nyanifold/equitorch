"""Shared scalar/gate equivalence, source-degree routing and group actions.

Full coefficients carry SO(3); truncated and m-block coefficients carry local
SO(2). Gates are invariant real scalars. Batch, focus and channel axes do not
mix. For the invariant squared-output objective, input gradients and HVPs carry
input representations; gate/parameter derivatives are invariant. Covectors, if
used, carry the dual action. All errors use representation L2, plus worst L2.
"""

import importlib

import pytest
import torch
from torch import nn

from equitorch.irreps import SphericalLayout
from equitorch.nn import SphericalGate, LinearSwiGLU, LinearPairProduct, SmoothLeakyReLU
from equitorch.core import Gate, SO2RealGate, ScalarActivation, SwiGLU, PairProduct
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils import symmetry


dtype = symmetry.dtype
device = symmetry.device


@pytest.mark.parity
@pytest.mark.parametrize("so2", [False, True])
def test_explicit_shared_scalar_gate_group(so2, dtype, device):
    from equitorch.irreps import Irreps, SO2RealIrreps, ChanneledIrreps

    spec = SO2RealIrreps("2x0 + 3x1 + 2x2") if so2 else Irreps("2x0e + 3x1o + 2x2e")
    copies = sum(mul for mul, _ in spec)
    layer = (SO2RealGate if so2 else Gate)(
        None, ChanneledIrreps(spec, 3), gate_groups=(0,) * copies
    ).to(device)
    x = torch.randn(4, spec.dim, 3, dtype=dtype, device=device, requires_grad=True)
    g = torch.randn(4, 1, 3, dtype=dtype, device=device, requires_grad=True)
    a, b = layer(x, g), x * g
    _compare(a, b, name="shared_scalar_gate")
    ga = torch.autograd.grad(a.square().sum(), (x, g), create_graph=True)
    gb = torch.autograd.grad(b.square().sum(), (x, g), create_graph=True)
    for va, vb in zip(ga, gb):
        _compare(va, vb, name="shared_gate_gradient")
    assert layer.num_gates == 1
    with pytest.raises(ValueError, match="gate_groups"):
        (SO2RealGate if so2 else Gate)(
            None, ChanneledIrreps(spec, 3), gate_groups=(1,) * copies
        )


def _compare(left, right, *, axes=(-2,), name="value"):
    double = left.dtype == torch.float64
    return compare_tensor(
        left,
        right,
        representation_axes=axes,
        atol=2e-10 if double else 3e-5,
        rtol=2e-9 if double else 3e-4,
        name=name,
    )


def _source(framework):
    if framework == "fairchem":
        importlib.import_module("equitorch.tests.utils.fairchem")

        return importlib.import_module("fairchem.core.models.uma.nn.activation")
    utils = importlib.import_module("equitorch.tests.utils." + framework)
    return (
        utils._REF["activation"]
        if framework == "equiformer_v2"
        else utils.REF["activation"]
    )


@pytest.mark.parity
@pytest.mark.parametrize(
    "framework,order,L,M",
    [
        ("equiformer_v2", "l_major", 3, 3),
        ("equiformer_v2", "l_major", 3, 1),
        ("equiformer_v3", "l_major", 3, 2),
        ("equiformer_v3", "m_block", 3, 1),
        ("fairchem", "l_major", 3, 3),
        ("fairchem", "m_block", 3, 2),
        ("fairchem", "l_major", 0, 0),
    ],
)
def test_gate_source_forward_gradient_hvp(framework, order, L, M, dtype, device):
    source = _source(framework)
    C = 3
    if framework == "equiformer_v2":
        ref = source.GateActivation(L, M, C).to(device)
    elif framework == "equiformer_v3":
        ref = source.GateActivation(L, M, use_m_primary=order == "m_block").to(device)
    else:
        ref = source.GateActivation(L, M, C, m_prime=order == "m_block").to(device)
    target = SphericalGate(L, M, C, order=order).to(device)
    expected_type = Gate if M == L and order == "l_major" else SO2RealGate
    assert isinstance(target.tensor_gate, expected_type)
    B, F = 2, 3
    x = torch.randn(B, F, target.plan.dim, C, dtype=dtype, device=device)
    g = torch.randn(B, F, L, C, dtype=dtype, device=device)

    def reference(a, b):
        features = a.flatten(0, 1)
        scalars = b.reshape(B * F, L * C)
        y = (
            ref(features, scalars)
            if framework == "equiformer_v3"
            else ref(scalars, features)
        )
        return y.reshape_as(a)

    values, gradients, hvps = [], [], []
    vx, vg = torch.randn_like(x), torch.randn_like(g)
    for call in (reference, target):
        a, b = x.detach().requires_grad_(), g.detach().requires_grad_()
        y = call(a, b)
        values.append(y)
        first = torch.autograd.grad(
            y.square().sum(), (a, b), create_graph=True, allow_unused=True
        )
        first = tuple(
            torch.zeros_like(v) if derivative is None else derivative
            for derivative, v in zip(first, (a, b))
        )
        gradients.append(first)
        directional = (first[0] * vx).sum() + (first[1] * vg).sum()
        second = torch.autograd.grad(directional, (a, b), allow_unused=True)
        hvps.append(
            tuple(
                torch.zeros_like(v) if derivative is None else derivative
                for derivative, v in zip(second, (a, b))
            )
        )
    _compare(*values, name="gate output")
    for index in range(2):
        if index and L == 0:
            continue
        _compare(gradients[0][index], gradients[1][index], name="input/gate gradient")
        _compare(hvps[0][index], hvps[1][index], name="joint input/gate HVP")
    # Independent focus slots cannot affect each other's output.
    shifted = g.clone()
    if L:
        shifted[0, 1] += 1
        _compare(target(x, shifted)[1], target(x, g)[1], name="batch isolation")
        _compare(target(x, shifted)[0, 0], target(x, g)[0, 0], name="focus isolation")


@pytest.mark.parity
@pytest.mark.parametrize(
    "order,M", [("l_major", 3), ("l_major", 1), ("m_block", 2), ("l_major", 0)]
)
def test_gate_group_actions_and_derivatives(order, M, dtype, device):
    L, C, N = 3, 3, 4
    gate = SphericalGate(L, M, C, order=order).to(device)
    x = torch.randn(N, gate.plan.dim, C, dtype=dtype, device=device)
    g = torch.randn(N, L, C, dtype=dtype, device=device)

    def action(value):
        if M == L and order == "l_major":
            return symmetry.rotate_features(value, gate.plan.so3_irreps)
        labels = gate.plan.components
        indexes = {label: i for i, label in enumerate(labels)}
        entries = []
        phi = value.new_tensor(0.731)
        for degree, copy, m in labels:
            if not m:
                entries.append(value[:, indexes[(degree, copy, 0)]])
            elif m > 0:
                entries.append(
                    torch.cos(m * phi) * value[:, indexes[(degree, copy, m)]]
                    - torch.sin(m * phi) * value[:, indexes[(degree, copy, -m)]]
                )
            else:
                entries.append(
                    torch.sin(-m * phi) * value[:, indexes[(degree, copy, -m)]]
                    + torch.cos(m * phi) * value[:, indexes[(degree, copy, m)]]
                )
        return torch.stack(entries, dim=1)

    outputs, gradients, hvps = [], [], []
    v = torch.randn_like(x)
    for value, tangent in ((x, v), (action(x), action(v))):
        a = value.detach().requires_grad_()
        b = g.detach().requires_grad_()
        y = gate(a, b)
        first = torch.autograd.grad(y.square().sum(), (a, b), create_graph=True)
        second = torch.autograd.grad((first[0] * tangent).sum(), (a, b))
        outputs.append(y)
        gradients.append(first)
        hvps.append(second)
    for left, right in (
        (outputs[0], outputs[1]),
        (gradients[0][0], gradients[1][0]),
        (hvps[0][0], hvps[1][0]),
    ):
        _compare(action(left), right, name="equivariance")
    for left, right in ((gradients[0][1], gradients[1][1]), (hvps[0][1], hvps[1][1])):
        _compare(left, right, name="invariant gate derivative")


@pytest.mark.parity
def test_spherical_plan_matches_original_mapping_and_keeps_copy_labels():
    importlib.import_module("equitorch.tests.utils.fairchem")
    from fairchem.core.models.uma.common.so3 import CoefficientMapping

    original = CoefficientMapping(3, 1)
    plan = SphericalLayout(3, 1)
    assert tuple(original.to_m.argmax(1).tolist()) == plan.inverse_component_order
    counts = (2, 3, 1, 2)
    for order in ("l_major", "m_block"):
        layout = SphericalLayout(3, 1, order=order, multiplicities=counts)
        assert len(layout.components) == sum(
            count * (2 * min(degree, 1) + 1) for degree, count in enumerate(counts)
        )
        assert len(set(layout.components)) == layout.dim
        assert all(abs(m) <= 1 for _, _, m in layout.components)
        assert len(layout.copy_degrees) == sum(counts) + sum(counts[1:])
        full = torch.randn(2, layout.full_dim, 3)
        retained = full[:, layout.full_indices]
        restored = torch.zeros_like(full)
        restored[:, layout.full_indices] = retained
        omitted = list(set(range(layout.full_dim)) - set(layout.full_indices))
        torch.testing.assert_close(
            restored[:, omitted], torch.zeros_like(restored[:, omitted])
        )
        with pytest.raises(ValueError, match="complete"):
            _ = layout.so3_irreps


@pytest.mark.parity
@pytest.mark.parametrize(
    "problem", ["rank", "flat_gates", "channels", "batch", "cutoff", "order"]
)
def test_gate_rejects_undeclared_shapes(problem):
    if problem == "cutoff":
        with pytest.raises(ValueError):
            SphericalLayout(2, 3)
        return
    if problem == "order":
        with pytest.raises(ValueError):
            SphericalLayout(2, 1, order="guess")
        return
    gate = SphericalGate(2, 1, 3)
    x = torch.randn(4, 7, 3)
    g = torch.randn(4, 2, 3)
    if problem == "rank":
        x = x.flatten(1)
    if problem == "flat_gates":
        g = g.flatten(1)
    if problem == "channels":
        x = x[:, :, :2]
    if problem == "batch":
        g = g[:1]
    with pytest.raises(ValueError):
        gate(x, g)


@pytest.mark.parity
@pytest.mark.parametrize(
    "framework,kind",
    [
        ("equiformer_v2", "scaled_silu"),
        ("fairchem", "scaled_sigmoid"),
        ("equiformer_v2", "smooth"),
        ("fairchem", "scaled_smooth"),
        ("equiformer_v2", "linear_swiglu"),
        ("fairchem", "scaled_linear_swiglu"),
        ("equiformer_v3", "linear_swiglu"),
        ("equiformer_v3", "linear_pair"),
    ],
)
def test_scalar_compositions_exact_reference_maps(framework, kind, dtype, device):
    source = _source(framework)
    from equitorch.tests.utils.allegro import default_dtype

    with default_dtype(dtype):
        if kind == "scaled_silu":
            ref, target = (
                source.ScaledSiLU(),
                ScalarActivation(nn.SiLU(), scale=1.6791767923989418),
            )
        elif kind == "scaled_sigmoid":
            ref, target = (
                source.ScaledSigmoid(),
                ScalarActivation(nn.Sigmoid(), scale=1.8467055342154763),
            )
        elif kind == "smooth":
            ref, target = source.SmoothLeakyReLU(), SmoothLeakyReLU()
        elif kind == "scaled_smooth":
            ref, target = (
                source.ScaledSmoothLeakyReLU(),
                SmoothLeakyReLU(scale=1.531320475574866),
            )
        elif kind == "linear_pair":
            ref, target = source.LinearSquare(4, 3), LinearPairProduct(4, 3)
        elif framework == "equiformer_v3":
            ref, target = source.LinearSwiGLU(4, 3), LinearSwiGLU(4, 3)
        elif kind == "scaled_linear_swiglu":
            ref, target = (
                source.ScaledSwiGLU(4, 3),
                LinearSwiGLU(4, 3, scale=1.6791767923989418),
            )
        else:
            ref, target = source.SwiGLU(4, 3), LinearSwiGLU(4, 3)
    ref.to(device)
    target.to(device)
    session = ConversionSession(ref, target)
    if hasattr(target, "linear"):
        session.common(ref.w if hasattr(ref, "w") else ref.linear, target.linear)
    session.common()
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(2, 3, 4, dtype=dtype, device=device)
    _compare(ref(x), target(x), axes=(-1,), name="scalar source formula")
    check = parameter_gradient_check(
        conversion,
        ref,
        target,
        reference_objective=lambda model, value: model(value).square().sum(),
        target_objective=lambda model, value: model(value).square().sum(),
        variable=x,
    )
    assert check()
    # Also exercise input curvature of stateless activations.
    derivatives = []
    for model in (ref, target):
        value = x.detach().requires_grad_()
        first = torch.autograd.grad(
            model(value).square().sum(), value, create_graph=True
        )[0]
        second = torch.autograd.grad(first.sum(), value)[0]
        derivatives.append((first, second))
    for index in range(2):
        _compare(
            derivatives[0][index],
            derivatives[1][index],
            axes=(-1,),
            name="scalar derivatives",
        )


@pytest.mark.parity
@pytest.mark.parametrize("activation", [SwiGLU, PairProduct])
def test_scalar_pairs_reject_odd_channels(activation):
    with pytest.raises(ValueError, match="even"):
        activation()(torch.randn(2, 5))


@pytest.mark.parity
@pytest.mark.parametrize("individual", [True, False])
def test_allegro_raw_gate_nonunit_alpha_and_dtype_move(individual, dtype, device):
    from equitorch.tests.utils.allegro import RefMakeWeightedChannels, default_dtype
    from e3nn import o3
    from equitorch.nn.models.allegro.channels import MakeWeightedChannels

    # Construct both at fp32, then move to the requested precision. The
    # reference's per-block alpha matrix retains its constructor rounding.
    with default_dtype(torch.float32):
        ref = RefMakeWeightedChannels(
            o3.Irreps("1x0e+1x1o+1x2e"),
            3,
            alpha=0.37,
            weight_individual_irreps=individual,
        )
        target = MakeWeightedChannels(
            "1x0e+1x1o+1x2e", 3, alpha=0.37, weight_individual_irreps=individual
        )
    ref.to(device=device, dtype=dtype)
    target.to(device=device, dtype=dtype)
    assert isinstance(target.gate, Gate)
    x = torch.randn(5, 9, dtype=dtype, device=device)
    w = torch.randn(5, target.weight_numel, dtype=dtype, device=device)
    outputs, derivatives = [], []
    for call in (lambda a, b: ref(a, b).transpose(-1, -2), target):
        a = x.detach().requires_grad_()
        b = w.detach().requires_grad_()
        y = call(a, b)
        first = torch.autograd.grad(y.square().sum(), (a, b), create_graph=True)
        second = torch.autograd.grad(first[0].sum(), b)[0]
        outputs.append(y)
        derivatives.append((*first, second))
    _compare(*outputs, name="Allegro alpha/channels")
    for index in range(3):
        _compare(
            derivatives[0][index],
            derivatives[1][index],
            axes=(-1,),
            name="Allegro derivatives",
        )


@pytest.mark.parity
def test_degree_layer_scale_reuses_gate_and_preserves_parameter_map(dtype, device):
    importlib.import_module("equitorch.tests.utils.fairchem")
    from fairchem.core.models.uma.nn.layer_norm import (
        EquivariantDegreeLayerScale as Ref,
    )
    from equitorch.nn.models.fairchem.layer_norm import EquivariantDegreeLayerScale as Target
    from equitorch.tests.utils.allegro import default_dtype

    with default_dtype(dtype):
        ref, target = Ref(3, 4), Target(3, 4)
    ref.to(device)
    target.to(device)
    assert isinstance(target.gate, Gate)
    session = ConversionSession(ref, target)
    session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(2, 16, 4, dtype=dtype, device=device)
    _compare(ref(x), target(x), name="degree scale")
    check = parameter_gradient_check(
        report,
        ref,
        target,
        reference_objective=lambda module, value: module(value).square().sum(),
        target_objective=lambda module, value: module(value).square().sum(),
        variable=x,
    )
    assert check()


@pytest.mark.parity
def test_reordered_so2_gate_preserves_distinct_base_copies(dtype, device):
    from equitorch.irreps import ChanneledIrreps

    plan = SphericalLayout(3, 1, multiplicities=(2, 3, 1, 2))
    gate = SO2RealGate(
        None, ChanneledIrreps(plan.so2_irreps, 3), component_order=plan.component_order
    ).to(device)
    x = torch.randn(4, plan.dim, 3, dtype=dtype, device=device)
    values = torch.randn(
        4, gate.num_gates, 3, dtype=dtype, device=device, requires_grad=True
    )
    # Derive the mathematical copy labels independently of the gate's index buffer.
    copies = [
        (m, degree, copy)
        for m in range(2)
        for degree, count in enumerate(plan.multiplicities)
        if degree >= m
        for copy in range(count)
    ]
    y = gate(x, values)
    i = plan.components.index((2, 0, 1))
    j = plan.components.index((2, 0, -1))
    copy_index = copies.index((1, 2, 0))
    for index in (i, j):
        derivative = torch.autograd.grad(y[1, index, 2], values, retain_graph=True)[0]
        expected = torch.zeros_like(values)
        expected[1, copy_index, 2] = x[1, index, 2]
        _compare(derivative, expected, name="copy and cos/sin gate sharing")


@pytest.mark.parity
@pytest.mark.parametrize("order", [(0, 0, 1), (True, 1, 2), (0, 1), (0, 1, 3)])
def test_so2_component_plan_rejects_non_bijections(order):
    from equitorch.irreps import SO2RealIrreps

    with pytest.raises(ValueError, match="permutation"):
        SO2RealGate(None, SO2RealIrreps("1x0+1x1"), component_order=order)


@pytest.mark.parity
def test_complex_extension_does_not_guess_noncanonical_layout():
    from equitorch.irreps import SO2RealIrreps

    with pytest.raises(ValueError, match="only for real"):
        SO2RealGate(
            None, SO2RealIrreps("2x0+1x1"), mode="complex", component_order=(1, 0, 2, 3)
        )
