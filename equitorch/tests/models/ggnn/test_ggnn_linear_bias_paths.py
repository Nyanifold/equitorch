"""GGNN missing-path scalar biases retain their independent source coordinates.

Features and their gradients/HVPs carry the declared O(3) action. Biases and
matrix coordinates are invariant. Odd scalars have no bias. Source raw blocks
are explicitly permuted to canonical storage. The installed e3nn code generator
requires one sample when a bias has no input path, so each actual source call
uses one row. Native arbitrary/empty batch storage is checked separately.
"""

import copy

import pytest
import torch
from e3nn.o3 import Linear as SourceLinear

from equitorch.convert.models.ggnn import map_linear
from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.irreps import Irreps, IrrepsOrderPlan
from equitorch.nn.models.ggnn import Linear
from equitorch.core.rotation import RepresentationAction, RepresentationMatrix
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device

PROFILES = [
    ("2x1o+1x2e", "1x1o+3x0e+1x0o"),
    ("1x2e+1x1o+1x1o", "1x0e+1x1o+2x0e+1x2e"),
    ("2x1o", "3x0e+1x0o+1x2e"),
    ("2x0e+1x1o", "1x0e+1x1o+2x0e"),
]


def _pair(profile, dtype, device):
    incoming, outgoing = PROFILES[profile]
    source = SourceLinear(incoming, outgoing, biases=True, _optimize_einsums=False).to(
        dtype=dtype, device=device
    )
    target = Linear(Irreps(incoming), Irreps(outgoing), biases=True).to(
        dtype=dtype, device=device
    )
    with torch.no_grad():
        source.bias.copy_(torch.tensor([0.2, -0.4, 0.7], dtype=dtype, device=device))
    session = ConversionSession(source, target)
    scalar_order = (2, 0, 1) if profile == 1 else (0, 1, 2)
    with session.planning():
        map_linear(session, source, target, output_copy_order={"0e": scalar_order})
    report = session.finish(
        source_constant=lambda name: (
            "Source reachability mask" if name == "output_mask" else None
        ),
        target_constant=lambda name: None,
    )
    incoming_order = IrrepsOrderPlan(source.irreps_in, storage="mul_ir")
    outgoing_order = IrrepsOrderPlan(source.irreps_out, storage="mul_ir")

    def reference_call(model, value):
        raw = value[..., list(incoming_order.from_canonical)]
        output = torch.cat([model(row.unsqueeze(0)) for row in raw], dim=0)
        canonical = output[..., list(outgoing_order.to_canonical)]
        return torch.cat((canonical[..., list(scalar_order)], canonical[..., 3:]), -1)

    return source, target, report, reference_call


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("profile", range(len(PROFILES)))
def test_actual_linear_bias_without_scalar_input(profile, dtype, device):
    torch.manual_seed(313)
    source, target, report, reference_call = _pair(profile, dtype, device)
    x = torch.randn(
        3, target.irreps_in.dim, dtype=dtype, device=device, requires_grad=True
    )
    expected, observed = reference_call(source, x), target(x)
    _compare(expected, observed, "GGNN scalar bias output", representation_axes=(-1,))
    if target.linear is not None:
        ga = torch.autograd.grad(expected.square().sum(), x, create_graph=True)[0]
        gb = torch.autograd.grad(observed.square().sum(), x, create_graph=True)[0]
        _compare(ga, gb, "GGNN input gradient", representation_axes=(-1,))
        for _ in range(3):
            direction = torch.randn_like(x)
            ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
            hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
            _compare(ha, hb, "GGNN input HVP", representation_axes=(-1,), second=True)
    checked = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: (
            reference_call(model, value).square().sum()
        ),
        target_objective=lambda model, value: model(value).square().sum(),
        variable=x,
        parameter_hvp_projections=3,
    )()
    assert checked
    # The O(3) action includes inversion, fixing even bias and reversing odd scalars.
    rotation = -symmetry.rotation_matrix(dtype=dtype, device=device)
    input_action = RepresentationAction(target.irreps_in).to(device)
    output_action = RepresentationAction(target.irreps_out).to(device)
    input_matrix = RepresentationMatrix(target.irreps_in).to(device)(rotation)
    output_matrix = RepresentationMatrix(target.irreps_out).to(device)(rotation)
    _compare(
        target(input_action(x, rep=input_matrix)),
        output_action(target(x), rep=output_matrix),
        "GGNN bias O(3) action",
        representation_axes=(-1,),
    )
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict())
    _compare(target(x), restored(x), "GGNN bias reload", representation_axes=(-1,))
    empty = x[:0]
    assert target(empty).shape == (0, target.irreps_out.dim)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_missing_scalar_bias_compiled_joint_ad(dtype, device):
    _, target, _, _ = _pair(0, dtype, device)
    x = torch.randn(3, target.irreps_in.dim, dtype=dtype, device=device)
    state = dict(target.named_parameters())

    def objective(parameters, value):
        return torch.func.functional_call(target, parameters, (value,)).square().sum()

    def bundle(parameters, value, directions, tangent):
        return torch.func.jvp(
            torch.func.grad(objective, argnums=(0, 1)),
            (parameters, value),
            (directions, tangent),
        )

    directions = {name: torch.randn_like(value) for name, value in state.items()}
    tangent = torch.randn_like(x)
    expected = bundle(state, x, directions, tangent)
    observed = torch.compile(bundle, fullgraph=True)(state, x, directions, tangent)
    for reference_side, native_side in zip(expected, observed):
        for name in state:
            _compare(
                reference_side[0][name],
                native_side[0][name],
                "compiled parameter " + name,
                representation_axes=tuple(range(state[name].ndim)),
                second=True,
            )
        _compare(
            reference_side[1],
            native_side[1],
            "compiled input AD",
            representation_axes=(-1,),
            second=True,
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("biases", [False, True])
def test_unmatched_odd_scalar_and_zero_map_storage(biases, dtype, device):
    model = Linear(Irreps("2x1o"), Irreps("3x0o+1x2e"), biases=biases).to(
        dtype=dtype, device=device
    )
    assert tuple(model.parameters()) == ()
    x = torch.full((2, 4, 6), 1e20, dtype=dtype, device=device, requires_grad=True)
    output = model(x)
    assert output.shape == (2, 4, 8) and torch.count_nonzero(output) == 0
    gradient = torch.autograd.grad(output.sum(), x, create_graph=True)[0]
    hvp = torch.autograd.grad((gradient * torch.ones_like(x)).sum(), x)[0]
    assert torch.count_nonzero(gradient) == torch.count_nonzero(hvp) == 0
    with pytest.raises(ValueError, match="trailing shape"):
        model(x[..., :1])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("biases", [False, True])
def test_unmatched_so3_scalar_bias(biases, dtype, device):
    model = Linear(Irreps("2x1"), Irreps("3x0"), biases=biases).to(
        dtype=dtype, device=device
    )
    x = torch.randn(2, 4, 6, dtype=dtype, device=device)
    if biases:
        with torch.no_grad():
            model.unmatched_bias.copy_(x.new_tensor([0.1, -0.4, 0.3]))
        expected = model.unmatched_bias.expand(2, 4, 3)
    else:
        assert tuple(model.parameters()) == ()
        expected = x.new_zeros(2, 4, 3)
    _compare(model(x), expected, "SO3 scalar bias", representation_axes=(-1,))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("wrong_input", [False, True])
def test_conversion_checks_unlearned_representation_blocks(wrong_input):
    source, _, _, _ = _pair(0, torch.float32, "cpu")
    target = Linear(
        Irreps("2x1o+2x2e" if wrong_input else "2x1o+1x2e"),
        Irreps("3x0e+1x0o+1x1o" if wrong_input else "3x0e+1x1o+1x2e"),
        biases=True,
    )
    previous = {name: value.clone() for name, value in target.state_dict().items()}
    session = ConversionSession(source, target)
    with pytest.raises(ConversionError, match="representation declarations differ"):
        with session.planning():
            map_linear(session, source, target)
    assert session.report.unsupported
    assert all(
        torch.equal(previous[name], value)
        for name, value in target.state_dict().items()
    )
