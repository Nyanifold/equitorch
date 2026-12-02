"""Original EV3 local frequency blocks retain explicit copy/channel storage.

Each cos/sin pair transforms under SO(2) at its declared frequency. Copies,
channels and all matrix parameters are invariant. Input gradients/HVPs carry
the dual pair action. Parameter errors use complete Frobenius coordinates.
Source class code is loaded directly from the unchanged reference file.
"""

import copy
import importlib.util
from pathlib import Path

import pytest
import torch
from torch.func import functional_call

from equitorch import ChanneledIrreps, SO2RealIrreps
from equitorch.core.o2 import SO2Linear as Primitive
from equitorch.nn.models.equiformer_v3 import SO2Linear, SO2MLinear
from equitorch.convert import ConversionError, verify_module_conversion
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture(scope="module")
def original():
    path = (
        Path(__file__).resolve().parents[4]
        / "references/equiformer_v3/experimental/models/equiformer_v3/so2_ops.py"
    )
    spec = importlib.util.spec_from_file_location("_original_ev3_so2_contract", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("m,lmax", [(1, 1), (1, 3), (2, 3)])
@pytest.mark.parametrize("concat", [False, True])
def test_single_frequency_original_conversion_and_joint_hvps(
    original, m, lmax, concat, dtype, device
):
    source = original.SO2MLinear(m, 2, 3, lmax, lmax).to(device=device, dtype=dtype)
    target = SO2MLinear(m, 2, 3, lmax).to(device=device, dtype=dtype)
    conversion = convert_weights(source, target)
    conversion.require_complete()
    copies = lmax - m + 1
    x = torch.randn(2, 3, copies, 2, dtype=dtype, device=device).transpose(0, 1)

    def call(module, value):
        result = module(value.flatten(-2), concat)
        result = result if concat else torch.cat(result, 1)
        return result.unflatten(-1, (copies, 3))

    report = verify_module_conversion(
        source,
        target,
        x,
        reference_forward=lambda model, value: {"features": call(model, value)},
        target_forward=lambda model, value: {"features": call(model, value)},
        outputs={"features": (-3,)},
        loss_key="features",
        conversion=conversion,
        energy_is_scalar=False,
        input_axes=(-3,),
    )
    assert report.passed

    def actual(value, weight):
        result = functional_call(
            target, {"linear.weights": weight.flatten()}, (value.flatten(-2), concat)
        )
        result = result if concat else torch.cat(result, 1)
        return result.unflatten(-1, (copies, 3))

    def definition(value, weight):
        result = functional_call(
            source, {"fc.weight": weight}, (value.flatten(-2), concat)
        )
        result = result if concat else torch.cat(result, 1)
        return result.unflatten(-1, (copies, 3))

    _joint(
        actual,
        definition,
        (x, source.fc.weight),
        (-3,),
        ((-3,), (-2, -1)),
        "actual EV3 single m",
    )
    raw = target(x.flatten(-2), concat)
    if concat:
        assert raw.shape == (3, 2, copies * 3)
    else:
        assert len(raw) == 2 and all(part.shape == (3, 1, copies * 3) for part in raw)
    for clone in (copy.deepcopy(target), copy.deepcopy(target).float().to(dtype=dtype)):
        clone.load_state_dict(target.state_dict())
        assert torch.equal(call(clone, x), call(target, x))
    assert call(target, x[:0]).shape == call(source, x[:0]).shape == (0, 2, copies, 3)
    with pytest.raises(ValueError, match="shape"):
        target(x.flatten(-2).flatten(1))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.parametrize(
    "lmax,mmax,extra", [(0, 0, None), (3, 0, 2), (3, 1, 0), (3, 3, 2)]
)
def test_all_frequency_original_public_conversion(
    original, lmax, mmax, extra, dtype, device
):
    source = original.SO2Linear(2, 3, lmax, mmax, extra).to(device=device, dtype=dtype)
    target = SO2Linear(2, 3, lmax, mmax, extra).to(device=device, dtype=dtype)
    conversion = convert_weights(source, target)
    x = torch.randn(3, target.coefficient_layout.dim, 2, dtype=dtype, device=device)

    def call(module, value):
        result = module(value)
        if extra is None:
            return {"features": result}
        features, auxiliary = result
        return (
            {"features": features, "extra": auxiliary}
            if extra
            else {"features": features}
        )

    outputs = {"features": (-2,)}
    if extra:
        outputs["extra"] = ()
    report = verify_module_conversion(
        source,
        target,
        x,
        reference_forward=call,
        target_forward=call,
        outputs=outputs,
        loss_key="features",
        conversion=conversion,
        energy_is_scalar=False,
        input_axes=(-2,),
    )
    assert report.passed
    torch._dynamo.reset()
    gradient = torch.func.grad(
        lambda value: call(target, value)["features"].square().sum()
    )
    observed = torch.compile(gradient, fullgraph=True)(x)
    symmetry.assert_equivariant(observed, gradient(x))
    empty = call(target, x[:0])["features"]
    assert empty.shape == (0, target.coefficient_layout.dim, 3)
    if extra == 0:
        assert target(x)[1].shape == source(x)[1].shape == (3, 0)
    with pytest.raises(ValueError, match="shape"):
        target(x.unsqueeze(1))


@pytest.mark.model
@pytest.mark.parity
def test_shared_mapper_rejects_same_shape_different_frequency(original):
    source = original.SO2MLinear(2, 2, 3, 3, 3)
    target = Primitive(
        ChanneledIrreps(SO2RealIrreps("2x1"), 2),
        ChanneledIrreps(SO2RealIrreps("2x1"), 3),
        bias=False,
    )
    before = {key: value.clone() for key, value in target.state_dict().items()}
    session = ConversionSession(source, target)
    with pytest.raises(ConversionError, match="frequency"):
        with session.planning():
            session.so2_blocks((source,), target)
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "mismatch",
    [
        "extra_input_frequency",
        "copy_channel_factorization",
        "flat_input",
        "flat_output",
    ],
)
@pytest.mark.parametrize("frozen", [False, True])
def test_shared_mapper_rejects_complete_storage_mismatch_atomically(
    original, mismatch, frozen, dtype, device
):
    source = (
        original.SO2MLinear(1, 2, 3, 2, 2)
        .to(dtype=dtype, device=device)
        .requires_grad_(not frozen)
    )
    irreps = SO2RealIrreps("2x1")
    input_spec = ChanneledIrreps(irreps, 2)
    output_spec = ChanneledIrreps(irreps, 3)
    if mismatch == "extra_input_frequency":
        input_spec = ChanneledIrreps(SO2RealIrreps("1x0+2x1"), 2)
    elif mismatch == "copy_channel_factorization":
        input_spec = ChanneledIrreps(SO2RealIrreps("1x1"), 4)
        output_spec = ChanneledIrreps(SO2RealIrreps("1x1"), 6)
    elif mismatch == "flat_input":
        input_spec = SO2RealIrreps("4x1")
    else:
        output_spec = SO2RealIrreps("6x1")
    target = (
        Primitive(input_spec, output_spec, bias=False)
        .to(dtype=dtype, device=device)
        .requires_grad_(not frozen)
    )
    assert target.weight_numel == source.fc.weight.numel()
    before = [
        (module, copy.deepcopy(module.state_dict())) for module in (source, target)
    ]
    session = ConversionSession(source, target)
    with pytest.raises(
        ConversionError, match="storage differs|channel/bias declaration"
    ) as caught:
        with session.planning():
            session.so2_blocks((source,), target)
    assert caught.value.report is session.report
    assert session.report.unsupported
    for module, state in before:
        assert all(
            torch.equal(value, state[name])
            for name, value in module.state_dict().items()
        )


@pytest.mark.model
@pytest.mark.parity
def test_output_tuple_policy_is_checked_before_conversion(original):
    source = original.SO2Linear(2, 3, 2, 1, None)
    target = SO2Linear(2, 3, 2, 1, 0)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ConversionError, match="declaration"):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("values", [(0, 2), (3, 2), (True, 2), (1, 1.5)])
def test_invalid_single_frequency_configuration_rejects_before_rng(values):
    before = torch.get_rng_state()
    with pytest.raises(ValueError, match="frequency"):
        SO2MLinear(values[0], 2, 3, values[1])
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.model
@pytest.mark.parity
def test_single_frequency_has_no_unused_truncation_argument():
    with pytest.raises(TypeError):
        SO2MLinear(1, 2, 3, 2, mmax=2)
