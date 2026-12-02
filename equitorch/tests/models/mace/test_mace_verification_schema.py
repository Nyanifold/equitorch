"""Actual MACE public verification of physical outputs and native namespaces.

Energy and scalar labels are invariant; positions, forces and energy position
gradients/HVPs are polar vectors. Stress/virials have two Cartesian axes. A
namespace change has identity action on every tensor and derivative. Parameter
checks use exact source coordinates and full Frobenius errors. Negative controls
corrupt native output hooks; the actual source forward is never replaced.
"""

import copy

import pytest
import torch

from equitorch.convert import VerificationError
from equitorch.convert.models.mace import (
    _native_verification_contract,
    convert_output,
    reference_input,
    verify_conversion,
)
from equitorch.convert.base.verification import (
    canonical_graph_call,
    parameter_gradient_check,
    required_output_objective,
)
from equitorch.core import configure_execution
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.mace_verification_schema_helpers import (
    _pair as _pair,
    _record as _record,
)

dtype, device = symmetry.dtype, symmetry.device
PHYSICAL = {
    "energy": (),
    "node_energy": (),
    "forces": (-1,),
    "stress": (-2, -1),
    "virials": (-2, -1),
}


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_actual_default_physical_schema_and_registered_namespace(
    scaled, mapped, dtype, device, record_property
):
    source, target, conversion, data = _pair(scaled, mapped, dtype, device)
    before = {name: value.clone() for name, value in data.items()}
    states = {m: m.training for model in (source, target) for m in model.modules()}
    result = verify_conversion(source, target, data, conversion=conversion)
    assert result.fully_verified and not result.not_checked
    assert set(PHYSICAL) <= result.comparisons.keys()
    assert result.parameter_objective == "sum(energy)"
    for name in ("forces", "stress", "virials"):
        assert result.comparisons[name].reference_norm > 1e-10
    assert result.comparisons["stress"].shape == (2, 3, 3)
    assert result.comparisons["virials"].shape == (2, 3, 3)
    assert all(torch.equal(value, data[name]) for name, value in before.items())
    assert all(m.training == training for m, training in states.items())
    _record(record_property, result)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("field", ["stress", "virials"])
@pytest.mark.parametrize("damage", ["missing", "value", "shape"])
def test_default_schema_rejects_corrupt_native_rank_two_outputs(field, damage):
    source, target, _, data = _pair(False, False, torch.float64, "cpu")
    key = "virial" if field == "virials" else field

    def damage_result(module, inputs, output):
        result = dict(output)
        if damage == "missing":
            result.pop(key)
        elif damage == "value":
            result[key] = result[key] + 0.1
        else:
            result[key] = result[key].flatten(-2)
        return result

    with target.register_forward_hook(damage_result):
        with pytest.raises(VerificationError, match=field):
            verify_conversion(source, target, data)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "outputs",
    [
        {"energy": (), "stress": (-2, -1)},
        {"energy": (), "virials": (-2, -1)},
        {"energy": (), "forces": (-1,)},
        {"energy": (), "node_energy": ()},
    ],
)
def test_explicit_outputs_enable_the_actual_source_readout(outputs):
    source, target, _, data = _pair(False, False, torch.float64, "cpu")
    result = verify_conversion(source, target, data, outputs=outputs)
    assert result.passed and set(outputs) <= result.comparisons.keys()
    assert not result.fully_verified
    assert set(PHYSICAL) & result.comparisons.keys() == set(outputs)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_current_energy_only_contract_and_compiled_wrapper_metadata():
    source, target, _, data = _pair(False, True, torch.float64, "cpu")
    target.force_out.do_derivatives = False
    result = verify_conversion(source, target, data)
    assert result.passed
    assert set(PHYSICAL) & result.comparisons.keys() == {"energy", "node_energy"}
    compiled = torch.compile(target, backend="eager", fullgraph=True)
    body, keys, schema = _native_verification_contract(compiled)
    assert body is target.force_out.func and keys["pos"] == "coordinates"
    assert schema == {"energy": (), "node_energy": ()}


@pytest.mark.model
@pytest.mark.parity
def test_namespace_collision_invalid_outputs_and_native_type_diagnostics():
    source, target, _, data = _pair(False, True, torch.float64, "cpu")
    with pytest.raises(ValueError, match="collide"):
        verify_conversion(source, target, dict(data, coordinates=data["pos"]))
    invalid = copy.deepcopy(target)
    invalid.force_out._keys["stress"] = invalid.force_out._keys["forces"]
    with pytest.raises(ValueError, match="distinct fields"):
        verify_conversion(source, invalid, data)
    with pytest.raises(ValueError, match="current native MACE"):
        verify_conversion(source, torch.nn.Linear(3, 3), data, outputs={"energy": ()})
    with target.register_forward_hook(lambda *_: torch.zeros(1)):
        with pytest.raises(VerificationError, match="mapping"):
            verify_conversion(source, target, data)


@pytest.mark.model
@pytest.mark.parity
def test_convert_output_uses_actual_source_virials_key():
    native = {"total_energy": torch.ones(2), "virial": torch.ones(2, 3, 3)}
    result = convert_output(native)
    assert set(result) == {"energy", "virials"}
    assert result["virials"] is native["virial"]
    with pytest.raises(ValueError, match="collide"):
        convert_output(dict(native, virials=torch.zeros(2, 3, 3)))


@pytest.mark.model
@pytest.mark.parity
def test_actual_full_physical_parameter_objective_is_explicit(
    dtype, device, record_property
):
    source, target, conversion, data = _pair(True, True, dtype, device)
    configure_execution(target, policy="autograd")
    _, keys, _ = _native_verification_contract(target)

    def prepare(pos):
        value = {name: tensor.clone() for name, tensor in data.items()}
        value["pos"] = pos
        value.pop("edge_vectors")
        value.pop("edge_lengths")
        return value

    def original(model, pos):
        # This is the actual source's derivative-retention argument, not a
        # replacement of its forward or its scalar/force/stress arithmetic.
        return required_output_objective(
            model(
                reference_input(prepare(pos)),
                training=True,
                compute_force=True,
                compute_virials=True,
                compute_stress=True,
            ),
            PHYSICAL,
        )

    def native(model, pos):
        # Only this readout's AD retention changes; neural modules remain eval.
        flag = model.force_out.training
        try:
            model.force_out.training = True
            return required_output_objective(
                convert_output(canonical_graph_call(model, prepare(pos), keys)),
                PHYSICAL,
            )
        finally:
            model.force_out.training = flag

    description = "covector(" + ",".join(PHYSICAL) + ") with retained readout AD"
    check = parameter_gradient_check(
        conversion,
        source,
        target,
        variable=data["pos"],
        reference_objective=original,
        target_objective=native,
        parameter_hvp_projections=3,
        objective_description=description,
    )
    result = verify_conversion(source, target, data, parameter_check=check)
    assert result.fully_verified and result.parameter_objective == description
    assert any(name.startswith("parameter_hvp/") for name in result.comparisons)
    _record(record_property, result)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_actual_cuda_compiled_model_runs_through_public_verifier(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch._dynamo.reset()
    source, target, _, data = _pair(False, True, dtype, "cuda")
    compiled = torch.compile(target, fullgraph=True, dynamic=False)
    _, keys, _ = _native_verification_contract(compiled)
    warmup = {name: tensor.clone() for name, tensor in data.items()}
    warmup["pos"].requires_grad_(True)
    compiled.eval()
    canonical_graph_call(compiled, warmup, keys)
    result = verify_conversion(source, compiled, data)
    assert result.passed and set(PHYSICAL) <= result.comparisons.keys()
    assert not result.fully_verified
