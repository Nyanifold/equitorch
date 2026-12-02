"""EV3 verification protocol controls, not framework-equivalence oracles.

Polynomial pair energy is O(3)/translation invariant; forces/position gradients
are polar vectors and stress/virial are full rank-two tensors. Parameters and
namespace labels are invariant. Corrupted-output callbacks test the verifier's
rejection contract; no real reference framework's forward is replaced.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert import VerificationError
from equitorch.convert.models.equiformer_v3 import verify_conversion, _native_verification_contract
from equitorch.convert.base.session import ConversionSession
from equitorch.nn.readouts.gradient import ForceStressOutput
from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel, EquiformerV3EnergyModel
from equitorch.nn.mlp import _resolve_keys
from equitorch.tests.utils.scale_shift_models_helpers import _graph
from equitorch.tests.utils.registered_energy_io_helpers import MAPPING
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


class PairEnergy(nn.Module):
    def __init__(self, mapping=None):
        super().__init__()
        self._keys = _resolve_keys(
            mapping,
            {
                key: key
                for key in (
                    "pos",
                    "cell",
                    "batch",
                    "ptr",
                    "edge_index",
                    "unit_shifts",
                    "total_energy",
                )
            },
        )
        self.coefficients = nn.Parameter(torch.tensor([0.1, 0.03], dtype=torch.float64))

    def forward(self, data):
        keys = self._keys
        pos, cell, batch = data[keys["pos"]], data[keys["cell"]], data[keys["batch"]]
        src, dst = data[keys["edge_index"]]
        vector = (
            pos[dst]
            - pos[src]
            + torch.einsum(
                "ei,eij->ej", data[keys["unit_shifts"]].to(pos), cell[batch[src]]
            )
        )
        norm2 = vector.square().sum(-1)
        value = self.coefficients[0] * norm2.square() + self.coefficients[
            1
        ] * norm2.pow(3)
        energy = pos.new_zeros(data[keys["ptr"]].shape[0] - 1).index_add(
            0, batch[src], value
        )
        return dict(data, **{keys["total_energy"]: energy})


class GradientControl(EquiformerV3GradientModel):
    """Controlled registered composition using the actual gradient wrapper API."""

    def __init__(self, mapping=None):
        nn.Module.__init__(self)
        self.force_out = ForceStressOutput(PairEnergy(mapping), key_mapping=mapping)


def _pair(dtype, device, mapped=False):
    source = GradientControl().to(dtype=dtype, device=device).train()
    target = (
        GradientControl(MAPPING if mapped else None)
        .to(dtype=dtype, device=device)
        .train()
    )
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    data = _graph(dtype, device)
    data["cell"] = data["cell"].clone() * 0.6
    data["unit_shifts"][0, 0] = 1
    data["unit_shifts"][6, 1] = -1
    return source, target, report, data


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("mapped", [False, True])
def test_gradient_default_requires_all_physical_outputs_and_parameter_objective(
    mapped, dtype, device
):
    source, target, conversion, data = _pair(dtype, device, mapped)
    report = verify_conversion(source, target, data, conversion=conversion)
    assert report.fully_verified
    assert {"total_energy", "forces", "stress", "virial"} <= set(report.comparisons)
    assert all(name in report.parameter_objective for name in ("stress", "virial"))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("field", ["stress", "virial"])
@pytest.mark.parametrize("problem", ["missing", "shifted", "shape"])
def test_gradient_defaults_reject_unchecked_tensor_outputs(field, problem):
    source, target, _, data = _pair(torch.float64, "cpu")

    def corrupt(module, values):
        result = dict(module(values))
        if problem == "missing":
            result.pop(field)
        elif problem == "shifted":
            result[field] = result[field] + 0.1
        else:
            result[field] = result[field].flatten(-2)
        return result

    with pytest.raises(VerificationError, match=field):
        verify_conversion(source, target, data, reference_forward=corrupt)


@pytest.mark.model
@pytest.mark.parity
def test_unknown_models_require_explicit_schema_instead_of_force_defaults():
    model = PairEnergy()
    data = _graph(torch.float64, "cpu")
    with pytest.raises(ValueError, match="Declare outputs explicitly"):
        verify_conversion(model, copy.deepcopy(model), data)
    report = verify_conversion(
        model, copy.deepcopy(model), data, outputs={"total_energy": ()}
    )
    assert report.passed and set(report.comparisons) >= {"total_energy"}


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "direct,forces,stress",
    [
        (True, False, False),
        (True, True, False),
        (True, False, True),
        (True, True, True),
        (False, True, True),
    ],
)
def test_current_energy_and_direct_contract_uses_effective_prediction_policy(
    direct, forces, stress
):
    model = EquiformerV3EnergyModel(
        lmax=2,
        mmax=1,
        num_channels=2,
        attn_hidden_channels=2,
        num_heads=1,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=3,
        num_layers=1,
        max_num_elements=10,
        num_radial_basis=3,
        edge_channels=3,
        attn_activation="gate",
        ffn_activation="gate",
        use_grid_mlp=False,
        norm_type="sep_layer_norm",
        direct_prediction=direct,
        regress_forces=forces,
        regress_stress=stress,
    )
    schema, _ = _native_verification_contract(model)
    assert ("forces" in schema) == (direct and forces)
    assert ("stress" in schema) == (direct and stress)
    if "stress" in schema:
        assert schema["stress"] == (-1,)


@pytest.mark.model
@pytest.mark.parity
def test_gradient_declares_full_rank_two_axes_and_namespace_collisions_reject():
    model = GradientControl()
    schema, _ = _native_verification_contract(model)
    assert schema["stress"] == schema["virial"] == (-2, -1)
    invalid = GradientControl({"total_energy": "forces"})
    with pytest.raises(ValueError, match="distinct fields"):
        _native_verification_contract(invalid)


@pytest.mark.model
@pytest.mark.parity
def test_gradient_energy_only_current_policy_remains_explicit():
    model = GradientControl()
    model.force_out.do_derivatives = False
    schema, _ = _native_verification_contract(model)
    assert schema == {"total_energy": ()}


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_current_compiled_wrapper_keeps_the_same_mathematical_schema():
    model = GradientControl(MAPPING)
    compiled = torch.compile(model, fullgraph=True)
    assert _native_verification_contract(compiled) == _native_verification_contract(
        model
    )


@pytest.mark.model
@pytest.mark.parity
def test_known_target_nonmapping_outputs_keep_verification_diagnostics():
    class Nonmapping(GradientControl):
        def forward(self, data):
            return None

    source, _, _, data = _pair(torch.float64, "cpu")
    with pytest.raises(VerificationError):
        verify_conversion(source, Nonmapping(), data)


@pytest.mark.model
@pytest.mark.parity
def test_canonical_input_cannot_also_supply_a_colliding_native_alias():
    source, target, _, data = _pair(torch.float64, "cpu", True)
    data["coordinates"] = data["pos"].clone()
    with pytest.raises(ValueError, match="collide"):
        verify_conversion(source, target, data)
