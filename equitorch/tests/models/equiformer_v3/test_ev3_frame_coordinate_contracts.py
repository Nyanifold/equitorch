"""Actual EV3 checkpoints retain paired local coordinates and inverse factors.

Positions/forces transform as Cartesian vectors, cell rows as vectors and
stress as a rank-two tensor. Energies and parameter coordinates are invariant.
Each local pair carries SO(2)_m, independently of degree-copy/channel axes.
Checkpoint permutations act within m and transport both pair components.
Errors preserve feature L2 or full source-coordinate parameter Frobenius axes.
"""

import copy

import pytest
import torch
from torch.func import functional_call

from equitorch import SphericalLayout
from equitorch.convert import ConversionError
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.ev3_original_geometry_helpers import _models, _data, _call
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils import equiformer_v3 as utils, symmetry

dtype, device = symmetry.dtype, symmetry.device


def _checkpoint_order(source):
    layout = SphericalLayout(source.lmax, source.mmax, order="m_block")
    permutation = []
    start = 0
    for m, count in enumerate(layout.order_multiplicities):
        order = tuple(reversed(range(count)))
        permutation.extend(start + index for index in order)
        if m:
            permutation.extend(start + count + index for index in order)
        start += count * (1 if m == 0 else 2)
    permutation = torch.tensor(permutation)
    checkpoint = source.state_dict()
    for name, value in checkpoint.items():
        order = permutation.to(value.device)
        if name.endswith("wigner_index_to_m_array"):
            checkpoint[name] = value.index_select(0, order)
        elif name.endswith("wigner_inv_rescale"):
            checkpoint[name] = value.index_select(-1, order)
    source.load_state_dict(checkpoint)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.parametrize("incoming", [False, True])
def test_checkpoint_local_boundary_compiled_joint_three_hvps(incoming, dtype, device):
    with utils.default_dtype(dtype):
        source, target, _ = _models(dtype, device, "gradient_force", lmax=3, mmax=2)
        _checkpoint_order(source)
        conversion = convert_weights(source, target)
    suffix = "so2_linear_1" if incoming else "so2_linear_2"
    prefix = "blocks.0.ga." + suffix
    reference = source.get_submodule(prefix)
    native = target.force_out.func.get_submodule(prefix)
    target_prefix = "force_out.func." + prefix + "."
    named = list(reference.named_parameters())
    positions = {prefix + "." + name: index for index, (name, _) in enumerate(named)}
    transforms = tuple(
        (
            item.target[len(target_prefix) :],
            item.apply,
            tuple(positions[name] for name in item.sources),
        )
        for item in conversion.transforms
        if item.target.startswith(target_prefix)
    )
    matrix = source.so3_rotation.wigner_index_to_m_array.detach().cpu()
    layout = SphericalLayout(3, 2, order="m_block")
    order = torch.tensor(
        [layout.full_indices.index(index) for index in matrix.argmax(-1).tolist()],
        device=device,
    )
    inverse_order = order.argsort()
    values = torch.randn(
        3, layout.dim, native.num_in_channels, dtype=dtype, device=device
    )

    def actual(value, *weights):
        replacements = {
            name: transform(*(weights[index] for index in indices))
            for name, transform, indices in transforms
        }
        result = functional_call(native, replacements, (value,))
        return result[0] if isinstance(result, tuple) else result

    def definition(value, *weights):
        inputs = value.index_select(1, order) if incoming else value
        result = functional_call(
            reference, dict(zip((name for name, _ in named), weights)), (inputs,)
        )
        result = result[0] if isinstance(result, tuple) else result
        return result if incoming else result.index_select(1, inverse_order)

    # This pure local boundary omits inverse scale factors. Both canonical and
    # source inverse factors are equal for freshly constructed declared dtype.
    _joint(
        actual,
        definition,
        (values, *(value for _, value in named)),
        (-2,),
        ((-2,), *(tuple(range(value.ndim)) for _, value in named)),
        "actual EV3 mapped local boundary",
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "profile,options,roundtrip",
    [
        ("gradient_force", {}, False),
        (
            "gradient_force",
            {"lmax": 3, "mmax": 2, "use_rad_l_parametrization": False},
            False,
        ),
        ("gradient_force", {"mmax": 0}, False),
        ("direct", {"use_add_merge": True}, False),
        ("gradient_stress", {}, True),
    ],
)
def test_actual_checkpoint_frame_coordinates_and_parameter_hvps(
    profile, options, roundtrip, dtype, device
):
    with utils.default_dtype(dtype):
        source, target, _ = _models(dtype, device, profile, **options)
        if roundtrip:
            source.float().to(dtype=dtype)
            target.float().to(dtype=dtype)
        _checkpoint_order(source)
        conversion = convert_weights(source, target)
        data = _data(dtype, device)
        positions = data["pos"].detach().requires_grad_(True)

        def call(module, point, original):
            return _call(module, data, point, data["cell"], original, device)

        expected, observed = (
            call(source, positions, True),
            call(target, positions, False),
        )
        keys = ["total_energy", "forces"]
        if profile != "gradient_force":
            keys.append("stress")
        for key in keys:
            first, second = expected[key], observed[key]
            if key == "stress":
                first, second = first.reshape(-1, 9), second.reshape(-1, 9)
            _compare(
                first,
                second,
                "checkpoint frame " + key,
                representation_axes=() if key == "total_energy" else (-1,),
            )
        checked = parameter_gradient_check(
            conversion,
            source,
            target,
            variable=positions,
            parameter_hvp_projections=3,
            reference_objective=lambda module, point: (
                call(module, point, True)["total_energy"].square().sum()
            ),
            target_objective=lambda module, point: (
                call(module, point, False)["total_energy"].square().sum()
            ),
        )()
        assert checked
        clone = copy.deepcopy(target).float().to(dtype=dtype)
        clone.load_state_dict(target.state_dict())
        _compare(
            call(target, positions, False)["total_energy"],
            call(clone, positions, False)["total_energy"],
            "checkpoint frame reload",
            representation_axes=(),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "invalid", ["nonpermutation", "unpaired", "inverse_zero", "inverse_pair"]
)
def test_actual_frame_metadata_rejected_before_commit(invalid):
    with utils.default_dtype(torch.float64):
        source, target, _ = _models(torch.float64, "cpu", "gradient_force")
    rotation = source.so3_rotation
    with torch.no_grad():
        if invalid == "nonpermutation":
            rotation.wigner_index_to_m_array[0].zero_()
        elif invalid == "unpaired":
            first = rotation.wigner_index_to_m_array[3].clone()
            rotation.wigner_index_to_m_array[3].copy_(
                rotation.wigner_index_to_m_array[4]
            )
            rotation.wigner_index_to_m_array[4].copy_(first)
        elif invalid == "inverse_zero":
            rotation.wigner_inv_rescale[0, :1, 0].zero_()
        else:
            rotation.wigner_inv_rescale[0, 1:4, 5].mul_(2)
    before = [
        (module, copy.deepcopy(module.state_dict())) for module in (source, target)
    ]
    with pytest.raises(ConversionError, match="EV3.*(frame|inverse)") as caught:
        convert_weights(source, target)
    assert caught.value.report.unsupported
    for module, state in before:
        assert all(
            torch.equal(value, state[name])
            for name, value in module.state_dict().items()
        )
