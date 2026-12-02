"""MACE interaction message/skip branches retain independently declared widths.

Node/direction features and their covectors carry O(3) components. Channels,
radial inputs, scalar attributes/cutoffs and all parameter coordinates are
invariant. Message and skip widths are independent. Errors retain component L2
or all parameter Frobenius axes. Oracles are actual original MACE modules.
"""

import copy

import pytest
import torch
from torch.func import functional_call

from equitorch import Irreps, ChanneledIrreps, TransposeIrrepsLayout
from equitorch.core import configure_execution
from equitorch.nn.models.mace.interaction import RealAgnosticResidualInteractionBlock
from equitorch.convert.models.mace import convert_weights
from equitorch.convert import ConversionError, verify_module_conversion
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "plain,channels_in,channels_edge,channels_out,channels_skip,cutoff_enabled",
    [
        (False, 2, 4, 3, 5, False),
        (False, 3, 2, 1, 4, True),
        (True, 2, 4, 3, 5, True),
    ],
)
def test_actual_mace_independent_message_and_skip_widths(
    plain,
    channels_in,
    channels_edge,
    channels_out,
    channels_skip,
    cutoff_enabled,
    dtype,
    device,
):
    from e3nn import o3
    from equitorch.tests.utils.mace import RefInteractionBlock, default_dtype

    base = Irreps("1x0e+1x1o")

    def declaration(channels):
        return base * channels if plain else ChanneledIrreps(base, channels)

    with default_dtype(dtype):
        source = RefInteractionBlock(
            o3.Irreps("2x0e"),
            o3.Irreps(f"{channels_in}x0e+{channels_in}x1o"),
            o3.Irreps("1x0e+1x1o"),
            o3.Irreps("3x0e"),
            o3.Irreps(f"{channels_out}x0e+{channels_out}x1o"),
            o3.Irreps(f"{channels_skip}x0e+{channels_skip}x1o"),
            2.5,
            edge_irreps=o3.Irreps(f"{channels_edge}x0e+{channels_edge}x1o"),
            radial_MLP=[4],
        ).to(device)
        target = RealAgnosticResidualInteractionBlock(
            Irreps("2x0e"),
            declaration(channels_in),
            Irreps("1x0e+1x1o"),
            Irreps("3x0e"),
            declaration(channels_out),
            declaration(channels_skip),
            2.5,
            edge_irreps=declaration(channels_edge),
            radial_MLP=[4],
        ).to(device)
    conversion = convert_weights(source, target)
    assert target.output_layout.flat_dim == 4 * channels_out
    input_order = TransposeIrrepsLayout(base * channels_in).to(device)
    skip_order = TransposeIrrepsLayout(base * channels_skip).to(device)
    x = torch.randn(3, 4, channels_in, dtype=dtype, device=device)
    attrs = torch.randn(3, 2, dtype=dtype, device=device)
    directions = torch.randn(4, 4, dtype=dtype, device=device)
    radial = torch.randn(4, 3, dtype=dtype, device=device)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], device=device)
    cutoff = torch.rand(4, 1, dtype=dtype, device=device) if cutoff_enabled else None

    def source_call(module, values, features, replacements=None):
        args = (
            attrs,
            input_order.ir_mul_to_mul_ir(values.flatten(-2)),
            directions,
            features,
            edges,
        )
        result = (
            module(*args, cutoff=cutoff)
            if replacements is None
            else functional_call(module, replacements, args, dict(cutoff=cutoff))
        )
        message, skip = result
        return {
            "message": message.transpose(-1, -2),
            "skip": skip_order.mul_ir_to_ir_mul(skip).unflatten(-1, (4, channels_skip)),
        }

    def target_call(module, values, features, replacements=None):
        graph = dict(
            node_attrs=attrs,
            node_features=values.flatten(-2),
            edge_attrs=directions,
            edge_embedding=features,
            edge_index=edges,
        )
        if cutoff is not None:
            graph["edge_cutoff"] = cutoff
        result = (
            module(graph)
            if replacements is None
            else functional_call(module, replacements, (graph,))
        )
        return {
            "message": result["node_features"].unflatten(-1, (4, channels_out)),
            "skip": result["node_features_sc"].unflatten(-1, (4, channels_skip)),
        }

    # Fused execution retains the ordinary module entry point and first VJP.
    expected = source_call(source, x, radial)
    observed = target_call(target, x, radial)
    for key in expected:
        symmetry.assert_equivariant(observed[key], expected[key])
    probe = x.detach().requires_grad_()
    source_probe, target_probe = (
        source_call(source, probe, radial),
        target_call(target, probe, radial),
    )
    first = torch.autograd.grad(
        sum(value.square().sum() for value in source_probe.values()), probe
    )[0]
    second = torch.autograd.grad(
        sum(value.square().sum() for value in target_probe.values()), probe
    )[0]
    symmetry.assert_equivariant(second, first)
    configure_execution(target, policy="autograd")
    report = verify_module_conversion(
        source,
        target,
        x,
        reference_forward=lambda module, value: source_call(module, value, radial),
        target_forward=lambda module, value: target_call(module, value, radial),
        outputs={"message": (-2,), "skip": (-2,)},
        loss_key="message",
        conversion=conversion,
        energy_is_scalar=False,
        input_axes=(-2,),
    )
    assert report.passed
    named = list(source.named_parameters())
    positions = {name: index for index, (name, _) in enumerate(named)}
    maps = tuple(
        (item.target, item.apply, tuple(positions[name] for name in item.sources))
        for item in conversion.transforms
        if conversion.target[item.target].trainable is not None
    )

    def actual(values, features, *parameters):
        replacements = {
            name: transform(*(parameters[index] for index in indices))
            for name, transform, indices in maps
        }
        return target_call(target, values, features, replacements)["message"]

    def definition(values, features, *parameters):
        return source_call(
            source,
            values,
            features,
            {name: value for (name, _), value in zip(named, parameters)},
        )["message"]

    parameters = tuple(value for _, value in named)
    _joint(
        actual,
        definition,
        (x, radial, *parameters),
        (-2,),
        ((-2,), (-1,), *(tuple(range(value.ndim)) for value in parameters)),
        "MACE independent target channels",
    )
    clone = copy.deepcopy(target).float().to(dtype=dtype)
    clone.load_state_dict(target.state_dict())
    assert torch.equal(
        target_call(clone, x, radial)["message"],
        target_call(target, x, radial)["message"],
    )
    rotated = symmetry.rotate_features(x, base, improper=True)
    original_directions = directions.clone()
    directions.copy_(symmetry.rotate_features(directions, base, improper=True))
    actual_rotated = target_call(target, rotated, radial)
    directions.copy_(original_directions)
    for key in expected:
        symmetry.assert_equivariant(
            actual_rotated[key],
            symmetry.rotate_features(
                target_call(target, x, radial)[key], base, improper=True
            ),
        )


@pytest.mark.model
@pytest.mark.parity
def test_interaction_normalization_rejection_is_atomic():
    from e3nn import o3
    from equitorch.tests.utils.mace import RefInteractionBlock

    source = RefInteractionBlock(
        o3.Irreps("2x0e"),
        o3.Irreps("2x0e"),
        o3.Irreps("1x0e"),
        o3.Irreps("3x0e"),
        o3.Irreps("3x0e"),
        o3.Irreps("4x0e"),
        2.0,
        radial_MLP=[4],
    )
    target = RealAgnosticResidualInteractionBlock(
        Irreps("2x0e"),
        Irreps("2x0e"),
        Irreps("1x0e"),
        Irreps("3x0e"),
        Irreps("3x0e"),
        Irreps("4x0e"),
        3.0,
        radial_MLP=[4],
    )
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError, match="normalization"):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
def test_complete_model_interaction_normalization_rejection_is_atomic():
    from equitorch.tests.utils.mace import default_cfg, build_reference_model, build_eqt_model

    options = dict(num_features=2, num_layers=1, l_max=1, correlation=1, radial_MLP=[4])
    source = build_reference_model(default_cfg(**options, avg_num_neighbors=2.0))
    target = build_eqt_model(default_cfg(**options, avg_num_neighbors=3.0))
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError, match="normalization"):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )
