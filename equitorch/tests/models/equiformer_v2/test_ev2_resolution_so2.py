"""EV2 resolutions retain per-copy m support and source matrix coordinates.

A retained +/-m pair transforms under local SO(2). Resolution copies, channels,
radial scalar inputs and all weights are invariant. Omitted copy/m components
remain structural zeros in full SO(3) storage. Source calls use the actual
SO3_Embedding format and unchanged forward. Parameter derivatives use the exact
conversion Jacobian, with full Frobenius errors and feature component L2.
"""

import copy

import pytest
import torch
from torch.func import functional_call

from equitorch.irreps import SphericalLayout
from equitorch.nn.models.equiformer_v2 import SO2_Convolution, SO2_Linear
from equitorch.convert.models.equiformer_v2 import convert_weights
from equitorch.convert import ConversionError, verify_module_conversion
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


_PROFILES = [
    ([2], [1], True, None, [4]),
    ([2, 1], [1, 1], False, 2, [4]),
    ([3, 1], [2, 0], True, None, [4]),
    ([2, 2], [0, 2], False, 0, [4, 6]),
]


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.parametrize("complex_mode", [False, True])
@pytest.mark.parametrize("degrees,orders,internal,extra,widths", _PROFILES)
def test_actual_resolution_so2_conversion_joint_compiled_hvps(
    complex_mode, degrees, orders, internal, extra, widths, dtype, device
):
    from equitorch.tests.utils.equiformer_v2 import _REF

    layout = SphericalLayout.from_resolutions(degrees, orders)
    mapping = _REF["so3"].CoefficientMappingModule(degrees, orders).to(device)
    cls = SO2_Convolution if complex_mode else SO2_Linear
    source_cls = getattr(_REF["so2_ops"], cls.__name__)
    options = dict(internal_weights=internal, edge_channels_list=widths)
    if complex_mode:
        options["extra_m0_output_channels"] = extra
    source = source_cls(2, 3, degrees, orders, mapping, **options).to(
        device=device, dtype=dtype
    )
    target = cls(2, 3, degrees, orders, layout, **options).to(
        device=device, dtype=dtype
    )
    conversion = convert_weights(source, target)
    raw_input_indices = torch.tensor(
        [layout.components.index(label) for label in layout.resolution_components],
        device=device,
    )
    native_output_indices = torch.tensor(
        [layout.resolution_components.index(label) for label in layout.components],
        device=device,
    )
    x = torch.randn(layout.dim, 3, 2, dtype=dtype, device=device).transpose(0, 1)
    edge = torch.randn(3, 4, dtype=dtype, device=device)

    def original_call(module, values, radial, replacements=None):
        embedding = _REF["so3"].SO3_Embedding(
            0, list(degrees), 2, values.device, values.dtype
        )
        embedding.set_embedding(values.index_select(1, raw_input_indices))
        embedding.set_lmax_mmax(list(degrees), list(orders))
        result = (
            module(embedding, radial)
            if replacements is None
            else functional_call(module, replacements, (embedding, radial))
        )
        if isinstance(result, tuple):
            result, auxiliary = result
            return result.embedding.index_select(1, native_output_indices), auxiliary
        return result.embedding.index_select(1, native_output_indices), None

    def outputs(module, values, original):
        result = (
            original_call(module, values, edge) if original else module(values, edge)
        )
        if original:
            features, auxiliary = result
        else:
            features, auxiliary = (
                result if isinstance(result, tuple) else (result, None)
            )
        data = {"features": features}
        if auxiliary is not None and auxiliary.numel():
            data["extra"] = auxiliary
        return data

    declaration = {"features": (-2,)}
    if complex_mode and extra:
        declaration["extra"] = ()
    report = verify_module_conversion(
        source,
        target,
        x,
        reference_forward=lambda module, values: outputs(module, values, True),
        target_forward=lambda module, values: outputs(module, values, False),
        outputs=declaration,
        loss_key="features",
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

    def actual(values, radial, *parameters):
        replacements = {
            name: transform(*(parameters[index] for index in indices))
            for name, transform, indices in maps
        }
        result = functional_call(target, replacements, (values, radial))
        return result[0] if isinstance(result, tuple) else result

    def definition(values, radial, *parameters):
        replacements = {name: value for (name, _), value in zip(named, parameters)}
        return original_call(source, values, radial, replacements)[0]

    parameters = tuple(value for _, value in named)
    _joint(
        actual,
        definition,
        (x, edge, *parameters),
        (-2,),
        ((-2,), (-1,), *(tuple(range(value.ndim)) for value in parameters)),
        "actual EV2 independent resolutions",
    )
    clone = copy.deepcopy(target)
    clone.load_state_dict(target.state_dict())
    assert torch.equal(
        outputs(clone, x, False)["features"], outputs(target, x, False)["features"]
    )
    empty = target(x[:0], edge[:0])
    assert (empty[0] if isinstance(empty, tuple) else empty).shape == (0, layout.dim, 3)
    with pytest.raises(ValueError):
        target(x.unsqueeze(1), edge)
    if not internal:
        with pytest.raises(ValueError, match="row"):
            target(x, edge[:1])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "degrees,orders", [([2, 1], [2, 0]), ([1, 3], [0, 2]), ([0, 0], [0, 0])]
)
@pytest.mark.parametrize("order", ["l_major", "m_block", "m_negative"])
def test_resolution_copy_support_and_full_embedding_indices(degrees, orders, order):
    layout = SphericalLayout.from_resolutions(degrees, orders, order=order)
    copies = {}
    expected = []
    for resolution, (limit, retained) in enumerate(zip(degrees, orders)):
        for degree in range(limit + 1):
            copy = sum(previous >= degree for previous in degrees[:resolution])
            copies[degree, copy] = min(retained, degree)
            expected.extend(
                (degree, copy, m)
                for m in range(-min(degree, retained), min(degree, retained) + 1)
            )
    assert set(layout.components) == set(expected)
    assert layout.resolution_components == tuple(expected)
    full = tuple(
        (degree, copy, m)
        for degree, count in enumerate(layout.multiplicities)
        for m in range(-degree, degree + 1)
        for copy in range(count)
    )
    assert tuple(full[index] for index in layout.full_indices) == layout.components
    assert layout.is_full_so3 == (len(expected) == len(full))
    for m, count in enumerate(layout.order_multiplicities):
        assert count == sum(retained >= m for retained in copies.values())


@pytest.mark.model
@pytest.mark.parity
def test_incorrect_uniform_truncation_is_rejected_before_rng():
    expected = SphericalLayout.from_resolutions([3, 1], [2, 0])
    uniform = SphericalLayout(
        3, 2, order="m_block", multiplicities=expected.multiplicities
    )
    before = torch.get_rng_state()
    for cls in (SO2_Convolution, SO2_Linear):
        with pytest.raises(ValueError, match="resolution"):
            cls(2, 3, [3, 1], [2, 0], uniform, internal_weights=True)
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "degrees,orders",
    [([], []), ([2], []), ([1], [2]), ([True], [0]), ([1.0], [0]), ([1], [-1])],
)
def test_invalid_resolution_lists_are_rejected(degrees, orders):
    with pytest.raises(ValueError, match="Resolutions"):
        SphericalLayout.from_resolutions(degrees, orders)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("problem", ["mixing", "internal", "resolution", "mapping"])
def test_invalid_source_policies_and_mapping_reject_atomically(problem):
    from equitorch.tests.utils.equiformer_v2 import _REF

    degrees, orders = [2, 1], [1, 1]
    mapping = _REF["so3"].CoefficientMappingModule(degrees, orders)
    source = _REF["so2_ops"].SO2_Convolution(
        2, 3, degrees, orders, mapping, internal_weights=True
    )
    target_degrees = [1, 2] if problem == "resolution" else degrees
    layout = SphericalLayout.from_resolutions(target_degrees, orders)
    target_cls = SO2_Linear if problem == "mixing" else SO2_Convolution
    target = target_cls(
        2,
        3,
        target_degrees,
        orders,
        layout,
        internal_weights=problem != "internal",
        edge_channels_list=[4],
    )
    if problem == "mapping":
        checkpoint = source.state_dict()
        checkpoint["mappingReduced.to_m"][0].zero_()
        source.load_state_dict(checkpoint)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
def test_full_maximum_order_does_not_hide_a_truncated_copy():
    layout = SphericalLayout.from_resolutions([2, 2], [2, 0], order="l_major")
    assert layout.mmax == layout.lmax and not layout.is_full_so3
    with pytest.raises(ValueError, match="complete"):
        _ = layout.so3_irreps


@pytest.mark.model
@pytest.mark.parity
def test_invalid_extra_scalar_width_rejects_before_rng():
    layout = SphericalLayout.from_resolutions([2], [1])
    before = torch.get_rng_state()
    for extra in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            SO2_Convolution(2, 3, [2], [1], layout, extra_m0_output_channels=extra)
    assert torch.equal(before, torch.get_rng_state())
