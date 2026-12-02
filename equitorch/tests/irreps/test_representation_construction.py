"""Construction-time identity, copy/channel and source-order contracts.

Coefficients and feature gradients/HVPs carry the declared O(3)/SO(2) action on
representation components. Copies/channels and parameter coordinates are
invariant. Metadata tests are integer-only; numerical comparisons preserve L2
representation axes and use full parameter-coordinate Frobenius norms.
"""

import copy
import pickle

import pytest
import torch

from equitorch import Gate, SO2Linear
from equitorch.irreps import (
    Irrep,
    Irreps,
    SO2Irrep,
    SO2RealIrreps,
    ChanneledIrreps,
    channeled_coerce,
    IrrepsLayout,
    IrrepsOrderPlan,
)
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.representation_construction_helpers import (
    _source_pair as _source_pair,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("value", [True, False, 1.5, -1])
def test_angular_identity_requires_nonnegative_integers(value):
    with pytest.raises(ValueError, match="nonnegative integer"):
        Irrep(value, 1)
    with pytest.raises(ValueError, match="nonnegative integer"):
        SO2Irrep(value)


@pytest.mark.contract
@pytest.mark.parametrize("value", [True, False, 1.0, -1.0, 0, 2])
def test_parity_requires_actual_integer_sign(value):
    with pytest.raises(ValueError, match="p must be"):
        Irrep(1, value)


@pytest.mark.contract
@pytest.mark.parametrize("value", [True, 1.5, -1])
def test_invalid_copy_count_is_rejected_before_duplicate_merging(value):
    for group, label in [(Irreps, Irrep(1, -1)), (SO2RealIrreps, SO2Irrep(1))]:
        with pytest.raises(ValueError, match="Multiplicities"):
            group([(value, label), (2, label)])
        for base in (group([]), group([(2, label)])):
            with pytest.raises((ValueError, TypeError)):
                _ = base * value


@pytest.mark.contract
@pytest.mark.parametrize("channels", [True, False, 0, -1, 1.5])
def test_channel_validation_cannot_be_bypassed_by_container(channels):
    base = Irreps("2x0e+1x1o")
    with pytest.raises(ValueError, match="positive integer"):
        ChanneledIrreps(base, channels)
    with pytest.raises(ValueError, match="positive integer"):
        channeled_coerce((base, channels))
    forged = tuple.__new__(ChanneledIrreps, (base, channels))
    with pytest.raises(ValueError, match="positive integer"):
        channeled_coerce(forged)
    with pytest.raises(ValueError, match="positive integer"):
        IrrepsLayout(forged)
    valid = ChanneledIrreps(base, 3)
    with pytest.raises(ValueError, match="positive integer"):
        valid._replace(num_channels=channels)


@pytest.mark.contract
def test_named_channel_declaration_keeps_tuple_copy_and_pickle_contracts():
    for base in (Irreps("2x0+3x1"), SO2RealIrreps("2x0+3x1")):
        value = ChanneledIrreps(base, 3)
        assert channeled_coerce(value) is value
        assert tuple(value) == (base, 3)
        assert value._asdict() == dict(irreps=base, num_channels=3)
        for operation in (
            copy.copy,
            copy.deepcopy,
            lambda x: pickle.loads(pickle.dumps(x)),
        ):
            assert operation(value) == value
        assert value._replace(num_channels=1).num_channels == 1
        assert ChanneledIrreps._make((base, 3)) == value


@pytest.mark.contract
def test_channeled_constructor_resolves_representation_family():
    spec = "2x0+3x1+2x2"
    so3 = ChanneledIrreps(spec, 64)
    so2 = ChanneledIrreps(spec, 64, "SO2")
    assert so3.irreps == Irreps(spec)
    assert so2.irreps == SO2RealIrreps(spec)
    assert so2 == ChanneledIrreps(spec, 64, SO2RealIrreps)
    assert so2 == ChanneledIrreps(so2.irreps, 64)
    assert so2 == channeled_coerce((spec, 64), group="SO2")
    assert IrrepsLayout(so3).dim == 21
    assert IrrepsLayout(so2, SO2RealIrreps).dim == 12
    with pytest.raises(TypeError, match="Expected IrrepsO2"):
        channeled_coerce(so3, group=SO2RealIrreps)
    with pytest.raises(TypeError, match="Expected Irreps"):
        ChanneledIrreps(so2.irreps, 64, "SO3")
    with pytest.raises(TypeError, match="group must be"):
        ChanneledIrreps(spec, 64, "so2")


@pytest.mark.contract
@pytest.mark.parametrize("k", [0, 4])
@pytest.mark.parametrize(
    "group, representation_class", [("SO2", SO2RealIrreps), ("SO3", Irreps)]
)
def test_integer_representation_cutoff(k, group, representation_class):
    expected = representation_class("+".join(str(index) for index in range(k + 1)))
    assert representation_class(k) == expected
    assert ChanneledIrreps(k, 64, group) == ChanneledIrreps(expected, 64)
    for invalid in (True, False, -1):
        with pytest.raises(ValueError, match="nonnegative integer"):
            representation_class(invalid)


@pytest.mark.contract
@pytest.mark.parametrize("k", [0, 4])
def test_o2_integer_representation_cutoff_includes_both_zero_parities(k):
    parts = ["0e", "0o"] + [str(index) for index in range(1, k + 1)]
    expected = SO2RealIrreps(" + ".join(parts), o2=True)
    assert SO2RealIrreps(k, o2=True) == expected
    assert ChanneledIrreps(k, 64, "O2") == ChanneledIrreps(expected, 64)
    assert SO2RealIrreps(k, o2=True).has_parity
    for invalid in (True, False, -1):
        with pytest.raises(ValueError, match="nonnegative integer"):
            SO2RealIrreps(invalid, o2=True)


@pytest.mark.contract
def test_spherical_irreps_have_natural_parity():
    assert Irreps.spherical(0) == Irreps("0e")
    assert Irreps.spherical(4) == Irreps("0e+1o+2e+3o+4e")
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            Irreps.spherical(invalid)


@pytest.mark.contract
def test_both_parities_has_one_copy_of_each_label_per_degree():
    assert Irreps.both_parities(0) == Irreps("0e+0o")
    assert Irreps.both_parities(2) == Irreps("0e+0o+1e+1o+2e+2o")
    for invalid in (True, -1, 1.5):
        with pytest.raises(ValueError, match="nonnegative integer"):
            Irreps.both_parities(invalid)


@pytest.mark.contract
def test_zero_copies_are_canonical_empty_but_raw_order_retains_their_slots():
    raw = "0x2e+2x1o+0x0e+3x1o"
    plan = IrrepsOrderPlan.from_spec(raw, storage="mul_ir")
    assert tuple(mu for mu, _ in plan.blocks) == (0, 2, 0, 3)
    assert plan.copy_ranges == ((0, 0), (0, 2), (0, 0), (2, 5))
    assert plan.canonical_irreps == Irreps("5x1o")
    assert plan.layout.dim == 15
    for form in ([(0, (2, 1)), (2, (1, -1)), (0, (0, 1)), (3, (1, -1))],):
        assert IrrepsOrderPlan.from_spec(form, storage="mul_ir").blocks == plan.blocks
    so2 = SO2RealIrreps([(0, 3), (2, 1), (0, 0), (3, 1)])
    assert so2 == SO2RealIrreps("5x1")
    for group, label in [(Irreps, Irrep(1, -1)), (SO2RealIrreps, SO2Irrep(1))]:
        empty = group([(0, label)])
        assert len(empty) == 0 and empty.dim == 0
        assert group([(2, label)]) * 0 == empty
        assert IrrepsLayout(empty, group).num_copies == 0


@pytest.mark.contract
def test_actual_zero_source_linear_and_independent_channels(dtype, device):
    source, native, report, source_call = _source_pair(dtype, device)
    assert native.C_in == 2 and native.C_out == 3
    assert native.input_layout.num_copies == native.output_layout.num_copies == 3
    x = torch.randn(4, 14, dtype=dtype, device=device, requires_grad=True)
    a, b = source_call(source, x), native(x)
    _compare(a, b, "zero-block actual linear", representation_axes=(-1,))

    def loss(y):
        norm2 = y.square().sum(-1)
        return (0.05 * norm2).sin().sum() + 0.1 * norm2.sum()

    ga, gb = [torch.autograd.grad(loss(y), x, create_graph=True)[0] for y in (a, b)]
    _compare(ga, gb, "zero-block input gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(ha, hb, "zero-block input HVP", second=True, representation_axes=(-1,))
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: loss(source_call(m, v)),
        target_objective=lambda m, v: loss(m(v)),
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )
    actual_in = Irreps([(mu * native.C_in, ir) for mu, ir in native.irreps_in])
    actual_out = Irreps([(mu * native.C_out, ir) for mu, ir in native.irreps_out])

    def rotate(value, irreps):
        return symmetry.rotate_features(
            value.unsqueeze(-1), irreps, improper=True
        ).squeeze(-1)

    rotated = rotate(x, actual_in)
    moved = native(rotated)
    _compare(
        rotate(b, actual_out), moved, "validated linear O(3)", representation_axes=(-1,)
    )
    moved_gradient = torch.autograd.grad(loss(moved), rotated, create_graph=True)[0]
    _compare(
        rotate(gb, actual_in),
        moved_gradient,
        "validated gradient O(3)",
        representation_axes=(-1,),
    )
    moved_hvp = torch.autograd.grad(
        (moved_gradient * rotate(direction, actual_in)).sum(), rotated
    )[0]
    _compare(
        rotate(hb, actual_in),
        moved_hvp,
        "validated HVP O(3)",
        second=True,
        representation_axes=(-1,),
    )


@pytest.mark.contract
def test_coerced_so2_family_and_declared_gate_storage(dtype, device):
    gate = Gate(None, ChanneledIrreps("0x2e+2x0e+1x1o", 3)).to(device)
    x = torch.randn(4, 5, 3, dtype=dtype, device=device)
    values = torch.randn(4, 3, 3, dtype=dtype, device=device)
    assert gate(x, values).shape == x.shape
    assert len(gate.layout.blocks) == 2
    layer = SO2Linear(("0x3+2x0+1x1", 3), ("2x0+1x1", 2)).to(dtype=dtype, device=device)
    result = layer(torch.randn(4, 4, 3, dtype=dtype, device=device))
    assert result.shape == (4, 4, 2)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_validated_representation_cuda_compile_and_reload(dtype):
    _, layer, _, _ = _source_pair(dtype, "cuda")
    restored = copy.deepcopy(layer)
    restored.load_state_dict(layer.state_dict(), strict=True)
    x = torch.randn(4, 14, dtype=dtype, device="cuda", requires_grad=True)
    a, b = layer(x), torch.compile(restored, fullgraph=True)(x)
    _compare(a, b, "validated channel compiled linear", representation_axes=(-1,))
    variables = [(x, *layer.parameters()), (x, *restored.parameters())]
    gradients = [
        torch.autograd.grad(value.square().sum(), var)
        for value, var in zip((a, b), variables)
    ]
    for index, (ga, gb) in enumerate(zip(*gradients)):
        _compare(
            ga,
            gb,
            "validated channel compiled gradient",
            representation_axes=(-1,) if index == 0 else tuple(range(ga.ndim)),
        )
