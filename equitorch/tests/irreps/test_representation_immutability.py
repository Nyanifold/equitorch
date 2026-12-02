"""Stable mathematical identity/cache keys and current model serialization.

Representation labels, copy/channel counts and parameter coordinates are
invariant metadata. Features/gradients/HVPs carry their declared representation
component axes; scalar objectives use invariant squared norms. Metadata tests
are integer-only. Numeric comparisons keep L2/Frobenius axes and original budgets.
"""

import copy
import io
import pickle
from dataclasses import FrozenInstanceError

import pytest
import torch

from equitorch.irreps import (
    Irrep,
    Irreps,
    SO2Irrep,
    SO2RealIrreps,
    ChanneledIrreps,
    IrrepsLayout,
    IrrepsOrderPlan,
)
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.representation_construction_helpers import _source_pair
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("so2", [False, True])
def test_labels_cannot_invalidate_hash_keys_or_cached_layouts(so2):
    group = SO2RealIrreps if so2 else Irreps
    value = group("2x0+3x1" if so2 else "2x0e+3x1o")
    layout = IrrepsLayout(ChanneledIrreps(value, 3), group)
    label = value[1][1]
    cache = {value: (layout.dim, layout.blocks), label: "identity"}
    hashes = hash(value), hash(label)
    field = "m" if so2 else "l"
    with pytest.raises(FrozenInstanceError):
        setattr(label, field, 2)
    with pytest.raises(FrozenInstanceError):
        delattr(label, field)
    if not so2:
        with pytest.raises(FrozenInstanceError):
            label.p = 1
    with pytest.raises(FrozenInstanceError):
        value._irreps = ()
    assert isinstance(value._irreps, tuple)
    assert hashes == (hash(value), hash(label))
    assert cache[value] == (value.dim, layout.blocks)
    assert cache[label] == "identity"
    assert layout.blocks[1].irrep is label


@pytest.mark.contract
@pytest.mark.parametrize("so2", [False, True])
def test_frozen_values_copy_pickle_and_new_values_preserve_math(so2):
    group, label = (SO2RealIrreps, SO2Irrep(1)) if so2 else (Irreps, Irrep(1, -1))
    base = group([(2, label)])
    values = [label, base, ChanneledIrreps(base, 3)]
    for value in values:
        for duplicate in (
            copy.copy(value),
            copy.deepcopy(value),
            pickle.loads(pickle.dumps(value)),
        ):
            assert duplicate == value and hash(duplicate) == hash(value)
    stream = io.BytesIO()
    torch.save(values, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)
    assert restored == values
    with pytest.raises(FrozenInstanceError):
        setattr(restored[0], "m" if so2 else "l", 0)
    derived = 2 * base + base
    assert derived == group([(6, label)])
    assert base == group([(2, label)])
    assert base[:1] == base and base.filter(
        **({"mmax": 0} if so2 else {"lmax": 0})
    ) == group([])


@pytest.mark.contract
def test_raw_order_plan_retains_frozen_source_identity():
    plan = IrrepsOrderPlan.from_spec("2x1o+0x2e+1x0e+3x1o", storage="mul_ir")
    before = plan.to_canonical, plan.from_canonical, plan.source_coordinates
    for _, label in plan.blocks:
        with pytest.raises(FrozenInstanceError):
            label.l = 0
    assert before == (plan.to_canonical, plan.from_canonical, plan.source_coordinates)
    assert len(plan.blocks) == 4 and plan.canonical_irreps == Irreps("1x0e+5x1o")


@pytest.mark.contract
def test_actual_source_linear_after_current_module_roundtrip(dtype, device):
    source, native, report, source_call = _source_pair(dtype, device)
    stream = io.BytesIO()
    torch.save(native, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False).to(device=device, dtype=dtype)
    x = torch.randn(4, 14, dtype=dtype, device=device, requires_grad=True)
    a, b = source_call(source, x), restored(x)
    _compare(a, b, "immutable module roundtrip", representation_axes=(-1,))
    assert native.irreps_in == restored.irreps_in
    with pytest.raises(FrozenInstanceError):
        restored.irreps_in[1][1].l = 3

    def loss(value):
        norm2 = value.square().sum(-1)
        return (0.05 * norm2).sin().sum() + 0.1 * norm2.sum()

    ga, gb = [
        torch.autograd.grad(loss(value), x, create_graph=True)[0] for value in (a, b)
    ]
    _compare(ga, gb, "immutable module input gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "immutable module input HVP", second=True, representation_axes=(-1,)
        )
    metrics = parameter_gradient_check(
        report,
        source,
        restored,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, value: loss(source_call(m, value)),
        target_objective=lambda m, value: loss(m(value)),
    )()
    _METRICS.extend(
        dict(
            name="immutable roundtrip " + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_frozen_metadata_cuda_compiled_roundtrip(dtype):
    _, native, _, _ = _source_pair(dtype, "cuda")
    restored = copy.deepcopy(native)
    restored.load_state_dict(native.state_dict(), strict=True)
    compiled = torch.compile(restored, fullgraph=True)
    x = torch.randn(4, 14, dtype=dtype, device="cuda", requires_grad=True)
    a, b = native(x), compiled(x)
    _compare(a, b, "immutable compiled output", representation_axes=(-1,))
    cache = {restored.irreps_in: restored.input_layout.dim}
    with pytest.raises(FrozenInstanceError):
        restored.irreps_in[1][1].p = 1
    assert cache[restored.irreps_in] == restored.input_layout.dim
    _compare(
        b, compiled(x), "immutable rejected mutation output", representation_axes=(-1,)
    )
    variables = [(x, *native.parameters()), (x, *restored.parameters())]
    gradients = [
        torch.autograd.grad(out.square().sum(), var)
        for out, var in zip((a, b), variables)
    ]
    for index, (ga, gb) in enumerate(zip(*gradients)):
        _compare(
            ga,
            gb,
            "immutable compiled gradient",
            representation_axes=(-1,) if index == 0 else tuple(range(ga.ndim)),
        )
