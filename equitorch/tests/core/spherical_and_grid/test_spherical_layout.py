"""Restriction plans, actual source ordering and explicit model metadata.

Full coefficients carry the declared SO(3)/O(3) irrep action; restriction with
M<L retains only the SO(2) subgroup, never a full SO(3) action. Copies/channels
are independent; source parity is provenance, not an SO(2) label. Scalar-loss
input gradients and HVPs carry the dual representation, transported covectors
give invariant objectives. Index maps and inverse zero embeddings are exact.
"""

import copy
import pytest
import torch

from equitorch.irreps import Irreps, SphericalLayout
from equitorch.core.o2_o3 import SO3ToSO2, SO2ToSO3
from equitorch.core.rotation import representation_from_matrix, RepresentationAction
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize(
    "degree,order", [(degree, m) for degree in range(5) for m in range(degree + 1)]
)
def test_actual_reference_coefficient_plans(degree, order):
    from equitorch.tests.utils import equiformer_v2, equiformer_v3, fairchem  # noqa: F401
    from fairchem.core.models.uma.common.so3 import CoefficientMapping

    plan = SphericalLayout(degree, order)
    original = [
        equiformer_v2._REF["so3"].CoefficientMappingModule([degree], [order]),
        equiformer_v3.REF["so3"].CoefficientMappingModule(degree, order),
        CoefficientMapping(degree, order),
    ]
    for generation, source in enumerate(original):
        assert tuple(source.to_m.argmax(1).tolist()) == plan.inverse_component_order
        assert tuple(source.l_harmonic.tolist()) == tuple(v[0] for v in plan.components)
        assert tuple(source.m_complex.tolist()) == tuple(v[2] for v in plan.components)
        if generation != 1:
            counts = source.m_size.tolist() if generation == 0 else source.m_size
            assert tuple(counts) == plan.order_multiplicities
    assert sum(plan.order_sizes) == plan.dim
    assert len(plan.copy_sources) == sum(plan.order_multiplicities)
    for provenance, degree_label in zip(plan.copy_sources, plan.copy_degrees):
        assert provenance.irrep.l == degree_label
        assert provenance.copy == 0 and provenance.irrep.p is None


@pytest.mark.contract
@pytest.mark.parametrize("spec", ["2x0+3x1+2x3", "2x0e+1x0o+3x1e+2x1o+2x3o"])
@pytest.mark.parametrize("retained", [0, 1, 3])
def test_mixed_copy_parity_restriction_derivatives(spec, retained, dtype, device):
    reps = Irreps(spec)
    plan = SphericalLayout.from_irreps(reps, retained, order="m_block")
    # Independent original coefficient coordinates: each parity block stores
    # (signed m,copy). Do not derive expected indices from another layout plan.
    full_sources, offset = {}, 0
    for block, (count, ir) in enumerate(reps):
        for m in range(-ir.l, ir.l + 1):
            for c in range(count):
                full_sources[(block, c, m)] = offset + (m + ir.l) * count + c
        offset += count * ir.dim
    expected, provenance = [], []
    for m in range(retained + 1):
        for sign in (0,) if m == 0 else (m, -m):
            for block, (count, ir) in enumerate(reps):
                if ir.l >= m:
                    expected.extend(
                        full_sources[(block, c, sign)] for c in range(count)
                    )
        for block, (count, ir) in enumerate(reps):
            if ir.l >= m:
                provenance.extend((ir, block, c, m) for c in range(count))
    assert plan.full_indices == tuple(expected)
    assert tuple(
        (p.irrep, p.block, p.copy, p.order) for p in plan.copy_sources
    ) == tuple(provenance)
    assert plan.source_irreps == reps
    restriction = SO3ToSO2((reps, 2), mmax=retained).to(device)
    restoration = SO2ToSO3((plan.so2_irreps, 2), (reps, 2), mmax=retained).to(device)
    x = torch.randn(4, reps.dim, 2, dtype=dtype, device=device, requires_grad=True)
    a, b = restriction(x), torch.stack([x[:, index, :] for index in expected], dim=1)
    assert torch.equal(a, b)
    l_order = SphericalLayout.from_irreps(reps, retained)
    projected = x[:, list(l_order.full_indices), :]
    assert torch.equal(restoration(a), projected)
    # Actual zero embedding into the original full parity-block storage.
    embedded = x.new_zeros(x.shape).index_copy(
        1, torch.tensor(expected, device=device), a
    )
    omitted = sorted(set(range(reps.dim)) - set(expected))
    assert torch.count_nonzero(embedded[:, omitted]) == 0
    assert torch.equal(embedded[:, expected], a)
    if retained < reps.lmax:
        assert not plan.is_full_so3
        with pytest.raises(ValueError, match="complete"):
            _ = plan.so3_irreps
    else:
        assert l_order.so3_irreps == reps
    covector = torch.randn_like(a)
    ga = torch.autograd.grad((a.sin() * covector).sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad((b.sin() * covector).sum(), x, create_graph=True)[0]
    _compare(ga, gb, "restriction input gradient", representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 0.1
        _compare(
            ha, hb, "restriction input HVP", second=True, representation_axes=(-2,)
        )
    r = symmetry.rotation_matrix(dtype, device, axis=(0.0, 0.0, 1.0))
    matrices = representation_from_matrix(reps, r[None])[0]
    true = Irreps([(count * 2, ir) for count, ir in reps])
    moved = (
        RepresentationAction(true)
        .to(device)(x.reshape(4, -1), rep=matrices)
        .reshape_as(x)
    )
    _compare(
        restriction(moved),
        symmetry.rotate_so2(a, plan.so2_irreps),
        "restricted subgroup action",
        representation_axes=(-2,),
    )


@pytest.mark.contract
@pytest.mark.parametrize("storage", ["l_major", "m_block", "m_negative"])
def test_plan_sparse_degrees_zero_counts_and_storage(storage):
    plan = SphericalLayout(3, 1, order=storage, multiplicities=(0, 2, 0, 3))
    assert plan.order_multiplicities == (5, 5)
    assert plan.order_sizes == (5, 10)
    assert plan.full_dim == 27 and plan.dim == 15
    duplicate = copy.deepcopy(plan)
    assert duplicate.components == plan.components
    assert duplicate.copy_sources == plan.copy_sources
    assert tuple(
        plan.inverse_component_order[v] for v in plan.component_order
    ) == tuple(range(plan.dim))


@pytest.mark.contract
def test_compositions_reject_wrong_layout_at_construction():
    from equitorch.nn.models.equiformer_v2 import SO2_Convolution as EV2
    from equitorch.nn.models.fairchem import SO2_Convolution as UMA

    correct = SphericalLayout(2, 1, order="m_block")
    assert correct.require(2, 1, order="m_block") is correct
    for wrong in (SphericalLayout(2, 1), SphericalLayout(2, 0, order="m_block")):
        with pytest.raises(ValueError, match="layout differs"):
            EV2(2, 3, [2], [1], wrong)
        with pytest.raises(ValueError, match="layout differs"):
            UMA(2, 3, 2, 1, wrong)
    with pytest.raises(ValueError, match="layout differs"):
        correct.require(2, 1, order="m_block", multiplicities=(2, 1, 1))
