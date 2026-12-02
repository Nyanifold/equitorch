"""Basis/state/gradient contracts for symmetric polynomial contractions.

Feature, output, gradient and Hessian axes carry the declared O(3)/SO(3)
representations. Element ids and weight coordinates are invariant. For squared
representation losses, parameter derivatives are invariant; arbitrary covectors
used for source comparisons have the dual action. Errors use representation L2.
"""

import importlib.util
from pathlib import Path
import pytest
import torch
from torch import nn

from equitorch import Irreps, ChanneledIrreps, SymmetricContraction
from equitorch.irreps import ContractionPlan
from equitorch.nn import ContractionWeights
from equitorch.convert import CouplingBasisTransform, MaceContractionConversionPlan
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.tests.utils import symmetry

dtype = symmetry.dtype
device = symmetry.device


def _compare(a, b, name="contraction", second=False):
    double = a.dtype == torch.float64
    return compare_tensor(
        a,
        b,
        representation_axes=(-2,) if a.ndim >= 3 else (-1,),
        atol=(1e-8 if second else 1e-10) if double else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8) if double else (1e-3 if second else 1e-4),
        name=name,
    )


@pytest.mark.parity
def test_inactive_output_slots_have_no_trainable_owned_coordinates(dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    with default_dtype(dtype):
        core = SymmetricContraction(
            ChanneledIrreps(Irreps("1x0e+1x1o"), 3), Irreps("1x0e+1x0o+1x1e+1x1o"), 2
        ).to(device)
    assert str(core.active_irreps) == "1x0e + 1x1o"
    active = sum(
        segment.stop - segment.start for segment in core.plan.segments if segment.active
    )
    frozen = core.weight_numel - active
    assert core.weights.numel() == active and core.frozen_weights.numel() == frozen
    assert not core.frozen_weights.requires_grad
    core.requires_grad_(True)
    assert not core.frozen_weights.requires_grad
    x = torch.randn(4, 4, 3, dtype=dtype, device=device, requires_grad=True)
    output = core(x)
    torch.testing.assert_close(output[:, 1:5], torch.zeros_like(output[:, 1:5]))
    for segment in core.plan.segments:
        basis = core.plan.basis(segment)
        assert basis.dtype == torch.float64
        original = basis.clone()
        basis.zero_()
        torch.testing.assert_close(core.plan.basis(segment), original)
    gradient = torch.autograd.grad(
        output.square().sum(), (x, core.weights), create_graph=True
    )
    assert all(torch.isfinite(value).all() for value in gradient)


@pytest.mark.parity
def test_frozen_contraction_parameters_survive_copy_and_checkpoint(dtype, device):
    import copy
    from equitorch.core._parameters import FixedParameter

    core = SymmetricContraction(
        ChanneledIrreps(Irreps("1x0e+1x1o"), 3), Irreps("1x0e+1x0o+1x1o"), 2
    ).to(device=device, dtype=dtype)
    copied = copy.deepcopy(core)
    copied.requires_grad_(True)
    assert isinstance(copied.frozen_weights, FixedParameter)
    assert not copied.frozen_weights.requires_grad
    restored = SymmetricContraction(
        ChanneledIrreps(Irreps("1x0e+1x1o"), 3), Irreps("1x0e+1x0o+1x1o"), 2
    ).to(device=device, dtype=dtype)
    restored.load_state_dict(copied.state_dict())
    x = torch.randn(3, 4, 3, dtype=dtype, device=device)
    _compare(core(x), copied(x), name="frozen model copy")
    _compare(core(x), restored(x), name="frozen checkpoint reload")
    assert not restored.frozen_weights.requires_grad


@pytest.mark.parity
def test_external_focus_broadcast_and_element_table(dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    with default_dtype(dtype):
        core = SymmetricContraction(
            ChanneledIrreps(Irreps("2x0e+2x1o"), 3),
            Irreps("2x0e+2x1o"),
            2,
            internal_weights=False,
        ).to(device)
        table = ContractionWeights(core.plan, 3).to(device)
    assert tuple(core.parameters()) == ()
    x = torch.randn(2, 3, 8, 3, dtype=dtype, device=device, requires_grad=True)
    weights = torch.randn(
        2, 1, core.weight_numel, dtype=dtype, device=device, requires_grad=True
    )
    _compare(
        core(x, weights), core(x, weights.expand(2, 3, -1)), name="focus weight sharing"
    )
    indexes = torch.tensor([[0, 1, 2], [2, 1, 0]], device=device)
    actual = core(x, table(indexes))
    pieces = []
    for index in range(3):
        pieces.append(core(x[:, index], table(indexes[:, index])))
    _compare(actual, torch.stack(pieces, dim=1), name="element/focus independence")
    first = torch.autograd.grad(actual.square().sum(), x, create_graph=True)[0]
    assert torch.isfinite(torch.autograd.grad(first.sum(), x)[0]).all()
    with pytest.raises(ValueError, match="leading axes"):
        core(x, weights.unsqueeze(0))


@pytest.mark.parity
def test_per_output_degree_zero_and_full_storage(dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    with default_dtype(dtype):
        core = SymmetricContraction(
            ChanneledIrreps(Irreps("1x1o"), 3), Irreps("1x0e+1x1o"), {"0e": 0, "1o": 1}
        ).to(device)
        constant = SymmetricContraction(
            ChanneledIrreps(Irreps("1x1o"), 3), Irreps("1x0e+1x1o"), 0
        ).to(device)
    assert {
        (segment.degree, str(segment.output_irrep)) for segment in core.plan.segments
    } == {(0, "0e"), (1, "1o")}
    x = torch.randn(4, 3, 3, dtype=dtype, device=device)
    output = constant(x)
    torch.testing.assert_close(output[:, 1:], torch.zeros_like(output[:, 1:]))
    _compare(
        constant(x + torch.randn_like(x)), output, name="degree-zero input independence"
    )
    torch.testing.assert_close(output[:, 0], constant.weights.expand(4, 3))


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["per_irrep", "joint", "recursive"])
def test_entirely_unreachable_outputs_are_differentiable_zero(mode, dtype, device):
    core = SymmetricContraction(
        ChanneledIrreps(Irreps("1x0e"), 2),
        Irreps("1x1o"),
        2,
        internal_weights=False,
        basis_mode=mode,
    ).to(device=device, dtype=dtype)
    assert not core.active_irreps
    assert not tuple(core.parameters())
    x = torch.randn(3, 1, 2, dtype=dtype, device=device, requires_grad=True)
    weights = torch.randn(
        core.weight_numel, dtype=dtype, device=device, requires_grad=True
    )
    output = core(x, weights)
    torch.testing.assert_close(output, torch.zeros(3, 3, 2, dtype=dtype, device=device))
    gradients = torch.autograd.grad(output.sum(), (x, weights), create_graph=True)
    for value in gradients:
        torch.testing.assert_close(value, torch.zeros_like(value))
    second = torch.autograd.grad(sum(value.sum() for value in gradients), (x, weights))
    assert all(value.norm() == 0 for value in second)


@pytest.mark.parity
def test_empty_and_invalid_coupling_basis_maps():
    empty = torch.empty(2, 2, 1, 0)
    conversion = CouplingBasisTransform(empty, empty, degree=2)
    assert conversion.rank == 0 and conversion.matrix.shape == (0, 0)
    assert conversion(torch.empty(3, 0, 4)).shape == (3, 0, 4)
    with pytest.raises(ValueError, match="axes"):
        CouplingBasisTransform(torch.ones(2, 3), torch.ones(2, 3), degree=2)
    with pytest.raises(ValueError, match="finite"):
        CouplingBasisTransform(
            torch.full((2, 1, 1), float("nan")), torch.ones(2, 1, 1), degree=1
        )
    with pytest.raises(ValueError, match="dimensions"):
        CouplingBasisTransform(torch.ones(2, 2, 4, 1), torch.ones(4, 4, 1, 1), degree=2)
    with pytest.raises(ValueError, match="ranks"):
        CouplingBasisTransform(
            torch.eye(2).reshape(2, 1, 2), torch.ones(2, 1, 2), degree=1
        )
    source = torch.tensor([1.0, 0.0, 0.0]).reshape(3, 1, 1)
    outside = torch.tensor([0.0, 1.0, 0.0]).reshape(3, 1, 1)
    with pytest.raises(ValueError, match="outside"):
        CouplingBasisTransform(source, outside, degree=1)


@pytest.mark.parity
@pytest.mark.parametrize("copies,reachable", [(1, False), (2, False), (3, True)])
def test_recursive_antisymmetric_paths_are_not_reachable_polynomial_outputs(
    copies, reachable
):
    # Three copies of the same polar vector have no pseudoscalar polynomial;
    # the nonzero epsilon CG path vanishes after identical-input symmetrization.
    plan = ContractionPlan(f"{copies}x1o", "1x0o", 3, basis_mode="recursive")
    assert bool(plan.active_irreps) == reachable
    assert any(segment.active for segment in plan.segments)
    assert any(segment.polynomial_active for segment in plan.segments) == reachable


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["per_irrep", "joint", "recursive"])
@pytest.mark.parametrize("parity", [False, True])
def test_contraction_output_gradient_hessian_group_actions(mode, parity, dtype, device):
    ir = Irreps("1x0e+1x1o+1x2e" if parity else "1x0+1x1+1x2")
    core = SymmetricContraction(
        ChanneledIrreps(ir, 2), ir, 2, internal_weights=False, basis_mode=mode
    ).to(device=device, dtype=dtype)
    x = torch.randn(3, ir.dim, 2, dtype=dtype, device=device)
    weights = torch.randn(core.weight_numel, dtype=dtype, device=device) * 0.2
    tangent = torch.randn_like(x)

    def derivatives(value, direction):
        value = value.detach().requires_grad_(True)
        weight = weights.detach().requires_grad_(True)
        out = core(value, weight)
        gx, gw = torch.autograd.grad(
            out.square().mean(), (value, weight), create_graph=True
        )
        hx, mixed = torch.autograd.grad((gx * direction).sum(), (value, weight))
        return out, gx, gw, hx, mixed

    base = derivatives(x, tangent)
    for improper in (False, True) if parity else (False,):

        def rotate(value):
            return symmetry.rotate_features(value, ir, improper=improper, element=1)

        transformed = derivatives(rotate(x), rotate(tangent))
        for index in (0, 1, 3):
            _compare(
                transformed[index],
                rotate(base[index]),
                name=f"{mode} group derivative {index}",
                second=index == 3,
            )
        for index in (2, 4):
            _compare(
                transformed[index],
                base[index],
                name=f"{mode} invariant parameter derivative {index}",
                second=index == 4,
            )


@pytest.mark.parity
def test_dense_basis_map_and_redundant_nullspace_bijection(dtype, device):
    target = torch.zeros(2, 2, 1, 3, dtype=torch.float64)
    target[0, 0, 0, 0] = 1
    target[1, 1, 0, 1] = 1
    target[0, 1, 0, 2] = target[1, 0, 0, 2] = 0.5
    mix = torch.tensor(
        [[1.0, 0.4, 0.2], [0.3, 1.2, 0.1], [0.2, 0.5, 1.0]], dtype=torch.float64
    )
    source = torch.einsum("...p,pq->...q", target, mix)
    conversion = CouplingBasisTransform(source, target, degree=2)
    torch.testing.assert_close(conversion.matrix, mix, atol=1e-12, rtol=1e-12)
    assert (conversion.matrix - torch.diag(conversion.matrix.diag())).norm() > 0
    weights = torch.randn(4, 3, 2, dtype=dtype, device=device, requires_grad=True)
    mapped = conversion(weights)
    expected = torch.einsum("qp,npc->nqc", mix.to(weights), weights)
    torch.testing.assert_close(
        mapped,
        expected,
        atol=2e-6 if dtype == torch.float32 else 1e-12,
        rtol=2e-6 if dtype == torch.float32 else 1e-12,
    )
    # Dependent basis coordinates must remain invertible, not silently discarded.
    repeated = target.clone()
    repeated[..., 2] = repeated[..., 0]
    redundant = CouplingBasisTransform(
        torch.einsum("...p,pq->...q", repeated, mix), repeated, degree=2
    )
    assert redundant.rank == 2 and torch.linalg.matrix_rank(redundant.matrix) == 3
    _compare(
        torch.einsum("abmp,npc->nabmc", repeated.to(weights), redundant(weights)),
        torch.einsum(
            "abmp,npc->nabmc",
            torch.einsum("...p,pq->...q", repeated, mix).to(weights),
            weights,
        ),
        name="preserved nullspace parameterization",
    )


@pytest.mark.parity
@pytest.mark.parametrize("degree", range(6))
def test_coupling_symmetrization_matches_full_permutation_average(degree):
    from itertools import permutations
    from equitorch.irreps import symmetrize_coupling_basis

    basis = torch.randn(*([2] * degree), 3, 4, dtype=torch.float64)
    orders = list(permutations(range(degree)))
    expected = sum(basis.permute(*order, degree, degree + 1) for order in orders) / len(
        orders
    )
    actual = symmetrize_coupling_basis(basis, degree)
    torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)


@pytest.mark.parity
@pytest.mark.parametrize("correlation,l_max", [(2, 1), (3, 1), (3, 2)])
def test_mace_mixed_parity_freeze_flags_and_full_derivatives(
    correlation, l_max, dtype, device
):
    from equitorch.tests.utils import mace as reference
    from equitorch.convert.models.mace import convert_weights, verify_conversion

    cfg = reference.default_cfg(
        num_elements=3,
        num_features=3,
        num_layers=2,
        l_max=l_max,
        correlation=correlation,
        radial_MLP=[5],
    )
    cfg["atomic_numbers"] = [1, 6, 8]
    cfg["hidden_irreps"] = "+".join(
        f"3x{degree}{parity}" for degree in range(l_max + 1) for parity in ("e", "o")
    )
    with reference.default_dtype(dtype):
        source = reference.build_reference_model(cfg).to(device)
        target = reference.build_eqt_model(cfg).to(device)
    conversion = convert_weights(source, target)
    assert conversion.complete
    for flag in (True, False):
        assert sum(
            p.numel() for p in source.parameters() if p.requires_grad == flag
        ) == sum(p.numel() for p in target.parameters() if p.requires_grad == flag)
    assert any(
        not parameter.requires_grad
        for parameter in target.force_out.func.products[
            0
        ].contraction_weights.parameters()
    )
    frame = {
        "pos": torch.tensor(
            [[0.0, 0.0, 0.0], [0.8, 0.1, 0.2], [0.1, 0.9, 0.3]],
            dtype=dtype,
            device=device,
        ),
        "atomic_numbers": torch.tensor([1, 6, 8], device=device),
    }
    data = reference.fixture_data(frame, cfg, dtype)
    with reference.default_dtype(dtype):
        report = verify_conversion(source, target, data, conversion=conversion)
    assert report.fully_verified


def _ggnn_source():
    name = "_original_ggnn_v2_nonlinears"
    import sys

    if name in sys.modules:
        return sys.modules[name]
    path = (
        Path(__file__).resolve().parents[4]
        / "references/GGNN/GGNN/model/EquFlashV2/nn/nonlinears.py"
    )
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parity
def test_ggnn_v2_joint_basis_original_module(dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    with default_dtype(dtype):
        source = _ggnn_source().SymmetricContraction("3x0e+3x1o+3x2e").to(device)
        target = nn.Module()
        target.core = SymmetricContraction(
            ChanneledIrreps(Irreps("1x0e+1x1o+1x2e"), 3),
            Irreps("1x0e+1x1o+1x2e"),
            3,
            internal_weights=False,
            basis_mode="joint",
        ).to(device)
        target.table = ContractionWeights(target.core.plan, 1).to(device)
    session = ConversionSession(source, target)
    for segment in target.core.plan.segments:
        first, last = segment.start // 3, segment.stop // 3
        session.add(
            "sym_contraction.weight",
            "table.segments." + segment.key,
            operation="joint degree/output coordinate slice",
            transform=lambda value, first=first, last=last: value[:, first:last, :],
        )
    conversion = session.finish(
        source_constant=lambda _: "Original fixed coupling coefficients",
        target_constant=lambda _: "Target fixed coupling coefficients",
    )
    x = torch.randn(4, 9, 3, dtype=dtype, device=device)

    def source_call(model, value):
        return model(value.flatten(-2)).unflatten(-1, (9, 3))

    def target_call(model, value):
        return model.core(
            value,
            model.table(
                torch.zeros(value.shape[0], dtype=torch.long, device=value.device)
            ),
        )

    _compare(source_call(source, x), target_call(target, x), name="GGNN V2 joint basis")
    checker = parameter_gradient_check(
        conversion,
        source,
        target,
        reference_objective=lambda model, value: (
            source_call(model, value).square().sum()
        ),
        target_objective=lambda model, value: target_call(model, value).square().sum(),
        variable=x,
    )
    assert checker()


@pytest.mark.parity
@pytest.mark.parametrize(
    "kwargs",
    [
        {"correlation": -1},
        {"correlation": {"0e": 1}},
        {"basis_order": [(1, -1)]},
        {"basis_mode": "guess"},
    ],
)
def test_invalid_contraction_plan_rejects(kwargs):
    options = {
        "irreps_in": Irreps("1x0e+1x1o"),
        "irreps_out": Irreps("1x0e+1x1o"),
        "correlation": 2,
    }
    options.update(kwargs)
    with pytest.raises(ValueError):
        ContractionPlan(**options)


@pytest.mark.parity
def test_coupling_backend_failures_are_not_reclassified_as_unreachable(monkeypatch):
    import cuequivariance as cue

    def fail(*args, **kwargs):
        raise ValueError("backend construction failed")

    monkeypatch.setattr(cue, "reduced_symmetric_tensor_product_basis", fail)
    with pytest.raises(ValueError, match="backend construction failed"):
        ContractionPlan("4x0e", "1x5o", 1)


@pytest.mark.parity
@pytest.mark.parametrize("correlation", [2, 3, 4])
def test_mace_recursive_parameter_basis_original(correlation, dtype, device):
    from equitorch.tests.utils import mace as reference
    from equitorch.convert.models.mace import convert_weights, verify_conversion

    cfg = reference.default_cfg(
        num_elements=3,
        num_features=3,
        num_layers=2,
        l_max=1,
        correlation=correlation,
        radial_MLP=[5],
    )
    cfg["atomic_numbers"] = [1, 6, 8]
    cfg["use_reduced_cg"] = False
    with reference.default_dtype(dtype):
        source = reference.build_reference_model(cfg).to(device)
        target = reference.build_eqt_model(cfg).to(device)
    assert (
        target.force_out.func.products[0].symmetric_contractions.plan.basis_mode
        == "recursive"
    )
    conversion = convert_weights(source, target)
    assert conversion.complete
    if correlation >= 3:
        core = target.force_out.func.products[0].symmetric_contractions
        source_contraction = source.products[0].symmetric_contractions.contractions[1]
        segment = next(
            segment
            for segment in core.plan.segments
            if segment.degree == 3 and str(segment.output_irrep) == "1o"
        )
        plan = MaceContractionConversionPlan(source_contraction, core, segment)
        assert plan.rank < segment.num_paths
        matrix = plan.matrix
        assert (
            (matrix.abs() > matrix.norm(dim=1, keepdim=True) * 1e-7).sum(dim=1) > 1
        ).any()
    assert sum(p.numel() for p in source.parameters()) == sum(
        p.numel() for p in target.parameters()
    )
    frame = {
        "pos": torch.tensor(
            [[0.0, 0.0, 0.0], [0.8, 0.1, 0.2], [0.1, 0.9, 0.3]],
            dtype=dtype,
            device=device,
        ),
        "atomic_numbers": torch.tensor([1, 6, 8], device=device),
    }
    data = reference.fixture_data(frame, cfg, dtype)
    with reference.default_dtype(dtype):
        report = verify_conversion(source, target, data, conversion=conversion)
    assert report.fully_verified
