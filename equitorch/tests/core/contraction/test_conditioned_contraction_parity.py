"""Scalar-conditioned and shared contraction weights against actual MACE.

Features/residuals carry their declared O(3) irreps; scalar condition coefficients
and element ids are invariant. Parameter coordinates are invariant. Transported
output covectors give invariant objectives, so feature gradients/HVPs are dual
vectors and condition gradients/HVPs are invariant scalars. Packed AD inputs
declare separate feature, scalar-condition and residual blocks. Numeric checks
preserve representation axes and use mean(batch/channel)/L2 plus worst-vector.
"""

import copy
import pytest
import torch

from equitorch import (
    ChanneledIrreps,
    Irreps,
    TransposeIrrepsLayout,
    SymmetricContraction,
)
from equitorch.nn.contraction import ContractionWeights
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.parity
def test_scalar_condition_provider_focus_derivatives_and_state(dtype, device):
    torch.manual_seed(213)
    from equitorch.tests.utils.mace import default_dtype

    with default_dtype(dtype):
        core = SymmetricContraction(
            ChanneledIrreps(Irreps("1x0e+1x1o"), 2),
            Irreps("1x0e+1x1o+1x2e"),
            3,
            internal_weights=False,
        ).to(device)
        table = ContractionWeights(core.plan, 3).to(device)
    x = torch.randn(2, 3, 4, 2, dtype=dtype, device=device) * 0.4
    coefficients = torch.randn(2, 3, 3, dtype=dtype, device=device, requires_grad=True)
    actual = core(x, table.mix(coefficients))
    # Independent element evaluations: linearity in scalar coefficients should
    # equal a sum of separate physical element-row contractions.
    expected = sum(
        core(x, table(torch.tensor(e, device=device)))
        * coefficients[..., e, None, None]
        for e in range(3)
    )
    _compare(expected, actual, "conditioned polynomial", representation_axes=(-2,))
    ga = torch.autograd.grad(actual.square().sum(), coefficients, create_graph=True)[0]
    gb = torch.autograd.grad(expected.square().sum(), coefficients, create_graph=True)[
        0
    ]
    _compare(ga, gb, "condition scalar gradient", representation_axes=())
    assert ga.norm() > 1e-5
    for _ in range(3):
        direction = torch.randn_like(coefficients)
        ha = torch.autograd.grad(
            (ga * direction).sum(), coefficients, retain_graph=True
        )[0]
        hb = torch.autograd.grad(
            (gb * direction).sum(), coefficients, retain_graph=True
        )[0]
        assert ha.norm() > 1e-5
        _compare(ha, hb, "condition scalar HVP", second=True, representation_axes=())
    indices = torch.tensor([[0, 1, 2], [2, 0, 1]], device=device)
    onehot = torch.nn.functional.one_hot(indices, 3).to(dtype)
    assert torch.equal(table(indices), table.mix(onehot))
    for clone in (
        copy.deepcopy(table),
        ContractionWeights(core.plan, 3).to(device=device, dtype=dtype),
    ):
        clone.load_state_dict(table.state_dict())
        assert torch.equal(table.mix(coefficients), clone.mix(coefficients))
    assert table.mix(torch.empty(0, 3, dtype=dtype, device=device)).shape == (
        0,
        table.weight_numel,
    )
    shared = ContractionWeights(core.plan, 1).to(device=device, dtype=dtype)
    assert torch.equal(shared.shared(), shared(torch.tensor(0, device=device)))
    assert tuple(p.requires_grad for p in copy.deepcopy(shared).parameters()) == tuple(
        p.requires_grad for p in shared.parameters()
    )


@pytest.mark.parity
@pytest.mark.parametrize(
    "agnostic,attrs_mode,residual,degree,reduced",
    [
        (False, "onehot", True, 2, True),
        (False, "soft", False, 3, True),
        (True, "soft", True, 3, True),
        (True, "none", False, 2, False),
    ],
)
def test_actual_product_basis_all_condition_derivatives(
    agnostic, attrs_mode, residual, degree, reduced, dtype, device
):
    from e3nn import o3
    from equitorch.tests.utils.mace import default_dtype, RefEquivariantProductBasisBlock
    from mace.modules.irreps_tools import reshape_irreps
    from equitorch.nn.models.mace.blocks import EquivariantProductBasisBlock
    from equitorch.convert.models.mace import convert_product_basis
    from equitorch.convert.base.verification import parameter_gradient_check

    torch.manual_seed(173)
    base, output, channels = Irreps("1x0e+1x1o"), Irreps("1x0e+1x1o+1x2e"), 2
    true_in = Irreps([(mul * channels, ir) for mul, ir in base])
    true_out = Irreps([(mul * channels, ir) for mul, ir in output])
    with default_dtype(dtype):
        source = RefEquivariantProductBasisBlock(
            o3.Irreps(str(true_in)),
            o3.Irreps(str(true_out)),
            degree,
            use_sc=residual,
            num_elements=3,
            use_agnostic_product=agnostic,
            use_reduced_cg=reduced,
        ).to(device)
        target = EquivariantProductBasisBlock(
            (base, channels),
            (output, channels),
            degree,
            use_sc=residual,
            num_elements=3,
            use_agnostic_product=agnostic,
            basis_mode="per_irrep" if reduced else "recursive",
        ).to(device)
    conversion = convert_product_basis(source, target)
    assert conversion.complete
    assert target.contraction_weights.num_elements == (1 if agnostic else 3)
    for flag in (True, False):
        assert sum(
            p.numel() for p in source.parameters() if p.requires_grad == flag
        ) == sum(p.numel() for p in target.parameters() if p.requires_grad == flag)
    into_source, from_source = (
        TransposeIrrepsLayout(true_in, device=device),
        TransposeIrrepsLayout(true_out, device=device),
    )
    source_reshape = reshape_irreps(o3.Irreps(str(true_in)))
    dx, dy = true_in.dim, true_out.dim
    variable = torch.randn(4, dx + 3 + dy, dtype=dtype, device=device) * 0.4
    if attrs_mode == "onehot":
        variable[:, dx : dx + 3] = torch.nn.functional.one_hot(
            torch.tensor([0, 1, 2, 0], device=device), 3
        ).to(dtype)

    def rc(module, value):
        x = source_reshape(into_source(value[:, :dx]))
        attrs = None if attrs_mode == "none" else value[:, dx : dx + 3]
        sc = into_residual(value[:, dx + 3 :]) if residual else None
        return from_source.mul_ir_to_ir_mul(module(x, sc, attrs))

    def into_residual(value):
        return from_source.ir_mul_to_mul_ir(value)

    def tc(module, value):
        return module(
            value[:, :dx],
            value[:, dx + 3 :] if residual else None,
            None if attrs_mode == "none" else value[:, dx : dx + 3],
        )

    value = variable.requires_grad_(True)
    a, b = rc(source, value), tc(target, value)
    _compare(
        a.reshape(4, output.dim, channels),
        b.reshape(4, output.dim, channels),
        "actual product-basis output",
        representation_axes=(-2,),
    )
    covector = torch.randn_like(a)

    def loss(y):
        return 0.1 * (y * covector).sum().sin() + y.square().sum()

    ga = torch.autograd.grad(loss(a), value, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), value, create_graph=True)[0]
    _compare(
        ga[:, :dx].reshape(4, base.dim, channels),
        gb[:, :dx].reshape(4, base.dim, channels),
        "product feature gradient",
        representation_axes=(-2,),
    )
    _compare(
        ga[:, dx : dx + 3],
        gb[:, dx : dx + 3],
        "product condition gradient",
        representation_axes=(),
    )
    if not agnostic:
        assert ga[:, dx : dx + 3].norm() > 1e-5
    else:
        assert torch.count_nonzero(ga[:, dx : dx + 3]) == 0
    for _ in range(3):
        direction = torch.randn_like(value)
        ha = torch.autograd.grad((ga * direction).sum(), value, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), value, retain_graph=True)[0]
        assert ha.norm() > 1e-5
        _compare(ha, hb, "product packed HVP", second=True, representation_axes=(-1,))
    metrics = parameter_gradient_check(
        conversion,
        source,
        target,
        variable=variable,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: loss(rc(m, v)),
        target_objective=lambda m, v: loss(tc(m, v)),
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )
    if agnostic:
        # Check true absence of dependence, not a zero connection manufactured
        # by multiplying attributes by zero in the shared-parameter branch.
        attrs = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
        s = source(source_reshape(into_source(variable[:, :dx])), None, attrs)
        t = target(variable[:, :dx], None, attrs)
        assert (
            torch.autograd.grad(s.square().sum(), attrs, allow_unused=True)[0] is None
        )
        assert (
            torch.autograd.grad(t.square().sum(), attrs, allow_unused=True)[0] is None
        )


@pytest.mark.parity
def test_conditioning_policy_rejects_even_with_equal_table_shapes():
    from e3nn import o3
    from equitorch.tests.utils.mace import RefEquivariantProductBasisBlock
    from equitorch.nn.models.mace.blocks import EquivariantProductBasisBlock
    from equitorch.convert.models.mace import convert_product_basis
    from equitorch.convert import ConversionError

    source = RefEquivariantProductBasisBlock(
        o3.Irreps("2x0e+2x1o"),
        o3.Irreps("2x0e"),
        2,
        num_elements=1,
        use_agnostic_product=True,
    )
    target = EquivariantProductBasisBlock(
        (Irreps("1x0e+1x1o"), 2),
        (Irreps("1x0e"), 2),
        2,
        num_elements=1,
        use_agnostic_product=False,
    )
    before = {k: v.clone() for k, v in target.state_dict().items()}
    with pytest.raises(ConversionError, match="conditioning/residual policy"):
        convert_product_basis(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.parity
@pytest.mark.parametrize("periodic", [False, True])
def test_actual_agnostic_complete_mace_energy_force_and_parameter_hvp(
    periodic, dtype, device
):
    from equitorch.tests.utils import mace as utils
    from equitorch.convert.models.mace import convert_weights, verify_conversion, reference_input
    from equitorch.convert.base.verification import parameter_gradient_check
    from equitorch.core import configure_execution

    torch.manual_seed(812)
    cfg = utils.default_cfg(
        num_elements=3,
        num_features=3,
        num_layers=2,
        l_max=1,
        correlation=3,
        num_bessel=4,
        r_max=2.0,
        radial_MLP=[4],
    )
    cfg.update(atomic_numbers=[1, 6, 8], use_agnostic_product=True)
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device).train()
        target = utils.build_eqt_model(cfg).to(device).train()
    conversion = convert_weights(source, target)
    assert conversion.complete
    assert all(
        p.contraction_weights.num_elements == 1 for p in target.force_out.func.products
    )
    assert all(p.use_agnostic_product for p in source.products)
    frame = dict(
        pos=torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    if periodic:
        frame.update(
            cell=torch.eye(3, dtype=dtype, device=device) * 2.8,
            pbc=torch.ones(3, dtype=torch.bool, device=device),
        )
    data = utils.fixture_data(frame, cfg, dtype)
    with utils.default_dtype(dtype):
        report = verify_conversion(source, target, data, conversion=conversion)
    assert report.fully_verified
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in report.comparisons.items()
    )
    # Default auto was verified above. Force-loss third derivatives separately
    # request the polynomial strategy; parameter/state conversion remains valid.
    configure_execution(target, policy="autograd")

    def rc(module, position):
        value = dict(data, pos=position)
        return module(
            reference_input(value),
            training=True,
            compute_force=True,
            compute_virials=False,
            compute_stress=False,
        )

    def tc(module, position):
        return module(dict(data, pos=position))

    def objective(output, key):
        return output[key].square().sum() + 0.05 * output["forces"].square().sum()

    with utils.default_dtype(dtype):
        metrics = parameter_gradient_check(
            conversion,
            source,
            target,
            variable=data["pos"],
            parameter_hvp_projections=3,
            reference_objective=lambda m, v: objective(rc(m, v), "energy"),
            target_objective=lambda m, v: objective(tc(m, v), "total_energy"),
            objective_description="energy squared plus force-loss; shared element weights",
        )()
    assert any(name.startswith("parameter_hvp/") for name in metrics)
    assert (
        max(
            m.reference_norm
            for name, m in metrics.items()
            if name.startswith("parameter_hvp/")
        )
        > 1e-5
    )
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )


@pytest.mark.parity
def test_empty_condition_provider_and_invalid_contracts():
    core = SymmetricContraction(
        (Irreps("1x0e"), 2),
        Irreps("1x1o"),
        2,
        internal_weights=False,
        basis_mode="joint",
    )
    table = ContractionWeights(core.plan, 1)
    attrs = torch.ones(3, 1, requires_grad=True)
    assert table.mix(attrs).shape == (3, 0)
    assert table(torch.tensor([0, 0])).shape == (2, 0)
    assert table.shared().shape == (0,)
    assert torch.equal(
        torch.autograd.grad(table.mix(attrs).sum(), attrs)[0], torch.zeros_like(attrs)
    )
    full = ContractionWeights(
        SymmetricContraction((Irreps("1x0e"), 2), Irreps("1x0e"), 2).plan, 2
    )
    with pytest.raises(ValueError, match="exactly one row"):
        full.shared()
    with pytest.raises(ValueError, match="floating"):
        full.mix(torch.ones(3, 2, dtype=torch.long))
    with pytest.raises(ValueError, match="num_elements"):
        full.mix(torch.ones(3, 3))
    with pytest.raises(IndexError):
        full(torch.tensor([-1]))


@pytest.mark.parity
@pytest.mark.cuda
def test_frozen_table_condition_hessian_and_execution_caches(dtype, device):
    from equitorch.core import configure_execution
    from equitorch.tests.utils.mace import default_dtype

    torch.manual_seed(529)
    with default_dtype(dtype):
        core = SymmetricContraction(
            (Irreps("1x0e+1x1o"), 2),
            Irreps("1x0e+1x0o+1x1o+1x2e"),
            3,
            internal_weights=False,
        ).to(device)
        table = ContractionWeights(core.plan, 3).to(device)
    table.requires_grad_(False)
    x = torch.randn(6, 4, 2, dtype=dtype, device=device) * 0.4
    attrs = torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True)
    rows = torch.stack(
        [core(x, table(torch.tensor(e, device=device))) for e in range(3)], dim=1
    ).detach()
    y = core(x, table.mix(attrs))
    g = torch.autograd.grad(y.square().sum(), attrs, create_graph=True)[0]
    for _ in range(3):
        direction = torch.randn_like(attrs)
        actual = torch.autograd.grad((g * direction).sum(), attrs, retain_graph=True)[0]
        expected = 2 * torch.einsum("nemc,nfmc,nf->ne", rows, rows, direction)
        assert expected.norm() > 1e-5
        _compare(
            expected,
            actual,
            "frozen-table condition Hessian",
            second=True,
            representation_axes=(),
        )
    # Optimized forward is retained and compared in a genuine no-AD context;
    # both caches rebuild from the same mathematical descriptor on copy/move.
    fused_calls = []
    hook = (
        core.execution.inference_operation.register_forward_hook(
            lambda *_: fused_calls.append(True)
        )
        if device == "cuda"
        else None
    )
    with torch.no_grad():
        fast = core(x, table.mix(attrs))
    if device == "cuda":
        assert fused_calls == [True]
        hook.remove()
    _compare(y.detach(), fast, "no-AD optimized contraction", representation_axes=(-2,))
    copied = copy.deepcopy(core)
    _compare(
        y.detach(),
        copied(x, table.mix(attrs)),
        "copied dual execution caches",
        representation_axes=(-2,),
    )
    assert not any("operation" in key for key in copied.state_dict())
    if device == "cuda":
        assert copied.execution.inference_operation is not None
        assert (
            copied.execution.inference_operation
            is not core.execution.inference_operation
        )
        copied.cpu().to(device=device, dtype=dtype)
        _compare(
            y.detach(),
            copied(x, table.mix(attrs)),
            "moved dual execution caches",
            representation_axes=(-2,),
        )
    configure_execution(copied, policy="autograd")
    assert copied.execution.inference_operation is None
    # Forward AD remains valid inside no_grad, which only disables reverse AD.
    with torch.no_grad():
        tangent = torch.randn_like(attrs)
        value, differential = torch.func.jvp(
            lambda a: core(x, table.mix(a)), (attrs,), (tangent,)
        )
    expected_differential = torch.einsum("nemc,ne->nmc", rows, tangent)
    _compare(value, fast, "no_grad forward-AD value", representation_axes=(-2,))
    _compare(
        differential,
        expected_differential,
        "no_grad forward-AD tangent",
        representation_axes=(-2,),
    )


@pytest.mark.parity
@pytest.mark.compile
def test_conditioned_polynomial_fullgraph_and_export(dtype, device):
    from equitorch.tests.utils.mace import default_dtype

    torch.manual_seed(137)
    with default_dtype(dtype):
        core = SymmetricContraction(
            (Irreps("1x0e+1x1o"), 2),
            Irreps("1x0e+1x1o+1x2e"),
            2,
            internal_weights=False,
        ).to(device)
        table = ContractionWeights(core.plan, 3).to(device)
    x = torch.randn(3, 4, 2, dtype=dtype, device=device) * 0.4
    attrs = torch.randn(3, 3, dtype=dtype, device=device)
    direction = torch.randn_like(attrs)

    def bundle(coefficients, tangent):
        def objective(a):
            return core(x, table.mix(a)).square().sum()

        gradient = torch.func.grad(objective)
        return (
            core(x, table.mix(coefficients)),
            gradient(coefficients),
            torch.func.jvp(gradient, (coefficients,), (tangent,))[1],
        )

    expected = bundle(attrs, direction)
    actual = torch.compile(bundle, fullgraph=True)(attrs, direction)
    for name, a, b in zip(
        ("output", "condition gradient", "condition HVP"), expected, actual
    ):
        assert a.norm() > 1e-5
        _compare(
            a,
            b,
            "compiled conditioned " + name,
            second="HVP" in name,
            representation_axes=(-2,) if a.ndim == 3 else (),
        )
    exported = torch.export.export(
        table, (torch.tensor([0, 1, 2], device=device),)
    ).module()
    assert torch.equal(
        exported(torch.tensor([0, 1, 2], device=device)),
        table(torch.tensor([0, 1, 2], device=device)),
    )
