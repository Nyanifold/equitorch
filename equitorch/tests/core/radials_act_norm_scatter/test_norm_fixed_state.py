"""Actual focus normalization constants survive conversion and checkpoints.

Global coefficients carry SO(3), reduced coefficients local SO(2); channels
and focus are independent axes. Epsilon, statistic weights and parameter
coordinates are invariant. Input gradients/HVPs retain coefficient actions;
parameter gradients/3HVP/mixed compare in actual source coordinates by L2.
"""

import copy
from dataclasses import replace
import pytest
import torch

from equitorch.irreps import SphericalLayout
from equitorch.nn.feature_normalization import SphericalNorm
from equitorch.convert import ConversionError
from equitorch.convert.models.dpa4 import from_reference, convert_weights
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _source, _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _pair(reduced, frozen, rounded, dtype, device):
    module = _source("norm")
    L, C, F = 2, 3, 2
    if reduced:
        plan = SphericalLayout(L, 1, order="m_negative")
        source = module.ReducedEquivariantRMSNorm(
            lmax=L,
            mmax=1,
            channels=C,
            n_focus=F,
            eps=0.037187,
            dtype=dtype,
            degree_index_m=torch.tensor(
                [row[0] for row in plan.components], dtype=torch.long
            ),
            trainable=not frozen,
        ).to(device)
    else:
        source = module.EquivariantRMSNorm(
            L, C, n_focus=F, eps=0.037187, dtype=dtype, trainable=not frozen
        ).to(device)
    with torch.no_grad():
        source.eps_tensor.copy_(
            torch.tensor(
                0.091, dtype=torch.float32 if rounded else dtype, device=device
            )
        )
        source.balance_weight.mul_(1.37)
        for param in source.parameters():
            param.uniform_(0.2, 1.1)
    target, report = from_reference(source)
    assert report.complete and "epsilon_value" in target.state_dict()
    assert torch.equal(source.eps_tensor, target.epsilon_value)
    return source, target, report


@pytest.mark.contract
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("frozen", [False, True])
@pytest.mark.parametrize("rounded", [False, True])
def test_actual_focus_constants_reload_and_ad(reduced, frozen, rounded, dtype, device):
    torch.manual_seed(264)
    source, target, report = _pair(reduced, frozen, rounded, dtype, device)
    x = (
        torch.randn(4, 2, target.layout.dim, 3, dtype=dtype, device=device) * 0.1
    ).requires_grad_(True)

    def rc(module, value):
        return (
            module(value) if reduced else module(value.movedim(-3, -2)).movedim(-3, -2)
        )

    a, b = rc(source, x), target(x)
    _compare(a, b, "actual focus epsilon output", representation_axes=(-2,))
    restored = SphericalNorm(
        target.lmax,
        target.num_channels,
        mmax=target.layout.mmax,
        order=target.layout.order,
        epsilon=source.eps,
        affine_batch_shape=(2,),
        policy=target.policy,
        dtype=dtype,
    ).to(device)
    restored.requires_grad_(not frozen)
    restored.load_state_dict(target.state_dict(), strict=True)
    for model in (restored, copy.deepcopy(target)):
        _compare(b, model(x), "fresh norm state/deepcopy", representation_axes=(-2,))
        assert model.compute_dtype == dtype
    probe = torch.randn_like(a)

    def loss(value):
        return ((value * probe).sum() / 20).sin() + 0.03 * value.square().sum()

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(restored(x)), x, create_graph=True)[0]
    _compare(ga, gb, "restored normalization gradient", representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1e-5
        _compare(
            ha, hb, "restored normalization HVP", second=True, representation_axes=(-2,)
        )
    metrics = parameter_gradient_check(
        report,
        source,
        restored,
        variable=x,
        reference_objective=lambda m, v: loss(rc(m, v)),
        target_objective=lambda m, v: loss(m(v)),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in metrics.items()
    )
    records = [
        row for row in report.constant_transforms if row.target == "epsilon_value"
    ]
    assert (
        len(records) == 1
        and not records[0].source_persistent
        and records[0].target_persistent
    )
    for model in (source, restored):
        model.float().to(dtype=dtype, device=device)
    _compare(
        rc(source, x),
        restored(x),
        "actual norm dtype roundtrip",
        representation_axes=(-2,),
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem", ["inverse", "dtype", "restore", "tensor", "epsilon"]
)
def test_focus_execution_policy_mismatch_rejected_transactionally(problem):
    source, target, _ = _pair(False, False, False, torch.float64, "cpu")
    if problem == "epsilon":
        target.epsilon = 0.02
    else:
        changes = {
            "inverse": dict(inverse="power"),
            "dtype": dict(compute_dtype=torch.float32),
            "restore": dict(restore_input_dtype=False),
            "tensor": dict(epsilon_tensor=False),
        }
        target.policy = replace(target.policy, **changes[problem])
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="policy"):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.contract
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf")])
def test_invalid_actual_epsilon_rejected_before_state_commit(value):
    source, target, _ = _pair(False, False, False, torch.float64, "cpu")
    source.eps_tensor.fill_(value)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError):
        convert_weights(source, target)
    assert all(
        torch.equal(data, target.state_dict()[name]) for name, data in before.items()
    )


@pytest.mark.contract
def test_generic_session_owns_complete_focus_norm_state():
    source, target, _ = _pair(False, False, False, torch.float64, "cpu")
    session = ConversionSession(source, target)
    session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert report.complete
    assert any(
        record.target == "epsilon_value" for record in report.constant_transforms
    )


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("reduced", [False, True])
def test_restored_focus_norm_fullgraph_derivatives(reduced, dtype):
    torch._dynamo.reset()
    _, model, _ = _pair(reduced, False, True, dtype, "cuda")
    restored = SphericalNorm(
        model.lmax,
        model.num_channels,
        mmax=model.layout.mmax,
        order=model.layout.order,
        epsilon=model.epsilon,
        affine_batch_shape=(2,),
        policy=model.policy,
        dtype=dtype,
    ).cuda()
    restored.load_state_dict(model.state_dict())
    x = torch.randn(4, 2, model.layout.dim, 3, dtype=dtype, device="cuda") * 0.1
    direction = torch.randn_like(x)
    probe = torch.randn_like(x)

    def bundle(value, tangent):
        def objective(v):
            return (restored(v) * probe).sum().sin() + 0.03 * restored(v).square().sum()

        gradient = torch.func.grad(objective)
        return (
            restored(value),
            gradient(value),
            torch.func.jvp(gradient, (value,), (tangent,))[1],
        )

    expected = bundle(x, direction)
    compiled = torch.compile(bundle, fullgraph=True, dynamic=False)
    compiled(x, direction)
    actual = compiled(x, direction)
    for i, (left, right) in enumerate(zip(expected, actual)):
        assert left.norm() > 1e-5
        _compare(
            left,
            right,
            "restored focus norm compiled output/gradient/HVP",
            second=i == 2,
            representation_axes=(-2,),
        )
