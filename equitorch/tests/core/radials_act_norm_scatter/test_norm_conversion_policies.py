"""Actual normalization conversion rejects wrong arithmetic and incomplete state.

Scalar inputs, parameters, epsilon and focus labels are SO(3)/SO(2) invariants;
their gradients/HVPs are invariant too. Spherical coefficients use global
SO(3), with local truncated layouts declared separately. Scalar comparisons
have no representation axis; spherical comparisons use the coefficient L2.
Parameter gradients, 3HVP and mixed derivatives use exact source coordinates.
"""

import copy
from dataclasses import replace

import pytest
import torch

from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.feature_normalization import ScalarNorm, SphericalNorm, NormalizationPolicy
from equitorch.tests.utils.metrics import _source, _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.norm_unification_helpers import _source as _ev_source
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _scalar_pair(kind, dtype, device, frozen=False):
    module = _source("norm")
    focus = None if kind == "plain" else 3 if kind == "focus" else 1
    args = dict(channels=3, dtype=dtype, trainable=not frozen, eps=0.037187)
    source = (
        module.RMSNorm(**args)
        if focus is None
        else module.ScalarRMSNorm(n_focus=focus, **args)
    ).to(device)
    shape = (focus,) if kind in ("focus", "single_explicit") else ()
    target = ScalarNorm(
        3,
        epsilon=source.eps,
        compute_dtype="parameter",
        restore_input_dtype=True,
        epsilon_as_tensor=True,
        affine_batch_shape=shape,
        dtype=dtype,
    ).to(device)
    target.requires_grad_(not frozen)
    with torch.no_grad():
        source.eps_tensor.fill_(0.091)
        source.adam_scale.uniform_(0.2, 1.1)
    return source, target


def _convert(source, target):
    session = ConversionSession(source, target)
    session.common()
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["plain", "single_shared", "single_explicit", "focus"])
@pytest.mark.parametrize("frozen", [False, True])
def test_actual_scalar_session_preserves_constants_and_derivatives(
    kind, frozen, dtype, device
):
    torch.manual_seed(762)
    source, target = _scalar_pair(kind, dtype, device, frozen)
    report = _convert(source, target)
    assert report.complete
    assert target.weight.requires_grad == source.adam_scale.requires_grad
    constants = report.constant_transforms
    assert len(constants) == 1
    assert not constants[0].source_persistent and constants[0].target_persistent
    assert torch.equal(source.eps_tensor, target.state_dict()["epsilon_value"])
    restored = copy.deepcopy(target)
    restored.epsilon_value.fill_(source.eps)
    restored.load_state_dict(target.state_dict(), strict=True)
    focus = 3 if kind == "focus" else 1
    x = (torch.randn(4, focus, 3, dtype=dtype, device=device) * 0.1).requires_grad_()
    probe = torch.randn_like(x)

    def loss(value):
        return (value * probe).sum().sin() + 0.03 * value.square().sum()

    a, b = source(x), restored(x)
    _compare(a, b, "actual scalar session state", representation_axes=())
    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, "actual scalar session gradient", representation_axes=())
    for _ in range(3):
        tangent = torch.randn_like(x)
        ha = torch.autograd.grad((ga * tangent).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * tangent).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1e-5
        _compare(
            ha, hb, "actual scalar session HVP", second=True, representation_axes=()
        )
    metrics = parameter_gradient_check(
        report,
        source,
        restored,
        variable=x,
        reference_objective=lambda m, v: loss(m(v)),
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
    if kind in ("plain", "single_shared"):
        _compare(
            source(x[:, 0]),
            restored(x[:, 0]),
            "declared shared scalar axes",
            representation_axes=(),
        )
    for model in (source, restored):
        model.float().to(dtype=dtype, device=device)
    _compare(
        source(x), restored(x), "scalar session dtype roundtrip", representation_axes=()
    )


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["plain", "single_shared", "focus"])
@pytest.mark.parametrize(
    "problem", ["dtype", "cast", "restore", "tensor", "epsilon", "sharing"]
)
def test_scalar_session_policy_rejection_is_transactional(kind, problem):
    source, target = _scalar_pair(kind, torch.float64, "cpu")
    if problem == "dtype":
        target.compute_dtype = torch.float16
    elif problem == "cast":
        target.cast_before_affine = True
    elif problem == "restore":
        target.restore_input_dtype = False
    elif problem == "tensor":
        target.epsilon_value = None
    elif problem == "epsilon":
        target.epsilon = 0.02
    else:
        target.affine_batch_shape = (2,)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="policy"):
        _convert(source, target)
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


@pytest.mark.parity
@pytest.mark.parametrize("value", [-0.1, float("nan"), float("inf"), [0.1]])
def test_scalar_session_actual_epsilon_rejected_before_commit(value):
    source, target = _scalar_pair("plain", torch.float64, "cpu")
    source.eps_tensor = torch.as_tensor(value, dtype=torch.float64)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError):
        _convert(source, target)
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


@pytest.mark.parity
@pytest.mark.parametrize(
    "problem", [None, "dtype", "cast", "restore", "tensor", "epsilon"]
)
def test_actual_ev3_scalar_execution_policy(problem, dtype, device):
    torch.manual_seed(872)
    source = (
        _ev_source("equiformer_v3")
        .RMSNorm(3, eps=0.037187)
        .to(dtype=dtype, device=device)
    )
    target = ScalarNorm(
        3,
        epsilon=source.eps,
        compute_dtype=torch.float32,
        cast_before_affine=True,
        dtype=dtype,
    ).to(device)
    if problem:
        if problem == "dtype":
            target.compute_dtype = torch.float64
        elif problem == "cast":
            target.cast_before_affine = False
        elif problem == "restore":
            target.restore_input_dtype = True
        elif problem == "tensor":
            target.epsilon_value = torch.tensor(source.eps, dtype=dtype, device=device)
        else:
            target.epsilon = 0.02
        before = copy.deepcopy(target.state_dict())
        with pytest.raises(ConversionError, match="policy"):
            _convert(source, target)
        assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())
        return
    with torch.no_grad():
        source.weight.uniform_(0.2, 1.1)
    report = _convert(source, target)
    x = (torch.randn(4, 3, dtype=dtype, device=device) * 0.1).requires_grad_()
    a, b = source(x), target(x)
    _compare(a, b, "actual EV3 scalar policy", representation_axes=())
    ga = torch.autograd.grad(a.square().sum().sin(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum().sin(), x, create_graph=True)[0]
    _compare(ga, gb, "actual EV3 scalar gradient", representation_axes=())
    for _ in range(3):
        tangent = torch.randn_like(x)
        ha = torch.autograd.grad((ga * tangent).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * tangent).sum(), x, retain_graph=True)[0]
        _compare(ha, hb, "actual EV3 scalar HVP", second=True, representation_axes=())
    parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: m(v).square().sum().sin(),
        target_objective=lambda m, v: m(v).square().sum().sin(),
        parameter_hvp_projections=3,
    )()


@pytest.mark.parity
@pytest.mark.parametrize("framework", ["equiformer_v2", "equiformer_v3", "fairchem"])
@pytest.mark.parametrize(
    "problem",
    [
        "dtype",
        "inverse",
        "affine_order",
        "channels_first",
        "autocast",
        "restore",
        "epsilon_tensor",
        "layout",
        "truncation",
        "sharing",
        "persistence",
    ],
)
def test_actual_spherical_source_policy_and_layout_rejected(framework, problem):
    source_module = _ev_source(framework)
    name = (
        "EquivariantMergeLayerNorm"
        if framework == "equiformer_v3"
        else "EquivariantRMSNormArraySphericalHarmonicsV2"
    )
    source = getattr(source_module, name)(2, 3).double()
    policy = NormalizationPolicy(
        channels_first=framework == "equiformer_v3",
        disable_cpu_autocast=framework == "fairchem",
    )
    changes = {
        "dtype": dict(compute_dtype=torch.float16),
        "inverse": dict(inverse="rsqrt"),
        "affine_order": dict(affine_order="sequential"),
        "channels_first": dict(channels_first=not policy.channels_first),
        "autocast": dict(disable_cpu_autocast=not policy.disable_cpu_autocast),
        "restore": dict(restore_input_dtype=True),
        "epsilon_tensor": dict(epsilon_tensor=True),
    }
    target = SphericalNorm(
        2,
        3,
        policy=replace(policy, **changes.get(problem, {})),
        mmax=1 if problem == "truncation" else 2,
        order="m_block" if problem == "layout" else "l_major",
        affine_batch_shape=(2,) if problem == "sharing" else (),
        statistics_persistent=problem != "persistence",
        dtype=torch.float64,
    )
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="policy/layout|persistence"):
        _convert(source, target)
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["plain", "single_shared", "single_explicit", "focus"])
def test_converted_scalar_session_cuda_fullgraph(kind, dtype):
    torch.manual_seed(388)
    source, target = _scalar_pair(kind, dtype, "cuda")
    _convert(source, target)
    focus = 3 if kind == "focus" else 1
    x = torch.randn(4, focus, 3, dtype=dtype, device="cuda") * 0.1
    tangent, probe = torch.randn_like(x), torch.randn_like(x)

    def bundle(value, direction):
        def objective(v):
            return (target(v) * probe).sum().sin()

        grad = torch.func.grad(objective)
        return (
            target(value),
            grad(value),
            torch.func.jvp(grad, (value,), (direction,))[1],
        )

    torch._dynamo.reset()
    compiled = torch.compile(bundle, fullgraph=True, dynamic=False)
    compiled(x, tangent)
    expected = bundle(x, tangent)
    _compare(
        source(x), expected[0], "compiled scalar actual source", representation_axes=()
    )
    for i, (a, b) in enumerate(zip(expected, compiled(x, tangent))):
        assert a.norm() > 1e-5
        _compare(
            a,
            b,
            "scalar session compiled output/gradient/HVP",
            second=i == 2,
            representation_axes=(),
        )
