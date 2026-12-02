"""Normalization statistics, original-source comparisons and focus contracts.

Full coefficients/gradients/HVPs carry SO(3); retained |m| coefficients carry
SO(2). Scalar biases are allowed only on the group's trivial representations.
Focus, copies and channels have declared sharing; fixed covectors in source
comparisons are in the same basis (dual action for symmetry experiments).
Parameter derivatives are compared after exact source-coordinate pullback.
"""

import pytest
import torch
from equitorch import Irreps, ChanneledIrreps, EquivariantNorm
from equitorch.nn.feature_normalization import SphericalNorm, ScalarNorm, NormalizationPolicy
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.norm_unification_helpers import (
    _source as _source,
    _sezm as _sezm,
)

dtype = symmetry.dtype
device = symmetry.device


def _compare(a, b, *, name="features", second=False):
    double = a.dtype == torch.float64
    return compare_tensor(
        a,
        b,
        representation_axes=(-2,),
        atol=(1e-8 if second else 1e-10) if double else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8) if double else (1e-3 if second else 1e-4),
        name=name,
    )


# Reference profile table covers each distinct statistic/center/persistence order.
PROFILES = [
    ("equiformer_v2", "degree", "component", True, True, True),
    ("equiformer_v2", "degree", "norm", True, True, False),
    ("equiformer_v2", "higher", "component", True, True, True),
    ("equiformer_v2", "higher", "component", False, True, False),
    ("equiformer_v2", "higher", "norm", True, True, True),
    ("equiformer_v2", "all", "component", True, True, True),
    ("equiformer_v2", "all", "component", False, False, False),
    ("equiformer_v2", "all", "norm", False, False, True),
    ("equiformer_v3", "degree", "component", True, True, True),
    ("equiformer_v3", "higher", "component", True, True, True),
    ("equiformer_v3", "all", "component", True, True, True),
    ("equiformer_v3", "all", "component", False, False, False),
    ("equiformer_v3", "all", "norm", True, True, True),
    ("fairchem", "degree", "norm", True, True, True),
    ("fairchem", "higher", "component", True, True, True),
    ("fairchem", "all", "component", True, True, True),
    ("fairchem", "all_old", "component", False, False, True),
]


@pytest.mark.parity
@pytest.mark.parametrize(
    "framework,scope,normalization,balanced,center,affine", PROFILES
)
def test_original_norm_forward_derivatives_and_parameter_maps(
    framework, scope, normalization, balanced, center, affine, dtype, device
):
    source = _source(framework)
    from equitorch.tests.utils.allegro import default_dtype

    L, C = 3, 3
    names = (
        (
            "EquivariantLayerNorm",
            "EquivariantSeparableLayerNorm",
            "EquivariantMergeLayerNorm",
        )
        if framework == "equiformer_v3"
        else (
            "EquivariantLayerNormArray",
            "EquivariantLayerNormArraySphericalHarmonics",
            "EquivariantRMSNormArraySphericalHarmonicsV2",
        )
    )
    index = {"degree": 0, "higher": 1, "all": 2, "all_old": 2}[scope]
    cls = getattr(
        source,
        "EquivariantRMSNormArraySphericalHarmonics"
        if scope == "all_old"
        else names[index],
    )
    kwargs = {"eps": 1e-5, "affine": affine, "normalization": normalization}
    if scope in ("higher", "all"):
        kwargs["std_balance_degrees"] = balanced
    if scope == "all":
        kwargs["centering"] = center
    with default_dtype(dtype):
        ref = cls(L, C, **kwargs).to(device)
        target = SphericalNorm(
            L,
            C,
            scope="all" if scope == "all_old" else scope,
            normalization=normalization,
            balance_degrees=balanced,
            center_scalar=center,
            affine=affine,
            policy=NormalizationPolicy(
                channels_first=framework == "equiformer_v3" and scope != "degree",
                disable_cpu_autocast=framework == "fairchem",
            ),
            statistics_persistent=True,
        ).to(device)
    with torch.no_grad():
        for parameter in ref.parameters():
            parameter.uniform_(0.2, 1.1)
    session = ConversionSession(ref, target)
    session.common()
    conversion = session.finish(
        source_constant=lambda name: "Fixed reference coefficient plan",
        target_constant=lambda name: "Declared coefficient plan",
    )
    assert conversion.complete
    x = torch.randn(4, (L + 1) ** 2, C, dtype=dtype, device=device)
    x = x * torch.tensor([0.03, 0.7, 4.0], dtype=dtype, device=device)
    values, gradients, hvps = [], [], []
    tangent = torch.randn_like(x)
    for model in (ref, target):
        z = x.detach().requires_grad_()
        y = model(z)
        first = torch.autograd.grad(y.square().sum(), z, create_graph=True)[0]
        second = torch.autograd.grad((first * tangent).sum(), z)[0]
        values.append(y)
        gradients.append(first)
        hvps.append(second)
    _compare(*values, name="reference norm")
    _compare(*gradients, name="reference norm input gradient")
    _compare(*hvps, name="reference norm HVP", second=True)
    check = parameter_gradient_check(
        conversion,
        ref,
        target,
        reference_objective=lambda model, z: model(z).square().sum(),
        target_objective=lambda model, z: model(z).square().sum(),
        variable=x,
    )
    assert check()
    original = target(x)
    target.load_state_dict(target.state_dict(), strict=True)
    _compare(target(x), original, name="state reload")


@pytest.mark.parity
def test_channel_pooling_and_unequal_blocks_have_distinct_statistics(dtype, device):
    ir = ChanneledIrreps(Irreps("1x0e+2x1o"), 3)
    x = torch.randn(4, 7, 3, dtype=dtype, device=device) * torch.tensor(
        [0.1, 1.0, 9.0], dtype=dtype, device=device
    )
    x[:, 0] *= 4
    global_norm = EquivariantNorm(ir, aggregation="global", affine=False).to(device)
    block_norm = EquivariantNorm(ir, aggregation="avg_blocks", affine=False).to(device)
    expected = x / torch.sqrt(x.square().mean(dim=(-2, -1), keepdim=True) + 1e-5)
    _compare(global_norm(x), expected, name="dimension-weighted global RMS")
    assert torch.linalg.vector_norm(global_norm(x) - block_norm(x)) > 1e-2
    independent = EquivariantNorm(ir, pool_channels=False, affine=False).to(device)
    pooled = EquivariantNorm(ir, pool_channels=True, affine=False).to(device)
    _compare(
        pooled(x)[:, :1],
        x[:, :1]
        / torch.sqrt(x[:, :1].square().mean(dim=(-2, -1), keepdim=True) + 1e-5),
    )
    assert torch.linalg.vector_norm(independent(x) - pooled(x)) > 1e-2


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["layer", "batch"])
def test_focus_axes_external_copy_affine_and_gradients(kind, dtype, device):
    ir = ChanneledIrreps(Irreps("2x0e+2x0o+3x1o"), 3)
    module = EquivariantNorm(
        ir, kind=kind, center=True, affine=False, affine_sharing="copy"
    ).to(device)
    x = torch.randn(
        5, 2, ir.irreps.dim, 3, dtype=dtype, device=device, requires_grad=True
    )
    weight = torch.randn(
        2, *module.weight_shape, dtype=dtype, device=device, requires_grad=True
    )
    bias = torch.randn(
        2, *module.bias_shape, dtype=dtype, device=device, requires_grad=True
    )
    y = module(x, scale=weight, bias=bias)
    assert y.shape == x.shape
    dx = torch.autograd.grad(y[:, 0].square().sum(), x, create_graph=True)[0]
    torch.testing.assert_close(dx[:, 1], torch.zeros_like(dx[:, 1]))
    moved = x.detach().clone()
    moved[:, 1] += 3
    _compare(
        module(moved, scale=weight, bias=bias)[:, 0],
        y[:, 0],
        name="focus statistics isolation",
    )
    assert module.bias is None and module.weight is None
    assert module.bias_shape == (2, 3)  # only two even-scalar base copies
    with pytest.raises(ValueError, match="leading axes"):
        module(x, scale=weight.unsqueeze(0).unsqueeze(0))


@pytest.mark.parity
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("trainable", [True, False])
def test_sezm_focus_full_reduced_norm_original(reduced, trainable, dtype, device):
    source = _sezm()
    L, M, C, F = 3, 1 if reduced else 3, 3, 2
    policy = NormalizationPolicy(
        fused_channels=True,
        inverse="rsqrt",
        affine_order="sequential",
        compute_dtype="parameter",
        restore_input_dtype=True,
        epsilon_tensor=True,
    )
    target = SphericalNorm(
        L,
        C,
        mmax=M,
        order="m_block" if reduced else "l_major",
        affine_batch_shape=(F,),
        policy=policy,
        dtype=dtype,
    ).to(device)
    target.requires_grad_(trainable)
    if reduced:
        degrees = torch.tensor(
            [entry[0] for entry in target.layout.components],
            dtype=torch.long,
            device=device,
        )
        ref = source.ReducedEquivariantRMSNorm(
            lmax=L,
            mmax=M,
            channels=C,
            n_focus=F,
            degree_index_m=degrees,
            dtype=dtype,
            trainable=trainable,
        ).to(device)
    else:
        ref = source.EquivariantRMSNorm(
            L, C, n_focus=F, dtype=dtype, trainable=trainable
        ).to(device)
    with torch.no_grad():
        for parameter in ref.parameters():
            parameter.uniform_(0.2, 1.2)
    session = ConversionSession(ref, target)
    session.common()
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(4, F, target.layout.dim, C, dtype=dtype, device=device)

    def source_call(module, value):
        return (
            module(value if reduced else value.movedim(-3, -2)).movedim(-3, -2)
            if not reduced
            else module(value)
        )

    _compare(source_call(ref, x), target(x), name="SeZM focus norm")
    derivatives = []
    tangent = torch.randn_like(x)
    for call in (lambda value: source_call(ref, value), target):
        value = x.detach().requires_grad_()
        gradient = torch.autograd.grad(
            call(value).square().sum(), value, create_graph=True
        )[0]
        hvp = torch.autograd.grad((gradient * tangent).sum(), value)[0]
        derivatives.append((gradient, hvp))
    _compare(derivatives[0][0], derivatives[1][0], name="SeZM input gradient")
    _compare(derivatives[0][1], derivatives[1][1], name="SeZM HVP", second=True)

    check = parameter_gradient_check(
        conversion,
        ref,
        target,
        reference_objective=lambda module, z: source_call(module, z).square().sum(),
        target_objective=lambda module, z: module(z).square().sum(),
        variable=x,
    )
    assert check()
    changed = x.clone()
    changed[:, 1] += 1
    _compare(target(changed)[:, 0], target(x)[:, 0], name="SeZM independent focus")


@pytest.mark.parity
@pytest.mark.parametrize("compute_dtype", [torch.float32, torch.float64])
def test_sezm_half_input_computes_at_declared_precision(compute_dtype, device):
    source = _sezm()
    L, C, F = 2, 3, 2
    ref = source.EquivariantRMSNorm(
        L, C, n_focus=F, dtype=compute_dtype, trainable=True
    ).to(device)
    policy = NormalizationPolicy(
        fused_channels=True,
        inverse="rsqrt",
        affine_order="sequential",
        compute_dtype="parameter",
        restore_input_dtype=True,
        epsilon_tensor=True,
    )
    target = SphericalNorm(
        L, C, policy=policy, affine_batch_shape=(F,), dtype=compute_dtype
    ).to(device)
    session = ConversionSession(ref, target)
    session.common()
    session.finish(source_constant=lambda _: None, target_constant=lambda _: None)
    x = torch.randn(4, F, 9, C, dtype=torch.float16, device=device)
    expected = ref(x.movedim(-3, -2)).movedim(-3, -2)
    actual = target(x)
    assert actual.dtype == x.dtype
    torch.testing.assert_close(actual, expected, atol=2e-3, rtol=2e-3)


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["layer_rms", "batch_rms"])
def test_rms_presets_reject_center_and_unused_bias(kind):
    with pytest.raises(ValueError, match="RMS"):
        EquivariantNorm(ChanneledIrreps(Irreps("2x1o"), 3), kind=kind, center=True)
    norm = EquivariantNorm(
        ChanneledIrreps(Irreps("2x1o"), 3), kind="layer", center=True
    )
    assert norm.bias is None and norm.bias_shape == (0, 3)
    with pytest.raises(ValueError, match="bias"):
        norm(torch.randn(4, 6, 3), bias=torch.zeros(1, 3))


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("framework", ["equiformer_v2", "equiformer_v3", "fairchem"])
@pytest.mark.parametrize("autocast_device", ["cpu", "cuda"])
def test_reference_autocast_policies(framework, autocast_device):
    if autocast_device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = _source(framework)
    C = 3
    cls = getattr(
        source,
        "EquivariantMergeLayerNorm"
        if framework == "equiformer_v3"
        else "EquivariantRMSNormArraySphericalHarmonicsV2",
    )
    ref = cls(2, C).float().to(autocast_device)
    target = (
        SphericalNorm(
            2,
            C,
            policy=NormalizationPolicy(
                channels_first=framework == "equiformer_v3",
                disable_cpu_autocast=framework == "fairchem",
            ),
            statistics_persistent=True,
        )
        .float()
        .to(autocast_device)
    )
    session = ConversionSession(ref, target)
    session.common()
    session.finish(
        source_constant=lambda _: "Source fixed plans",
        target_constant=lambda _: "Target fixed plans",
    )
    x = torch.randn(4, 9, C, device=autocast_device)
    with torch.autocast(
        autocast_device,
        dtype=torch.bfloat16 if autocast_device == "cpu" else torch.float16,
    ):
        expected, actual = ref(x), target(x)
    assert expected.dtype == actual.dtype
    _compare(expected, actual, name="autocast policy")


@pytest.mark.parity
@pytest.mark.parametrize("focused", [False, 1, 3])
def test_sezm_scalar_norm_sharing_and_precision(focused, dtype, device):
    source = _sezm()
    C, F = 4, (int(focused) if focused else 3)
    if focused:
        ref = source.ScalarRMSNorm(
            channels=C, n_focus=F, dtype=dtype, trainable=True
        ).to(device)
    else:
        ref = source.RMSNorm(channels=C, dtype=dtype, trainable=True).to(device)
    target = ScalarNorm(
        C,
        epsilon=1e-7,
        compute_dtype="parameter",
        restore_input_dtype=True,
        affine_batch_shape=(F,) if focused and F > 1 else (),
        dtype=dtype,
        epsilon_as_tensor=True,
    ).to(device)
    session = ConversionSession(ref, target)
    session.common()
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(5, F, C, dtype=dtype, device=device)
    _compare(ref(x), target(x), name="scalar focus norm")
    if focused and F == 1:
        _compare(ref(x[:, 0]), target(x[:, 0]), name="single-focus scalar layout")

    check = parameter_gradient_check(
        conversion,
        ref,
        target,
        reference_objective=lambda model, z: model(z).square().sum(),
        target_objective=lambda model, z: model(z).square().sum(),
        variable=x,
    )
    assert check()


@pytest.mark.parity
def test_zero_degree_separable_norm_parameter_tangent_space():
    source = _source("equiformer_v3")
    ref = source.EquivariantSeparableLayerNorm(0, 3)
    target = SphericalNorm(
        0, 3, scope="higher", policy=NormalizationPolicy(channels_first=True)
    )
    session = ConversionSession(ref, target)
    session.common()
    conversion = session.finish(
        source_constant=lambda _: "Empty fixed coefficient pool",
        target_constant=lambda _: "Empty fixed coefficient pool",
    )
    x = torch.randn(4, 1, 3)
    _compare(ref(x), target(x))
    checker = parameter_gradient_check(
        conversion,
        ref,
        target,
        reference_objective=lambda model, z: model(z).square().sum(),
        target_objective=lambda model, z: model(z).square().sum(),
        variable=x,
    )
    comparisons = checker()
    assert comparisons["parameter_gradient/affine_weight"].shape == (0, 3)


@pytest.mark.parity
def test_norm_converter_rejects_same_shape_different_statistics_before_mutation():
    from equitorch.convert import ConversionError

    source = _source("equiformer_v3").EquivariantLayerNorm(2, 3)
    target = SphericalNorm(2, 3, scope="all")
    before = {name: value.clone() for name, value in target.state_dict().items()}
    session = ConversionSession(source, target)
    with pytest.raises(ConversionError, match="statistic"):
        session.common()
    assert session.report.unsupported
    for name, value in target.state_dict().items():
        torch.testing.assert_close(value, before[name])


@pytest.mark.parity
@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_channels": 0},
        {"epsilon": -1},
        {"compute_dtype": torch.int64},
        {"affine_batch_shape": (0,)},
    ],
)
def test_scalar_norm_rejects_undefined_configuration(kwargs):
    options = {"num_channels": 3}
    options.update(kwargs)
    with pytest.raises(ValueError):
        ScalarNorm(**options)


@pytest.mark.parity
@pytest.mark.parametrize("scope", ["degree", "higher", "all"])
@pytest.mark.parametrize("order,M", [("l_major", 2), ("l_major", 1), ("m_block", 1)])
def test_spherical_norm_group_derivatives(scope, order, M, dtype, device):
    layer = SphericalNorm(2, 3, mmax=M, order=order, scope=scope, dtype=dtype).to(
        device
    )
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.uniform_(0.2, 1.1)
    x = torch.randn(4, layer.layout.dim, 3, dtype=dtype, device=device)

    def action(value):
        if order == "l_major" and M == 2:
            return symmetry.rotate_features(value, layer.layout.so3_irreps)
        labels = layer.layout.components
        slots = {label: index for index, label in enumerate(labels)}
        phi = value.new_tensor(0.731)
        parts = []
        for degree, copy, m in labels:
            if m == 0:
                parts.append(value[:, slots[(degree, copy, 0)]])
            elif m > 0:
                parts.append(
                    torch.cos(m * phi) * value[:, slots[(degree, copy, m)]]
                    - torch.sin(m * phi) * value[:, slots[(degree, copy, -m)]]
                )
            else:
                parts.append(
                    torch.sin(-m * phi) * value[:, slots[(degree, copy, -m)]]
                    + torch.cos(m * phi) * value[:, slots[(degree, copy, m)]]
                )
        return torch.stack(parts, dim=1)

    tangent = torch.randn_like(x)
    outputs, gradients, curvatures, parameter_gradients = [], [], [], []
    parameters = tuple(layer.parameters())
    for value, direction in ((x, tangent), (action(x), action(tangent))):
        variable = value.detach().requires_grad_()
        output = layer(variable)
        gradient, *pg = torch.autograd.grad(
            output.square().sum(), (variable, *parameters), create_graph=True
        )
        curvature = torch.autograd.grad((gradient * direction).sum(), variable)[0]
        outputs.append(output)
        gradients.append(gradient)
        curvatures.append(curvature)
        parameter_gradients.append(pg)
    for a, b in (
        (outputs[0], outputs[1]),
        (gradients[0], gradients[1]),
        (curvatures[0], curvatures[1]),
    ):
        _compare(action(a), b, name="normalization group covariance", second=True)
    for a, b in zip(*parameter_gradients):
        compare_tensor(
            a,
            b,
            representation_axes=tuple(range(a.ndim)),
            atol=1e-8 if dtype == torch.float64 else 1e-4,
            rtol=1e-6 if dtype == torch.float64 else 1e-3,
            name="invariant normalization parameter derivative",
        )


@pytest.mark.parity
@pytest.mark.parametrize("scope,L", [("higher", 0), ("higher", 2), ("all", 2)])
def test_explicit_computation_dtype_is_active_with_double_parameters(
    scope, L, monkeypatch
):
    from equitorch.nn import feature_normalization as implementation

    observed = []
    original_moment = implementation.second_moment
    original_layer_norm = torch.nn.functional.layer_norm

    def moment(value, **kwargs):
        observed.append(value.dtype)
        return original_moment(value, **kwargs)

    def scalar(value, *args, **kwargs):
        observed.append(value.dtype)
        return original_layer_norm(value, *args, **kwargs)

    monkeypatch.setattr(implementation, "second_moment", moment)
    monkeypatch.setattr(torch.nn.functional, "layer_norm", scalar)
    module = SphericalNorm(
        L,
        3,
        scope=scope,
        policy=NormalizationPolicy(
            compute_dtype=torch.float32, restore_input_dtype=True
        ),
        dtype=torch.float64,
    )
    x = torch.randn(4, (L + 1) ** 2, 3, dtype=torch.float64, requires_grad=True)
    result = module(x)
    assert result.dtype == x.dtype
    assert observed and set(observed) == {torch.float32}
    assert all(parameter.dtype == torch.float64 for parameter in module.parameters())
    gradient = torch.autograd.grad(result.square().sum(), x)[0]
    assert gradient.dtype == x.dtype and torch.isfinite(gradient).all()


@pytest.mark.parity
@pytest.mark.parametrize("framework", ["equiformer_v2", "equiformer_v3", "fairchem"])
def test_constructor_rounding_dtype_move_conversion_and_fresh_checkpoint(framework):
    source = _source(framework)
    from equitorch.tests.utils.allegro import default_dtype

    cls = getattr(
        source,
        "EquivariantMergeLayerNorm"
        if framework == "equiformer_v3"
        else "EquivariantRMSNormArraySphericalHarmonicsV2",
    )
    with default_dtype(torch.float32):
        ref = cls(2, 3)
    ref.double()
    policy = NormalizationPolicy(
        channels_first=framework == "equiformer_v3",
        disable_cpu_autocast=framework == "fairchem",
    )
    target = SphericalNorm(2, 3, policy=policy, dtype=torch.float64)
    x = torch.randn(4, 9, 3, dtype=torch.float64)
    assert torch.linalg.vector_norm(ref(x) - target(x)) > 1e-10
    session = ConversionSession(ref, target)
    session.common()
    report = session.finish(
        source_constant=lambda _: "Fixed source plans",
        target_constant=lambda _: "Fixed target plans",
    )
    _compare(ref(x), target(x), name="actual constructor-rounded coefficients")
    if framework == "fairchem":
        assert len(report.constant_transforms) == 1
        entry = report.to_dict()["constant_transforms"][0]
        assert (
            not entry["source_persistent"]
            and entry["target_persistent"]
            and entry["executable"]
        )
    for model in (ref, target):
        model.float()
        model.double()
    report.validate_modules(ref, target)
    _compare(ref(x), target(x), name="dtype roundtrip")
    restored = SphericalNorm(2, 3, policy=policy, dtype=torch.float64)
    restored.load_state_dict(target.state_dict(), strict=True)
    _compare(ref(x), restored(x), name="fresh checkpoint including fixed coefficients")


@pytest.mark.parity
@pytest.mark.parametrize("nonfinite", [False, True])
def test_fixed_buffer_conversion_is_transactional_and_tracks_registration(nonfinite):
    from torch import nn
    from equitorch.convert import ConversionError

    source = nn.Linear(2, 2)
    target = nn.Linear(2, 2)
    source.register_buffer(
        "coefficient",
        torch.tensor([float("nan") if nonfinite else 0.7]),
        persistent=False,
    )
    target.register_buffer("coefficient", torch.zeros(1))
    session = ConversionSession(source, target)
    session.common()
    session.constant_buffer(source, "coefficient", target, "coefficient")
    before = {name: value.clone() for name, value in target.state_dict().items()}
    if nonfinite:
        with pytest.raises(ConversionError, match="Nonfinite constant"):
            session.finish(
                source_constant=lambda _: None, target_constant=lambda _: None
            )
        for name, value in target.state_dict().items():
            torch.testing.assert_close(value, before[name])
    else:
        report = session.finish(
            source_constant=lambda _: None, target_constant=lambda _: None
        )
        torch.testing.assert_close(target.coefficient, source.coefficient)
        report.validate_modules(source, target)
        source._buffers.pop("coefficient")
        with pytest.raises(ConversionError, match="constant buffer changed"):
            report.validate_modules(source, target)
