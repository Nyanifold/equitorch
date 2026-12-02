"""Actual scalar MLP contracts, parameter coordinates and higher derivatives.

Input/output features are independent trivial SO(3) scalars, unchanged by
rotations and translations. Samples permute; input gradients/HVPs permute and
parameter gradients are invariant. Parameter coordinates retain full Frobenius
L2. Scalar outputs use independent-scalar mean/worst L2, not angular abs errors.
All reference comparisons import actual source classes; constants and auxiliary
parametrization state are copied before evaluation.
"""

import copy
import importlib
import json
import pytest
import torch
from torch import nn

from equitorch.nn import ScaledScalarLinear, VarianceScalarMLP, DeepLinearProduct
from equitorch.nn.mlp import ScalarMLPFunction
from equitorch.convert import convert_scalar_network, ConversionError
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

dtype = symmetry.dtype
device = symmetry.device
_METRICS = []


@pytest.fixture(autouse=True)
def _record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("scalar_comparisons", json.dumps(_METRICS))


def _compare(a, b, name, second=False):
    metric = compare_tensor(
        a,
        b,
        representation_axes=(),
        name=name,
        atol=(1e-8 if second else 1e-10)
        if a.dtype == torch.float64
        else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8)
        if a.dtype == torch.float64
        else (1e-3 if second else 1e-4),
    )
    _METRICS.append(
        dict(
            name=name,
            dtype=str(a.dtype),
            worst_l2=metric.worst_l2,
            reference_norm=metric.reference_norm,
        )
    )


def _nequip():
    importlib.import_module("equitorch.tests.utils.nequip")
    from nequip.nn.mlp import ScalarMLPFunction as Original

    return Original


def _check_pair(source, target, x, training=False):
    source.train(training)
    target.train(training)
    report = convert_scalar_network(source, target)
    assert report.complete
    a, b = source(x), target(x)
    _compare(a, b, "forward")
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    if x.numel():
        _compare(ga, gb, "input_gradient")
    else:
        assert ga.shape == gb.shape == x.shape and ga.numel() == gb.numel() == 0
    direction = torch.randn_like(x)
    ha = torch.autograd.grad((ga * direction).sum(), x)[0]
    hb = torch.autograd.grad((gb * direction).sum(), x)[0]
    if x.numel():
        _compare(ha, hb, "input_HVP", True)
    else:
        assert ha.shape == hb.shape == x.shape and ha.numel() == hb.numel() == 0
    checked = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: model(value).square().sum(),
        target_objective=lambda model, value: model(value).square().sum(),
        variable=x,
    )()
    assert checked
    for name, metric in checked.items():
        _METRICS.append(
            dict(
                name=name,
                dtype=str(x.dtype),
                worst_l2=metric.worst_l2,
                reference_norm=metric.reference_norm,
            )
        )
    # These standalone networks preserve the source parameter coordinate shapes.
    # Probe the weight Hessian independently of the input/parameter mixed check.
    sp = tuple(p for p in source.parameters() if p.requires_grad)
    tp = tuple(p for p in target.parameters() if p.requires_grad)
    assert len(sp) == len(tp) and all(a.shape == b.shape for a, b in zip(sp, tp))
    for projection in range(3):
        directions = tuple(torch.randn_like(p) for p in sp)
        results = []
        for model, parameters in ((source, sp), (target, tp)):
            first = torch.autograd.grad(
                model(x).square().sum(),
                parameters,
                create_graph=True,
                allow_unused=True,
            )
            terms = [
                (g * v).sum()
                for g, v in zip(first, directions)
                if g is not None and g.requires_grad
            ]
            second = (
                torch.autograd.grad(sum(terms), parameters, allow_unused=True)
                if terms
                else (None,) * len(parameters)
            )
            results.append(
                tuple(
                    torch.zeros_like(p) if h is None else h
                    for p, h in zip(parameters, second)
                )
            )
        for index, (a, b) in enumerate(zip(*results)):
            if a.numel():
                metric = compare_tensor(
                    a,
                    b,
                    representation_axes=tuple(range(a.ndim)),
                    name="parameter_HVP",
                    atol=1e-8 if x.dtype == torch.float64 else 1e-4,
                    rtol=1e-6 if x.dtype == torch.float64 else 1e-3,
                )
                _METRICS.append(
                    dict(
                        name=f"parameter_HVP/{projection}/{index}",
                        dtype=str(x.dtype),
                        worst_l2=metric.worst_l2,
                        reference_norm=metric.reference_norm,
                    )
                )
            else:
                assert a.shape == b.shape and b.numel() == 0
    return report


@pytest.mark.parity
@pytest.mark.parametrize(
    "activation",
    [
        None,
        "silu",
        "mish",
        "gelu",
        "ssp",
        "tanh",
        "sigmoid",
        "softplus",
        "None",
        "null",
    ],
)
def test_original_nequip_activation_and_deep_linear_modes(activation, dtype, device):
    original = _nequip()
    native_act = "identity" if activation in ("None", "null") else activation
    options = dict(
        input_dim=3, output_dim=4, hidden_layers_depth=2, hidden_layers_width=5
    )
    with default_dtype(dtype):
        source = original(**options, nonlinearity=activation).to(device)
        target = ScalarMLPFunction(**options, nonlinearity=native_act).to(device)
    x = torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True)
    _check_pair(source, target, x)
    assert isinstance(target.mlp, DeepLinearProduct) == (activation is None)


@pytest.mark.parity
@pytest.mark.parametrize(
    "parametrization", [None, "weight_norm", "spectral_norm", "orthogonal"]
)
@pytest.mark.parametrize("forward_init", [False, True])
@pytest.mark.parametrize("bias", [False, True])
def test_original_nequip_parametrizations_and_initialization(
    parametrization, forward_init, bias, dtype, device
):
    options = dict(
        input_dim=4,
        output_dim=3,
        hidden_layers_depth=2,
        hidden_layers_width=5,
        nonlinearity="silu",
        bias=bias,
        forward_weight_init=forward_init,
        init_mode="normal" if bias else "uniform",
        parametrization=parametrization,
    )
    with default_dtype(dtype):
        source = _nequip()(**options).to(device)
        target = ScalarMLPFunction(**options).to(device)
    _check_pair(
        source,
        target,
        torch.randn(6, 4, dtype=dtype, device=device, requires_grad=True),
    )


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["silu", "tanh", "identity", None])
@pytest.mark.parametrize("out_activation", [False, True])
@pytest.mark.parametrize("variance", [(1.0, 1.0), (0.7, 2.3)])
def test_original_e3nn_variance_normalization(
    kind, out_activation, variance, dtype, device
):
    from e3nn.nn import FullyConnectedNet

    acts = {
        "silu": torch.nn.functional.silu,
        "tanh": torch.tanh,
        "identity": nn.Identity(),
        None: None,
    }
    activation = acts[kind]
    with default_dtype(dtype):
        source = FullyConnectedNet(
            [3, 5, 6, 4],
            act=activation,
            variance_in=variance[0],
            variance_out=variance[1],
            out_act=out_activation,
        ).to(device)
        target = VarianceScalarMLP(
            [3, 5, 6, 4],
            activation,
            variance_in=variance[0],
            variance_out=variance[1],
            out_activation=out_activation,
        ).to(device)
    _check_pair(
        source,
        target,
        torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True),
    )


@pytest.mark.parity
@pytest.mark.parametrize(
    "widths,variance_in,zero_out",
    [
        ([3, 0, 4], 0.7, False),
        ([0, 5, 4], 0.7, False),
        ([0, 5, 4], 0.0, False),
        ([3, 5, 4], 0.7, True),
    ],
)
def test_source_empty_matrix_and_zero_variance_edges(
    widths, variance_in, zero_out, dtype, device
):
    from e3nn.nn import FullyConnectedNet

    options = dict(variance_in=variance_in, variance_out=0.0 if zero_out else 1.0)
    activation = torch.sigmoid if widths[0] == 0 else torch.nn.functional.silu
    with default_dtype(dtype):
        source = FullyConnectedNet(
            widths, act=activation, out_act=zero_out, **options
        ).to(device)
        target = VarianceScalarMLP(
            widths, activation, out_activation=zero_out, **options
        ).to(device)
    _check_pair(
        source,
        target,
        torch.randn(6, widths[0], dtype=dtype, device=device, requires_grad=True),
    )


@pytest.mark.parity
@pytest.mark.parametrize("deep", [False, True])
def test_nequip_actual_rounding_constants_and_fresh_checkpoint(deep, device):
    options = dict(
        input_dim=3,
        output_dim=4,
        hidden_layers_depth=2,
        hidden_layers_width=5,
        nonlinearity=None if deep else "silu",
    )
    with default_dtype(torch.float32):
        source = _nequip()(**options).to(device=device, dtype=torch.float64)
    with default_dtype(torch.float64):
        target = ScalarMLPFunction(**options).to(device)
        restored = ScalarMLPFunction(**options).to(device)
    report = _check_pair(
        source,
        target,
        torch.randn(6, 3, device=device, dtype=torch.float64, requires_grad=True),
    )
    assert report.constant_transforms
    restored.load_state_dict(copy.deepcopy(target.state_dict()))
    x = torch.randn(6, 3, device=device, dtype=torch.float64)
    _compare(source(x), restored(x), "fresh_checkpoint_actual_source_constants")


@pytest.mark.parity
def test_finite_variance_budget_preserves_source_divisor_overflow(dtype, device):
    from e3nn.nn import FullyConnectedNet

    # The finite configuration overflows its first Python denominator to +inf.
    # Division produces zero weights; sigmoid retains a nonzero hidden signal.
    with default_dtype(dtype):
        source = FullyConnectedNet(
            [3, 5, 4], act=torch.sigmoid, variance_in=1e308, variance_out=2.3
        ).to(device)
        target = VarianceScalarMLP(
            [3, 5, 4], torch.sigmoid, variance_in=1e308, variance_out=2.3
        ).to(device)
    assert target.layer0.scale == float("inf")
    _check_pair(
        source,
        target,
        torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True),
    )


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["silu", "ssp", "identity"])
def test_variance_python_constants_survive_dtype_moves_and_checkpoint(kind, device):
    from e3nn.nn import FullyConnectedNet
    from equitorch.core.scalar_functions import shifted_softplus

    if kind == "ssp":
        from equitorch.tests.utils.ggnn import import_reference_equflash_v2

        import_reference_equflash_v2()
        original = importlib.import_module(
            "GGNN.model.EquFlashV2.nn.activation"
        ).ShiftedSoftPlus
        native = shifted_softplus
    else:
        original = native = (
            torch.nn.functional.silu if kind == "silu" else nn.Identity()
        )
    with default_dtype(torch.float32):
        source = FullyConnectedNet(
            [3, 5, 4], act=original, variance_in=0.7, variance_out=2.3
        ).to(device=device, dtype=torch.float64)
    with default_dtype(torch.float64):
        target = VarianceScalarMLP(
            [3, 5, 4], native, variance_in=0.7, variance_out=2.3
        ).to(device)
        fresh = VarianceScalarMLP(
            [3, 5, 4], native, variance_in=0.7, variance_out=2.3
        ).to(device)
    _check_pair(
        source,
        target,
        torch.randn(6, 3, device=device, dtype=torch.float64, requires_grad=True),
    )
    target.float().double()
    fresh.load_state_dict(copy.deepcopy(target.state_dict()))
    x = torch.randn(6, 3, device=device, dtype=torch.float64)
    _compare(source(x), fresh(x), "variance_dtype_move_fresh_checkpoint")
    assert isinstance(target.layer0.scale, float)


@pytest.mark.parity
def test_mutable_activation_configuration_does_not_reuse_stale_moments(dtype, device):
    from e3nn.nn import FullyConnectedNet

    activation = nn.LeakyReLU(0.1)
    first = VarianceScalarMLP([3, 5, 4], activation).layer0.activation.scale
    activation.negative_slope = 0.7
    with default_dtype(dtype):
        source = FullyConnectedNet([3, 5, 4], act=activation).to(device)
        target = VarianceScalarMLP([3, 5, 4], activation).to(device)
    assert first != target.layer0.activation.scale
    _check_pair(
        source,
        target,
        torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True),
    )


@pytest.mark.parity
@pytest.mark.parametrize("wrong", ["activation", "variance", "bias", "parametrization"])
def test_scalar_semantic_rejection_precedes_state_writes(wrong):
    source = _nequip()(3, 4, 2, 5, nonlinearity="silu", bias=True)
    options = dict(
        input_dim=3,
        output_dim=4,
        hidden_layers_depth=2,
        hidden_layers_width=5,
        nonlinearity="silu",
        bias=True,
    )
    if wrong == "activation":
        options["nonlinearity"] = "sigmoid"
    elif wrong == "bias":
        options["bias"] = False
    elif wrong == "parametrization":
        options["parametrization"] = "weight_norm"
    if wrong == "variance":
        from e3nn.nn import FullyConnectedNet

        source = FullyConnectedNet(
            [3, 5, 4], act=torch.nn.functional.silu, variance_out=2.0
        )
        target = VarianceScalarMLP(
            [3, 5, 4], torch.nn.functional.silu, variance_out=1.0
        )
    else:
        target = ScalarMLPFunction(**options)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError):
        convert_scalar_network(source, target)
    for name, value in target.state_dict().items():
        assert torch.equal(value, before[name])


@pytest.mark.parity
@pytest.mark.parametrize(
    "parametrization", ["weight_norm", "spectral_norm", "orthogonal"]
)
@pytest.mark.parametrize("deep", [False, True])
def test_training_parametrizations_and_source_deep_clone(
    deep, parametrization, dtype, device
):
    options = dict(
        input_dim=3,
        output_dim=4,
        hidden_layers_depth=2,
        hidden_layers_width=5,
        nonlinearity=None if deep else "tanh",
        parametrization=parametrization,
    )
    with default_dtype(dtype):
        source = _nequip()(**options).to(device)
        target = ScalarMLPFunction(**options).to(device)
    _check_pair(
        source,
        target,
        torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True),
        training=True,
    )


@pytest.mark.parity
@pytest.mark.parametrize("alpha", [-0.5, 0.0, 0.37])
def test_original_scaled_linear_signed_and_zero_coefficients(alpha, dtype, device):
    _nequip()
    from nequip.nn.mlp import ScalarLinearLayer

    with default_dtype(dtype):
        source = ScalarLinearLayer(3, 4, alpha=alpha, bias=True).to(device)
        target = ScaledScalarLinear(
            3, 4, scale=torch.tensor(1.0), bias=True, matrix_input=True
        ).to(device)
    _check_pair(
        source,
        target,
        torch.randn(6, 3, dtype=dtype, device=device, requires_grad=True),
    )


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind", ["nequip", "deep", "variance", "spectral_norm", "orthogonal"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_scalar_network_cuda_compile(kind, dtype):
    torch.compiler.reset()
    with default_dtype(dtype):
        if kind == "variance":
            from e3nn.nn import FullyConnectedNet

            source = FullyConnectedNet(
                [3, 5, 4],
                act=torch.nn.functional.silu,
                variance_in=0.7,
                variance_out=2.3,
            ).cuda()
            target = VarianceScalarMLP(
                [3, 5, 4], torch.nn.functional.silu, variance_in=0.7, variance_out=2.3
            ).cuda()
        else:
            options = dict(
                input_dim=3,
                output_dim=4,
                hidden_layers_depth=2,
                hidden_layers_width=5,
                nonlinearity=None if kind == "deep" else "silu",
                bias=kind == "nequip",
                parametrization=kind
                if kind in ("spectral_norm", "orthogonal")
                else None,
            )
            source = _nequip()(**options).cuda()
            target = ScalarMLPFunction(**options).cuda()
    source.eval()
    target.eval()
    convert_scalar_network(source, target)
    x = torch.randn(6, 3, dtype=dtype, device="cuda", requires_grad=True)
    compiled = torch.compile(target, fullgraph=True, dynamic=False)
    compiled(x)
    a, b = compiled(x), target(x)
    _compare(a, b, "compiled_forward")
    variables = (x, *target.parameters())
    left = torch.autograd.grad(a.square().sum(), variables)
    right = torch.autograd.grad(b.square().sum(), variables)
    _compare(left[0], right[0], "compiled_input_gradient")
    for u, v in zip(left[1:], right[1:]):
        metric = compare_tensor(
            u,
            v,
            representation_axes=tuple(range(u.ndim)),
            name="compiled_parameter_gradient",
            atol=1e-10 if dtype == torch.float64 else 1e-5,
            rtol=1e-8 if dtype == torch.float64 else 1e-4,
        )
        _METRICS.append(
            dict(
                name="compiled_parameter_gradient",
                dtype=str(dtype),
                worst_l2=metric.worst_l2,
                reference_norm=metric.reference_norm,
            )
        )
