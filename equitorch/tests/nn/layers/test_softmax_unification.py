"""Actual scalar-attention sources, derivatives and graph/group invariance.

Logits, edge envelopes, source gates, raw bias, scalar queries and their gradients
are invariant. Group/edge/focus/head permutations relabel their corresponding
axes. Equivariant values transform on m; scalar attention broadcasts across m.
For invariant value losses, feature gradients and HVPs transform as features.
L2 comparisons preserve vector components and test worst samples as well as means.
"""

import importlib
import importlib.util
import json
import sys
import pytest
import torch
from torch import nn

from equitorch.core.scatter import ScatterSoftmax, ScatterSum
from equitorch.nn.attention import (
    EnvelopeAttentionWeights,
    SourceFreezeGate,
    DepthAttentionResidual,
)
from equitorch.core.radials import BridgingSwitch
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.modules.attention import convert_depth_attention
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.softmax_unification_helpers import (
    _ev3 as _ev3,
)

dtype = symmetry.dtype
device = symmetry.device


@pytest.fixture(autouse=True)
def capture_attention_metrics(monkeypatch, record_property):
    """Record existing L2 checks without replacing or weakening assertions."""
    import equitorch.convert.base.verification as verification

    original = compare_tensor
    rows = {}

    def capture(reference, target, **kwargs):
        result = original(reference, target, **kwargs)
        key = str(reference.dtype) + ":" + kwargs.get("name", "tensor")
        item = rows.setdefault(
            key,
            {
                "mean_l2": 0.0,
                "worst_l2": 0.0,
                "relative_l2": 0.0,
                "reference_norm": 0.0,
            },
        )
        for name in item:
            item[name] = max(item[name], getattr(result, name))
        return result

    monkeypatch.setattr(sys.modules[__name__], "compare_tensor", capture)
    monkeypatch.setattr(verification, "compare_tensor", capture)
    yield
    if rows:
        record_property("attention_metrics", json.dumps(rows, sort_keys=True))


def _compare(a, b, name="scalar attention", second=False):
    return compare_tensor(
        a,
        b,
        representation_axes=tuple(range(1, a.ndim)),
        atol=(1e-8 if second else 1e-10)
        if a.dtype == torch.float64
        else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8)
        if a.dtype == torch.float64
        else (1e-3 if second else 1e-4),
        name=name,
    )


def _sezm(module):
    from equitorch.tests.utils.norm_unification_helpers import _sezm as initialize

    initialize()
    return importlib.import_module("deepmd.pt.model.descriptor.sezm_nn." + module)


def _derivatives(call, variables, probe, directions):
    output = call(*variables)
    gradients = torch.autograd.grad(
        (output * probe).sum(), variables, create_graph=True
    )
    hessian = torch.autograd.grad(
        sum((a * b).sum() for a, b in zip(gradients, directions)), variables
    )
    return output, gradients, hessian


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("dim", [0, 1, -1])
@pytest.mark.parametrize("csr", [False, True])
@pytest.mark.parametrize("softcap", [None, 2.0])
def test_ev3_original_epsilon_dim_and_csr(dim, csr, softcap, dtype, device):
    E, N = 9, 5
    shape = (E, 3) if dim == 0 else ((2, E, 3) if dim == 1 else (2, 3, E))
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 4, 4], device=device)
    ptr = torch.tensor([0, 2, 5, 5, 7, 9], device=device)
    source = _ev3().GraphSoftmax(eps=2e-3, softcap=softcap).to(device)
    target = ScatterSoftmax(
        softcap=softcap, epsilon=2e-3, epsilon_mode="add", detach_max=True
    ).to(device)
    x = torch.randn(*shape, dtype=dtype, device=device, requires_grad=True)
    weight = torch.rand(E, dtype=dtype, device=device, requires_grad=True)
    axis = dim % len(shape)
    expansion = [1] * len(shape)
    expansion[axis] = E
    src_kwargs = {"ptr": ptr} if csr else {"index": index, "num_nodes": N}

    def a(logit, w):
        return source(logit, dim=dim, exp_rescale=w.reshape(expansion), **src_kwargs)

    def b(logit, w):
        return target(
            logit,
            None if csr else index,
            N,
            weights=w,
            ptr=ptr if csr else None,
            dim=dim,
        )

    probe = torch.randn_like(x)
    directions = (torch.randn_like(x), torch.randn_like(weight))
    if csr:
        # Current PyTorch's CSR segment backward has no second derivative.
        # Compare its actual forward/first derivative, then use the original
        # class's mathematically identical index branch for the HVP oracle.
        try:
            first = a(x, weight)
        except RuntimeError as error:
            if device != "cuda" or "Not compiled with CUDA support" not in str(error):
                raise
            pytest.xfail("Actual torch-scatter CSR extension has no CUDA support")
        except ImportError as error:
            assert "arbitrary dimension" in str(error)
            first = source(
                x,
                index=index,
                num_nodes=N,
                dim=dim,
                exp_rescale=weight.reshape(expansion),
            )
        first_gradient = torch.autograd.grad(
            (first * probe).sum(), (x, weight), create_graph=True
        )
        _compare(first, b(x, weight), "actual CSR forward")
        native_gradient = torch.autograd.grad(
            (b(x, weight) * probe).sum(), (x, weight), create_graph=True
        )
        for u, v in zip(first_gradient, native_gradient):
            _compare(u, v, "actual CSR gradient")
        original = _derivatives(
            lambda v, w: source(
                v, index=index, num_nodes=N, dim=dim, exp_rescale=w.reshape(expansion)
            ),
            (x, weight),
            probe,
            directions,
        )
    else:
        original = _derivatives(a, (x, weight), probe, directions)
    actual = _derivatives(b, (x, weight), probe, directions)
    _compare(original[0], actual[0], "EV3 actual epsilon/dim/ptr")
    for u, v in zip(original[1], actual[1]):
        _compare(u, v, "EV3 input/weight gradient")
    for u, v in zip(original[2], actual[2]):
        _compare(u, v, "EV3 joint HVP", second=True)


class _KnownDropout(nn.Module):
    def __init__(self, mask, p):
        super().__init__()
        self.mask, self.p = mask, p

    def forward(self, value):
        return value * self.mask / (1 - self.p)


@pytest.mark.parity
@pytest.mark.parametrize("dim", [0, 1, -1])
def test_native_csr_against_actual_index_source(dim, dtype, device):
    # The native CSR path does not use torch-scatter's optional CUDA extension.
    # Compare to the original module's index path, whose gradients/HVPs exist.
    x = torch.randn(3, 2, 8, dtype=dtype, device=device).permute(2, 1, 0)
    x = x.movedim(0, dim).requires_grad_(True)
    weight = torch.rand(8, dtype=dtype, device=device, requires_grad=True)
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 3], device=device)
    ptr = torch.tensor([0, 2, 5, 5, 8, 8], device=device)
    source = _ev3().GraphSoftmax(eps=0.03, softcap=1.7)
    target = ScatterSoftmax(epsilon=0.03, epsilon_mode="add", softcap=1.7)
    shape = [1] * x.ndim
    shape[dim % x.ndim] = 8
    probe = torch.randn_like(x)
    directions = (torch.randn_like(x), torch.randn_like(weight))
    original = _derivatives(
        lambda v, w: source(v, index=index, num_nodes=5, dim=dim,
                            exp_rescale=w.reshape(shape)),
        (x, weight), probe, directions,
    )
    native = _derivatives(
        lambda v, w: target(v, None, 5, weights=w, ptr=ptr, dim=dim),
        (x, weight), probe, directions,
    )
    _compare(original[0], native[0], "native CSR / actual index output")
    for order, (left, right) in enumerate(zip(original[1:], native[1:]), start=1):
        for a, b in zip(left, right):
            _compare(a, b, "native CSR / actual index derivative", second=order == 2)


@pytest.mark.parity
@pytest.mark.cuda
def test_exp_dropout_actual_training_mask_and_rng(dtype, device):
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 3], device=device)
    x = torch.randn(8, 3, dtype=dtype, device=device, requires_grad=True)
    weight = torch.rand(8, 1, dtype=dtype, device=device, requires_grad=True)
    mask = (torch.rand_like(x) > 0.4).to(dtype)
    mask[:2] = 0
    source = _ev3().GraphSoftmax(eps=1e-3, exp_dropout=0.4, softcap=1.7).to(device)
    target = ScatterSoftmax(
        softcap=1.7, exp_dropout=0.4, epsilon=1e-3, epsilon_mode="add"
    )
    state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state() if device == "cuda" else None
    expected = source(x, index=index, num_nodes=5, exp_rescale=weight)
    torch.random.set_rng_state(state)
    if cuda_state is not None:
        torch.cuda.set_rng_state(cuda_state)
    _compare(expected, target(x, index, 5, weights=weight), "same actual dropout RNG")
    source.dropout = _KnownDropout(mask, 0.4)
    probe = torch.randn_like(x)
    directions = (torch.randn_like(x), torch.randn_like(weight))
    expected = _derivatives(
        lambda v, w: source(v, index=index, num_nodes=5, exp_rescale=w),
        (x, weight),
        probe,
        directions,
    )
    actual = _derivatives(
        lambda v, w: target(v, index, 5, weights=w, dropout_mask=mask),
        (x, weight),
        probe,
        directions,
    )
    _compare(expected[0], actual[0], "prescribed dropout mask")
    for a, b in zip(expected[1], actual[1]):
        _compare(a, b, "dropout gradients")
    for a, b in zip(expected[2], actual[2]):
        _compare(a, b, "dropout HVP", second=True)


@pytest.mark.parity
@pytest.mark.parametrize("zero", [False, True])
def test_sezm_actual_envelope_bias_and_all_derivatives(zero, dtype, device):
    source = _sezm("attention").segment_envelope_gated_softmax
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 4], device=device)
    logits = (torch.randn(8, 2, 3, dtype=dtype, device=device) * 2 - 2).requires_grad_(
        True
    )
    env = torch.tensor(
        [[1.0], [0.0], [0.3], [-0.2], [0.7], [0.0], [0.0], [0.8]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    src = torch.tensor(
        [[0.6], [1.0], [1.0], [1.0], [0.0], [0.0], [1.0], [0.5]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    if zero:
        env = torch.zeros_like(env, requires_grad=True)
    raw = torch.randn(2, 3, dtype=dtype, device=device, requires_grad=True)
    core = ScatterSoftmax(
        epsilon=1e-3, epsilon_mode="add", detach_max=False, maximum="positive"
    )
    variables = (logits, env, src, raw)

    def actual(x, e, s, z):
        return core(
            x,
            index,
            6,
            weights=e.reshape(8).clamp_min(0).square() * s.reshape(8).clamp_min(0),
            denominator_bias=torch.nn.functional.softplus(z),
        )

    probe = torch.randn_like(logits)
    directions = tuple(torch.randn_like(value) for value in variables)
    expected = _derivatives(
        lambda x, e, s, z: source(x, e, index, 6, z, 1e-3, s),
        variables,
        probe,
        directions,
    )
    result = _derivatives(actual, variables, probe, directions)
    _compare(expected[0], result[0], "actual SeZM denominator frame")
    for a, b in zip(expected[1], result[1]):
        _compare(a, b, "SeZM all input gradients")
    for a, b in zip(expected[2], result[2]):
        _compare(a, b, "SeZM all input HVP", second=True)


@pytest.mark.parity
def test_envelope_weight_parameter_conversion_and_mixed_derivatives(dtype, device):
    source_fn = _sezm("attention").segment_envelope_gated_softmax

    class Original(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.randn(2, 3, dtype=dtype, device=device))

        def forward(self, x, env, src, index):
            return source_fn(x, env, index, 5, self.z, 1e-4, src)

    original = Original()
    target = EnvelopeAttentionWeights(2, 3, epsilon=1e-4, dtype=dtype, device=device)
    session = ConversionSession(original, target)
    session.add("z", "bias_raw")
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    x = torch.randn(9, 2, 3, dtype=dtype, device=device)
    env = torch.rand(9, 1, dtype=dtype, device=device)
    src = torch.rand(9, 1, dtype=dtype, device=device)
    index = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 3], device=device)
    _compare(
        original(x, env, src, index),
        target(x, env, index, 5, source_weight=src),
        "shared envelope NN",
    )
    assert parameter_gradient_check(
        report,
        original,
        target,
        reference_objective=lambda model, value: (
            model(value, env, src, index).square().sum()
        ),
        target_objective=lambda model, value: (
            model(value, env, index, 5, source_weight=src).square().sum()
        ),
        variable=x,
    )()


@pytest.mark.parity
@pytest.mark.parametrize("masked", [False, True])
def test_source_freeze_actual_distance_derivatives(masked, dtype, device):
    cache = _sezm("edge_cache")
    radial = _sezm("radial")
    source = radial.BridgingSwitch(1.0, 2.0).to(device)
    target = SourceFreezeGate(BridgingSwitch(1.0, 2.0)).to(device)
    distances = torch.tensor(
        [[0.4], [1.0], [1.3], [1.6], [2.0], [2.4], [1.8], [0.2]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    index = torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], device=device)
    keep = (
        torch.tensor(
            [[1.0], [1.0], [1.0], [1.0], [1.0], [1.0], [1.0], [0.0]],
            dtype=dtype,
            device=device,
        )
        if masked
        else None
    )
    expected = cache.compute_edge_src_gate(
        edge_len=distances,
        src=index,
        n_nodes=5,
        bridging_switch=source,
        edge_keep_f=keep,
    )
    actual = target(distances, index, 5, keep=keep)
    _compare(expected, actual, "actual SFPG physical confidences")
    probe = torch.randn_like(actual)
    first_a = torch.autograd.grad(
        (expected * probe).sum(), distances, create_graph=True
    )[0]
    first_b = torch.autograd.grad((actual * probe).sum(), distances, create_graph=True)[
        0
    ]
    _compare(first_a, first_b, "SFPG distance gradient")
    direction = torch.randn_like(distances)
    second_a = torch.autograd.grad(
        (first_a * direction).sum(), distances, create_graph=True
    )[0]
    second_b = torch.autograd.grad(
        (first_b * direction).sum(), distances, create_graph=True
    )[0]
    _compare(second_a, second_b, "SFPG distance HVP", second=True)
    third_a = torch.autograd.grad((second_a * direction).sum(), distances)[0]
    third_b = torch.autograd.grad((second_b * direction).sum(), distances)[0]
    if dtype == torch.float32:
        # Third derivatives at the upper polynomial endpoint suffer fp32
        # cancellation in the original switch. Keep its actual fp32 forward,
        # gradient and HVP checks, and use its fp64 derivative as the C3 oracle.
        high = distances.detach().double().requires_grad_(True)
        high_output = cache.compute_edge_src_gate(
            edge_len=high,
            src=index,
            n_nodes=5,
            bridging_switch=source,
            edge_keep_f=None if keep is None else keep.double(),
        )
        high_first = torch.autograd.grad(
            (high_output * probe.double()).sum(), high, create_graph=True
        )[0]
        high_second = torch.autograd.grad(
            (high_first * direction.double()).sum(), high, create_graph=True
        )[0]
        third_a = torch.autograd.grad((high_second * direction.double()).sum(), high)[
            0
        ].to(dtype)
    _compare(third_a, third_b, "SFPG third distance derivative", second=True)
    for derivative in (first_b, second_b, third_b):
        assert derivative[:2].norm() == 0 and derivative[4:6].norm() == 0
    order = torch.tensor([5, 2, 0, 7, 1, 4, 3, 6], device=device)
    _compare(
        target(
            distances[order],
            index[order],
            5,
            keep=None if keep is None else keep[order],
        ),
        actual[order],
        "SFPG edge relabel",
    )


@pytest.mark.parity
@pytest.mark.parametrize("dependent", [False, True])
@pytest.mark.parametrize("trainable", [False, True])
def test_depth_attention_original_parameter_maps_and_group_action(
    dependent, trainable, dtype, device
):
    original = _sezm("attn_res").DepthAttnRes
    source = original(
        channels=4,
        input_dependent=dependent,
        bias=True,
        eps=1e-4,
        dtype=dtype,
        trainable=trainable,
    ).to(device)
    target = DepthAttentionResidual(
        4,
        input_dependent=dependent,
        epsilon=1e-4,
        dtype=dtype,
        trainable=trainable,
        device=device,
    )
    with torch.no_grad():
        for value in source.parameters():
            value.normal_(0, 0.3)
    report = convert_depth_attention(source, target)
    assert report.complete
    spec = symmetry.Irreps("1x0e+1x1o+1x2e")
    states = torch.randn(4, 4, 9, 4, dtype=dtype, device=device)

    def extract(value):
        return value[:, 0, :]

    def source_call(model, value):
        return model(
            sources=list(value[1:]), scalar_extractor=extract, current_x=value[0]
        )

    def target_call(model, value):
        return model(list(value[1:]), scalar_extractor=extract, current=value[0])

    expected = source_call(source, states)
    actual = target_call(target, states)
    compare_tensor(
        expected,
        actual,
        representation_axes=(1,),
        atol=1e-10 if dtype == torch.float64 else 1e-5,
        rtol=1e-8 if dtype == torch.float64 else 1e-4,
        name="original depth equivariant values",
    )
    assert parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=lambda model, value: (
            source_call(model, value).square().sum()
        ),
        target_objective=lambda model, value: target_call(model, value).square().sum(),
        variable=states,
    )()
    moved = torch.stack(
        [symmetry.rotate_features(value, spec, improper=True) for value in states]
    )
    compare_tensor(
        target_call(target, moved),
        symmetry.rotate_features(actual, spec, improper=True),
        representation_axes=(1,),
        atol=1e-9 if dtype == torch.float64 else 1e-5,
        rtol=1e-7 if dtype == torch.float64 else 1e-4,
        name="depth attention O(3)",
    )
    one = states[0]
    assert target([one], scalar_extractor=extract) is one


@pytest.mark.parity
@pytest.mark.parametrize("empty", [False, True])
def test_softmax_empty_masked_and_extreme_finite_extension(empty, dtype, device):
    target = EnvelopeAttentionWeights(2, 3, epsilon=1e-6, dtype=dtype, device=device)
    x = (
        torch.tensor([1000.0, -1000.0, 0.0, -1000.0], dtype=dtype, device=device)
        .reshape(4, 1, 1)
        .expand(4, 2, 3)
        .clone()
    )
    env = torch.tensor([[0.0], [1.0], [0.0], [1.0]], dtype=dtype, device=device)
    index = torch.tensor([0, 0, 1, 2], device=device)
    if empty:
        x = x[:0]
        env = env[:0]
        index = index[:0]
    x.requires_grad_(True)
    output = target(x, env, index, 5)
    assert output.shape == x.shape and torch.isfinite(output).all()
    gradients = torch.autograd.grad(
        output.sum(), (x, target.bias_raw), create_graph=True
    )
    assert all(torch.isfinite(value).all() for value in gradients)
    second = torch.autograd.grad(
        sum(value.sum() for value in gradients), (x, target.bias_raw)
    )
    assert all(torch.isfinite(value).all() for value in second)
    if not empty:
        assert output.norm() == 0


@pytest.mark.parity
@pytest.mark.parametrize("axis", [0, 1])
def test_weighted_scatter_fractional_degree_and_empty_groups(axis, dtype, device):
    x = torch.randn(6, 3, 2, dtype=dtype, device=device)
    index = torch.tensor([0, 0, 2, 2, 2, 4], device=device)
    weights = torch.tensor([0.1, 0.2, 0.0, 0.0, 0.0, 0.3], dtype=dtype, device=device)
    core = ScatterSum(normalize="weighted_avg", degree_floor=0)
    expected = torch.stack(
        [
            x[:2].mul(weights[:2, None, None]).sum(0) / weights[:2].sum(),
            torch.zeros_like(x[0]),
            torch.zeros_like(x[0]),
            torch.zeros_like(x[0]),
            x[-1],
            torch.zeros_like(x[0]),
        ]
    )
    actual = core(x.movedim(0, axis), index, 6, weights=weights, dim=axis).movedim(
        axis, 0
    )
    _compare(expected, actual, "fractional weighted mean")
    blank = core(x[:0], index[:0], 6, weights=weights[:0])
    assert blank.shape == (6, 3, 2) and blank.norm() == 0


@pytest.mark.parity
def test_none_and_clamp_denominator_policies(dtype, device):
    x = torch.randn(7, 3, dtype=dtype, device=device, requires_grad=True)
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3], device=device)
    layer = ScatterSoftmax(epsilon_mode="none")
    expected = torch.cat(
        [
            torch.softmax(x[:2], dim=0),
            torch.softmax(x[2:5], dim=0),
            torch.softmax(x[5:], dim=0),
        ],
        dim=0,
    )
    _compare(layer(x, index, 5), expected, "unregularized scalar softmax")
    w = torch.tensor([0.01, 0.02], dtype=dtype, device=device, requires_grad=True)
    flat = ScatterSoftmax(epsilon=0.1, epsilon_mode="clamp")
    output = flat(
        torch.zeros(2, dtype=dtype, device=device),
        torch.zeros(2, dtype=torch.long, device=device),
        1,
        weights=w,
    )
    _compare(
        output,
        torch.tensor([0.1, 0.2], dtype=dtype, device=device),
        "active denominator floor",
    )
    gradient = torch.autograd.grad(
        (output * torch.tensor([2.0, -1.0], dtype=dtype, device=device)).sum(), w
    )[0]
    _compare(
        gradient,
        torch.tensor([20.0, -10.0], dtype=dtype, device=device),
        "active-floor weight derivatives",
    )


@pytest.mark.parity
@pytest.mark.parametrize("restore", [False, True])
def test_explicit_fp32_compute_and_dtype_restoration(restore, device):
    source = _ev3().GraphSoftmax(eps=1e-3)
    target = ScatterSoftmax(
        epsilon=1e-3,
        epsilon_mode="add",
        compute_dtype=torch.float32,
        restore_input_dtype=restore,
    )
    x = torch.randn(8, 3, device=device, dtype=torch.float16, requires_grad=True)
    w = torch.rand(8, 1, device=device, dtype=torch.float16, requires_grad=True)
    index = torch.tensor([0, 0, 0, 2, 2, 3, 3, 3], device=device)
    expected = source(x.float(), index=index, num_nodes=5, exp_rescale=w.float())
    if restore:
        expected = expected.to(x.dtype)
    actual = target(x, index, 5, weights=w)
    assert actual.dtype == (x.dtype if restore else torch.float32)
    compare_tensor(
        actual,
        expected,
        representation_axes=(-1,),
        atol=2e-3 if restore else 1e-6,
        rtol=2e-3 if restore else 1e-5,
        name="attention compute dtype policy",
    )
    assert torch.isfinite(
        torch.autograd.grad(actual.float().square().sum(), x)[0]
    ).all()


@pytest.mark.parity
def test_focus_head_edge_and_group_permutations(dtype, device):
    x = torch.randn(9, 2, 3, dtype=dtype, device=device)
    env = torch.rand(9, 1, dtype=dtype, device=device)
    src = torch.rand(9, 1, dtype=dtype, device=device)
    index = torch.tensor([0, 0, 1, 1, 1, 3, 3, 4, 4], device=device)
    layer = EnvelopeAttentionWeights(2, 3, dtype=dtype, device=device)
    with torch.no_grad():
        layer.bias_raw.normal_(0, 0.4)
    original = layer(x, env, index, 6, source_weight=src)
    edges = torch.tensor([6, 0, 8, 3, 1, 4, 7, 2, 5], device=device)
    groups = torch.tensor([3, 5, 1, 0, 2, 4], device=device)
    inverse = torch.argsort(groups)
    _compare(
        layer(x[edges], env[edges], inverse[index[edges]], 6, source_weight=src[edges]),
        original[edges],
        "attention edge/group relabel",
    )
    focus = torch.tensor([1, 0], device=device)
    heads = torch.tensor([2, 0, 1], device=device)
    moved = EnvelopeAttentionWeights(2, 3, dtype=dtype, device=device)
    with torch.no_grad():
        moved.bias_raw.copy_(layer.bias_raw[focus][:, heads])
    _compare(
        moved(x[:, focus][:, :, heads], env, index, 6, source_weight=src),
        original[:, focus][:, :, heads],
        "independent focus/head relabel",
    )


@pytest.mark.parity
def test_empty_axis_inference_and_all_dropped_exponentials(dtype, device):
    empty = torch.empty(0, 3, dtype=dtype, device=device, requires_grad=True)
    index = torch.empty(0, dtype=torch.long, device=device)
    layer = ScatterSoftmax(exp_dropout=1.0, epsilon_mode="add", epsilon=1e-3)
    output = layer(empty, index)
    assert output.shape == (0, 3)
    assert torch.autograd.grad(output.sum(), empty)[0].shape == empty.shape
    x = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
    output = layer(x, torch.tensor([0, 0, 1, 1], device=device), 3)
    assert output.norm() == 0
    assert torch.autograd.grad(output.sum(), x)[0].norm() == 0


@pytest.mark.parity
@pytest.mark.parametrize("reduce", ["amin", "amax"])
def test_scalar_extrema_empty_group_policy(reduce, dtype, device):
    from equitorch.core.segment import segment_extrema

    x = torch.tensor(
        [[2.0, -3.0], [-1.0, 4.0], [0.5, -2.0]], dtype=dtype, device=device
    )
    index = torch.tensor([0, 0, 2], device=device)
    actual = segment_extrema(x, index, 4, reduce=reduce)
    expected = x[:2].min(0).values if reduce == "amin" else x[:2].max(0).values
    _compare(actual[0], expected, "scalar min/max")
    assert (
        torch.isposinf(actual[1]).all()
        if reduce == "amin"
        else torch.isneginf(actual[1]).all()
    )
    with pytest.raises(ValueError):
        from equitorch.nn.models.allegro.edgewise import EdgewiseReduce

        EdgewiseReduce("vector", reduce="min", irreps_in={"vector": "1x1o"})


@pytest.mark.parity
def test_csr_reference_backend_limit_and_native_symbolic_hvp():
    from torch.fx.experimental.proxy_tensor import make_fx

    ptr = torch.tensor([0, 2, 5, 5, 6, 6])
    core = ScatterSoftmax(
        epsilon=1e-3, epsilon_mode="add", maximum="positive", detach_max=False
    )
    x = torch.randn(6, 3, dtype=torch.float64)
    weights = torch.rand(6, 1, dtype=torch.float64)
    raw = torch.randn(3, dtype=torch.float64)
    direction = torch.randn_like(x)

    def derivatives(logits, w, z, tangent, pointers):
        logits = logits.requires_grad_(True)
        alpha = core(
            logits,
            None,
            5,
            weights=w,
            ptr=pointers,
            denominator_bias=torch.nn.functional.softplus(z),
        )
        first = torch.autograd.grad(alpha.square().sum(), logits, create_graph=True)[0]
        return torch.autograd.grad((first * tangent).sum(), logits)[0]

    expected = derivatives(x.clone(), weights, raw, direction, ptr)
    traced = make_fx(derivatives, tracing_mode="symbolic")(
        x.clone(), weights, raw, direction, ptr
    )
    _compare(
        traced(x.clone(), weights, raw, direction, ptr), expected, "symbolic CSR HVP"
    )


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["weighted_avg", "weighted_sqrt"])
def test_zero_weight_degree_finite_derivatives(mode, dtype, device):
    x = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
    weight = torch.zeros(4, dtype=dtype, device=device, requires_grad=True)
    index = torch.tensor([0, 0, 2, 2], device=device)
    output = ScatterSum(normalize=mode, degree_floor=0)(x, index, 4, weights=weight)
    assert output.norm() == 0
    first = torch.autograd.grad(output.square().sum(), (x, weight), create_graph=True)
    second = torch.autograd.grad(sum(value.sum() for value in first), (x, weight))
    assert all(torch.isfinite(value).all() for value in (*first, *second))


@pytest.mark.parity
def test_value_head_aggregation_dense_oracle_and_equivariance(dtype, device):
    from equitorch.nn.attention import AttentionValueAggregation

    spec = symmetry.Irreps("1x0e+1x1o+1x2e")
    layer = AttentionValueAggregation(spec, 2, 3, 2).to(device)
    value = torch.randn(7, 9, 2, 3, 2, dtype=dtype, device=device, requires_grad=True)
    alpha = torch.rand(7, 2, 3, dtype=dtype, device=device, requires_grad=True)
    gate = torch.rand(5, 2, 3, dtype=dtype, device=device, requires_grad=True)
    index = torch.tensor([0, 0, 1, 1, 3, 3, 3], device=device)
    incidence = torch.nn.functional.one_hot(index, 5).T.to(dtype)
    expected = (
        torch.einsum("ne,edfhc,efh->ndfhc", incidence, value, alpha)
        * gate[:, None, :, :, None]
    )
    actual = layer(value, alpha, index, 5, head_gate=gate)
    compare_tensor(
        expected,
        actual,
        representation_axes=(1,),
        atol=1e-10 if dtype == torch.float64 else 1e-5,
        rtol=1e-8 if dtype == torch.float64 else 1e-4,
        name="dense attention incidence oracle",
    )
    variables = (value, alpha, gate)
    gs = torch.autograd.grad(expected.square().sum(), variables, create_graph=True)
    gt = torch.autograd.grad(actual.square().sum(), variables, create_graph=True)
    directions = tuple(torch.randn_like(item) for item in variables)
    hs = torch.autograd.grad(
        sum((a * b).sum() for a, b in zip(gs, directions)), variables
    )
    ht = torch.autograd.grad(
        sum((a * b).sum() for a, b in zip(gt, directions)), variables
    )
    for a, b in zip(gs, gt):
        _compare(a, b, "value/head aggregation gradients")
    for a, b in zip(hs, ht):
        _compare(a, b, "value/head aggregation HVP", second=True)
    rotated = symmetry.rotate_features(
        value.flatten(-3), spec, improper=True
    ).reshape_as(value)
    desired = symmetry.rotate_features(
        actual.flatten(-3), spec, improper=True
    ).reshape_as(actual)
    compare_tensor(
        layer(rotated, alpha, index, 5, head_gate=gate),
        desired,
        representation_axes=(1,),
        atol=1e-9 if dtype == torch.float64 else 1e-5,
        rtol=1e-7 if dtype == torch.float64 else 1e-4,
        name="invariant head gates O(3)",
    )


@pytest.mark.parity
def test_multi_head_attention_aggregation_oracle_and_f1_parity(dtype, device):
    from equitorch.nn.attention import AttentionValueAggregation, MultiHeadAttentionAggregation
    from equitorch.core.scatter import ScatterSoftmax

    spec = symmetry.Irreps("1x0e+1x1o+1x2e")
    num_heads, c_head, num_nodes = 3, 2, 6
    layer = MultiHeadAttentionAggregation(num_heads, c_head).to(device)
    legacy = AttentionValueAggregation(spec, 1, num_heads, c_head).to(device)
    softmax = ScatterSoftmax().to(device)

    logits = torch.randn(7, num_heads, dtype=dtype, device=device, requires_grad=True)
    values = torch.randn(
        7, 9, num_heads, c_head, dtype=dtype, device=device, requires_grad=True
    )
    gate = torch.rand(num_nodes, num_heads, dtype=dtype, device=device, requires_grad=True)
    dst = torch.tensor([0, 0, 1, 1, 3, 3, 3], device=device)

    actual = layer(logits, values, dst, num_nodes, head_gate=gate)
    assert actual.shape == (num_nodes, 9, num_heads, c_head)
    assert torch.all(actual[2] == 0)
    assert torch.all(actual[4:] == 0)

    alpha = softmax(logits, dst, num_nodes)
    expected_f1 = legacy(
        values.unsqueeze(2), alpha.unsqueeze(1), dst, num_nodes, head_gate=gate.unsqueeze(1)
    ).squeeze(2)
    compare_tensor(
        expected_f1,
        actual,
        representation_axes=(1,),
        atol=1e-10 if dtype == torch.float64 else 1e-5,
        rtol=1e-8 if dtype == torch.float64 else 1e-4,
        name="multi-head aggregation F=1 parity",
    )

    gs = torch.autograd.grad(expected_f1.square().sum(), (logits, values, gate), retain_graph=True)
    gt = torch.autograd.grad(actual.square().sum(), (logits, values, gate), retain_graph=True)
    for a, b in zip(gs, gt):
        _compare(a, b, "multi-head aggregation gradients")

    rotated = symmetry.rotate_features(
        values.flatten(-2), spec, improper=True
    ).reshape_as(values)
    desired = symmetry.rotate_features(
        actual.flatten(-2), spec, improper=True
    ).reshape_as(actual)
    compare_tensor(
        layer(logits, rotated, dst, num_nodes, head_gate=gate),
        desired,
        representation_axes=(1,),
        atol=1e-9 if dtype == torch.float64 else 1e-5,
        rtol=1e-7 if dtype == torch.float64 else 1e-4,
        name="multi-head aggregation O(3)",
    )
