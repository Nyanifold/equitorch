"""Actual reference random masks and pathwise symmetry/derivative contracts.

Features and their covectors carry SO(3)/O(3) or real SO(2) actions; graph ids,
mask values and weights are invariant scalars. A realized mask is transported
with samples/focus under permutations and held fixed under rotations. Squared
output norms yield covariant input gradients/HVPs. Graph relabeling transports
graph masks. Translation is trivial for feature-only modules. Numerical errors
use mean(sample,channel) representation L2 plus worst sample/channel L2.
"""

import importlib
import pytest
import torch

from equitorch import Irreps, ChanneledIrreps
from equitorch.irreps import SphericalLayout
from equitorch.nn import GraphDropPath, EquivariantDropout, spherical_dropout
from equitorch.convert import convert_regularization, ConversionError
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.regularization_unification_helpers import (
    _METRICS as _METRICS,
    _record_metrics as _record_metrics,
    _compare as _compare,
    _rng as _rng,
    _restore as _restore,
    _paired as _paired,
    verify_actual_whole_network_training_regularization,
)

dtype = symmetry.dtype
device = symmetry.device


def _source(family):
    utils = importlib.import_module("equitorch.tests.utils." + family)
    return utils._REF if family == "equiformer_v2" else utils.REF


@pytest.mark.parity
@pytest.mark.parametrize("family", ["equiformer_v2", "equiformer_v3"])
@pytest.mark.parametrize("probability", [0.0, 0.35])
@pytest.mark.parametrize("training", [False, True])
def test_original_graph_drop_path(family, probability, training, dtype, device):
    source = (
        _source(family)["drop"].GraphDropPath(probability).train(training).to(device)
    )
    target = GraphDropPath(probability).train(training).to(device)
    assert convert_regularization(source, target, kind="path").complete
    x = torch.randn(8, 9, 3, dtype=dtype, device=device, requires_grad=True)
    batch = torch.tensor([0, 0, 2, 2, 2, 4, 4, 4], device=device)
    _paired(
        lambda value: source(value, batch), lambda value: target(value, batch, 5), x
    )


@pytest.mark.parity
@pytest.mark.parametrize("graph", [False, True])
@pytest.mark.parametrize("probability", [0.0, 0.35, 1.0])
@pytest.mark.parametrize("training", [False, True])
def test_original_ev2_all_component_dropout(
    graph, probability, training, dtype, device
):
    source = (
        _source("equiformer_v2")["drop"]
        .EquivariantDropoutArraySphericalHarmonics(probability, drop_graph=graph)
        .train(training)
        .to(device)
    )
    target = (
        spherical_dropout(
            SphericalLayout(2, 2),
            3,
            probability,
            sharing="all",
            sampling="graph" if graph else "node",
        )
        .train(training)
        .to(device)
    )
    assert convert_regularization(source, target, kind="all").complete
    x = torch.randn(8, 9, 3, dtype=dtype, device=device, requires_grad=True)
    batch = torch.tensor([0, 0, 2, 2, 2, 4, 4, 4], device=device)
    _paired(
        lambda value: source(value, batch),
        lambda value: (
            target(value, batch=batch, num_graphs=5) if graph else target(value)
        ),
        x,
    )


@pytest.mark.parity
@pytest.mark.parametrize("primary", [False, True])
@pytest.mark.parametrize("degree,order", [(0, 0), (2, 0), (2, 1), (3, 3)])
@pytest.mark.parametrize("training", [False, True])
def test_original_ev3_degree_and_local_offset_dropout(
    primary, degree, order, training, dtype, device
):
    source = (
        _source("equiformer_v3")["drop"]
        .EquivariantDropout(degree, order, 0.35, use_m_primary=primary)
        .train(training)
        .to(device)
    )
    layout = SphericalLayout(degree, order, order="m_block" if primary else "l_major")
    target = (
        spherical_dropout(
            layout, 3, 0.35, sharing="degree_offset" if primary else "degree"
        )
        .train(training)
        .to(device)
    )
    assert convert_regularization(source, target, kind="degree").complete
    x = torch.randn(8, layout.dim, 3, dtype=dtype, device=device, requires_grad=True)
    _paired(source, target, x)


@pytest.mark.parity
@pytest.mark.parametrize("channeled", [False, True])
@pytest.mark.parametrize("improper", [False, True])
@pytest.mark.parametrize("share_focus", [False, True])
@pytest.mark.parametrize("graph", [False, True])
def test_arbitrary_copies_focus_o3_and_permutation_masks(
    channeled, improper, share_focus, graph, dtype, device
):
    spec = Irreps("2x0e+1x0o+3x1o+2x2e")
    model = EquivariantDropout(
        ChanneledIrreps(spec, 3) if channeled else spec,
        0.3,
        focus_shape=(2,),
        share_focus=share_focus,
        sampling="graph" if graph else "node",
    ).to(device)
    shape = (8, 2, spec.dim, 3) if channeled else (8, 2, spec.dim)
    x = torch.randn(shape, dtype=dtype, device=device)
    batch = torch.tensor([0, 0, 2, 2, 2, 4, 4, 4], device=device)
    options = dict(batch=batch, num_graphs=5) if graph else {}
    mask = model.sample_mask(x, num_graphs=5 if graph else None)
    axes = (-2,) if channeled else (-1,)

    def rotate(value):
        return symmetry.rotate_features(
            value.flatten(0, 1), spec, improper=improper
        ).unflatten(0, (8, 2))

    expected = rotate(model(x, mask=mask, **options))
    actual = model(rotate(x), mask=mask, **options)
    _compare(expected, actual, "arbitrary O3 dropout action", axes=axes)
    perm = torch.tensor([3, 6, 1, 7, 0, 2, 5, 4], device=device)
    moved = model(
        x[perm],
        mask=mask if graph else mask[perm],
        **(dict(batch=batch[perm], num_graphs=5) if graph else {}),
    )
    _compare(
        model(x, mask=mask, **options)[perm],
        moved,
        "node permutation with transported masks",
        axes=axes,
    )
    direction = torch.randn_like(x)

    def derivatives(value, tangent):
        value = value.detach().requires_grad_(True)
        gradient = torch.autograd.grad(
            model(value, mask=mask, **options).square().sum(), value, create_graph=True
        )[0]
        return gradient, torch.autograd.grad((gradient * tangent).sum(), value)[0]

    a, b = derivatives(x, direction), derivatives(rotate(x), rotate(direction))
    for index, (u, v) in enumerate(zip(a, b)):
        _compare(
            rotate(u), v, "O3 dropout derivative action", axes=axes, second=index == 1
        )


@pytest.mark.parity
def test_original_ev2_irrep_copy_dropout_plain_layout(dtype, device):
    from e3nn import o3

    spec = Irreps("2x0e+1x0o+3x1o+2x2e")
    source = (
        _source("equiformer_v2")["drop"]
        .EquivariantDropout(o3.Irreps(str(spec)), 0.35)
        .to(device)
    )
    target = EquivariantDropout(spec, 0.35).to(device)

    def reorder(value, to_source):
        pieces = []
        offset = 0
        for mul, ir in spec:
            block = value[:, offset : offset + mul * ir.dim]
            shape = (mul, ir.dim) if not to_source else (ir.dim, mul)
            pieces.append(
                block.reshape(value.shape[0], *shape).transpose(-1, -2).flatten(-2)
            )
            offset += mul * ir.dim
        return torch.cat(pieces, -1)

    def original(value):
        return reorder(source(reorder(value, True)), False)

    x = torch.randn(8, spec.dim, dtype=dtype, device=device, requires_grad=True)
    _paired(original, target, x, axes=(-1,))


@pytest.mark.parity
@pytest.mark.parametrize("kind", ["path", "node", "graph"])
@pytest.mark.parametrize("count", [0, 3])
def test_empty_samples_and_unused_graph_masks(kind, count, dtype, device):
    x = torch.empty(0, 9, 3, dtype=dtype, device=device, requires_grad=True)
    batch = torch.empty(0, dtype=torch.long, device=device)
    if kind == "path":
        model = GraphDropPath(0.3).to(device)
        output = model(x, batch, count)
        mask = model.sample_mask(x, count)
        assert mask.shape == (count, 1, 1)
    else:
        model = spherical_dropout(
            SphericalLayout(2, 2),
            3,
            0.3,
            sampling="graph" if kind == "graph" else "node",
        ).to(device)
        output = (
            model(x, batch=batch, num_graphs=count) if kind == "graph" else model(x)
        )
    assert output.shape == x.shape and torch.isfinite(output).all()
    gradient = torch.autograd.grad(output.sum(), x)[0]
    assert gradient.numel() == 0


@pytest.mark.parity
@pytest.mark.parametrize("probability", [-0.1, 1.1, float("nan"), True])
def test_invalid_probability_rejected(probability):
    with pytest.raises(ValueError):
        GraphDropPath(probability)
    with pytest.raises(ValueError):
        EquivariantDropout("1x0+1x1", probability)


@pytest.mark.parity
def test_source_path_probability_one_is_nonfinite_and_native_rejects():
    source = _source("equiformer_v3")["drop"].GraphDropPath(1.0)
    result = source(torch.ones(4, 3, 2), torch.tensor([0, 0, 1, 1]))
    assert not torch.isfinite(result).all()
    with pytest.raises(ValueError):
        GraphDropPath(1.0)


@pytest.mark.parity
@pytest.mark.parametrize("wrong", ["probability", "groups", "sampling"])
def test_regularization_conversion_checks_nonparameter_semantics(wrong):
    source = _source("equiformer_v3")["drop"].EquivariantDropout(2, 2, 0.3)
    options = {
        "probability": dict(probability=0.2),
        "groups": dict(probability=0.3, sharing="all"),
        "sampling": dict(probability=0.3, sampling="graph"),
    }[wrong]
    target = spherical_dropout(SphericalLayout(2, 2), 3, **options)
    with pytest.raises(ConversionError):
        convert_regularization(source, target, kind="degree")


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["path", "node", "graph"])
def test_compile_mask_injection_and_rng_sampling_cuda(kind, dtype):
    torch.compiler.reset()
    x = torch.randn(8, 9, 3, dtype=dtype, device="cuda", requires_grad=True)
    batch = torch.tensor([0, 0, 2, 2, 2, 4, 4, 4], device="cuda")
    if kind == "path":
        model = GraphDropPath(0.3).cuda()
        mask = model.sample_mask(x, 5)

        def call(value, realized):
            return model(value, batch, 5, mask=realized)

        def sample(value):
            return model.sample_mask(value, 5)
    else:
        model = spherical_dropout(
            SphericalLayout(2, 2),
            3,
            0.3,
            sampling="graph" if kind == "graph" else "node",
        ).cuda()
        count = 5 if kind == "graph" else None
        mask = model.sample_mask(x, num_graphs=count)

        def call(value, realized):
            return model(
                value,
                mask=realized,
                **(dict(batch=batch, num_graphs=5) if kind == "graph" else {}),
            )

        def sample(value):
            return model.sample_mask(value, num_graphs=count)

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x, mask)
    a, b = compiled(x, mask), call(x, mask)
    _compare(a, b, "compiled injected mask")
    ga = torch.autograd.grad(a.square().sum(), x)[0]
    gb = torch.autograd.grad(b.square().sum(), x)[0]
    _compare(ga, gb, "compiled dropout gradient")
    draw = torch.compile(sample, fullgraph=True, dynamic=False)
    realized = draw(x)
    assert realized.shape == mask.shape and torch.isfinite(realized).all()
    assert torch.all(
        (realized == 0) | torch.isclose(realized, torch.full_like(realized, 1 / 0.7))
    )


@pytest.mark.parity
@pytest.mark.parametrize("family", ["equiformer_v2", "equiformer_v3"])
def test_actual_whole_network_training_regularization(family, dtype, device, m_share_rad=None):
    return verify_actual_whole_network_training_regularization(family, dtype, device, m_share_rad)


@pytest.mark.parity
@pytest.mark.parametrize("order", ["l_major", "m_block", "m_negative"])
@pytest.mark.parametrize("sharing", ["all", "degree", "degree_offset"])
def test_local_so2_nonuniform_masks(order, sharing, dtype, device):
    plan = SphericalLayout(2, 1, order=order, multiplicities=(2, 3, 1))
    model = spherical_dropout(plan, 3, 0.3, sharing=sharing).to(device)
    x = torch.randn(5, plan.dim, 3, dtype=dtype, device=device)
    mask = model.sample_mask(x)
    permutation = torch.tensor(plan.component_order, device=device)
    inverse = torch.tensor(plan.inverse_component_order, device=device)

    def rotate(value):
        canonical = value.index_select(1, inverse)
        return symmetry.rotate_so2(canonical, plan.so2_irreps).index_select(
            1, permutation
        )

    _compare(
        model(rotate(x), mask=mask),
        rotate(model(x, mask=mask)),
        "local SO2 mask action",
    )
    first = x.detach().requires_grad_(True)
    second = rotate(x).detach().requires_grad_(True)
    a = torch.autograd.grad(
        model(first, mask=mask).square().sum(), first, create_graph=True
    )[0]
    b = torch.autograd.grad(
        model(second, mask=mask).square().sum(), second, create_graph=True
    )[0]
    _compare(rotate(a), b, "local SO2 gradient action")
    direction = torch.randn_like(x)
    ha = torch.autograd.grad((a * direction).sum(), first)[0]
    hb = torch.autograd.grad((b * rotate(direction)).sum(), second)[0]
    _compare(rotate(ha), hb, "local SO2 HVP action", second=True)


@pytest.mark.parity
@pytest.mark.parametrize("family", ["equiformer_v2", "equiformer_v3"])
def test_residual_output_channels_have_separate_declared_masks(family, dtype, device):
    utils = importlib.import_module("equitorch.tests.utils." + family)
    cfg = utils.default_cfg(drop_path_rate=0.3, proj_drop=0.25)
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    converter = importlib.import_module("equitorch.convert.models." + family)
    converter.convert_weights(source, target)
    package = importlib.import_module("equitorch.nn.models." + family)
    common = dict(
        attn_hidden_channels=8,
        num_heads=2,
        attn_alpha_channels=4,
        attn_value_channels=4,
        ffn_hidden_channels=16,
        max_num_elements=90,
        edge_channels_list=[8, 8, 8],
        drop_path_rate=0.3,
        proj_drop=0.25,
    )
    with utils.default_dtype(dtype):
        block = (
            package.TransBlockV2(
                sphere_channels=8,
                output_channels=5,
                lmax_list=[2],
                mmax_list=[1],
                coefficient_layout=target.coefficient_layout,
                **common,
            )
            if family == "equiformer_v2"
            else package.TransBlockV3(
                num_in_channels=8, num_out_channels=5, lmax=2, mmax=1, **common
            )
        ).to(device)
    # Both native calls declare their own channel width. The original reuses a
    # dynamically sized dropout; its actual two-call RNG sequence is preserved.
    output_drop = block.ffn_proj_drop
    assert block.proj_drop.layout.channels == 8 and output_drop.layout.channels == 5
    x = torch.randn(6, 9, 8, dtype=dtype, device=device, requires_grad=True)
    y = torch.randn(6, 9, 5, dtype=dtype, device=device, requires_grad=True)
    batch = torch.tensor([0, 0, 0, 1, 1, 1], device=device)
    ref_drop = source.blocks[0].proj_drop

    def original(value):
        first = ref_drop(value, batch) if family == "equiformer_v2" else ref_drop(value)
        last = ref_drop(y, batch) if family == "equiformer_v2" else ref_drop(y)
        return torch.cat((first, last), -1)

    def native(value):
        return torch.cat((block.proj_drop(value), output_drop(y)), -1)

    _paired(original, native, x)
