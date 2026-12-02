"""CG path/copy plans and shared graph TP products vs original e3nn.

Inputs, outputs, their gradients and Hessian axes carry the declared O(3)/SO(3)
representations; path weights and graph indices are invariant. Source/receiver
permutations relabel graph nodes. Scalar losses are squared representation norms;
all representation comparisons use L2 and preserve independent channels.
"""

import math
import pytest
import torch
from equitorch import Irreps, ChanneledIrreps, FullTensorProduct
from equitorch.irreps import TensorProductPlan
from equitorch.irreps.layout import TransposeIrrepsLayout
from equitorch.nn.message_passing import TensorProductMessage
from equitorch.convert.modules.tensor_product import ChannelwiseTPConversionPlan
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils import symmetry

dtype = symmetry.dtype
device = symmetry.device


def _compare(a, b, *, name="product", second=False):
    double = a.dtype == torch.float64
    return compare_tensor(
        a,
        b,
        representation_axes=(-2,) if a.ndim >= 3 else (-1,),
        atol=(1e-8 if second else 1e-10) if double else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8) if double else (1e-3 if second else 1e-4),
        name=name,
    )


def _reference_full(node, attrs):
    from e3nn import o3

    return o3.FullTensorProduct(
        str(Irreps([(mul * node.num_channels, ir) for mul, ir in node.irreps])),
        str(attrs),
    )


def _full_reference_value(ref, plan, a, b, C):
    true1 = Irreps([(mul * C, ir) for mul, ir in plan.irreps_in1])
    first = TransposeIrrepsLayout(true1, device=a.device).ir_mul_to_mul_ir(a.flatten(-2))
    second = TransposeIrrepsLayout(plan.irreps_in2, device=a.device).ir_mul_to_mul_ir(b)
    raw = ref(first, second)
    pieces = {}
    for i, j, k in plan.paths:
        out = plan.output_blocks[k][1]
        matching = [
            ins
            for ins in ref.instructions
            if ins.i_in1 == i
            and ins.i_in2 == j
            and str(ref.irreps_out[ins.i_out][1]) == str(out)
        ]
        assert len(matching) == 1
        block = raw[..., ref.irreps_out.slices()[matching[0].i_out]]
        mu, nu = plan.irreps_in1[i][0], plan.irreps_in2[j][0]
        value = (
            block.reshape(a.shape[0], mu, C, nu, out.dim)
            .permute(0, 4, 1, 3, 2)
            .reshape(a.shape[0], out.dim, mu * nu, C)
        )
        pieces.setdefault(out, []).append(value)
    return torch.cat(
        [torch.cat(pieces[ir], dim=-2).flatten(-3, -2) for _, ir in plan.irreps_out],
        dim=-2,
    )


@pytest.mark.parity
@pytest.mark.parametrize("parity", [False, True])
def test_full_product_explicit_nontrivial_copies(parity, dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    first = Irreps("2x0e+4x1o" if parity else "2x0+4x1")
    attrs = Irreps("2x0e+3x1o" if parity else "2x0+3x1")
    C = 3  # deliberately below gcd of the true input multiplicities
    spec = ChanneledIrreps(first, C)
    with default_dtype(dtype):
        target = FullTensorProduct(spec, attrs, mode="u1u").to(device)
        if parity:
            ref = _reference_full(spec, attrs).to(device)
        else:
            # e3nn only labels O(3); all-even labels are the same SO(3) CG algebra.
            from e3nn import o3

            ref = o3.FullTensorProduct(
                o3.Irreps([(mul * C, (ir.l, 1)) for mul, ir in first]),
                o3.Irreps([(mul, (ir.l, 1)) for mul, ir in attrs]),
            ).to(device)
    assert target.C == C and target.plan.output_layout.num_copies > target.num_paths
    x = torch.randn(4, first.dim, C, dtype=dtype, device=device)
    y = torch.randn(4, attrs.dim, dtype=dtype, device=device)
    # For SO(3), match reference label parity through equivalent all-even labels.
    if not parity:
        reference_plan = TensorProductPlan(
            Irreps([(mul, (ir.l, 1)) for mul, ir in first]),
            Irreps([(mul, (ir.l, 1)) for mul, ir in attrs]),
            mode="u1u",
            channels=C,
        )
    else:
        reference_plan = target.plan
    values, derivatives, curvatures = [], [], []
    vx, vy = torch.randn_like(x), torch.randn_like(y)
    for call in (
        lambda a, b: _full_reference_value(ref, reference_plan, a, b, C),
        target,
    ):
        a = x.detach().requires_grad_()
        b = y.detach().requires_grad_()
        output = call(a, b)
        values.append(output)
        first_grad = torch.autograd.grad(
            output.square().sum(), (a, b), create_graph=True
        )
        second_grad = torch.autograd.grad(
            (first_grad[0] * vx).sum() + (first_grad[1] * vy).sum(), (a, b)
        )
        derivatives.append(first_grad)
        curvatures.append(second_grad)
    _compare(*values)
    for i in range(2):
        _compare(derivatives[0][i], derivatives[1][i], name="input derivative")
        _compare(curvatures[0][i], curvatures[1][i], name="joint HVP", second=True)


@pytest.mark.parity
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_path_normalization_metadata_matches_original_instructions(mode, dtype):
    from e3nn import o3
    from equitorch.tests.utils.allegro import default_dtype

    first = Irreps("2x0e+2x1o")
    second = Irreps("1x0e+1x1o")
    out = Irreps("2x0e+2x1o+1x2e")
    plan = TensorProductPlan(first, second, out, mode=mode, channels=3)

    def segments(base, channels):
        return o3.Irreps(
            [(channels, (ir.l, ir.p)) for mul, ir in base for _ in range(mul)]
        )

    with default_dtype(dtype):
        source = o3.TensorProduct(
            segments(first, 3),
            segments(second, 1 if mode == "u1u" else 3),
            segments(out, 1 if mode == "uu1" else 3),
            [
                (*path, {"uuu": "uuu", "u1u": "uvu", "uu1": "uuw"}[mode], True)
                for path in plan.weight_paths
            ],
            internal_weights=False,
            shared_weights=False,
        )
    assert len(source.instructions) == len(plan.copy_paths)
    for instruction, path in zip(source.instructions, plan.copy_paths):
        assert math.isclose(instruction.path_weight, path.wigner3j_scale, rel_tol=1e-14)
        assert math.isclose(
            path.component_scale * math.sqrt(path.irreps[2].dim),
            path.wigner3j_scale,
            rel_tol=1e-14,
        )


@pytest.mark.parity
@pytest.mark.parametrize("problem", ["duplicate", "index", "parity", "empty"])
def test_invalid_path_selection_rejects_before_backend(problem):
    paths = {
        "duplicate": [(0, 0, 0), (0, 0, 0)],
        "index": [(3, 0, 0)],
        "parity": [(0, 0, 1)],
        "empty": [],
    }[problem]
    with pytest.raises(ValueError):
        TensorProductPlan("1x0e", "1x0e", "1x0e+1x1o", paths=paths)


@pytest.mark.parity
@pytest.mark.parametrize("empty", [False, True])
@pytest.mark.parametrize("normalize", [None, "weighted_avg"])
def test_graph_message_gather_scatter_and_external_gradients(
    empty, normalize, dtype, device
):
    from equitorch.tests.utils.allegro import default_dtype

    nodes = ChanneledIrreps(Irreps("1x0e+1x1o"), 3)
    attrs = Irreps("1x0e+1x1o")
    with default_dtype(dtype):
        target = TensorProductMessage(nodes, attrs, normalize=normalize).to(device)
        ref = _reference_full(nodes, attrs).to(device)
    full_plan = TensorProductPlan(nodes.irreps, attrs, mode="u1u", channels=3)
    N, E = 5, 0 if empty else 7
    src = torch.tensor([0, 1, 2, 1, 4, 3, 0], device=device)[:E]
    dst = torch.tensor([1, 2, 0, 3, 2, 1, 4], device=device)[:E]
    x = torch.randn(N, nodes.irreps.dim * 3, dtype=dtype, device=device)
    attributes = torch.randn(E, attrs.dim, dtype=dtype, device=device)
    weights = torch.randn(E, target.weight_numel, dtype=dtype, device=device)
    edge_scale = torch.rand(E, dtype=dtype, device=device) + 0.1
    output_columns = torch.tensor(
        [target.plan.weight_paths.index(path) for path in full_plan.weight_paths],
        device=device,
    )
    output_weights = weights.unflatten(-1, (len(full_plan.copy_paths), 3)).index_select(
        1, output_columns
    )
    source_products = _full_reference_value(
        ref, full_plan, x[src].unflatten(-1, (nodes.irreps.dim, 3)), attributes, 3
    )
    source_blocks = []
    offset = 0
    copy = 0
    for mu, ir in target.plan.irreps_out:
        block = source_products[:, offset : offset + mu * ir.dim].unflatten(
            -2, (ir.dim, mu)
        )
        source_blocks.append(
            (
                block
                * output_weights[:, None, copy : copy + mu]
            ).flatten(-3)
        )
        offset += mu * ir.dim
        copy += mu
    messages = torch.cat(source_blocks, dim=-1)
    expected = torch.zeros(
        N, target.output_irreps.dim, dtype=dtype, device=device
    ).index_add(0, dst, messages * edge_scale[:, None])
    if normalize == "weighted_avg":
        degree = edge_scale.new_zeros(N).index_add(0, dst, edge_scale)
        expected = expected / degree.clamp_min(1)[:, None]
    actual = target(
        x, attributes, weights, edge_src=src, edge_dst=dst, num_nodes=N,
        edge_scale=edge_scale,
    )
    _compare(
        actual.unflatten(-1, (target.plan.irreps_out.dim, 3)),
        expected.unflatten(-1, (target.plan.irreps_out.dim, 3)),
        name="graph aggregation",
    )
    a = x.detach().requires_grad_()
    b = attributes.detach().requires_grad_()
    w = weights.detach().requires_grad_()
    scale = edge_scale.detach().requires_grad_()
    result = target(
        a, b, w, edge_src=src, edge_dst=dst, num_nodes=N, edge_scale=scale
    )
    gradients = torch.autograd.grad(
        result.square().sum(), (a, b, w, scale), create_graph=True
    )
    assert all(torch.isfinite(value).all() for value in gradients)
    if not empty:
        mixed = torch.autograd.grad(gradients[0].sum(), w)[0]
        assert torch.linalg.vector_norm(mixed) > 0
    else:
        torch.testing.assert_close(gradients[0], torch.zeros_like(a))


@pytest.mark.parity
def test_unsorted_source_instructions_head_bias_and_consuming_linear(dtype, device):
    from e3nn import o3
    from torch import nn
    from equitorch.core import PerIrrepLinear
    from equitorch.convert.modules.linear import LinearConversionPlan
    from equitorch.tests.utils.allegro import default_dtype

    # Deliberately noncanonical mixed-parity source blocks and unequal copies.
    source_in = o3.Irreps("6x1o+4x0e+2x1e")
    source_attr = o3.Irreps("1x0e+1x1o")
    outputs = []
    instructions = []
    for i, (mu, left) in enumerate(source_in):
        for j, (_, right) in enumerate(source_attr):
            for out in left * right:
                k = len(outputs)
                outputs.append((mu, out))
                instructions.append((i, j, k, "uvu", True))
    sorted_out, permutation, _ = o3.Irreps(outputs).sort()
    instructions = [
        (i, j, permutation[k], mode, weighted)
        for i, j, k, mode, weighted in instructions
    ]
    native_in = Irreps(str(source_in))
    attrs = Irreps(str(source_attr))
    C = 2
    node = ChanneledIrreps(Irreps([(mu // C, ir) for mu, ir in native_in]), C)
    output_ir = Irreps("4x0e+3x1o")
    with default_dtype(dtype):
        ref = nn.Module()
        ref.tp = o3.TensorProduct(
            source_in,
            source_attr,
            sorted_out,
            instructions,
            internal_weights=False,
            shared_weights=False,
        )
        ref.head = nn.Linear(5, ref.tp.weight_numel)
        ref.linear = o3.Linear(sorted_out.simplify(), str(output_ir))
        target = nn.Module()
        target.message = TensorProductMessage(node, attrs)
        target.head = nn.Linear(5, target.message.weight_numel)
        target.linear = PerIrrepLinear(
            target.message.output_irreps, output_ir, bias=False, channel_normalize=True
        )
    ref.to(device)
    target.to(device)
    path_map = ChannelwiseTPConversionPlan(ref.tp, target.message)
    assert path_map.weight_indices != tuple(range(path_map.weight_numel))
    linear_map = LinearConversionPlan(
        ref.linear, target.linear, input_copy_order=path_map.input_copy_order
    )
    session = ConversionSession(ref, target)
    session.add(
        "head.weight",
        "head.weight",
        operation="actual path head rows",
        transform=lambda value: path_map(value.T).T,
    )
    session.add(
        "head.bias", "head.bias", operation="actual path head bias", transform=path_map
    )
    session.add(
        "linear.weight",
        "linear.weights",
        operation="actual output-copy consuming linear",
        transform=linear_map,
    )
    conversion = session.finish(
        source_constant=lambda _: "Reference CG coefficients",
        target_constant=lambda _: "Canonical CG coefficients",
    )
    N, E = 4, 6
    src = torch.tensor([0, 1, 2, 1, 3, 0], device=device)
    dst = torch.tensor([1, 2, 0, 3, 1, 2], device=device)
    embedding = torch.randn(E, 5, dtype=dtype, device=device)
    attr = torch.randn(E, attrs.dim, dtype=dtype, device=device)
    x = torch.randn(N, native_in.dim, dtype=dtype, device=device)
    input_slices = {
        str(ir): part for (_, ir), part in zip(native_in, native_in.slices())
    }

    def source_forward(model, value):
        parts = []
        for mu, ir in source_in:
            block = (
                value[..., input_slices[str(ir)]]
                .reshape(N, ir.dim, mu)
                .transpose(-1, -2)
                .flatten(-2)
            )
            parts.append(block)
        features = torch.cat(parts, dim=-1)
        messages = model.tp(features[src], attr, model.head(embedding))
        reduced = messages.new_zeros((N, model.tp.irreps_out.dim)).index_add(
            0, dst, messages
        )
        raw = model.linear(reduced)
        return TransposeIrrepsLayout(output_ir, device=value.device).mul_ir_to_ir_mul(raw)

    def target_forward(model, value):
        return model.linear(
            model.message(
                value,
                attr,
                model.head(embedding),
                edge_src=src,
                edge_dst=dst,
                num_nodes=N,
            )
        )

    _compare(
        source_forward(ref, x),
        target_forward(target, x),
        name="unsorted nonuniform convolution",
    )
    check = parameter_gradient_check(
        conversion,
        ref,
        target,
        reference_objective=lambda model, value: (
            source_forward(model, value).square().sum()
        ),
        target_objective=lambda model, value: (
            target_forward(model, value).square().sum()
        ),
        variable=x,
    )
    assert check()
    derivatives = []
    tangent = torch.randn_like(x)
    for call in (
        lambda value: source_forward(ref, value),
        lambda value: target_forward(target, value),
    ):
        value = x.detach().requires_grad_()
        first = torch.autograd.grad(
            call(value).square().sum(), value, create_graph=True
        )[0]
        second = torch.autograd.grad((first * tangent).sum(), value)[0]
        derivatives.append((first, second))
    for index in range(2):
        _compare(
            derivatives[0][index],
            derivatives[1][index],
            name="graph input derivatives",
            second=True,
        )


@pytest.mark.parity
def test_message_group_actions_node_edge_permutations_and_gradients(dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    nodes = ChanneledIrreps(Irreps("1x0e+1x1o"), 3)
    attrs = Irreps("1x0e+1x1o")
    with default_dtype(dtype):
        layer = TensorProductMessage(nodes, attrs).to(device)
    N, E = 4, 6
    src = torch.tensor([0, 1, 2, 1, 3, 0], device=device)
    dst = torch.tensor([1, 2, 0, 3, 1, 2], device=device)
    x = torch.randn(N, nodes.irreps.dim * 3, dtype=dtype, device=device)
    a = torch.randn(E, attrs.dim, dtype=dtype, device=device)
    w = torch.randn(E, layer.weight_numel, dtype=dtype, device=device)

    def call(value, attributes, weights):
        return layer(
            value, attributes, weights, edge_src=src, edge_dst=dst, num_nodes=N
        )

    out = call(x, a, w).unflatten(-1, (layer.plan.irreps_out.dim, 3))
    for improper in (False, True):
        rx = symmetry.rotate_features(
            x.unflatten(-1, (nodes.irreps.dim, 3)), nodes.irreps, improper=improper
        ).flatten(-2)
        ra = symmetry.rotate_features(a, attrs, improper=improper)
        changed = call(rx, ra, w).unflatten(-1, (layer.plan.irreps_out.dim, 3))
        _compare(
            changed,
            symmetry.rotate_features(out, layer.plan.irreps_out, improper=improper),
            name="O3 graph equivariance",
        )
        gradients = []
        for value, attributes in ((x, a), (rx, ra)):
            z = value.detach().requires_grad_()
            b = attributes.detach().requires_grad_()
            weight = w.detach().requires_grad_()
            gradients.append(
                torch.autograd.grad(call(z, b, weight).square().sum(), (z, b, weight))
            )
        expected_x = symmetry.rotate_features(
            gradients[0][0].unflatten(-1, (nodes.irreps.dim, 3)),
            nodes.irreps,
            improper=improper,
        )
        _compare(
            gradients[1][0].unflatten(-1, (nodes.irreps.dim, 3)),
            expected_x,
            name="node gradient group action",
            second=True,
        )
        _compare(
            gradients[1][1],
            symmetry.rotate_features(gradients[0][1], attrs, improper=improper),
            name="edge gradient group action",
            second=True,
        )
        _compare(
            gradients[1][2],
            gradients[0][2],
            name="invariant gate gradient",
            second=True,
        )
    permutation = torch.tensor([2, 0, 3, 1], device=device)
    inverse = torch.argsort(permutation)
    permuted = layer(
        x[permutation], a, w, edge_src=inverse[src], edge_dst=inverse[dst], num_nodes=N
    ).unflatten(-1, (layer.plan.irreps_out.dim, 3))
    _compare(permuted, out[permutation], name="node relabeling")
    order = torch.tensor([2, 0, 4, 1, 5, 3], device=device)
    permuted = layer(
        x, a[order], w[order], edge_src=src[order], edge_dst=dst[order], num_nodes=N
    ).unflatten(-1, (layer.plan.irreps_out.dim, 3))
    _compare(permuted, out, name="edge order")
