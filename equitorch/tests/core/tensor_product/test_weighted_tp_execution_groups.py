"""三类路径的权重列不变，输入/输出和梯度按 SO(3)/O(3)/SO(2) 表示作用。

权重及其导数为不变量。比较逐表示向量最大 L2，HVP 与输入具有相同变换律。
"""

import json
from itertools import product
import pytest
import torch
from e3nn import o3

from equitorch import Irreps, SO2RealIrreps, ChanneledIrreps, TensorProduct, SO2TensorProduct
from equitorch.core._weighted_tp import GroupedWeightedTP
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.so2_tensor_product_helpers import _complex_reference
from equitorch.tests.utils.symmetry import dtype, device

_METRICS = []


@pytest.fixture(autouse=True)
def record_metrics(record_property, monkeypatch):
    monkeypatch.setenv("EQT_WEIGHTED_TP_GROUPING", "1")
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("weighted_group_metrics", json.dumps(_METRICS))


def compare(a, b, axes, name):
    double = a.dtype == torch.float64
    metric = compare_tensor(
        a,
        b,
        representation_axes=axes,
        name=name,
        atol=1e-10 if double else 1e-5,
        rtol=1e-8 if double else 1e-4,
    )
    _METRICS.append(dict(name=name, dtype=str(a.dtype), worst_l2=metric.worst_l2))


def paths_for(pattern):
    permutation = (4, 0, 5, 1, 3, 2)
    if pattern == "cartesian":
        return (2, 3, 4), list(product(range(2), range(3), range(4)))
    if pattern == "aligned":
        return (3, 3, 3), [(0, 2, 1), (1, 0, 2), (2, 1, 0)]
    if pattern == "pair_to_output":
        return (2, 3, 6), [
            (a, b, permutation[a * 3 + b]) for a, b in product(range(2), range(3))
        ]
    if pattern == "pair_to_first":
        return (6, 2, 3), [
            (permutation[b * 3 + c], b, c) for b, c in product(range(2), range(3))
        ]
    if pattern == "pair_to_second":
        return (2, 6, 3), [
            (a, permutation[a * 3 + c], c) for a, c in product(range(2), range(3))
        ]
    return (3, 3, 3), [(0, 0, 0), (0, 1, 0), (1, 0, 1)]


def reference(module, x, y, w):
    if isinstance(module, SO2TensorProduct):
        return _complex_reference(module, x, y, w)
    values = {}
    for p, path in enumerate(module.plan.copy_paths):
        blocks = [
            layout.blocks[i]
            for layout, i in zip(
                (*module.input_layouts, module.output_layout),
                (*path.input_blocks, path.output_block),
            )
        ]
        a = x[:, blocks[0].start : blocks[0].stop].unflatten(
            1, (blocks[0].irrep.dim, blocks[0].multiplicity)
        )[:, :, path.input_copies[0]]
        b = y[:, blocks[1].start : blocks[1].stop].unflatten(
            1, (blocks[1].irrep.dim, blocks[1].multiplicity)
        )[:, :, path.input_copies[1]]
        cg = (
            o3.wigner_3j(*(ir.l for ir in path.irreps), dtype=x.dtype, device=x.device)
            * path.wigner3j_scale
        )
        weights = w[..., p]
        if weights.ndim == 1:
            weights = weights.unsqueeze(0)
        if module.mode == "uuu":
            value = torch.einsum("nac,nbc,abk->nkc", a, b, cg) * weights[:, None, :]
        elif module.mode == "u1u":
            value = (
                torch.einsum("nac,nb,abk->nkc", a, b[:, :, 0], cg) * weights[:, None, :]
            )
        else:
            value = torch.einsum(
                "nac,nbc,abk,nc->nk", a, b, cg, weights.expand(x.shape[0], -1)
            ).unsqueeze(-1)
        values[path.output] = values.get(path.output, 0) + value
    zero = x.sum() * 0 + y.sum() * 0 + w.sum() * 0
    parts = []
    for block in module.output_layout.blocks:
        empty = (
            x.new_zeros(x.shape[0], block.irrep.dim, module.output_layout.channels)
            + zero
        )
        parts.append(
            torch.stack(
                [
                    values.get(i, empty)
                    for i in range(block.copy_start, block.copy_stop)
                ],
                2,
            ).flatten(1, 2)
        )
    return torch.cat(parts, 1)


def build(kind, mode, sizes, paths, *, internal_weights=False):
    if kind == "so2":
        group, cls = SO2RealIrreps, SO2TensorProduct
        labels = (1, 1, 0)
        copy_paths = [(*p, "dot") for p in paths]
        declarations = [group([(size, label)]) for size, label in zip(sizes, labels)]
    else:
        group, cls = Irreps, TensorProduct
        labels = (
            ((1, None), (1, None), (1, None))
            if kind == "so3"
            else ((1, -1), (1, -1), (1, 1))
        )
        declarations = [group([(size, label)]) for size, label in zip(sizes, labels)]
        copy_paths = paths
    channels = (3, 1 if mode == "u1u" else 3, 1 if mode == "uu1" else 3)
    return cls(
        *(ChanneledIrreps(ir, C) for ir, C in zip(declarations, channels)),
        mode=mode,
        copy_paths=copy_paths,
        internal_weights=internal_weights,
    )


@pytest.mark.backend
@pytest.mark.parametrize("kind", ["so3", "o3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize(
    "pattern",
    [
        "cartesian",
        "aligned",
        "pair_to_output",
        "pair_to_first",
        "pair_to_second",
        "sparse",
    ],
)
def test_weighted_patterns_preserve_values_columns_and_joint_hvps(
    kind, mode, pattern, dtype, device
):
    torch.manual_seed(1811)
    sizes, paths = paths_for(pattern)
    module = build(kind, mode, sizes, paths).to(device=device, dtype=dtype)
    assert module.plan.execution_groups[0].pattern == pattern
    assert isinstance(module.backend, GroupedWeightedTP) == (pattern != "sparse")
    if pattern != "sparse":
        assert module.backend.groups[0]._poly.operations[0][1].num_paths == 1
    # 使用显式通道声明，输入为 m,copy,C；参考逐路径使用同一公开权重列。
    a = torch.randn(2, module.input_layouts[0].dim, 3, device=device, dtype=dtype) * 0.2
    b = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device=device,
            dtype=dtype,
        )
        * 0.2
    )
    for batched in (False, True):
        x, y = (value.detach().requires_grad_() for value in (a, b))
        shape = (3, len(module.plan.copy_paths))
        w = (
            torch.randn((2, *shape) if batched else shape, device=device, dtype=dtype)
            * 0.3
        ).requires_grad_()
        first, second = reference(module, x, y, w), module(x, y, w)
        compare(first, second, (-2,), "weighted grouped forward")
        variables = (x, y, w)
        gradients = [
            torch.autograd.grad(out.square().sum(), variables, create_graph=True)
            for out in (first, second)
        ]
        for i, (expected, actual) in enumerate(zip(*gradients)):
            compare(
                expected, actual, (-2,) if i < 2 else (), "weighted grouped gradient"
            )
        directions = tuple(torch.randn_like(value) for value in variables)
        hessians = [
            torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(gs, directions)), variables
            )
            for gs in gradients
        ]
        for i, (expected, actual) in enumerate(zip(*hessians)):
            compare(
                expected, actual, (-2,) if i < 2 else (), "weighted grouped joint HVP"
            )


@pytest.mark.backend
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_mixed_dense_sparse_and_nonuniform_fans(kind, mode, dtype, device):
    torch.manual_seed(1907)
    group, cls = (
        (Irreps, TensorProduct) if kind == "so3" else (SO2RealIrreps, SO2TensorProduct)
    )
    base = group("2x0+3x1")
    out = group("3x0")
    dense = list(product(range(2), range(2), range(3)))
    sparse = [(2, 2, 0), (2, 3, 0), (3, 2, 2)]
    paths = dense + sparse
    if kind == "so2":
        paths = [(*p, "product" if p in dense else "dot") for p in paths]
    module = cls(
        ChanneledIrreps(base, 3),
        ChanneledIrreps(base, 1 if mode == "u1u" else 3),
        ChanneledIrreps(out, 1 if mode == "uu1" else 3),
        mode=mode,
        copy_paths=paths,
    ).to(device=device, dtype=dtype)
    assert [g.pattern for g in module.plan.execution_groups] == ["cartesian", "sparse"]
    if dtype == torch.float64:
        module.float().double()
        for execution in module.backend.groups:
            if execution.weight_scale is not None:
                assert torch.equal(
                    execution.weight_scale,
                    torch.tensor(execution.weight_ratios, dtype=dtype, device=device),
                )
    x = torch.randn(2, base.dim, 3, device=device, dtype=dtype) * 0.1
    y = (
        torch.randn(2, base.dim, 1 if mode == "u1u" else 3, device=device, dtype=dtype)
        * 0.1
    )
    compare(
        reference(module, x, y, module.weights),
        module(x, y),
        (-2,),
        "mixed fan normalization",
    )


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize(
    "pattern",
    ["cartesian", "aligned", "pair_to_output", "pair_to_first", "pair_to_second"],
)
def test_weighted_groups_cuda_fullgraph(kind, mode, pattern):
    torch._dynamo.reset()
    torch.manual_seed(2011)
    sizes, paths = paths_for(pattern)
    module = build(kind, mode, sizes, paths).cuda()
    x = (
        torch.randn(
            2, module.input_layouts[0].dim, 3, device="cuda", requires_grad=True
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device="cuda",
            requires_grad=True,
        )
        * 0.1
    )
    w = (
        torch.randn(
            2, 3, len(module.plan.copy_paths), device="cuda", requires_grad=True
        )
        * 0.2
    )
    expected = module(x, y, w)
    actual = torch.compile(module, fullgraph=True, dynamic=False)(x, y, w)
    compare(expected, actual, (-2,), "compiled weighted group")
    variables = (x, y, w)
    gradients = [
        torch.autograd.grad(value.square().mean(), variables)
        for value in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*gradients)):
        compare(a, b, (-2,) if i < 2 else (), "compiled weighted gradients")


@pytest.mark.backend
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_internal_weights_checkpoint_and_unused_copies(kind, mode, dtype, device):
    torch.manual_seed(2129)
    paths = [(1, 3, 4), (4, 0, 1), (5, 2, 3)]
    module = build(kind, mode, (7, 5, 6), paths, internal_weights=True).to(
        device=device, dtype=dtype
    )
    assert module.plan.execution_groups[0].pattern == "aligned"
    x = torch.randn(2, module.input_layouts[0].dim, 3, device=device, dtype=dtype) * 0.1
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device=device,
            dtype=dtype,
        )
        * 0.1
    )
    # 保留真实 Parameter 身份与公开 (C,P) 列顺序。
    with torch.no_grad():
        module.weights.mul_(0.2)
    value = module(x, y)
    expected = reference(module, x, y, module.weights)
    compare(expected, value, (-2,), "subset aligned internal")
    clone = build(kind, mode, (7, 5, 6), paths, internal_weights=True).to(
        device=device, dtype=dtype
    )
    clone.load_state_dict(module.state_dict())
    compare(value, clone(x, y), (-2,), "grouped checkpoint")


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_shared_internal_weights_float64_fullgraph(kind, mode):
    torch._dynamo.reset()
    torch.manual_seed(2213)
    sizes, paths = paths_for("pair_to_first")
    module = build(kind, mode, sizes, paths, internal_weights=True).cuda().double()
    x = (
        torch.randn(
            2,
            module.input_layouts[0].dim,
            3,
            device="cuda",
            dtype=torch.float64,
            requires_grad=True,
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device="cuda",
            dtype=torch.float64,
            requires_grad=True,
        )
        * 0.1
    )
    expected = module(x, y)
    actual = torch.compile(module, fullgraph=True, dynamic=False)(x, y)
    compare(expected, actual, (-2,), "fp64 compiled shared group")
    gradients = [
        torch.autograd.grad(value.square().mean(), (x, y, module.weights))
        for value in (expected, actual)
    ]
    for i, (first, second) in enumerate(zip(*gradients)):
        compare(
            first, second, (-2,) if i < 2 else (), "fp64 compiled internal gradients"
        )


def shared_output_module(kind, mode):
    group, cls = (
        (Irreps, TensorProduct) if kind == "so3" else (SO2RealIrreps, SO2TensorProduct)
    )
    base, out = group("2x0+3x1"), group("3x0")
    paths = list(product(range(2), range(2), range(3))) + list(
        product(range(2, 5), range(2, 5), range(3))
    )
    if kind == "so2":
        paths = [(*path, "product" if path[0] < 2 else "dot") for path in paths]
    return cls(
        ChanneledIrreps(base, 3),
        ChanneledIrreps(base, 1 if mode == "u1u" else 3),
        ChanneledIrreps(out, 1 if mode == "uu1" else 3),
        mode=mode,
        copy_paths=paths,
    )


@pytest.mark.backend
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_same_pattern_groups_share_execution_and_output_segment(
    kind, mode, dtype, device
):
    torch.manual_seed(2311)
    module = shared_output_module(kind, mode).to(device=device, dtype=dtype)
    assert len(module.backend.groups) == 2 and len(module.backend.executors) == 1
    descriptor = module.backend.executors[0]._poly.operations[0][1]
    assert descriptor.num_paths == 2 and descriptor.operands[-1].num_segments == 1
    x = (
        torch.randn(
            2,
            module.input_layouts[0].dim,
            3,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        * 0.1
    )
    expected, actual = reference(module, x, y, module.weights), module(x, y)
    compare(expected, actual, (-2,), "merged shared output")
    gradients = [
        torch.autograd.grad(value.square().sum(), (x, y, module.weights))
        for value in (expected, actual)
    ]
    for i, (first, second) in enumerate(zip(*gradients)):
        compare(first, second, (-2,) if i < 2 else (), "merged output gradient")


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_shared_output_fullgraph(kind, mode):
    torch._dynamo.reset()
    torch.manual_seed(2339)
    module = shared_output_module(kind, mode).cuda()
    x = (
        torch.randn(
            2, module.input_layouts[0].dim, 3, device="cuda", requires_grad=True
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device="cuda",
            requires_grad=True,
        )
        * 0.1
    )
    expected = module(x, y)
    actual = torch.compile(module, fullgraph=True, dynamic=False)(x, y)
    compare(expected, actual, (-2,), "compiled merged output")
    gradients = [
        torch.autograd.grad(value.square().mean(), (x, y, module.weights))
        for value in (expected, actual)
    ]
    for i, (first, second) in enumerate(zip(*gradients)):
        compare(first, second, (-2,) if i < 2 else (), "compiled merged gradient")


@pytest.mark.backend
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("cast_parameters", [False, True])
def test_bfloat16_auto_execution_and_mixed_output_routing(kind, mode, cast_parameters):
    import copy
    from equitorch.core import configure_execution

    torch.manual_seed(2503)
    sizes, paths = paths_for("aligned")
    module = build(kind, mode, sizes, paths, internal_weights=True).cuda()
    if cast_parameters:
        module.bfloat16()
    ordinary = copy.deepcopy(module)
    configure_execution(ordinary, policy="autograd")
    x = (
        torch.randn(
            2,
            module.input_layouts[0].dim,
            3,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        * 0.1
    )
    expected, actual = ordinary(x, y), module(x, y)
    assert actual.dtype == module.weights.dtype
    assert torch.isfinite(actual).all()
    if torch.cuda.get_device_capability()[0] < 8:
        assert module.backend.executors[0]._bf16_execution is not None
        assert torch.equal(expected, actual)
    variables = (x, y, module.weights)
    gradients = torch.autograd.grad(actual.float().square().mean(), variables)
    assert all(torch.isfinite(value).all() for value in gradients)


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_bfloat16_auto_fullgraph(kind, mode):
    if torch.cuda.get_device_capability()[0] < 8:
        pytest.skip("Inductor BF16 compilation requires native SM80+ support")
    torch._dynamo.reset()
    torch.manual_seed(2531)
    sizes, paths = paths_for("aligned")
    module = build(kind, mode, sizes, paths, internal_weights=True).cuda()
    x = (
        torch.randn(
            2,
            module.input_layouts[0].dim,
            3,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device="cuda",
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        * 0.1
    )
    expected = module(x, y)
    actual = torch.compile(module, fullgraph=True, dynamic=False)(x, y)
    compare_tensor(
        expected,
        actual,
        representation_axes=(-2,),
        name="BF16 compiled forward",
        atol=1e-5,
        rtol=0.032,
    )
    gradients = [
        torch.autograd.grad(value.float().square().mean(), (x, y, module.weights))
        for value in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*gradients)):
        compare_tensor(
            a,
            b,
            representation_axes=(-2,) if i < 2 else (),
            name="BF16 compiled gradient",
            atol=1e-5,
            rtol=0.032,
        )


@pytest.mark.backend
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_environment_switch_and_checkpoint_parameter_coordinates(
    kind, mode, dtype, device, monkeypatch
):
    from equitorch.tests.utils.allegro import default_dtype

    torch.manual_seed(2707)
    sizes, paths = paths_for("cartesian")
    with default_dtype(dtype):
        monkeypatch.setenv("EQT_WEIGHTED_TP_GROUPING", "1")
        enabled = build(kind, mode, sizes, paths, internal_weights=True).to(
            device=device
        )
        monkeypatch.setenv("EQT_WEIGHTED_TP_GROUPING", "0")
        disabled = build(kind, mode, sizes, paths, internal_weights=True).to(
            device=device
        )
    assert enabled.grouped_execution and not disabled.grouped_execution
    assert enabled.weight_paths == disabled.weight_paths
    assert set(enabled.state_dict()) == set(disabled.state_dict())
    disabled.load_state_dict(enabled.state_dict(), strict=True)
    x = (
        torch.randn(
            2,
            enabled.input_layouts[0].dim,
            3,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            enabled.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device=device,
            dtype=dtype,
            requires_grad=True,
        )
        * 0.1
    )
    first, second = enabled(x, y), disabled(x, y)
    compare(first, second, (-2,), "environment execution switch")
    grads = [
        torch.autograd.grad(value.square().mean(), (x, y, module.weights))
        for value, module in ((first, enabled), (second, disabled))
    ]
    for i, (a, b) in enumerate(zip(*grads)):
        compare(a, b, (-2,) if i < 2 else (), "environment switch gradients")


@pytest.mark.backend
@pytest.mark.parametrize(
    "value,expected", [("true", True), ("ON", True), ("false", False), ("off", False)]
)
def test_environment_switch_spellings(value, expected, monkeypatch):
    monkeypatch.setenv("EQT_WEIGHTED_TP_GROUPING", value)
    module = build("so3", "uuu", *paths_for("aligned"))
    assert module.grouped_execution == expected


@pytest.mark.backend
def test_environment_switch_invalid_value_rejects(monkeypatch):
    monkeypatch.setenv("EQT_WEIGHTED_TP_GROUPING", "invalid")
    with pytest.raises(ValueError, match="EQT_WEIGHTED_TP_GROUPING"):
        build("so3", "uuu", *paths_for("aligned"))


@pytest.mark.backend
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("enabled", [False, True])
def test_environment_selected_backend_fullgraph(kind, mode, enabled, monkeypatch):
    torch._dynamo.reset()
    monkeypatch.setenv("EQT_WEIGHTED_TP_GROUPING", "1" if enabled else "0")
    torch.manual_seed(2801)
    module = build(kind, mode, *paths_for("cartesian"), internal_weights=True).cuda()
    assert module.grouped_execution == enabled
    x = (
        torch.randn(
            2, module.input_layouts[0].dim, 3, device="cuda", requires_grad=True
        )
        * 0.1
    )
    y = (
        torch.randn(
            2,
            module.input_layouts[1].dim,
            1 if mode == "u1u" else 3,
            device="cuda",
            requires_grad=True,
        )
        * 0.1
    )
    expected = module(x, y)
    actual = torch.compile(module, fullgraph=True, dynamic=False)(x, y)
    compare(expected, actual, (-2,), "selected backend compile")
    gradients = [
        torch.autograd.grad(value.square().mean(), (x, y, module.weights))
        for value in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*gradients)):
        compare(a, b, (-2,) if i < 2 else (), "selected backend gradients")
