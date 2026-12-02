"""Low-rank export preserves operators while resolving effective-weight aliases.

Global SO(3) coefficients transform on m; local SO(2) coefficients transform
on their paired component axis. Focus/channel axes and base/factor coordinates
are invariant. Scalar norm objectives have covariant input gradients/HVPs.
Before export, source parameter comparisons retain full Frobenius coordinates;
after export the parameter space changes, so source comparisons cover values
and input derivatives. Compiled parameter checks use the new native coordinates.
Real SeZM forward methods remain unchanged.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert.models.dpa4 import (
    from_reference,
    map_spherical_linear,
    map_local_linear,
    _constants,
)
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn import merge_low_rank, parametrize_low_rank
from equitorch.nn.low_rank import low_rank_adapter
from equitorch.tests.utils.low_rank_unification_helpers import _linear
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _base_coordinates(module, kind):
    return (
        [(module, "weight")]
        if kind == "SO3"
        else [
            (module, "weight_m0"),
            *[(module.weight_m, str(i)) for i in range(len(module.weight_m))],
        ]
    )


def _factor_coordinates(module, kind):
    return (
        [(module, "A_by_l"), (module, "B_by_l")]
        if kind == "SO3"
        else [
            (module, "A_m0"),
            (module, "B_m0"),
            *[(module.A_m, str(i)) for i in range(len(module.A_m))],
            *[(module.B_m, str(i)) for i in range(len(module.B_m))],
        ]
    )


def _link(left, right):
    for (owner, name), (other, key) in zip(left, right):
        setattr(other, key, getattr(owner, name))


def _pair(kind, profile, dtype, device):
    a, b = [_linear(kind, 2, 1, 2, 2, True, dtype, device) for _ in range(2)]
    base_a, base_b = [_base_coordinates(value, kind) for value in (a, b)]
    factor_a, factor_b = [_factor_coordinates(value, kind) for value in (a, b)]
    if profile in ("base", "complete", "scale"):
        _link(base_a, base_b)
    if profile in ("factors", "complete", "scale"):
        _link(factor_a, factor_b)
    if profile == "scale":
        b.scaling *= 2
    if profile == "equal_values":
        with torch.no_grad():
            for (owner, name), (other, key) in zip(
                base_a + factor_a, base_b + factor_b
            ):
                getattr(other, key).copy_(getattr(owner, name))
    # A plain source projection uses the very same unadapted base coordinates.
    plain = a.merge_into_base().to(device)
    _link(base_a, _base_coordinates(plain, kind))
    source = nn.ModuleList([a, b, plain])
    modules, coordinates = [], {}
    for original in source:
        native, report = from_reference(original)
        # Restore registered coordinate aliases using the actual executable maps.
        # All three projections have identical layouts within this family.
        for transform in report.transforms:
            if len(transform.sources) != 1:
                continue
            key = transform.sources[0]
            if report.source[key].trainable is None:
                continue
            parameter = original.get_parameter(key)
            path, _, member = transform.target.rpartition(".")
            owner = native.get_submodule(path)
            if id(parameter) in coordinates:
                shared = coordinates[id(parameter)]
                assert shared.shape == getattr(owner, member).shape
                setattr(owner, member, shared)
            else:
                coordinates[id(parameter)] = getattr(owner, member)
        modules.append(native)
    target = nn.ModuleList(modules)
    session = ConversionSession(source, target)
    with session.planning():
        for original, native in zip(source, target):
            (map_spherical_linear if kind == "SO3" else map_local_linear)(
                session, original, native
            )
    report = session.finish(source_constant=_constants, target_constant=_constants)
    assert report.complete
    return source, target, report


def _outputs(modules, values, kind, *, original=False):
    return tuple(
        module(values.transpose(1, 2)).transpose(1, 2)
        if original and kind == "SO2"
        else module(values)
        for module in modules
    )


def _loss(outputs):
    return sum(
        (index + 1)
        * (
            (value.new_tensor(0.1) * value.square().sum()).sin()
            + value.new_tensor(0.02) * value.square().sum()
        )
        for index, value in enumerate(outputs)
    )


def _derivatives(modules, x, directions, kind, *, original=False):
    outputs = _outputs(modules, x, kind, original=original)
    gradient = torch.autograd.grad(_loss(outputs), x, create_graph=True)[0]
    hvps = [
        torch.autograd.grad((gradient * direction).sum(), x, retain_graph=True)[0]
        for direction in directions
    ]
    return outputs, gradient, hvps


def _compare_derivatives(expected, actual):
    for a, b in zip(expected[0], actual[0]):
        _compare(a, b, "alias-aware low-rank output", representation_axes=(-3,))
    _compare(
        expected[1],
        actual[1],
        "alias-aware low-rank gradient",
        representation_axes=(-3,),
    )
    for a, b in zip(expected[2], actual[2]):
        _compare(
            a, b, "alias-aware low-rank HVP", second=True, representation_axes=(-3,)
        )


def _merged_weight_groups(modules, kind):
    return (
        [[module.weight for module in modules]]
        if kind == "SO3"
        else zip(*(module.parts for module in modules))
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["SO3", "SO2"])
@pytest.mark.parametrize(
    "profile", ["base", "complete", "factors", "equal_values", "scale"]
)
def test_actual_source_shared_coordinates_and_copy_inplace_merge(
    kind, profile, dtype, device
):
    source, target, report = _pair(kind, profile, dtype, device)
    x = torch.randn(
        4, 9 if kind == "SO3" else 7, 2, 3, dtype=dtype, device=device
    ).requires_grad_()
    directions = [torch.randn_like(x) for _ in range(3)]
    expected = _derivatives(source, x, directions, kind, original=True)
    _compare_derivatives(expected, _derivatives(target, x, directions, kind))
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: _loss(_outputs(m, v, kind, original=True)),
        target_objective=lambda m, v: _loss(_outputs(m, v, kind)),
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
    saved = copy.deepcopy(target.state_dict())
    for inplace in (False, True):
        current = copy.deepcopy(target) if inplace else target
        exported = merge_low_rank(current, inplace=inplace)
        assert (exported is current) == inplace
        _compare_derivatives(expected, _derivatives(exported, x, directions, kind))
        assert not any("parametrizations" in key for key in exported.state_dict())
        for weights in _merged_weight_groups(exported, kind):
            assert (weights[0] is weights[1]) == (profile == "complete")
            assert weights[0] is not weights[2]
        assert all(
            torch.equal(value, target.state_dict()[key]) for key, value in saved.items()
        )
        # Removing a property from a copied parametrized class must not break
        # the still-live original tree.
        _compare_derivatives(expected, _derivatives(target, x, directions, kind))


def _dense_tree(dtype, device):
    a, b, plain = [
        nn.Linear(3, 4, bias=False, dtype=dtype, device=device) for _ in range(3)
    ]
    b.weight = plain.weight = a.weight
    for module in (a, b):
        adapter = parametrize_low_rank(
            module, "weight", input_size=3, output_shape=(4,), rank=2
        )
        with torch.no_grad():
            adapter.B.normal_(std=0.2)
    return nn.ModuleList([a, b, plain, a])


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.parametrize("trainable", [None, False, True])
def test_merge_policy_preserves_plain_alias_module_alias_and_rng(
    trainable, dtype, device
):
    tree = _dense_tree(dtype, device)
    base = tree[2].weight.detach().clone()
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    result = merge_low_rank(tree, inplace=True, trainable=trainable)
    assert result[0] is result[3]
    assert result[0].weight is not result[1].weight
    assert torch.equal(result[2].weight, base)
    assert not result[2].weight.requires_grad
    assert result[0].weight.requires_grad == bool(trainable)
    assert result[1].weight.requires_grad == bool(trainable)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    if cuda_rng is not None:
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())


@pytest.mark.contract
@pytest.mark.parametrize("problem", ["nonfinite", "inplace", "trainable"])
def test_invalid_merge_preserves_all_weights_and_parametrizations(problem):
    tree = _dense_tree(torch.float64, "cpu")
    kwargs = dict(inplace=True)
    if problem == "nonfinite":
        with torch.no_grad():
            low_rank_adapter(tree[1], "weight").B[0, 0] = float("inf")
    elif problem == "inplace":
        kwargs["inplace"] = "yes"
    else:
        kwargs["trainable"] = 1
    saved = copy.deepcopy(tree.state_dict())
    with pytest.raises((TypeError, ValueError)):
        merge_low_rank(tree, **kwargs)
    assert low_rank_adapter(tree[0], "weight") is not None
    assert low_rank_adapter(tree[1], "weight") is not None
    assert all(
        torch.equal(value, tree.state_dict()[key]) for key, value in saved.items()
    )


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["SO3", "SO2"])
@pytest.mark.parametrize("profile", ["base", "complete"])
def test_merged_aliases_cuda_move_reload_compile_and_input_hvps(kind, profile, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _ = _pair(kind, profile, dtype, "cuda")
    merged = merge_low_rank(target, trainable=True)
    restored = merge_low_rank(target, trainable=True).to(
        device="cpu", dtype=torch.float64
    )
    restored.load_state_dict(merged.state_dict())
    restored.to(device="cuda", dtype=dtype)
    for weights in _merged_weight_groups(restored, kind):
        assert (weights[0] is weights[1]) == (profile == "complete")
        assert weights[0] is not weights[2] and not weights[2].requires_grad
    x = torch.randn(
        4, 9 if kind == "SO3" else 7, 2, 3, dtype=dtype, device="cuda"
    ).requires_grad_()
    compiled = torch.compile(
        lambda values: _outputs(restored, values, kind), fullgraph=True
    )
    expected = _outputs(source, x, kind, original=True)
    actual = compiled(x)
    for a, b in zip(expected, actual):
        _compare(a, b, "compiled alias-aware merge output", representation_axes=(-3,))
    variables = (x,) + tuple(p for p in merged.parameters() if p.requires_grad)
    restored_variables = (x,) + tuple(
        p for p in restored.parameters() if p.requires_grad
    )
    gradients = torch.autograd.grad(_loss(_outputs(merged, x, kind)), variables)
    compiled_gradients = torch.autograd.grad(_loss(actual), restored_variables)
    for index, (a, b) in enumerate(zip(gradients, compiled_gradients)):
        _compare(
            a,
            b,
            "compiled alias-aware merge gradient",
            representation_axes=(-3,) if index == 0 else tuple(range(a.ndim)),
        )

    def materialized(values, direction):
        return torch.func.jvp(
            torch.func.grad(lambda value: _loss(_outputs(restored, value, kind))),
            (values,),
            (direction,),
        )[1]

    compiled_hvp = torch.compile(materialized, fullgraph=True)
    source_gradient = torch.autograd.grad(_loss(expected), x, create_graph=True)[0]
    for _ in range(3):
        direction = torch.randn_like(x)
        reference_hvp = torch.autograd.grad(
            (source_gradient * direction).sum(), x, retain_graph=True
        )[0]
        _compare(
            reference_hvp,
            compiled_hvp(x, direction),
            "compiled alias-aware merge HVP",
            second=True,
            representation_axes=(-3,),
        )


@pytest.mark.contract
def test_alias_merge_invalidates_only_the_exported_execution_cache():
    class CachedTree(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = _dense_tree(torch.float64, "cpu")
            self.cache = "compiled handle"
            self.clears = 0

        def clear_execution_cache(self):
            self.cache = None
            self.clears += 1

    tree = CachedTree()
    exported = merge_low_rank(tree)
    assert exported.cache is None and exported.clears == 1
    assert tree.cache == "compiled handle" and tree.clears == 0
    merge_low_rank(tree, inplace=True)
    assert tree.cache is None and tree.clears == 1
