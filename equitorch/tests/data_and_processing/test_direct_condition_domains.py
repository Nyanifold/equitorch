"""Explicit endpoint Z and fitting type/graph domains at direct NN entries.

Labels are discrete invariants. Fitting descriptors/conditions are invariant
scalars. Attention features transform on their global SO(3) coefficient axis.
Gradients and Hessians carry the corresponding dual actions. Source parameter
comparisons retain full Frobenius axes through the actual conversion maps.
"""

import copy

import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference
from equitorch.convert.models.equiformer_v3 import convert_attention
from equitorch.nn.models.equiformer_v3 import EquivariantGraphAttention
from equitorch.tests.utils.dpa4_fitting_helpers import _fitting
from equitorch.tests.utils.metrics import _check, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils.stochastic_contracts_helpers import _pair
from equitorch.tests.utils.equiformer_v3_layers_helpers import _wigner_pair
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("mode", ["shared", "per_type", "film"])
def test_actual_signed_fitting_types_and_three_hvps(mode, dtype, device):
    config = {"mixed_types": mode != "per_type"}
    if mode == "film":
        config.update(dim_case_embd=3, case_film_embd=True, mixed_types=False)
    source = _fitting(dtype, device, **config)
    target, report = from_reference(source)
    types = torch.tensor([[-2, -1, 0], [1, -1, -2]], device=device)
    batch = torch.arange(2, device=device).repeat_interleave(3)

    def rc(module, value):
        result = module(
            value[:, 0, 0].reshape(2, 3, 3), types, return_atomic_feature=True
        )
        return torch.cat(
            (result["energy"].reshape(6, 1), result["atomic_feature"].reshape(6, -1)),
            dim=-1,
        ).to(dtype)[:, None, None]

    def tc(module, value):
        energy, hidden = module(value[:, 0, 0], types.flatten(), batch, 2)
        return torch.cat((energy, hidden), dim=-1).to(dtype)[:, None, None]

    _check(
        source,
        target,
        report,
        torch.randn(6, 1, 1, 3, dtype=dtype, device=device),
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
    )


@pytest.mark.contract
def test_actual_fitting_conditions_with_empty_graph_and_joint_ad(dtype, device):
    source = _fitting(dtype, device, numb_fparam=2, numb_aparam=1)
    target, report = from_reference(source)
    types = torch.tensor([[0, 1, 0], [1, 0, 1]], device=device)
    batch = torch.tensor([2, 2, 2, 0, 0, 0], device=device)

    def unpack(value):
        value = value[:, 0, 0]
        return (
            value[:, :3].reshape(2, 3, 3),
            value.reshape(2, 3, 6)[:, 0, 3:5],
            value[:, 5:].reshape(2, 3, 1),
        )

    def rc(module, value):
        descriptor, frame, atomic = unpack(value)
        result = module(
            descriptor, types, fparam=frame, aparam=atomic, return_atomic_feature=True
        )
        return torch.cat(
            (result["energy"].reshape(6, 1), result["atomic_feature"].reshape(6, -1)),
            dim=-1,
        ).to(dtype)[:, None, None]

    def tc(module, value):
        descriptor, frame, atomic = unpack(value)
        frames = torch.stack((frame[1], torch.zeros_like(frame[0]), frame[0]))
        energy, hidden = module(
            descriptor.reshape(6, 3),
            types.flatten(),
            batch,
            3,
            frame=frames,
            atomic=atomic.reshape(6, 1),
        )
        return torch.cat((energy, hidden), dim=-1).to(dtype)[:, None, None]

    _check(
        source,
        target,
        report,
        torch.randn(6, 1, 1, 6, dtype=dtype, device=device),
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
    )


@pytest.mark.contract
def test_actual_prepared_endpoint_attention_and_parameter_hvps(dtype, device):
    from equitorch.tests.utils.equiformer_v3 import REF, default_dtype

    original, native, rotation = _pair(dtype, device)
    source, target = original.ga.eval(), native.ga.eval()
    report = convert_attention(source, target)
    edges = torch.tensor([[0, 1, 0, 2], [1, 2, 1, 0]], device=device)
    numbers = torch.tensor([1, 8, 6], dtype=torch.int32, device=device)
    radial = torch.randn(4, 3, dtype=dtype, device=device)
    with default_dtype(dtype):
        rotation.set_wigner(
            REF["edge_rot_mat"].init_edge_rot_mat(
                torch.randn(4, 3, dtype=dtype, device=device)
            )
        )
    order = torch.argsort(target.align.perm)
    wigner = rotation.wigner.index_select(1, order)
    inverse = rotation.wigner_inv.index_select(2, order)
    args = (numbers[edges[0]], numbers[edges[1]], radial, edges)
    _check(
        source,
        target,
        report,
        torch.randn(3, 9, 1, 4, dtype=dtype, device=device),
        reference_call=lambda m, x: m(x[:, :, 0], *args)[:, :, None],
        target_call=lambda m, x: m(x[:, :, 0], *args, wigner, inverse)[:, :, None],
        input_hvp_projections=3,
    )


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem",
    ["zero", "negative", "large", "float", "bool", "rows", "axis", "radial", "edges"],
)
def test_attention_rejects_invalid_prepared_endpoint_arrays(problem):
    module = EquivariantGraphAttention(
        1,
        1,
        1,
        1,
        1,
        1,
        0,
        0,
        max_num_elements=3,
        edge_channels_list=[1, 1],
        activation="gate",
    )
    source = torch.tensor([1, 2])
    target = torch.tensor([2, 1])
    radial = torch.randn(2, 1)
    edges = torch.tensor([[0, 1], [1, 0]])
    if problem == "zero":
        source[0] = 0
    elif problem == "negative":
        target[0] = -1
    elif problem == "large":
        target[0] = 3
    elif problem == "float":
        source = source.float()
    elif problem == "bool":
        target = target.bool()
    elif problem == "rows":
        source = source[:1]
    elif problem == "axis":
        target = target[:, None]
    elif problem == "radial":
        radial = radial[:, 0]
    else:
        edges = edges[:, :1]
    with pytest.raises((ValueError, RuntimeError)):
        module(torch.randn(2, 1, 1), source, target, radial, edges, None, None)


@pytest.mark.contract
@pytest.mark.compile
def test_prepared_attention_compiled_joint_ad_and_reload(dtype, device):
    torch._dynamo.reset()
    try:
        model = (
            EquivariantGraphAttention(
                2,
                2,
                1,
                1,
                1,
                2,
                1,
                1,
                max_num_elements=4,
                edge_channels_list=[2, 2],
                activation="gate",
            )
            .to(dtype=dtype, device=device)
            .eval()
        )
        x = torch.randn(3, 4, 2, dtype=dtype, device=device, requires_grad=True)
        source = torch.tensor([1, 2, 1, 3], dtype=torch.int32, device=device)
        target = torch.tensor([2, 3, 2, 1], dtype=torch.int32, device=device)
        radial = torch.randn(4, 2, dtype=dtype, device=device, requires_grad=True)
        edges = torch.tensor([[0, 1, 0, 2], [1, 2, 1, 0]], device=device)
        wigner, inverse = [
            value.to(dtype=dtype, device=device).requires_grad_()
            for value in _wigner_pair(4, 1, 1)
        ]
        args = (x, source, target, radial, edges, wigner, inverse)
        compiled = torch.compile(model, fullgraph=True)
        exported = torch.export.export(model, args).module()
        restored = copy.deepcopy(model)
        restored.load_state_dict(model.state_dict())
        for candidate in (compiled, exported, restored):
            expected, actual = model(*args), candidate(*args)
            _compare(
                expected,
                actual,
                "prepared attention compiled",
                representation_axes=(-2,),
            )
            variables = (x, radial, wigner, inverse)
            ga = torch.autograd.grad(
                expected.sin().sum(),
                (*variables, *model.parameters()),
                allow_unused=True,
            )
            gb = torch.autograd.grad(
                actual.sin().sum(),
                (*variables, *candidate.parameters()),
                allow_unused=True,
            )
            for a, b in zip(ga, gb):
                assert (a is None) == (b is None)
                if a is not None:
                    _compare(
                        a,
                        b,
                        "prepared attention joint AD",
                        representation_axes=tuple(range(a.ndim)),
                    )
        empty_args = (
            x,
            source[:0],
            target[:0],
            radial[:0],
            edges[:, :0],
            wigner[:0],
            inverse[:0],
        )
        expected = model(*empty_args)
        _compare(
            expected,
            compiled(*empty_args),
            "prepared attention empty edges",
            representation_axes=(-2,),
        )
    finally:
        torch._dynamo.reset()


@pytest.mark.contract
@pytest.mark.parametrize(
    "problem",
    [
        "type_float",
        "type_bool",
        "type_low",
        "type_high",
        "batch_float",
        "batch_bool",
        "batch_low",
        "batch_high",
        "graphs_float",
        "graphs_bool",
        "graphs_low",
        "frame_integer",
        "frame_rows",
        "atomic_integer",
        "atomic_rows",
        "descriptor_integer",
    ],
)
def test_fitting_rejects_invalid_label_and_condition_domains(problem):
    target, _ = from_reference(
        _fitting(torch.float32, "cpu", numb_fparam=2, numb_aparam=1)
    )
    descriptor = torch.randn(3, 3)
    types, batch, B = torch.tensor([0, 1, -1]), torch.tensor([0, 0, 0]), 2
    frame, atomic = torch.randn(2, 2), torch.randn(3, 1)
    if problem == "type_float":
        types = types.float()
    elif problem == "type_bool":
        types = types.bool()
    elif problem == "type_low":
        types[0] = -3
    elif problem == "type_high":
        types[0] = 2
    elif problem == "batch_float":
        batch = batch.float()
    elif problem == "batch_bool":
        batch = batch.bool()
    elif problem == "batch_low":
        batch[0] = -1
    elif problem == "batch_high":
        batch[0] = 2
    elif problem == "graphs_float":
        B = 2.0
    elif problem == "graphs_bool":
        B = True
    elif problem == "graphs_low":
        B = -1
    elif problem == "frame_integer":
        frame = frame.long()
    elif problem == "frame_rows":
        frame = frame[:1]
    elif problem == "atomic_integer":
        atomic = atomic.long()
    elif problem == "atomic_rows":
        atomic = atomic[:1]
    else:
        descriptor = descriptor.long()
    with pytest.raises((ValueError, RuntimeError)):
        target(descriptor, types, batch, B, frame=frame, atomic=atomic)


@pytest.mark.contract
@pytest.mark.compile
def test_fitting_signed_types_compiled_joint_ad_and_zero_graphs(dtype, device):
    torch._dynamo.reset()
    try:
        model, _ = from_reference(_fitting(dtype, device, numb_fparam=2, numb_aparam=1))
        x = torch.randn(3, 3, dtype=dtype, device=device, requires_grad=True)
        types = torch.tensor([-2, -1, 1], dtype=torch.int32, device=device)
        batch = torch.tensor([2, 0, 2], dtype=torch.int32, device=device)
        frame = torch.randn(3, 2, dtype=dtype, device=device, requires_grad=True)
        atomic = torch.randn(3, 1, dtype=dtype, device=device, requires_grad=True)
        args = (x, types, batch, 3)
        kwargs = dict(frame=frame, atomic=atomic)
        compiled = torch.compile(model, fullgraph=True)
        exported = torch.export.export(model, args, kwargs).module()
        restored = copy.deepcopy(model)
        restored.load_state_dict(model.state_dict())
        for candidate in (compiled, exported, restored):
            actual = candidate(*args, **kwargs)
            expected = model(*args, **kwargs)
            for a, b in zip(expected, actual):
                _compare(
                    a,
                    b,
                    "signed fitting compiled forward",
                    representation_axes=(),
                    comparison_dtype=model.compute_dtype,
                )
            variables = (x, frame, atomic)
            trainable = tuple(p for p in model.parameters() if p.requires_grad)
            current = tuple(p for p in candidate.parameters() if p.requires_grad)
            ga = torch.autograd.grad(
                sum(y.sin().sum() for y in expected),
                (*variables, *trainable),
                allow_unused=True,
            )
            gb = torch.autograd.grad(
                sum(y.sin().sum() for y in actual),
                (*variables, *current),
                allow_unused=True,
            )
            for a, b in zip(ga, gb):
                assert (a is None) == (b is None)
                if a is not None:
                    _compare(
                        a,
                        b,
                        "signed fitting joint AD",
                        representation_axes=tuple(range(a.ndim)),
                        comparison_dtype=model.compute_dtype,
                    )
            assert torch.equal(ga[1][1], torch.zeros_like(ga[1][1]))
        for candidate in (model, compiled):
            empty = candidate(
                x[:0], types[:0], batch[:0], 0, frame=frame[:0], atomic=atomic[:0]
            )
            assert empty[0].shape == (0, 1) and empty[1].shape == (0, 4)
    finally:
        torch._dynamo.reset()
