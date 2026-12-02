"""Actual radial modulation uses pure real gates with declared sharing.

Global degree gates are SO(3)/O(3) invariant scalars; local copy gates are SO(2)
invariants shared over cos/sin. Channels/base copies are independent. Features,
input gradients and HVPs carry their declared representation; radial inputs,
gate coefficients and parameters are invariant. Compare representation L2 and
source-coordinate parameter Frobenius with mean/worst-vector checks.
"""

import importlib
import pytest
import torch

from equitorch.irreps import SphericalLayout
from equitorch.core import SO2RealGate
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.equiformer_v2 import default_dtype

dtype, device = symmetry.dtype, symmetry.device


def _pair(framework, kind, M, dtype, device):
    L, C, out_channels = 3, 3, 4
    plan = SphericalLayout(L, M, order="m_block")
    with default_dtype(dtype):
        if framework == "equiformer_v2":
            from equitorch.tests.utils.equiformer_v2 import _REF

            source_ops, source_so3 = _REF["so2_ops"], _REF["so3"]
            native_ops = importlib.import_module("equitorch.nn.models.equiformer_v2.so2_ops")
            mapping = source_so3.CoefficientMappingModule([L], [M]).to(device)
            args = (C, out_channels, [L], [M])
        else:
            import equitorch.tests.utils.fairchem  # noqa: F401

            source_ops = importlib.import_module(
                "fairchem.core.models.uma.nn.so2_layers"
            )
            source_so3 = importlib.import_module("fairchem.core.models.uma.common.so3")
            native_ops = importlib.import_module("equitorch.nn.models.fairchem.so2_layers")
            mapping = source_so3.CoefficientMapping(L, M).to(device)
            args = (C, out_channels, L, M)
        name = "SO2_Convolution" if kind == "complex" else "SO2_Linear"
        kwargs = dict(internal_weights=False, edge_channels_list=[4, 5, 6])
        if kind == "complex":
            kwargs["extra_m0_output_channels"] = 2
        source = getattr(source_ops, name)(*args, mapping, **kwargs).to(device)
        target = getattr(native_ops, name)(*args, plan, **kwargs).to(device)
    session = ConversionSession(source, target)
    session.common()
    if kind == "complex":
        if framework == "equiformer_v2":
            session.so2_blocks(source.so2_m_conv, target.so2_m_conv)
        else:
            for old, new in zip(source.so2_m_conv, target.so2_m_conv):
                session.add(
                    session.source_name(old.fc, "weight"),
                    session.target_name(new.fc, "weights"),
                    operation="actual m-frequency complex matrix",
                    transform=lambda value: value.reshape(-1),
                )
    else:
        if M:
            session.add(
                tuple(
                    session.source_name(layer, "weight") for layer in source.so2_m_fc
                ),
                session.target_name(target.so2_m_fc, "weights"),
                operation="actual m-frequency structurally real matrices",
                transform=lambda *values: torch.cat(
                    [value.reshape(-1) for value in values]
                ),
            )
    report = session.finish(
        source_constant=lambda key: (
            "Actual fixed source mapping" if "mappingReduced." in key else None
        ),
        target_constant=lambda _: None,
    )

    def reference(module, x, radial):
        if framework == "equiformer_v2":
            values = torch.einsum("eic,ij->ejc", x, mapping.to_m)
            embedding = source_so3.SO3_Embedding(0, [L], C, x.device, x.dtype)
            embedding.set_embedding(values)
            embedding.set_lmax_mmax([L], [M])
            result = module(embedding, radial)
            if kind == "complex":
                result, extra = result
            values = torch.einsum("eic,ji->ejc", result.embedding, mapping.to_m)
        elif kind == "real":
            result = module(torch.einsum("eic,ij->ejc", x, mapping.to_m), radial)
            values = torch.einsum("eic,ji->ejc", result, mapping.to_m)
        else:
            values, extra = module(x, radial)
        return (values, extra) if kind == "complex" else (values,)

    return source, target, report, plan, reference


@pytest.mark.unit
@pytest.mark.parametrize("framework", ["equiformer_v2", "fairchem"])
@pytest.mark.parametrize("kind", ["complex", "real"])
@pytest.mark.parametrize("M", [0, 1, 3])
def test_actual_local_radial_gate(framework, kind, M, dtype, device):
    torch.manual_seed(143)
    source, target, report, plan, reference = _pair(framework, kind, M, dtype, device)
    assert report.complete and isinstance(target.radial_gate, SO2RealGate)
    x = torch.randn(5, plan.dim, 3, dtype=dtype, device=device, requires_grad=True)
    r = torch.randn(5, 4, dtype=dtype, device=device, requires_grad=True)
    calls = []
    handle = target.radial_gate.register_forward_hook(lambda *_: calls.append(1))
    try:
        out = target(x, r)
    finally:
        handle.remove()
    assert calls == [1]
    a = reference(source, x, r)
    b = out if kind == "complex" else (out,)
    for i, (left, right) in enumerate(zip(a, b)):
        _compare(
            left,
            right,
            "actual radial Gate output",
            representation_axes=(-2,) if i == 0 else (),
        )
    probes = tuple(torch.randn_like(v) for v in a)

    def loss(values):
        score = sum((v * p).sum() for v, p in zip(values, probes)) / 20
        return score.sin() + 0.02 * sum(v.square().sum() for v in values)

    ga = torch.autograd.grad(loss(a), (x, r), create_graph=True)
    gb = torch.autograd.grad(loss(b), (x, r), create_graph=True)
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(
            left,
            right,
            "radial Gate input gradient",
            representation_axes=(-2,) if i == 0 else (),
        )
    for _ in range(3):
        directions = (torch.randn_like(x), torch.randn_like(r))
        ha = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(ga, directions)),
            (x, r),
            retain_graph=True,
        )
        hb = torch.autograd.grad(
            sum((g * d).sum() for g, d in zip(gb, directions)),
            (x, r),
            retain_graph=True,
        )
        for i, (left, right) in enumerate(zip(ha, hb)):
            _compare(
                left,
                right,
                "radial Gate input HVP",
                second=True,
                representation_axes=(-2,) if i == 0 else (),
            )
    packed = torch.cat((x.detach().flatten(), r.detach().flatten())).requires_grad_(
        True
    )

    def unpack(value):
        return value[: x.numel()].reshape(x.shape), value[x.numel() :].reshape(r.shape)

    def native(module, value):
        result = module(*unpack(value))
        return result if kind == "complex" else (result,)

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=packed,
        reference_objective=lambda m, v: loss(reference(m, *unpack(v))),
        target_objective=lambda m, v: loss(native(m, v)),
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


@pytest.mark.unit
@pytest.mark.parametrize("degree,merge", [(True, False), (False, False), (True, True)])
def test_actual_ev3_global_and_local_radial_branches(degree, merge, dtype, device):
    from equitorch.tests.utils.stochastic_contracts_helpers import (
        verify_actual_nonzero_dropout_residual_transformer as verify_actual_transformer,
    )

    verify_actual_transformer(
        "gate", False, dtype, device, radial_degree=degree, add_merge=merge
    )


@pytest.mark.unit
def test_actual_ev2_degree_shared_radial_model(dtype, device):
    from equitorch.tests.utils.regularization_unification_helpers import (
        verify_actual_whole_network_training_regularization as verify_actual_model,
    )

    verify_actual_model("equiformer_v2", dtype, device, m_share_rad=True)


@pytest.mark.unit
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("framework", ["equiformer_v2", "fairchem"])
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_local_radial_gate_fullgraph(framework, kind, dtype):
    torch._dynamo.reset()
    _, model, _, plan, _ = _pair(framework, kind, 1, dtype, "cuda")
    x = torch.randn(5, plan.dim, 3, dtype=dtype, device="cuda", requires_grad=True)
    r = torch.randn(5, 4, dtype=dtype, device="cuda", requires_grad=True)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(x, r)
    a, b = model(x, r), compiled(x, r)
    a = a if kind == "complex" else (a,)
    b = b if kind == "complex" else (b,)
    probes = tuple(torch.randn_like(value) for value in a)
    for i, (left, right) in enumerate(zip(a, b)):
        _compare(
            left,
            right,
            "compiled radial gate output",
            representation_axes=(-2,) if i == 0 else (),
        )
    params = tuple(model.parameters())
    ga = torch.autograd.grad(
        sum((v * p).sum() for v, p in zip(a, probes)), (x, r, *params)
    )
    gb = torch.autograd.grad(
        sum((v * p).sum() for v, p in zip(b, probes)), (x, r, *params)
    )
    for i, (left, right) in enumerate(zip(ga, gb)):
        _compare(
            left,
            right,
            "compiled radial gate derivative",
            representation_axes=(-2,)
            if i == 0
            else ()
            if i == 1
            else tuple(range(left.ndim)),
        )


@pytest.mark.unit
@pytest.mark.parametrize("framework", ["equiformer_v2", "fairchem"])
@pytest.mark.parametrize("kind", ["complex", "real"])
def test_empty_local_radial_gate(framework, kind, dtype, device):
    _, model, _, plan, _ = _pair(framework, kind, 0, dtype, device)
    x = torch.empty(0, plan.dim, 3, dtype=dtype, device=device, requires_grad=True)
    r = torch.empty(0, 4, dtype=dtype, device=device, requires_grad=True)
    outputs = model(x, r)
    outputs = outputs if kind == "complex" else (outputs,)
    assert outputs[0].shape == (0, plan.dim, 4)
    gradients = torch.autograd.grad(sum(out.sum() for out in outputs), (x, r))
    assert gradients[0].shape == x.shape and gradients[1].shape == r.shape
