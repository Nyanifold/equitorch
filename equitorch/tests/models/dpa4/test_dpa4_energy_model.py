"""Actual conservative SeZM, physical scatter and materialized force-loss AD.

Canonical edge vectors/forces are Cartesian polar vectors; energies and weights
are invariant. Virials and atomic virials transform R W R^T. Message-owner and
force-scatter domains are independently declared and permuted. Translation drops
out of edge vectors. Source core explicitly creates a detached edge leaf; input
gradient/HVP checks compare that actual endpoint, with the canonical sign map.
Three input and three source-coordinate weight HVP directions are checked.
"""

import copy
import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference, convert_model_inputs
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.dpa4_energy_model_helpers import (
    _model as _model,
    _inputs as _inputs,
    _source_call as _source_call,
    _compare_outputs as _compare_outputs,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "profile",
    [
        {},
        dict(images=True),
        dict(bridge=True),
        dict(bridge=True, exclude=True),
        dict(exclude=True),
        dict(condition=True),
        dict(ordinary=True, condition=True),
        dict(mixed_types=False, condition=True),
    ],
)
def test_actual_conservative_model(profile, dtype, device):
    profile = dict(profile)
    images = profile.pop("images", False)
    source = _model(dtype, device, **profile)
    target, report = from_reference(source)
    inputs = _inputs(dtype, device, images=images)
    a = _source_call(source, inputs)
    b = target(convert_model_inputs(source, **inputs))
    _compare_outputs(a, b, dtype)
    assert report.complete
    source_embedding = source.core_compute(
        **{
            k: v.to(source.global_pt_float_precision)
            if k in ("coord", "edge_vec", "fparam", "aparam")
            else v
            for k, v in inputs.items()
        },
        embedding_only=True,
    )
    _compare(
        source_embedding["atomic_feature"].reshape(6, 1, 1, -1),
        b["atomic_features"][:, None, None],
        "atomic_embedding",
    )
    _compare(
        source_embedding["structural_feature"][:, None, None],
        b["structural_features"][:, None, None],
        "structural_embedding",
    )


def _actual_edge_leaf(output, module, shape):
    """Inspect the original energy graph's nonparameter autograd endpoint."""
    pending = [output.grad_fn]
    seen = set()
    leaves = []
    params = {id(p) for p in module.parameters()}
    while pending:
        node = pending.pop()
        if node is None or node in seen:
            continue
        seen.add(node)
        value = getattr(node, "variable", None)
        if (
            isinstance(value, torch.Tensor)
            and value.shape == shape
            and id(value) not in params
        ):
            leaves.append(value)
        pending.extend(child for child, _ in node.next_functions)
    unique = {id(value): value for value in leaves}
    assert len(unique) == 1, "Actual source edge endpoint must be unambiguous"
    return next(iter(unique.values()))


@pytest.mark.model
@pytest.mark.parity
def test_actual_model_edge_hvp_and_force_loss_parameters(dtype, device):
    source = _model(dtype, device, condition=True)
    target, report = from_reference(source)
    inputs = _inputs(dtype, device, images=True)
    a = _source_call(source, inputs)
    b = target(convert_model_inputs(source, **inputs))
    edge_source = _actual_edge_leaf(a["energy"], source, inputs["edge_vec"].shape)
    edge_native = b["edge_vectors"]
    ga = torch.autograd.grad(a["energy"].sum() / 6, edge_source, create_graph=True)[0]
    gb = torch.autograd.grad(
        b["total_energy"].sum() / 6, edge_native, create_graph=True
    )[0]
    _compare(
        (-ga).to(dtype)[:, :, None, None],
        gb.to(dtype)[:, :, None, None],
        "actual_model_edge_gradient",
    )
    for _ in range(3):
        direction = torch.randn_like(edge_native)
        ha = torch.autograd.grad(
            (ga * (-direction)).sum(), edge_source, retain_graph=True
        )[0]
        hb = torch.autograd.grad(
            (gb * direction).sum(), edge_native, retain_graph=True
        )[0]
        _compare(
            (-ha).to(dtype)[:, :, None, None],
            hb.to(dtype)[:, :, None, None],
            "actual_model_edge_HVP",
            second=True,
        )
    variable = inputs["fparam"].detach()

    def src_objective(module, value):
        out = _source_call(module, dict(inputs, fparam=value))
        return (
            out["energy"].square().sum() + 0.2 * out["extended_force"].square().sum()
        ) / 6

    def dst_objective(module, value):
        out = module(convert_model_inputs(source, **dict(inputs, fparam=value)))
        return (
            out["total_energy"].square().sum() + 0.2 * out["forces"].square().sum()
        ) / 6

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        reference_objective=src_objective,
        target_objective=dst_objective,
        variable=variable,
        parameter_hvp_projections=3,
    )()
    for name, m in metrics.items():
        _METRICS.append(
            dict(
                name=name,
                dtype=str(dtype),
                worst_l2=m.worst_l2,
                reference_norm=m.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_full_force_loss_cuda_inductor(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = _model(dtype, "cuda", condition=True)
    target, _ = from_reference(source)
    inputs = _inputs(dtype, "cuda", images=True)
    data = convert_model_inputs(source, **inputs)
    eager = target(data)
    before = torch._dynamo.utils.counters["stats"]["unique_graphs"]
    target.compile_force_readout()
    target(data)  # actual forward/backward graph warmup
    assert torch._dynamo.utils.counters["stats"]["unique_graphs"] > before
    actual = target(data)
    for name in ("total_energy", "forces", "atomic_virial", "virial"):
        a, b = eager[name].to(dtype), actual[name].to(dtype)
        if name == "total_energy":
            a, b = a[:, None, None, None], b[:, None, None, None]
            axes = (-3,)
        elif name == "forces":
            a, b = a[:, :, None, None], b[:, :, None, None]
            axes = (-3,)
        else:
            axes = (-2, -1)
        _compare(a, b, "compiled_" + name, representation_axes=axes)
    params = tuple(p for p in target.parameters() if p.requires_grad)

    def objective(out):
        return (
            out["total_energy"].square().sum() + 0.2 * out["forces"].square().sum()
        ) / 6

    for _ in range(3):
        direction = torch.randn_like(eager["forces"])
        ha = torch.autograd.grad(
            (eager["forces"] * direction).sum(),
            eager["edge_vectors"],
            retain_graph=True,
        )[0]
        hb = torch.autograd.grad(
            (actual["forces"] * direction).sum(),
            actual["edge_vectors"],
            retain_graph=True,
        )[0]
        _compare(
            ha.to(dtype)[:, :, None, None],
            hb.to(dtype)[:, :, None, None],
            "compiled_force_input_energy_Hessian",
            second=True,
        )
    ga = torch.autograd.grad(objective(eager), params, allow_unused=True)
    gb = torch.autograd.grad(objective(actual), params, allow_unused=True)
    count = 0
    for p, a, b in zip(params, ga, gb):
        a = torch.zeros_like(p) if a is None else a
        b = torch.zeros_like(p) if b is None else b
        count += bool(a.norm() > 0)
        _compare(
            a.reshape(1, 1, 1, -1),
            b.reshape(1, 1, 1, -1),
            "compiled_force_loss_mixed_gradient",
            second=True,
            representation_axes=(-1,),
        )
    assert count > 5
    fresh = copy.deepcopy(target)
    assert fresh._compiled_force_readout is None
    assert set(target.state_dict()) == set(fresh.state_dict())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("periodic", [False, True])
def test_actual_public_forward_on_neighbor_schema(periodic, dtype, device):
    source = _model(dtype, device)
    target, _ = from_reference(source)
    inputs = _inputs(dtype, device)
    pos, types = inputs["coord"], inputs["atype"]
    cell = (
        pos.new_tensor([[5.0, 0.1, 0.0], [0.0, 5.5, 0.2], [0.0, 0.0, 6.0]]).expand(
            2, 3, 3
        )
        if periodic
        else None
    )
    result = source(
        pos,
        types,
        box=None if cell is None else cell.reshape(2, 9),
        do_atomic_virial=True,
    )
    schema = source.build_neighbor_list(
        pos.to(source.global_pt_float_precision),
        types,
        None
        if cell is None
        else cell.to(source.global_pt_float_precision).reshape(2, 9),
    )
    native = target(
        convert_model_inputs(
            source,
            coord=pos,
            atype=types,
            edge_index=schema.edge_index,
            edge_vec=schema.edge_vec,
            edge_scatter_index=schema.edge_scatter_index,
            edge_mask=schema.edge_mask,
        )
    )
    expected = dict(
        atom_energy=result["atom_energy"],
        energy=result["energy"],
        extended_force=result["force"],
        virial=result["virial"],
        extended_virial=result["atom_virial"],
    )
    _compare_outputs(expected, native, dtype)


@pytest.mark.model
@pytest.mark.parity
def test_complete_potential_cartesian_actions(dtype, device):
    source = _model(dtype, device)
    target, _ = from_reference(source)
    inputs = _inputs(dtype, device)
    data = convert_model_inputs(source, **inputs)
    a = target(data)
    rotation = symmetry.rotation_matrix(dtype=dtype, device=device)
    rotated = dict(data)
    rotated["pos"] = data["pos"] @ rotation.T
    rotated["edge_vectors"] = data["edge_vectors"] @ rotation.T
    b = target(rotated)
    _compare(
        a["total_energy"][:, None, None, None].to(dtype),
        b["total_energy"][:, None, None, None].to(dtype),
        "potential_rotation",
    )
    _compare(
        (a["forces"] @ rotation.T)[:, :, None, None],
        b["forces"][:, :, None, None],
        "force_rotation",
    )
    for key in ("virial", "atomic_virial"):
        action = rotation.to(a[key])
        _compare(
            (action @ a[key] @ action.T).to(dtype),
            b[key].to(dtype),
            key + "_rotation",
            representation_axes=(-2, -1),
        )
    shifted = dict(data, pos=data["pos"] + data["pos"].new_tensor([0.4, -0.3, 0.7]))
    _compare(
        a["forces"][:, :, None, None],
        target(shifted)["forces"][:, :, None, None],
        "force_translation",
    )
    with torch.no_grad():
        out = target(data, derivatives=False)
        assert not out["total_energy"].requires_grad
