"""Actual full UMA expert backbone plus dataset EFS readout and merged export.

Energy is invariant, Cartesian forces covariant and stress rank two. Model AD
enables geometry leaves before backbone construction, even under no_grad.
Parameter maps cover both expert domains, including unused dataset slots.
Export fixes router/expert coordinates; only input AD is claimed after merge.
"""

import copy
import pytest
import torch

from equitorch.nn.models.fairchem import DatasetExpertModel
from equitorch.convert.models.fairchem import convert_dataset_model
from equitorch.convert.base.verification import parameter_gradient_check, finite_difference_hessian
from equitorch.tests.utils.dataset_expert_head_helpers import (
    _heads,
    _inputs,
    _compare_outputs,
    HeadData,
)
from equitorch.tests.utils.metrics import _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.dataset_expert_model_helpers import (
    OriginalModel as OriginalModel,
    _native_data as _native_data,
    _source_graph as _source_graph,
    _loss as _loss,
    _source_basis as _source_basis,
)

dtype, device = symmetry.dtype, symmetry.device


def _models(dtype, device, *, stress=True, hessian=False, experts=3):
    sh, nh, _, sb, nb = _heads(
        dtype,
        device,
        forces=True,
        stress=stress,
        with_backbones=True,
        hessian=hessian,
        experts=experts,
    )
    source = OriginalModel(sb, sh)
    native = DatasetExpertModel(nb, nh)
    return source, native, convert_dataset_model(source, native)


def _source_force_fd_hessian_loss(
    module, data, positions, *, force_key="a_subset_forces"
):
    """Use actual Source force calls and only its valid first force AD order."""
    head = module.head.head
    config = head.regress_config
    hessian, training = config.hessian, head.training
    try:
        # The actual force-only head mode avoids the unused Source Hessian graph.
        # Only its graph-creation flag changes; Linear/SiLU/MoLE child modes and
        # the backbone's evaluation/dropout policy remain unchanged.
        config.hessian = False
        head.training = True

        def forces(point):
            graph = _source_graph(data, point)
            return module(HeadData(**graph))[force_key]

        hessian_value = finite_difference_hessian(forces, positions)
        return hessian_value.square().sum() / 3
    finally:
        config.hessian, head.training = hessian, training


@pytest.mark.model
@pytest.mark.parity
def test_actual_complete_dataset_model_parameter_hvp(dtype, device):
    source, native, report = _models(dtype, device)
    source.train()
    native.train()
    data = _inputs(dtype, device)
    native_data = _native_data(data)
    _compare_outputs(
        source(HeadData(**dict(data))),
        _source_basis(native(dict(native_data)), dtype, device),
        dtype,
    )
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: _loss(
            m(HeadData(**_source_graph(data, x))), x.dtype
        ),
        target_objective=lambda m, x: _loss(m(dict(native_data, pos=x)), x.dtype),
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="full dataset " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("experts", [0, 3])
def test_complete_dataset_model_no_grad_state_and_export(experts, dtype, device):
    source, native, report = _models(dtype, device, stress=False, experts=experts)
    source.eval()
    native.eval()
    data = _inputs(dtype, device)
    data["dataset"] = ["a_subset", "a_subset"]
    data["charge"][1] = data["charge"][0]
    data["spin"][1] = data["spin"][0]
    native_data = _native_data(data)
    with torch.no_grad():
        a = source(HeadData(**dict(data)))
        b = native(dict(native_data))
    _compare_outputs(a, _source_basis(b, dtype, device), dtype)
    assert report.complete
    snapshot = copy.deepcopy(native.state_dict())
    merged = native.merge_experts(native_data, system=0, dataset="a_subset")
    result = _source_basis(merged(dict(native_data)), dtype, device)
    _compare_outputs(
        {key: value for key, value in a.items() if key.startswith("a_subset_")},
        {key: value for key, value in result.items() if key.startswith("a_subset_")},
        dtype,
    )
    assert all(
        torch.equal(snapshot[key], value) for key, value in native.state_dict().items()
    )
    changed = dict(native_data, dataset=["a", "a"])
    with pytest.raises(ValueError, match="merged head"):
        merged(changed)
    restored = copy.deepcopy(merged)
    state = copy.deepcopy(merged.state_dict())
    with torch.no_grad():
        for value in restored.state_dict().values():
            value.zero_()
    restored.load_state_dict(state)
    _compare_outputs(
        {key: value for key, value in result.items() if key.startswith("a_subset_")},
        {
            key: value
            for key, value in _source_basis(
                restored(dict(native_data)), dtype, device
            ).items()
            if key.startswith("a_subset_")
        },
        dtype,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("vmap", [False, True])
def test_actual_full_dataset_model_single_graph_hessian(vmap, dtype, device):
    source, native, report = _models(dtype, device, stress=True, hessian=True)
    source.backbone.regress_config.hessian_vmap = vmap
    native.backbone.regress_config.hessian_vmap = vmap
    source.eval()
    native.eval()
    data = _inputs(dtype, device)
    data.update(
        pos=data["pos"][:3],
        atomic_numbers=data["atomic_numbers"][:3],
        batch=data["batch"][:3],
        batch_full=data["batch_full"][:3],
        natoms=data["natoms"][:1],
        nedges=data["nedges"][:1],
        edge_index=data["edge_index"][:, :6],
        cell_offsets=data["cell_offsets"][:6],
        cell=data["cell"][:1],
        charge=data["charge"][:1],
        spin=data["spin"][:1],
        dataset=["a_subset"],
    )
    native_data = _native_data(data)
    a = source(HeadData(**dict(data)))
    b = _source_basis(native(dict(native_data)), dtype, device)
    _compare_outputs(a, b, dtype)
    assert b["a_subset_hessian"].shape == (1, 9, 9)

    def loss(output):
        return output["a_subset_hessian"].to(dtype).square().sum() / 3

    before = {
        name: value.detach().clone() for name, value in source.state_dict().items()
    }
    flags = {name: module.training for name, module in source.named_modules()}
    config = dict(vars(source.backbone.regress_config))
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: _source_force_fd_hessian_loss(m, data, x),
        target_objective=lambda m, x: loss(m(dict(native_data, pos=x))),
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,
        reference_dtype=torch.float64,
        objective_description="Actual Source force-FD Hessian squared loss versus native analytic Hessian",
    )()
    assert all(
        torch.equal(value, source.state_dict()[name]) for name, value in before.items()
    )
    assert flags == {name: module.training for name, module in source.named_modules()}
    assert config == vars(source.backbone.regress_config)
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="full Hessian " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
def test_source_force_fd_hessian_observation_restores_model_policy_and_state():
    source, _, _ = _models(torch.float64, "cpu", stress=True, hessian=True)
    source.eval()
    data = _inputs(torch.float64, "cpu")
    data.update(
        pos=data["pos"][:3].detach().requires_grad_(),
        atomic_numbers=data["atomic_numbers"][:3],
        batch=data["batch"][:3],
        batch_full=data["batch_full"][:3],
        natoms=data["natoms"][:1],
        nedges=data["nedges"][:1],
        edge_index=data["edge_index"][:, :6],
        cell_offsets=data["cell_offsets"][:6],
        cell=data["cell"][:1],
        charge=data["charge"][:1],
        spin=data["spin"][:1],
        dataset=["a_subset"],
    )
    source(HeadData(**dict(data)))
    before = {
        name: value.detach().clone() for name, value in source.state_dict().items()
    }
    flags = {name: module.training for name, module in source.named_modules()}
    config = dict(vars(source.backbone.regress_config))
    loss = _source_force_fd_hessian_loss(source, data, data["pos"])
    gradients = torch.autograd.grad(
        loss,
        tuple(p for p in source.parameters() if p.requires_grad),
        allow_unused=True,
    )
    assert any(g is not None and torch.linalg.vector_norm(g) > 0 for g in gradients)
    assert all(
        torch.equal(value, source.state_dict()[name]) for name, value in before.items()
    )
    assert flags == {name: module.training for name, module in source.named_modules()}
    assert config == vars(source.backbone.regress_config)
