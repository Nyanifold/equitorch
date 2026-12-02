"""Explicit UMA node/edge partitions and actual source projection semantics.

Graph conditions and expert coordinates are invariant. Node coefficients carry
SO(3) on m, Cartesian positions/AD on xyz. Whole-graph permutation transports
all graph conditions and indices; the original edge-prefix node partition is
checked separately from correct node routing, never silently repaired in an
exact-conversion claim.
"""

import copy
import pytest
import torch
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data, _basis
from equitorch.tests.utils.fairchem import RefData
from equitorch.tests.utils.metrics import (
    _check as _module_check,
    _compare,
    _METRICS,
    _record_metrics,  # noqa: F401 - autouse comparison artifact
)  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.convert.models.fairchem import convert_weights
from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.verification import VerificationError
from equitorch.convert.modules.experts import convert_expert_weights

dtype, device = symmetry.dtype, symmetry.device


def _native(data):
    result = dict(data)
    result["unit_shifts"] = -result.pop("cell_offsets")
    return result


def _swap(data):
    order = torch.tensor([3, 4, 5, 0, 1, 2], device=data["pos"].device)
    inverse = order.argsort()
    other = dict(data)
    for key in ("pos", "atomic_numbers"):
        other[key] = data[key][order]
    for key in ("charge", "spin", "natoms", "nedges", "cell"):
        other[key] = data[key].flip(0)
    edges = data["edge_index"]
    other["edge_index"] = inverse[torch.cat((edges[:, 6:], edges[:, :6]), 1)]
    other["cell_offsets"] = torch.cat(
        (data["cell_offsets"][6:], data["cell_offsets"][:6])
    )
    return other, order


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "mode,shared", [("notso2", False), ("all", False), ("all", True)]
)
def test_actual_source_node_projection_reproduction(mode, shared, dtype, device):
    source, native, report = _pair(
        dtype, device, projections=mode, shared=shared, node_partition="edges"
    )
    data = _data(dtype, device)
    nd = _native(data)
    basis = _basis(dtype, device)

    def rc(m, x):
        return m(RefData(**dict(data, pos=x)))["node_embedding"][:, :, None]

    def tc(m, x):
        return basis(m(dict(nd, pos=x))["node_embedding"])[:, :, None]

    _module_check(
        source,
        native,
        report,
        data["pos"],
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda y: y.square().sum() / 6,
    )
    assert report.complete
    assert native.node_mole_tensors is not native.global_mole_tensors
    assert native.node_mole_tensors.mole_sizes == (6, 6)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("mode", ["notso2", "all"])
def test_correct_node_domain_oracle_permutation_and_export(mode, dtype, device):
    source, reproducer, _ = _pair(
        dtype, device, projections=mode, node_partition="edges"
    )
    canonical = copy.deepcopy(reproducer)
    canonical.node_partition = "nodes"
    data = _data(dtype, device)
    nd = _native(data)
    expected_source = source(RefData(**dict(data)))["node_embedding"]
    actual = canonical(dict(nd))["node_embedding"]
    discrepancy = _basis(dtype, device)(actual) - expected_source
    _METRICS.append(
        dict(
            name="declared_node_policy_function_difference",
            dtype=str(dtype),
            worst_l2=float(torch.linalg.vector_norm(discrepancy.detach())),
            reference_norm=float(torch.linalg.vector_norm(expected_source.detach())),
        )
    )
    assert canonical.node_mole_tensors.mole_sizes == (3, 3)
    assert canonical.global_mole_tensors.mole_sizes == (6, 6)
    # Actual original node-layer API, supplied the correct explicit row counts.
    node = source.blocks[0].atom_wise.scalar_mlp[0]
    target = canonical.blocks[0].atom_wise.scalar_mlp[0]
    counts = source.global_mole_tensors.mole_sizes
    source_coeff = source.global_mole_tensors.expert_mixing_coefficients
    target_coeff = canonical.node_mole_tensors.expert_mixing_coefficients
    source.global_mole_tensors.mole_sizes = torch.tensor([3, 3])
    source.global_mole_tensors.expert_mixing_coefficients = source_coeff.detach()
    canonical.node_mole_tensors.expert_mixing_coefficients = target_coeff.detach()
    try:
        value = torch.randn(6, 1, node.in_features, dtype=dtype, device=device)
        _compare(
            node(value),
            target(value),
            "actual node-layer domain oracle",
            representation_axes=(),
        )
        tangent = convert_expert_weights(node, target)
        _module_check(
            node,
            target,
            tangent,
            value,
            reference_call=lambda m, x: m(x).reshape(6, 1, 1, -1),
            target_call=lambda m, x: m(x).reshape(6, 1, 1, -1),
            input_hvp_projections=3,
            input_representation_axes=(),
        )
    finally:
        source.global_mole_tensors.mole_sizes = counts
        source.global_mole_tensors.expert_mixing_coefficients = source_coeff
        canonical.node_mole_tensors.expert_mixing_coefficients = target_coeff
    swapped, order = _swap(data)
    changed = canonical(_native(swapped))["node_embedding"]
    _compare(
        actual[order][:, :, None], changed[:, :, None], "correct node graph permutation"
    )
    # Conversion must reject claiming the changed whole-model function is exact.
    with pytest.raises(ConversionError, match="edge partition"):
        convert_weights(source, canonical)
    data["atomic_numbers"][3:] = data["atomic_numbers"][:3]
    data["charge"][1] = data["charge"][0]
    data["spin"][1] = data["spin"][0]
    nd = _native(data)
    exported = canonical.merge_experts(nd, system=0)
    _compare(
        canonical(dict(nd))["node_embedding"][:, :, None],
        exported(dict(nd))["node_embedding"][:, :, None],
        "correct node expert export",
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    raises=VerificationError,
    reason="Actual Source uses edge counts for node projections and leaks graph-0 coefficients across graphs",
)
def test_original_node_graph_permutation_pending(dtype, device):
    source, _, _ = _pair(dtype, device, projections="notso2", node_partition="edges")
    data = _data(dtype, device)
    a = source(RefData(**dict(data)))["node_embedding"]
    swapped, order = _swap(data)
    b = source(RefData(**swapped))["node_embedding"]
    difference = torch.linalg.vector_norm((a[order] - b).flatten())
    _METRICS.append(
        dict(
            name="known_source_node_partition_defect",
            dtype=str(dtype),
            worst_l2=float(difference),
            reference_norm=float(torch.linalg.vector_norm(a)),
        )
    )
    _compare(a[order][:, :, None], b[:, :, None], "original node graph permutation")


@pytest.mark.model
@pytest.mark.parity
def test_actual_cross_domain_shared_expert_matrix(dtype, device):
    source, native, report = _pair(
        dtype,
        device,
        projections="all",
        shared=True,
        node_partition="edges",
        ff_type="grid",
        hidden_channels=8,
    )
    dense = native.blocks[0].atom_wise.grid_mlp[2]
    local = native.blocks[0].edge_wise.so2_conv_2.so2_m_conv[1].fc
    assert dense.weights is local.expert_weights
    assert dense.global_mole_tensors is not local.global_mole_tensors
    assert dense.weights.shape == (3, 8, 8)
    original_dense = source.blocks[0].atom_wise.grid_mlp[2]
    original_local = source.blocks[0].edge_wise.so2_conv_2.so2_m_conv[1].fc
    assert original_dense.weights is original_local.weights
    data = _data(dtype, device)
    nd = _native(data)
    basis = _basis(dtype, device)
    _module_check(
        source,
        native,
        report,
        data["pos"],
        reference_call=lambda m, x: m(RefData(**dict(data, pos=x)))["node_embedding"][
            :, :, None
        ],
        target_call=lambda m, x: basis(m(dict(nd, pos=x))["node_embedding"])[
            :, :, None
        ],
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda y: y.square().sum() / 6,
    )


@pytest.mark.model
@pytest.mark.parity
def test_cross_domain_export_keeps_one_parameter_coordinate(dtype, device):
    _, reproducer, _ = _pair(
        dtype,
        device,
        projections="all",
        shared=True,
        node_partition="edges",
        ff_type="grid",
        hidden_channels=8,
    )
    native = copy.deepcopy(reproducer)
    native.node_partition = "nodes"
    data = _data(dtype, device)
    data["atomic_numbers"][3:] = data["atomic_numbers"][:3]
    data["charge"][1] = data["charge"][0]
    data["spin"][1] = data["spin"][0]
    nd = _native(data)
    merged = native.merge_experts(nd, system=0)
    dense = merged.blocks[0].atom_wise.grid_mlp[2]
    local = merged.blocks[0].edge_wise.so2_conv_2.so2_m_conv[1].fc
    assert dense.parametrizations.weight.original is local.weights
    a = native(dict(nd))["node_embedding"]
    b = merged(dict(nd))["node_embedding"]
    _compare(a[:, :, None], b[:, :, None], "cross-domain alias export")
    clone = copy.deepcopy(merged)
    clone.load_state_dict(merged.state_dict())
    assert (
        clone.blocks[0].atom_wise.grid_mlp[2].parametrizations.weight.original
        is clone.blocks[0].edge_wise.so2_conv_2.so2_m_conv[1].fc.weights
    )
    _compare(
        b[:, :, None],
        clone(dict(nd))["node_embedding"][:, :, None],
        "cross-domain alias export reload",
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_correct_node_model_first_second_numeric_derivatives(device):
    _, native, _ = _pair(
        torch.float64, device, projections="all", node_partition="edges"
    )
    native.node_partition = "nodes"
    data = _data(torch.float64, device)
    nd = _native(data)
    x = data["pos"].detach().requires_grad_(True)

    def objective(pos):
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.manual_seed(341)
            value = native(dict(nd, pos=pos))["node_embedding"]
            probe = torch.linspace(
                0.13, 1.17, value.numel(), dtype=value.dtype, device=value.device
            ).reshape_as(value)
            return (value * probe).sum() / 6

    assert torch.linalg.vector_norm(torch.autograd.grad(objective(x), x)[0]) > 0.001
    assert torch.autograd.gradcheck(objective, (x,), fast_mode=True)
    assert torch.autograd.gradgradcheck(objective, (x,), fast_mode=True)
