"""Actual source/native expert exports, applicability, shared state and input AD.

Merge fixes invariant expert coefficients and changes parameter coordinates.
Only function values and Cartesian input gradients/three HVPs are compared to
the unmerged source, not nonexistent original router optimization coordinates.
Conditions/composition do not transform; graph positions and their AD do.
"""

import copy
import pytest
import torch

from equitorch.nn import ExpertLinear, ExpertSO2Linear
from equitorch.data import prepare_graph_partition
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data, _basis
from equitorch.tests.utils.fairchem import RefData
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.expert_merge_helpers import (
    _consistent as _consistent,
)

dtype, device = symmetry.dtype, symmetry.device


def _native(data):
    result = dict(data)
    result["unit_shifts"] = -result.pop("cell_offsets")
    return result


@pytest.mark.contract
@pytest.mark.cuda
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"composition": True},
        {"composition": True, "include_self": True, "normalization": "pnorm"},
        {"shared": True},
        {"projections": "so2m0"},
        {"checkpoint": True},
    ],
)
def test_actual_source_and_native_model_merge(config, dtype, device):
    source, native, _ = _pair(dtype, device, **config)
    data = _consistent(dtype, device)
    native_data = _native(data)
    before = {name: p.detach().clone() for name, p in native.state_dict().items()}
    # Fill actual runtime context with a nonleaf tensor before copying/exporting.
    native(dict(native_data))
    previous = native.global_mole_tensors.expert_mixing_coefficients
    cpu_rng = torch.get_rng_state().clone()
    cuda_rng = torch.cuda.get_rng_state().clone() if device == "cuda" else None
    merged = native.merge_experts(native_data, system=0)
    assert torch.equal(cpu_rng, torch.get_rng_state())
    if device == "cuda":
        assert torch.equal(cuda_rng, torch.cuda.get_rng_state())
    assert native.global_mole_tensors.expert_mixing_coefficients is previous
    assert native.expert_routing and not merged.expert_routing
    assert not any(
        isinstance(m, (ExpertLinear, ExpertSO2Linear)) for m in merged.modules()
    )
    assert not any(
        "expert_weights" in name
        or "routing_mlp" in name
        or "composition_embedding" in name
        for name in merged.state_dict()
    )
    assert all(torch.equal(before[name], p) for name, p in native.state_dict().items())
    basis = _basis(dtype, device)
    x = data["pos"].detach().requires_grad_(True)
    a = source(RefData(**dict(data, pos=x)))["node_embedding"]
    b = basis(merged(dict(native_data, pos=x))["node_embedding"])
    _compare(a[:, :, None], b[:, :, None], "merged actual backbone")
    ga = torch.autograd.grad(a.square().sum() / 6, x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum() / 6, x, create_graph=True)[0]
    _compare(ga, gb, "merged Cartesian input gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        _compare(ha, hb, "merged Cartesian HVP", second=True, representation_axes=(-1,))
    if config.get("shared"):
        first = merged.blocks[0].edge_wise.so2_conv_1.so2_m_conv[0].fc.weights
        second = merged.blocks[1].edge_wise.so2_conv_1.so2_m_conv[0].fc.weights
        assert first is second
    if config.get("projections", "so2") == "so2":
        # Actual source creates a new model using global dtype/default device.
        # Set that documented construction context explicitly, then move device.
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            source_merged = source.merge_MOLE_model(RefData(**data)).to(device)
        finally:
            torch.set_default_dtype(previous_dtype)
        expected = source_merged(RefData(**data))["node_embedding"]
        _compare(
            expected[:, :, None],
            basis(merged(dict(native_data))["node_embedding"])[:, :, None],
            "actual source merge implementation",
        )


@pytest.mark.contract
@pytest.mark.parametrize(
    "normalization,include_self",
    [("softmax", False), ("softmax", True), ("pnorm", False)],
)
def test_merge_condition_guards_and_scaled_composition(
    normalization, include_self, dtype, device
):
    _, native, _ = _pair(
        dtype,
        device,
        composition=True,
        normalization=normalization,
        include_self=include_self,
    )
    data = _native(_consistent(dtype, device))
    merged = native.merge_experts(data, system=0)
    for key in ("charge", "spin"):
        changed = dict(data)
        changed[key] = data[key] + 1
        with pytest.raises(ValueError, match=key.capitalize()):
            merged(changed)
    changed = dict(data, atomic_numbers=data["atomic_numbers"].clone())
    changed["atomic_numbers"][0] = 2
    with pytest.raises(ValueError, match="Composition"):
        merged(changed)
    # Duplicate atoms/edges within both systems: same reduced composition,
    # but include-self pooling intentionally gives different coefficients.
    expanded = dict(data)
    expanded["pos"] = data["pos"].reshape(2, 3, 3).repeat(1, 2, 1).reshape(12, 3)
    expanded["atomic_numbers"] = (
        data["atomic_numbers"].reshape(2, 3).repeat(1, 2).reshape(-1)
    )
    expanded["batch"] = torch.arange(2, device=device).repeat_interleave(6)
    expanded["natoms"] = torch.tensor([6, 6], device=device)
    edges = data["edge_index"]
    local = edges % 3
    frame = edges[0] // 3
    expanded["edge_index"] = local + 6 * frame
    expanded["graph_partition"] = prepare_graph_partition(expanded['batch'], expanded['edge_index'], 2)
    if include_self:
        with pytest.raises(ValueError, match="Composition"):
            merged(expanded)
    else:
        expected = native(dict(expanded))["node_embedding"]
        _compare(
            expected[:, :, None],
            merged(dict(expanded))["node_embedding"][:, :, None],
            "reduced composition export applicability",
        )
    single = dict(
        data,
        pos=data["pos"][:3],
        atomic_numbers=data["atomic_numbers"][:3],
        batch=data["batch"][:3],
        natoms=data["natoms"][:1],
        nedges=data["nedges"][:1],
        cell=data["cell"][:1],
        edge_index=data["edge_index"][:, :6],
        unit_shifts=data["unit_shifts"][:6],
        charge=data["charge"][:1],
        spin=data["spin"][:1],
        dataset=[None],
    )
    single['graph_partition'] = prepare_graph_partition(single['batch'], single['edge_index'], 1)
    if normalization == "pnorm":
        with pytest.raises(ValueError, match="number of systems"):
            merged(single)
    else:
        _compare(
            native(dict(single))["node_embedding"][:, :, None],
            merged(dict(single))["node_embedding"][:, :, None],
            "softmax graph-count independence",
        )
    restored = copy.deepcopy(merged)
    state = copy.deepcopy(merged.state_dict())
    with torch.no_grad():
        for value in restored.state_dict().values():
            value.zero_()
    restored.load_state_dict(state)
    _compare(
        merged(dict(data))["node_embedding"][:, :, None],
        restored(dict(data))["node_embedding"][:, :, None],
        "merged weights and guard reload",
    )


@pytest.mark.contract
def test_explicit_selected_system_and_eval_requirement(dtype, device):
    _, native, _ = _pair(dtype, device, composition=True)
    heterogeneous = _native(_data(dtype, device))
    selected = native.merge_experts(heterogeneous, system=1)
    with pytest.raises(ValueError, match="Charge"):
        selected(dict(heterogeneous))
    valid = _native(_consistent(dtype, device, selected=1))
    _compare(
        native(dict(valid))["node_embedding"][:, :, None],
        selected(dict(valid))["node_embedding"][:, :, None],
        "explicit nonzero merge system",
    )
    native.train()
    with pytest.raises(ValueError, match="evaluation"):
        native.merge_experts(valid, system=1)


@pytest.mark.contract
def test_merged_backbone_dataset_alias_guard(dtype, device):
    mapping = {"a": "a", "a_subset": "a", "b": "b"}
    source, native, _ = _pair(dtype, device, dataset_mapping=mapping)
    source_data = _consistent(dtype, device)
    source_data["dataset"] = ["a", "a_subset"]
    data = _native(source_data)
    from equitorch.data import prepare_label_route

    data["dataset_embedding_route"] = prepare_label_route(
        source_data["dataset"], mapping, device=device
    )
    merged = native.merge_experts(data, system=1)
    expected = source(RefData(**source_data))["node_embedding"]
    actual = _basis(dtype, device)(merged(dict(data))["node_embedding"])
    _compare(expected[:, :, None], actual[:, :, None], "semantic dataset alias merge")
    for labels in (["a", "b"], ["a", "unknown"]):
        with pytest.raises(ValueError, match="Dataset"):
            merged(dict(data, dataset=labels))
