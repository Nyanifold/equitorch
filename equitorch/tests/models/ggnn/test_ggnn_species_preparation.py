"""GGNN species preparation and exact reordered source parameter coordinates.

Atomic numbers and model ids are invariant discrete labels. Node permutations
transport both. Feature coefficient axes carry O(3), edge gradients/HVPs and
forces are Cartesian vectors. Parameter tests retain complete Frobenius axes.
Source classes/forward methods remain unmodified.
"""

import copy

import pytest
import torch

from equitorch.data import SpeciesTable
from equitorch.nn.models.ggnn import OneHotNodeEmbedding, EquFlash
from equitorch.nn.models.ggnn.atomic_reduce import AtomicReduce
from equitorch.convert import ConversionError
from equitorch.convert.models.ggnn import convert_atomic_data, convert_weights, verify_conversion
from equitorch.tests.utils.ggnn_model_helpers import _cfg, _data
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.ggnn import build_reference_equflash
from equitorch.tests.utils import symmetry

device = symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_species_encoding_is_explicit_and_keeps_live_geometry(device):
    data = {k: v.to(device) for k, v in _data().items()}
    data["pos"].requires_grad_(True)
    data["edge_vec"] = (
        data["pos"][data["edge_index"][1]] - data["pos"][data["edge_index"][0]]
    )
    species = SpeciesTable((8, 1, 6, 7))
    data["atom_types"] = torch.full((5,), -1, device=device)
    converted = convert_atomic_data(data, species=species)
    assert torch.equal(
        converted["atom_types"], torch.tensor([1, 2, 3, 0, 1], device=device)
    )
    assert converted["edge_vec"] is data["edge_vec"] and converted["pos"] is data["pos"]
    assert torch.equal(data["atom_types"], torch.full((5,), -1, device=device))
    assert converted["atom_types"].dtype == torch.long
    permutation = torch.tensor([4, 1, 3, 0, 2], device=device)
    moved = dict(data, atomic_numbers=data["atomic_numbers"][permutation])
    assert torch.equal(
        convert_atomic_data(moved, species=species)["atom_types"],
        converted["atom_types"][permutation],
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "bad",
    [
        torch.tensor([0.5]),
        torch.tensor([True]),
        torch.tensor([-1]),
        torch.tensor([2]),
        torch.ones(1, 1, dtype=torch.long),
    ],
)
def test_node_projection_rejects_invalid_canonical_ids(bad):
    module = OneHotNodeEmbedding(2, "3x0e", False, {1: 0, 8: 1})
    data = {"atom_types": bad}
    with pytest.raises((ValueError, RuntimeError), match="atom_types"):
        module(data)
    assert data["atom_types"] is bad and set(data) == {"atom_types"}
    assert not hasattr(module, "type_map")


@pytest.mark.model
@pytest.mark.parity
def test_node_projection_requires_prepared_types():
    module = OneHotNodeEmbedding(2, "3x0e", False, {1: 0, 8: 1})
    with pytest.raises(KeyError, match="atom_types"):
        module({"atomic_numbers": torch.tensor([1, 8])})
    ids = torch.tensor([1, 0, 1])
    result = module({"atom_types": ids})
    assert result["atom_types"] is ids and "atom_mapper" not in result


@pytest.mark.model
@pytest.mark.parity
def test_actual_v1_global_species_permutation_includes_scale_rows(device):
    torch.manual_seed(517)
    source_config = _cfg(num_layers=1, lmax=1, channel=4)
    source_config["shift"] = {1: 0.2, 6: -0.3, 7: 0.7, 8: 1.1}
    source_config["scale"] = {1: 0.8, 6: 1.2, 7: 1.5, 8: 2.0}
    changed = copy.deepcopy(source_config)
    changed["type_map"] = {8: 0, 1: 1, 6: 2, 7: 3}
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float32)
        source = build_reference_equflash(source_config).to(device)
        native = EquFlash(changed).to(device)
    finally:
        torch.set_default_dtype(previous)
    report = convert_weights(source, native)
    graph = {k: v.to(device) for k, v in _data().items()}
    data = convert_atomic_data(graph, species=native.node_embedding.species)
    checked = verify_conversion(source, native, data, conversion=report)
    assert checked.fully_verified
    first = source(dict(data))
    second = native(dict(data))
    for name in ("energy", "atomic_energy", "forces", "stress"):
        _compare(
            first[name],
            second[name],
            "reordered v1 " + name,
            representation_axes=(-1,) if name in ("forces", "stress") else (),
        )
    order = torch.tensor([3, 0, 1, 2], device=device)
    for name in ("shift", "scale"):
        _compare(
            getattr(source.atomic_reduce.rescale_atomic_energy, name)[order],
            getattr(native.atomic_reduce.rescale_atomic_energy, name),
            "species scale row " + name,
            representation_axes=(0,),
        )


@pytest.mark.model
@pytest.mark.parity
def test_actual_v1_species_set_mismatch_is_atomic():
    cfg = _cfg(num_layers=1, lmax=1, channel=4)
    source = build_reference_equflash(cfg)
    changed = copy.deepcopy(cfg)
    changed["type_map"] = {1: 0, 6: 1, 7: 2, 9: 3}
    native = EquFlash(changed)
    before = copy.deepcopy(native.state_dict())
    with pytest.raises(ConversionError, match="species differ"):
        convert_weights(source, native)
    assert all(torch.equal(before[k], v) for k, v in native.state_dict().items())


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "integer_dtype", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]
)
def test_prepared_integer_widths_are_shared_by_projection_and_readout(
    integer_dtype, device
):
    model = EquFlash(_cfg(num_layers=1, lmax=1, channel=4)).to(device)
    data = {k: v.to(device) for k, v in _data().items()}
    reference = model(dict(data))
    data["atom_types"] = data["atom_types"].to(integer_dtype)
    actual = model(data)
    for name in reference:
        _compare(
            reference[name],
            actual[name],
            "prepared species integer width " + name,
            representation_axes=(-1,) if name in ("forces", "stress") else (),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "bad",
    [
        torch.tensor([-1, 0]),
        torch.tensor([2, 0]),
        torch.tensor([0]),
        torch.tensor([0.0, 1.0]),
    ],
)
def test_atomic_readout_requires_canonical_type_domain(bad):
    model = AtomicReduce("4x0e", 0.2, 0.7, {1: 0, 8: 1}, False)
    with pytest.raises((ValueError, RuntimeError), match="atom_types"):
        model(dict(x=torch.randn(2, 4), atom_types=bad))
