"""Canonical periodic geometry and current UMA input/constructor contracts.

Positions, cell rows and displacement vectors carry Cartesian indices. Unit
shifts, atom ids, graph ownership and topology are invariant. Source UMA uses
the opposite vector and opposite cell offsets from canonical target-minus-
source storage. Gradients/HVPs carry the dual Cartesian/cell actions; all
comparisons retain representation L2/worst vectors. Graph search is discrete;
derivatives are evaluated within a fixed neighbor domain.
"""

import copy
import itertools
import json

import pytest
import torch

from equitorch.convert.models.fairchem import (
    convert_atomic_data,
    to_reference_data,
    verify_conversion,
    convert_weights,
)
from equitorch.nn.models.fairchem import eSCNMDBackbone, eSCNMDMoeBackbone
from equitorch.processing import radius_graph, edge_geometry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.fairchem_parity_helpers import _small_cfg
from equitorch.tests.utils.fairchem import build_reference_backbone, build_eqt_backbone
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _data(dtype, device, periodic=True):
    return dict(
        pos=torch.tensor(
            [
                [0.1, 0.1, 0.2],
                [0.5, 0.15, 0.24],
                [0.2, 0.1, 0.2],
                [0.6, 0.1, 0.2],
                [0.25, 0.3, 0.1],
            ],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 1, 6, 1], device=device),
        batch=torch.tensor([0, 0, 1, 1, 2], device=device),
        natoms=torch.tensor([2, 2, 1, 0], device=device),
        cell=torch.diag(torch.tensor([1.0, 3.0, 3.0], dtype=dtype, device=device))
        .expand(4, -1, -1)
        .clone(),
        pbc=torch.tensor(
            [[periodic, periodic, periodic], [False] * 3, [False] * 3, [False] * 3],
            device=device,
        ),
        charge=torch.zeros(4, dtype=dtype, device=device),
        spin=torch.zeros(4, dtype=dtype, device=device),
    )


def _records(edges, shifts, node_ids=None):
    if node_ids is not None:
        edges = node_ids[edges]
    return sorted(
        (int(a), int(b), tuple(int(v) for v in s))
        for (a, b), s in zip(edges.T.tolist(), shifts.tolist())
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("periodic", [False, True])
def test_radius_graph_periodic_images_empty_graphs_and_node_order(
    periodic, dtype, device
):
    data = _data(dtype, device, periodic)
    graph = radius_graph(
        data["pos"], data["batch"], 4, 0.75, cell=data["cell"], pbc=data["pbc"]
    )
    expected = []
    for a, b in itertools.product(range(5), repeat=2):
        owner = int(data["batch"][a])
        if data["batch"][b] != owner:
            continue
        for image in itertools.product((-1, 0, 1), repeat=3):
            if a == b and image == (0, 0, 0):
                continue
            if any(image[k] and not data["pbc"][owner, k] for k in range(3)):
                continue
            vector = (
                data["pos"][b]
                - data["pos"][a]
                + data["pos"].new_tensor(image) @ data["cell"][owner]
            )
            if vector.norm() < 0.75:
                expected.append((a, b, image))
    assert _records(graph["edge_index"], graph["unit_shifts"]) == sorted(expected)
    assert graph["nedges"].tolist() == ([4, 2, 0, 0] if periodic else [2, 2, 0, 0])
    permutation = torch.tensor([2, 0, 4, 3, 1], device=device)
    reordered = radius_graph(
        data["pos"][permutation],
        data["batch"][permutation],
        4,
        0.75,
        cell=data["cell"],
        pbc=data["pbc"],
    )
    assert _records(
        reordered["edge_index"], reordered["unit_shifts"], permutation
    ) == sorted(expected)
    # Conversion and runtime search use this same graph, preserving empty graphs.
    converted = convert_atomic_data(data, 0.75, otf_graph=True)
    assert torch.equal(converted["edge_index"], graph["edge_index"])
    assert torch.equal(converted["unit_shifts"], graph["unit_shifts"])
    assert torch.equal(converted["nedges"], graph["nedges"])


@pytest.mark.model
@pytest.mark.parity
def test_actual_source_periodic_geometry_joint_derivatives(dtype, device):
    from fairchem.core.graph.compute import get_pbc_distances

    data = _data(dtype, device)
    graph = radius_graph(
        data["pos"], data["batch"], 4, 0.75, cell=data["cell"], pbc=data["pbc"]
    )
    pos, cell = [
        value.detach().requires_grad_(True) for value in (data["pos"], data["cell"])
    ]
    source = get_pbc_distances(
        pos,
        graph["edge_index"],
        cell,
        -graph["unit_shifts"],
        graph["nedges"],
        return_distance_vec=True,
    )
    vectors, length = edge_geometry(
        pos, graph["edge_index"], graph["unit_shifts"], cell, data["batch"]
    )
    _compare(
        source["distance_vec"],
        -vectors,
        "actual periodic vector sign",
        representation_axes=(-1,),
    )
    _compare(
        source["distances"], length, "actual periodic lengths", representation_axes=()
    )
    probe = torch.randn_like(vectors)

    def loss(v, d):
        return ((v * probe).sum() / 10).sin() + 0.1 * d.pow(3).sum()

    ga, gb = [
        torch.autograd.grad(value, (pos, cell), create_graph=True)
        for value in (
            loss(source["distance_vec"], source["distances"]),
            loss(-vectors, length),
        )
    ]
    for i, (a, b) in enumerate(zip(ga, gb)):
        _compare(
            a,
            b,
            "periodic position/cell gradient",
            representation_axes=(-1,) if i == 0 else (-2, -1),
        )
    for _ in range(3):
        tangent = (torch.randn_like(pos) * 0.1, torch.randn_like(cell) * 0.1)
        ha, hb = [
            torch.autograd.grad(
                sum((g * t).sum() for g, t in zip(grad, tangent)),
                (pos, cell),
                retain_graph=True,
            )
            for grad in (ga, gb)
        ]
        for i, (a, b) in enumerate(zip(ha, hb)):
            _compare(
                a,
                b,
                "periodic position/cell 3HVP",
                second=True,
                representation_axes=(-1,) if i == 0 else (-2, -1),
            )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("periodic", [False, True])
def test_actual_complete_uma_and_public_otf(periodic, dtype, device, record_property):
    cfg = _small_cfg(
        sphere_channels=2,
        lmax=1,
        mmax=1,
        hidden_channels=3,
        cutoff=0.75,
        ff_type="spectral",
    )
    with default_dtype(dtype):
        source = build_reference_backbone(cfg).to(device)
        native = build_eqt_backbone(cfg).to(device)
    conversion = convert_weights(source, native)
    data = _data(dtype, device, periodic)
    data.update(
        radius_graph(
            data["pos"], data["batch"], 4, 0.75, cell=data["cell"], pbc=data["pbc"]
        )
    )
    verified = verify_conversion(source, native, data, conversion=conversion)
    assert verified.fully_verified
    record_property(
        "uma_model_verification",
        json.dumps(
            {
                "dtype": str(dtype),
                "device": device,
                "periodic": periodic,
                "scope": sorted(verified.scope),
                "metrics": {
                    name: metric.worst_l2
                    for name, metric in verified.comparisons.items()
                },
            }
        ),
    )
    otf = copy.deepcopy(native)
    otf.otf_graph = True
    devices = [torch.cuda.current_device()] if device == "cuda" else []

    def run(model):
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed(518)
            return model(dict(data))["node_embedding"]

    _compare(
        run(native),
        run(otf),
        "public OTF versus explicit periodic graph",
        representation_axes=(-2,),
    )
    reference_data = to_reference_data(data)
    assert torch.equal(reference_data["cell_offsets"], -data["unit_shifts"])
    assert (
        reference_data["pos"] is data["pos"] and reference_data["cell"] is data["cell"]
    )
    roundtrip = convert_atomic_data(reference_data, 0.75)
    assert torch.equal(roundtrip["unit_shifts"], data["unit_shifts"])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("constructor", [eSCNMDBackbone, eSCNMDMoeBackbone])
@pytest.mark.parametrize(
    "argument",
    [
        "use_pbc",
        "use_pbc_single",
        "max_neighbors",
        "num_sphere_samples",
        "dataset_list",
        "use_cuda_graph_wigner",
        "use_quaternion_wigner",
        "radius_pbc_version",
        "always_use_pbc",
        "edge_chunk_size",
    ],
)
def test_constructor_rejects_ignored_source_arguments(constructor, argument):
    with pytest.raises(TypeError, match=argument):
        constructor(**{argument: True})


@pytest.mark.model
@pytest.mark.parity
def test_periodic_data_requires_cell_and_consistent_offsets():
    data = _data(torch.float64, "cpu")
    with pytest.raises(ValueError, match="explicit cell"):
        radius_graph(data["pos"], data["batch"], 4, 0.75, pbc=data["pbc"])
    data.update(
        radius_graph(
            data["pos"], data["batch"], 4, 0.75, cell=data["cell"], pbc=data["pbc"]
        )
    )
    with pytest.raises(ValueError, match="disagree"):
        convert_atomic_data(dict(data, cell_offsets=data["unit_shifts"]), 0.75)


@pytest.mark.model
@pytest.mark.parity
def test_isolated_otf_graph_has_no_artificial_edges(dtype, device):
    cfg = _small_cfg(
        sphere_channels=2,
        lmax=1,
        mmax=1,
        hidden_channels=3,
        cutoff=0.75,
        ff_type="spectral",
        otf_graph=True,
    )
    with default_dtype(dtype):
        native = build_eqt_backbone(cfg).to(device)
    data = _data(dtype, device, periodic=False)
    data["pos"] = data["pos"][:1]
    data["atomic_numbers"] = data["atomic_numbers"][:1]
    data["batch"] = data["batch"][:1]
    data["natoms"] = data["natoms"].new_tensor([1, 0, 0, 0])
    observed = []
    hook = native.edge_frame.register_forward_pre_hook(
        lambda _, args: observed.append(args[0].shape)
    )
    try:
        output = native(data)["node_embedding"]
    finally:
        hook.remove()
    assert observed == [(0, 3)]
    assert output.shape == (1, 4, 2) and torch.isfinite(output).all()


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    reason="Original UMA Euler Safeacos saves a detached clamped value, losing its nonzero second derivative",
)
def test_original_euler_acos_curvature_pending():
    from fairchem.core.models.uma.common.rotation import Safeacos

    x = torch.tensor([0.3], dtype=torch.float64, requires_grad=True)
    first = torch.autograd.grad(Safeacos.apply(x).sum(), x, create_graph=True)[0]
    expected = -x / (1 - x.square()).pow(1.5)
    assert expected.norm() > 0.3
    assert first.requires_grad
    actual = torch.autograd.grad(first.sum(), x)[0]
    _compare(actual, expected, "original Euler acos curvature", representation_axes=())
