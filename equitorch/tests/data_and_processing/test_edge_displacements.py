"""Shared displacement arithmetic against untouched NequIP/MACE geometry.

Positions, cell rows, Cartesian offsets and vectors carry Cartesian indices;
lattice coordinates and graph ids are invariant. Gradients/HVPs carry dual
actions. Cached sqrt(sum(square)) and vector_norm retain their distinct zero
derivatives. Topology is discrete; OTF tests compare edge sets independently of
edge ordering and assert native fixed-topology agreement, not source OTF RNG.
"""

import copy
import importlib

import pytest
import torch

from equitorch.processing import edge_displacements, edge_geometry
from equitorch.nn.models.nequip.embedding import with_edge_vectors_
from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import nequip as utils, symmetry

from equitorch.tests.utils.edge_displacements_helpers import (
    _data as _data,
)

dtype, device = symmetry.dtype, symmetry.device
KEYS = {
    name: name
    for name in ("pos", "cell", "batch", "edge_index", "unit_shifts", "edge_vectors")
}
KEYS["edge_length"] = "edge_lengths"


def _source(values, batch, edges, profile, lengths=True):
    pos, cell, shifts = values
    data = dict(pos=pos, edge_index=edges, edge_cell_shift=shifts)
    if profile != "no_cell":
        data["cell"] = cell
    if profile not in ("no_cell", "single"):
        data["batch"] = batch
    return importlib.import_module("nequip.nn.utils").with_edge_vectors_(
        data, with_lengths=lengths
    )


def _compare_derivatives(original, native, values, *, comparison_dtype=None):
    a = tuple(x.detach().requires_grad_() for x in values)
    b = tuple(x.detach().requires_grad_() for x in values)
    va, vb = original(a), native(b)
    for u, v in zip(va, vb):
        if u.numel():
            _compare(
                u,
                v,
                "actual displacement output",
                representation_axes=(-1,) if u.shape[-1] == 3 else (),
                comparison_dtype=comparison_dtype,
            )
        else:
            assert u.shape == v.shape
    loss = lambda out: out[0].square().sum() + out[1].pow(4).sum() * 0.07  # noqa: E731
    ga = torch.autograd.grad(loss(va), a, create_graph=True, allow_unused=True)
    gb = torch.autograd.grad(loss(vb), b, create_graph=True, allow_unused=True)
    gradient_axes = ((-1,), (-2, -1), ())
    for index, (u, v) in enumerate(zip(ga, gb)):
        assert (u is None) == (v is None)
        if u is not None and u.numel():
            _compare(
                u,
                v,
                "joint displacement gradient",
                representation_axes=gradient_axes[index],
                comparison_dtype=comparison_dtype,
            )
    for _ in range(3):
        directions = tuple(torch.randn_like(x) for x in a)
        second = []
        for inputs, gradients in ((a, ga), (b, gb)):
            score = sum(
                (g * d).sum()
                for g, d in zip(gradients, directions)
                if g is not None and g.requires_grad
            )
            second.append(
                torch.autograd.grad(score, inputs, allow_unused=True, retain_graph=True)
            )
        for index, (u, v) in enumerate(zip(*second)):
            assert (u is None) == (v is None)
            if u is not None and u.numel():
                _compare(
                    u,
                    v,
                    "joint displacement three-HVP",
                    second=True,
                    representation_axes=gradient_axes[index],
                    comparison_dtype=comparison_dtype,
                )


@pytest.mark.unit
@pytest.mark.parametrize("profile", ["no_cell", "single", "batched", "empty"])
def test_actual_nequip_cache_wrapper_and_joint_geometry(profile, dtype, device):
    pos, cell, shifts, batch, edges = _data(dtype, device)
    if profile == "single":
        cell = cell[:1]
    if profile == "empty":
        edges, shifts = edges[:, :0], shifts[:0]

    def original(values):
        out = _source(values, batch, edges, profile)
        return out["edge_vectors"], out["edge_lengths"]

    def native(values):
        p, c, s = values
        data = dict(pos=p, edge_index=edges, unit_shifts=s)
        if profile != "no_cell":
            data["cell"] = c
        if profile not in ("no_cell", "single"):
            data["batch"] = batch
        out = with_edge_vectors_(data, KEYS)
        return out["edge_vectors"], out["edge_lengths"]

    _compare_derivatives(original, native, (pos, cell, shifts))


@pytest.mark.unit
@pytest.mark.parametrize("execution", ["einsum", "sum", "matmul"])
def test_other_matrix_executions_against_actual_nequip(execution, dtype, device):
    pos, cell, shifts, batch, edges = _data(dtype, device)

    def original(values):
        vector = _source(values, batch, edges, "batched", lengths=False)["edge_vectors"]
        return vector, vector.square().sum(-1, keepdim=True)

    def native(values):
        p, c, s = values
        vector = edge_displacements(
            p, edges, unit_shifts=s, cell=c, batch=batch, matrix_execution=execution
        )
        return vector, vector.square().sum(-1, keepdim=True)

    _compare_derivatives(original, native, (pos, cell, shifts))


@pytest.mark.unit
def test_integer_lattice_coordinates_and_physical_actions(dtype, device):
    pos, cell, shifts, batch, edges = _data(dtype, device)
    vector = edge_displacements(
        pos, edges, unit_shifts=shifts.long(), cell=cell, batch=batch
    )
    expected = _source((pos, cell, shifts), batch, edges, "batched", False)[
        "edge_vectors"
    ]
    _compare(expected, vector, "integer lattice coordinates", representation_axes=(-1,))
    R = -symmetry.rotation_matrix(dtype, device)
    rotated = edge_displacements(
        pos @ R.T, edges, unit_shifts=shifts.long(), cell=cell @ R.T, batch=batch
    )
    _compare(vector @ R.T, rotated, "displacement O3", representation_axes=(-1,))
    moved = edge_displacements(
        pos + pos.new_tensor([0.2, -0.4, 0.1]),
        edges,
        unit_shifts=shifts,
        cell=cell,
        batch=batch,
    )
    _compare(vector, moved, "displacement translation", representation_axes=(-1,))


@pytest.mark.unit
def test_zero_length_policies_and_cached_vector_identity():
    # Actual source NequIP cache uses sqrt(sum(square)); its zero gradient is
    # undefined. Actual MACE vector_norm uses a zero first gradient instead.
    cached = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    source = importlib.import_module("nequip.nn.utils").with_edge_vectors_(
        {"edge_vectors": cached}
    )
    target = with_edge_vectors_({"edge_vectors": cached}, KEYS)
    assert target["edge_vectors"] is cached
    for out in (source, target):
        assert torch.isnan(
            torch.autograd.grad(out["edge_lengths"].sum(), cached, retain_graph=True)[0]
        ).all()
    from equitorch.tests.utils import mace  # noqa: F401 - load actual source package

    get_vectors = importlib.import_module(
        "mace.modules.utils"
    ).get_edge_vectors_and_lengths
    pos = torch.zeros(2, 3, dtype=torch.float64, requires_grad=True)
    edges = torch.tensor([[0, 1], [1, 0]])
    _, length = get_vectors(pos, edges, torch.zeros(2, 3, dtype=torch.float64))
    _, native_length = edge_geometry(
        pos,
        edges,
        torch.zeros(2, 3, dtype=torch.long),
        torch.eye(3, dtype=torch.float64)[None],
        torch.zeros(2, dtype=torch.long),
    )
    for value in (length, native_length):
        assert torch.equal(
            torch.autograd.grad(value.sum(), pos, retain_graph=True)[0],
            torch.zeros_like(pos),
        )


@pytest.mark.unit
def test_displacement_rejects_conflicting_and_incomplete_geometry():
    pos, cell, shifts, batch, edges = _data(torch.float64, "cpu")
    for kwargs in (
        dict(unit_shifts=shifts),
        dict(cell=cell),
        dict(unit_shifts=shifts, cell=cell),
        dict(unit_shifts=shifts, cell=cell, batch=batch, cartesian_shifts=shifts),
        dict(cartesian_shifts=shifts[:1]),
        dict(matrix_execution="unknown"),
        dict(unit_shifts=shifts, cell=cell, batch=batch.float()),
    ):
        with pytest.raises(ValueError):
            edge_displacements(pos, edges, **kwargs)


@pytest.mark.unit
@pytest.mark.parametrize("lattice_dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("batched_cell", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_shared_cell_post_gather_lattice_dtype_and_three_hvps(
    lattice_dtype, batched_cell, empty, dtype, device
):
    pos, cell, shifts, _, edges = _data(dtype, device)
    cell = cell[:1] if batched_cell else cell[0]
    cell = cell.to(torch.float64)
    shifts = shifts.to(torch.float64)
    if empty:
        edges, shifts = edges[:, :0], shifts[:0]

    def original(values):
        positions, lattice, images = values
        single = lattice[0] if batched_cell else lattice
        gathered = single.expand(images.shape[0], 3, 3).to(lattice_dtype)
        offsets = torch.bmm(images.to(lattice_dtype).unsqueeze(1), gathered).squeeze(1)
        vectors = positions[edges[1]] - positions[edges[0]] + offsets
        return vectors, torch.linalg.vector_norm(vectors, dim=-1)

    def native(values):
        positions, lattice, images = values
        vectors = edge_displacements(
            positions,
            edges,
            unit_shifts=images,
            cell=lattice,
            matrix_execution="matmul",
            lattice_dtype=lattice_dtype,
        )
        return vectors, torch.linalg.vector_norm(vectors, dim=-1)

    # FP64 storage does not recover precision lost in a differentiable FP32
    # position or lattice branch, including the covectors cast back to FP64.
    computation_dtype = (
        torch.float32
        if torch.float32 in (dtype, lattice_dtype)
        else torch.float64
    )
    _compare_derivatives(
        original, native, (pos, cell, shifts), comparison_dtype=computation_dtype
    )


@pytest.mark.unit
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("geometry", ["axis", "oblique"])
def test_ev3_otf_partition_cells_and_fixed_graph_agreement(
    periodic, geometry, dtype, device
):
    torch.manual_seed(82)
    args = dict(
        lmax=1,
        mmax=1,
        num_channels=2,
        attn_hidden_channels=2,
        num_heads=1,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=3,
        num_layers=1,
        max_num_elements=10,
        num_radial_basis=3,
        edge_channels=3,
        attn_activation="gate",
        ffn_activation="gate",
        use_grid_mlp=False,
        norm_type="sep_layer_norm",
        frame_policy="smooth",
        cutoff=0.75,
    )
    with utils.default_dtype(dtype):
        model = EquiformerV3EnergyModel(**args, otf_graph=True).to(device).eval()
    baseline = copy.deepcopy(model)
    baseline.otf_graph = False
    pos = torch.tensor(
        [[0.1, 0.1, 0.2], [0.2, 0.1, 0.2], [0.6, 0.1, 0.2], [0.7, 0.1, 0.2]],
        dtype=dtype,
        device=device,
    )
    batch = torch.tensor([0, 1, 0, 1], device=device)
    cell = torch.diag(pos.new_tensor([1.0, 3.0, 3.0])).repeat(3, 1, 1)
    cell[1, 0, 0] = 1.2
    cell[1, 1, 1] = 0.4
    if geometry == "oblique":
        pos = pos + pos.new_tensor(
            [
                [0.0, 0.0, 0.0],
                [0.04, 0.05, 0.12],
                [0.01, 0.17, 0.16],
                [0.04, 0.19, 0.33],
            ]
        )
        cell[0, 0, 1:] = cell.new_tensor([0.14, -0.08])
        cell[1, 0, 1:] = cell.new_tensor([-0.1, 0.11])
        cell[1, 1] = cell.new_tensor([0.09, 0.4, 0.07])
    pbc = torch.tensor(
        [[periodic, False, False], [periodic, periodic, False], [False] * 3],
        device=device,
    )
    pos.requires_grad_(True)
    cell.requires_grad_(True)
    graph = dict(
        pos=pos,
        cell=cell,
        batch=batch,
        pbc=pbc,
        atomic_numbers=torch.tensor([1, 6, 1, 6], device=device),
        ptr=torch.tensor([0, 2, 4, 4], device=device),
    )
    actual = model(graph)
    edges = graph["edge_index"]
    assert torch.equal(batch[edges[0]], batch[edges[1]])
    from equitorch.tests.utils import mace  # noqa: F401 - actual topology oracle

    neighborhood = importlib.import_module("mace.data.neighborhood").get_neighborhood
    expected = []
    expected_vectors = {}
    get_vectors = importlib.import_module(
        "mace.modules.utils"
    ).get_edge_vectors_and_lengths
    for owner in range(2):
        ids = torch.nonzero(batch == owner).flatten()
        e, shifts, s, _ = neighborhood(
            pos[ids].detach().cpu().numpy(),
            0.75,
            tuple(pbc[owner].cpu().tolist()),
            cell[owner].detach().cpu().numpy().copy(),
        )
        expected.extend(
            (int(ids[a]), int(ids[b]), tuple(map(int, image)))
            for (a, b), image in zip(e.T, s)
        )
        # EV3 follows OCP's FP32 post-gather lattice product even with FP64
        # positions. MACE supplies topology and the displacement definition.
        image = torch.as_tensor(s, device=device, dtype=torch.float32)
        lattice = cell[owner].to(torch.float32).expand(len(e.T), 3, 3)
        reference_shifts = torch.bmm(image.unsqueeze(1), lattice).squeeze(1).to(pos)
        source_vectors, _ = get_vectors(
            pos[ids], torch.as_tensor(e, device=device), reference_shifts
        )
        for (a, b), image, vector in zip(e.T, s, source_vectors):
            expected_vectors[(int(ids[a]), int(ids[b]), tuple(map(int, image)))] = (
                vector
            )
    observed = [
        (int(a), int(b), tuple(map(int, s)))
        for (a, b), s in zip(
            edges.T.cpu().tolist(), graph["unit_shifts"].cpu().tolist()
        )
    ]
    assert sorted(observed) == sorted(expected)
    _compare(
        torch.stack([expected_vectors[key] for key in observed]),
        graph["edge_vectors"],
        "OCP lattice policy with actual neighborhood oracle",
        representation_axes=(-1,),
    )
    fixed = dict(graph)
    fixed.pop("edge_vectors")
    fixed.pop("edge_lengths")
    expected_output = baseline(fixed)
    for key in ("total_energy", "forces"):
        _compare(
            actual[key],
            expected_output[key],
            "OTF fixed-domain native agreement",
            representation_axes=() if key == "total_energy" else (-1,),
        )
    assert actual["total_energy"][2] == 0

    def loss(out):
        return out["total_energy"].square().sum() + out["forces"].square().sum()

    ga, gb = [
        torch.autograd.grad(loss(out), (pos, cell), create_graph=True)
        for out in (actual, expected_output)
    ]
    for a, b in zip(ga, gb):
        _compare(a, b, "OTF " + geometry + " joint gradient", representation_axes=(-1,))
    if periodic:
        assert ga[1][0].norm() > 0 and ga[1][1].norm() > 0
    for _ in range(3):
        directions = (torch.randn_like(pos), torch.randn_like(cell))
        ha, hb = [
            torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(gradient, directions)),
                (pos, cell),
                retain_graph=True,
            )
            for gradient in (ga, gb)
        ]
        for a, b in zip(ha, hb):
            _compare(
                a,
                b,
                "OTF " + geometry + " joint three-HVP",
                second=True,
                representation_axes=(-1,),
            )


@pytest.mark.unit
@pytest.mark.compile
@pytest.mark.cuda
def test_displacement_cuda_fullgraph_materialized_joint_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    pos, cell, shifts, batch, edges = _data(dtype, "cuda")
    for execution in ("einsum", "sum", "matmul", "baddbmm"):

        def loss(p, c, s):
            vector = edge_displacements(
                p, edges, unit_shifts=s, cell=c, batch=batch, matrix_execution=execution
            )
            radius2 = vector.square().sum(-1)
            return (radius2.square() * vector.new_tensor(0.07) + radius2).sum()

        gradient = torch.func.grad(loss, argnums=(0, 1, 2))

        def bundle(p, c, s, dp, dc, ds):
            second = torch.func.grad(
                lambda x, y, z: sum(
                    (g * d).sum() for g, d in zip(gradient(x, y, z), (dp, dc, ds))
                ),
                argnums=(0, 1, 2),
            )
            return (*gradient(p, c, s), *second(p, c, s))

        compiled = torch.compile(bundle, fullgraph=True, dynamic=False)
        directions = tuple(torch.randn_like(x) for x in (pos, cell, shifts))
        compiled(pos, cell, shifts, *directions)
        for _ in range(3):
            directions = tuple(torch.randn_like(x) for x in (pos, cell, shifts))
            for index, (a, b) in enumerate(
                zip(
                    bundle(pos, cell, shifts, *directions),
                    compiled(pos, cell, shifts, *directions),
                )
            ):
                _compare(
                    a,
                    b,
                    "compiled displacement gradient/HVP",
                    second=index >= 3,
                    representation_axes=() if index % 3 == 2 else (-1,),
                )
