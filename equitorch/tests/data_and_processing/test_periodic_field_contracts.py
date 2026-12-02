"""Canonical Cartesian shifts and explicit source lattice offsets.

Positions, Cartesian shifts/vectors and their covectors are polar vectors.
Lattice shift coordinates and cell row labels are invariant; cell Cartesian
columns rotate. Integer graph labels and topology remain fixed. Joint packed
position/cell gradients and three Hessian actions use the full direct-sum norm.
Neural parameter comparisons retain full Frobenius norms in Source coordinates.
Actual source geometry and network methods are called without replacement.
"""

import importlib

import pytest
import torch

from equitorch.data import SpeciesTable
from equitorch.processing import edge_displacements
from equitorch.tests.utils.metrics import _compare, _check, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry, nequip as nq, allegro as al

dtype, device = symmetry.dtype, symmetry.device


def _frames(dtype, device):
    cell = torch.tensor(
        [[2.4, 0.3, -0.2], [0.1, 2.2, 0.4], [0.2, -0.1, 2.6]],
        dtype=dtype,
        device=device,
    )
    fractional = torch.tensor(
        [[0.12, 0.21, 0.14], [0.84, 0.18, 0.24], [0.31, 0.79, 0.68]],
        dtype=dtype,
        device=device,
    )
    other = cell * cell.new_tensor([[1.1, 1.0, 1.0], [1.0, 0.9, 1.0], [1.0, 1.0, 1.2]])
    return [
        dict(
            pos=fractional @ value,
            cell=value,
            pbc=torch.ones(3, dtype=torch.bool, device=device),
            atomic_numbers=torch.tensor([1, 8, 1], device=device),
        )
        for value in (cell, other)
    ]


def _graph(framework, dtype, device):
    api = importlib.import_module("equitorch.convert.models." + framework)
    return api.convert_atomic_data(
        _frames(dtype, device), r_max=2.8, species=SpeciesTable((8, 1)), dtype=dtype
    )


@pytest.mark.contract
@pytest.mark.parametrize("framework", ["nequip", "allegro", "mace"])
def test_all_graph_preparations_use_cartesian_shift_values_and_cell_derivatives(
    framework, dtype, device
):
    torch.manual_seed(290)
    graph = _graph(framework, dtype, device)
    units, index, batch = graph["unit_shifts"], graph["edge_index"], graph["batch"]
    assert bool((units != 0).any())
    expected = torch.bmm(units.unsqueeze(1), graph["cell"][batch[index[0]]]).squeeze(1)
    _compare(
        expected,
        graph["edge_cell_shift"],
        "canonical Cartesian shift",
        representation_axes=(-1,),
    )
    assert not torch.equal(units, graph["edge_cell_shift"])
    geometry = torch.cat(
        (graph["pos"].flatten(), graph["cell"].flatten())
    ).requires_grad_()
    split = graph["pos"].numel()

    def evaluate(x, reference):
        pos, cell = (
            x[:split].reshape_as(graph["pos"]),
            x[split:].reshape_as(graph["cell"]),
        )
        if reference and framework != "mace":
            from nequip.nn.utils import with_edge_vectors_

            api = importlib.import_module("equitorch.convert.models." + framework)
            result = with_edge_vectors_(
                api.reference_input(dict(graph, pos=pos, cell=cell))
            )
            return result["edge_vectors"]
        shifts = torch.einsum("ei,eij->ej", units, cell[batch[index[0]]])
        if reference:
            from equitorch.tests.utils import mace  # noqa: F401 - actual source loader
            from mace.modules.utils import get_edge_vectors_and_lengths

            return get_edge_vectors_and_lengths(pos, index, shifts)[0]
        return edge_displacements(pos, index, cartesian_shifts=shifts)

    a, b = evaluate(geometry, True), evaluate(geometry, False)
    _compare(a, b, "actual live periodic vectors", representation_axes=(-1,))
    probe = torch.randn_like(a)
    losses = [
        ((v * probe).sum() * 0.01).sin() + 0.002 * v.square().sum() for v in (a, b)
    ]
    gs = [torch.autograd.grad(v, geometry, create_graph=True)[0] for v in losses]
    _compare(*gs, "joint periodic geometry gradient", representation_axes=(0,))
    for _ in range(3):
        tangent = torch.randn_like(geometry)
        hs = [
            torch.autograd.grad((g * tangent).sum(), geometry, retain_graph=True)[0]
            for g in gs
        ]
        _compare(
            *hs,
            "joint periodic geometry three HVP",
            second=True,
            representation_axes=(0,),
        )
    rotation = symmetry.rotation_matrix(dtype, device)
    rotated = edge_displacements(
        graph["pos"] @ rotation.T,
        index,
        unit_shifts=units,
        cell=graph["cell"] @ rotation.T,
        batch=batch,
    )
    symmetry.assert_equivariant(rotated, graph["edge_vectors"] @ rotation.T)


@pytest.mark.contract
@pytest.mark.parametrize("framework", ["nequip", "allegro"])
def test_actual_periodic_models_joint_cell_position_and_parameter_hvps(
    framework, dtype, device
):
    torch.manual_seed(291)
    utils = nq if framework == "nequip" else al
    api = importlib.import_module("equitorch.convert.models." + framework)
    if framework == "nequip":
        cfg = nq.default_cfg(
            type_names=["O", "H"],
            num_features=3,
            l_max=1,
            num_layers=2,
            num_bessels=4,
            radial_mlp_width=4,
            r_max=2.8,
            do_derivatives=False,
        )
    else:
        cfg = al.default_cfg(
            type_names=["O", "H"],
            num_layers=2,
            l_max=1,
            r_max=2.8,
            num_tensor_features=2,
            num_scalar_features=3,
            radial_chemical_embed_dim=4,
            scalar_embed_mlp_width=4,
            allegro_mlp_width=4,
            readout_mlp_width=3,
        )
    with utils.default_dtype(dtype):
        source, target = (
            utils.build_reference_model(cfg).to(device),
            utils.build_eqt_model(cfg).to(device),
        )
    conversion = api.convert_weights(source, target)
    data = _graph(framework, dtype, device)
    split = data["pos"].numel()
    x = torch.cat((data["pos"].flatten(), data["cell"].flatten()))

    def energy(module, value, reference=False):
        sample = dict(
            data,
            pos=value[:split].reshape_as(data["pos"]),
            cell=value[split:].reshape_as(data["cell"]),
        )
        sample = api.reference_input(sample) if reference else api.model_input(sample)
        # Use the actual registered energy core so force-forward graph lifetime
        # does not consume the joint position/cell graph before higher AD.
        body = module.func if reference and framework == "allegro" else module.model.func
        return body(sample)["total_energy"].reshape(2, 1, 1, 1)

    _check(
        source,
        target,
        conversion,
        x,
        reference_call=lambda m, v: energy(m, v, True),
        target_call=energy,
        input_hvp_projections=3,
        input_representation_axes=(0,),
        comparison_dtype=dtype,
        objective=lambda y: (y.sum() * 0.1).sin() + 0.03 * y.square().sum(),
    )
