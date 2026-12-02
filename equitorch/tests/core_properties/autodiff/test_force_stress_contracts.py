"""Actual NequIP strain readout with live position/cell/weight derivatives.

Energy and stiffness are invariant. Positions, forces and each cell row carry
Cartesian vectors; stress and virial carry two Cartesian indices. Cell lattice
row labels do not rotate. For invariant losses position/cell gradients and joint
HVPs carry their corresponding dual axes. L2 comparisons preserve those axes.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.nn.readouts.gradient import ForceStressOutput
from equitorch.tests.utils import nequip as utils
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

dtype, device = symmetry.dtype, symmetry.device


class PairEnergy(nn.Module):
    def __init__(self, dtype, device):
        super().__init__()
        from e3nn import o3

        self.irreps_in = {"pos": o3.Irreps("1o")}
        self.irreps_out = {"total_energy": o3.Irreps("0e")}
        self.stiffness = nn.Parameter(torch.tensor(0.7, dtype=dtype, device=device))

    def forward(self, data):
        output = dict(data)
        p, edges = data["pos"], data["edge_index"]
        batch = data.get(
            "batch", torch.zeros(p.shape[0], dtype=torch.long, device=p.device)
        )
        count = data["ptr"].shape[0] - 1 if "ptr" in data else 1
        cell = data.get("cell")
        vectors = p[edges[1]] - p[edges[0]]
        if cell is not None:
            cells = cell.reshape(-1, 3, 3).expand(count, 3, 3)
            vectors = vectors + torch.einsum(
                "ei,eij->ej", data["unit_shifts"], cells[batch[edges[0]]]
            )
        radius2 = vectors.square().sum(-1)
        edge = self.stiffness.square() * (0.5 * radius2 + 0.07 * radius2.square())
        output["total_energy"] = p.new_zeros(count).index_add(0, batch[edges[0]], edge)
        return output


def _data(dtype, device, profile):
    p = torch.tensor(
        [[0.1, 0.2, -0.1], [0.6, 0.3, 0.4], [0.2, -0.1, 0.3], [0.7, 0.2, -0.2]],
        dtype=dtype,
        device=device,
    )
    base = dict(
        pos=p,
        edge_index=torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=device),
        unit_shifts=torch.tensor(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=dtype, device=device
        ),
    )
    if profile == "unbatched":
        return base
    count = 3 if profile == "empty_graph" else 2
    base.update(
        batch=torch.tensor([0, 0, 1, 1], device=device),
        ptr=torch.tensor([0, 2, 4, 4] if count == 3 else [0, 2, 4], device=device),
        num_atoms=torch.tensor([2, 2, 0] if count == 3 else [2, 2], device=device),
    )
    cell = torch.tensor(
        [[3.1, 0.1, 0], [0, 2.7, 0.1], [0.2, 0, 3.5]], dtype=dtype, device=device
    )
    if profile == "shared_cell":
        base["cell"] = cell
    else:
        cells = cell.unsqueeze(0).repeat(count, 1, 1)
        cells[1, 0] *= -1  # Left-handed cell still has positive physical volume.
        base["cell"] = cells
    return base


@pytest.mark.higher_ad
@pytest.mark.parametrize(
    "profile", ["unbatched", "shared_cell", "per_graph_cell", "empty_graph"]
)
def test_original_force_stress_training_and_joint_hvps(profile, dtype, device):
    source_body = PairEnergy(dtype, device)
    target_body = copy.deepcopy(source_body)
    source = utils.RefForceStressOutput(source_body).train().to(device)
    target = ForceStressOutput(target_body).train().to(device)
    data = _data(dtype, device, profile)
    values, variables = [], []
    for wrapper in (source, target):
        pos = data["pos"].detach().clone().requires_grad_(True)
        sample = dict(data, pos=pos)
        inputs = [pos]
        if "cell" in data:
            cell = data["cell"].detach().clone().requires_grad_(True)
            sample["cell"] = cell
            inputs.append(cell)
        inputs.append(wrapper.func.stiffness)
        values.append(wrapper(sample))
        variables.append(tuple(inputs))
    for key, axes in [("total_energy", ()), ("forces", (-1,)), ("virial", (-2, -1))]:
        _compare(
            values[0][key],
            values[1][key],
            "strain readout " + key,
            representation_axes=axes,
        )
    if "cell" in data:
        _compare(
            values[0]["stress"],
            values[1]["stress"],
            "strain readout stress",
            representation_axes=(-2, -1),
        )
        volume = (
            torch.linalg.det(data["cell"].reshape(-1, 3, 3)).abs().reshape(-1, 1, 1)
        )
        _compare(
            values[1]["stress"] * volume,
            -values[1]["virial"],
            "signed stress virial",
            representation_axes=(-2, -1),
        )
        assert values[1]["stress"].requires_grad and values[1]["virial"].requires_grad
    axes = [(-1,)] + ([(-1,)] if "cell" in data else []) + [()]

    def loss(out):
        score = 0.1 * out["forces"].square().sum() + 0.03 * out["virial"].square().sum()
        return score + (out["stress"].square().sum() if out["stress"].numel() else 0)

    gradients = [
        torch.autograd.grad(loss(out), xs, create_graph=True)
        for out, xs in zip(values, variables)
    ]
    assert gradients[1][-1].norm() > 1e-6
    for a, b, action in zip(*gradients, axes):
        _compare(a, b, "strain loss joint gradient", representation_axes=action)
    for _ in range(3):
        tangents = tuple(torch.randn_like(value) * 0.1 for value in variables[0])
        projected = [
            torch.autograd.grad(
                sum((g * t).sum() for g, t in zip(gs, tangents)), xs, retain_graph=True
            )
            for gs, xs in zip(gradients, variables)
        ]
        for a, b, action in zip(*projected, axes):
            _compare(
                a, b, "strain loss joint 3HVP", second=True, representation_axes=action
            )


@pytest.mark.higher_ad
def test_no_grad_derivatives_and_energy_only_modes(dtype, device):
    data = _data(dtype, device, "per_graph_cell")
    data["pos"] = data["pos"].requires_grad_(True)
    wrapper = ForceStressOutput(PairEnergy(dtype, device)).eval().to(device)
    original = dict(data)
    with torch.no_grad():
        actual = wrapper(data)
        assert not torch.is_grad_enabled()
        energy_only = ForceStressOutput(
            copy.deepcopy(wrapper.func), do_derivatives=False
        )(dict(data))
    assert torch.isfinite(actual["forces"]).all()
    assert not energy_only["total_energy"].requires_grad
    assert set(data) == set(original)
    assert all(data[name] is value for name, value in original.items())


@pytest.mark.higher_ad
def test_explicit_graph_count_and_live_input_contracts():
    data = _data(torch.float64, "cpu", "per_graph_cell")
    wrapper = ForceStressOutput(PairEnergy(torch.float64, "cpu"))
    with pytest.raises(ValueError, match="require gradients"):
        wrapper(data)
    data["pos"].requires_grad_(True)
    data.pop("ptr")
    with pytest.raises(ValueError, match="ptr"):
        wrapper(data)


@pytest.mark.higher_ad
@pytest.mark.parametrize("reduction", ["sum", "mean", "normalized_sum"])
@pytest.mark.parametrize("batched", [False, True])
def test_actual_atomwise_reduction_declared_empty_graphs(
    reduction, batched, dtype, device
):
    from equitorch.nn.models.nequip.atomwise import AtomwiseReduce

    reference = utils.RefAtomwiseReduce(
        field="values", reduce=reduction, avg_num_atoms=4.0
    )
    native = AtomwiseReduce(field="values", reduce=reduction, avg_num_atoms=4.0)
    x = torch.randn(4, 2, dtype=dtype, device=device, requires_grad=True)
    data = {"values": x}
    if batched:
        data.update(
            batch=torch.tensor([0, 0, 1, 1], device=device),
            ptr=torch.tensor([0, 2, 4, 4], device=device),
            num_atoms=torch.tensor([2, 2, 0], device=device),
        )
    key = ("sum" if reduction == "normalized_sum" else reduction) + "_values"
    b = native(dict(data))[key]
    if batched and reduction == "mean":
        # Original constructor advertises mean, but its utils.scatter asserts
        # reduce='sum'. Keep that real source limitation; verify native algebra.
        with pytest.raises(AssertionError):
            reference(dict(data))
        a = torch.stack((x[:2].mean(0), x[2:].mean(0), torch.zeros_like(x[0])))
    else:
        a = reference(dict(data))[key]
    _compare(a, b, "declared graph reduction", representation_axes=())
    expected = (
        x.sum(0, keepdim=True) * 0.5
        if not batched and reduction == "normalized_sum"
        else None
    )
    if expected is not None:
        _compare(expected, b, "normalized atom sum", representation_axes=())
    if batched:
        assert b.shape == (3, 2) and torch.equal(b[-1], torch.zeros_like(b[-1]))


@pytest.mark.higher_ad
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_force_stress_cuda_fullgraph_live_cell_loss(dtype):
    wrapper = ForceStressOutput(PairEnergy(dtype, "cuda")).train().cuda()
    data = _data(dtype, "cuda", "per_graph_cell")
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    expected = wrapper(data)
    actual = torch.compile(wrapper, fullgraph=True)(data)
    for name, axes in [("forces", (-1,)), ("stress", (-2, -1)), ("virial", (-2, -1))]:
        _compare(
            expected[name],
            actual[name],
            "compiled live " + name,
            representation_axes=axes,
        )

    def loss(out):
        return (
            0.1 * out["forces"].square().sum()
            + out["stress"].square().sum()
            + 0.03 * out["virial"].square().sum()
        )

    variables = (data["pos"], data["cell"], wrapper.func.stiffness)
    ga, gb = [torch.autograd.grad(loss(out), variables) for out in (expected, actual)]
    for a, b, axes in zip(ga, gb, [(-1,), (-1,), ()]):
        _compare(
            a, b, "compiled stress-loss gradient", second=True, representation_axes=axes
        )


@pytest.mark.higher_ad
def test_frozen_energy_still_has_live_stress_geometry(dtype, device):
    body = PairEnergy(dtype, device).requires_grad_(False)
    source = utils.RefForceStressOutput(body).train().to(device)
    target = ForceStressOutput(copy.deepcopy(body)).train().to(device)
    data = _data(dtype, device, "per_graph_cell")
    output, variables = [], []
    for wrapper in (source, target):
        p = data["pos"].detach().clone().requires_grad_(True)
        c = data["cell"].detach().clone().requires_grad_(True)
        output.append(wrapper(dict(data, pos=p, cell=c)))
        variables.append((p, c))
    gs = [
        torch.autograd.grad(out["stress"].square().sum(), values, create_graph=True)
        for out, values in zip(output, variables)
    ]
    for a, b in zip(*gs):
        _compare(a, b, "frozen energy stress gradient", representation_axes=(-1,))
    hs = [
        torch.autograd.grad(sum(g.square().sum() for g in group), values)
        for group, values in zip(gs, variables)
    ]
    for a, b in zip(*hs):
        _compare(
            a, b, "frozen energy stress HVP", second=True, representation_axes=(-1,)
        )


class EdgeEnergy(PairEnergy):
    def forward(self, data):
        value = data["edge_vectors"].square().sum(-1)
        return dict(
            data,
            total_energy=self.stiffness.square()
            * (value + 0.1 * value.square()).sum().reshape(1),
        )


@pytest.mark.higher_ad
def test_actual_lammps_edge_derivative_sign(dtype, device):
    body = EdgeEnergy(dtype, device)
    source = utils.RefForceStressOutput(body).to(device)
    target = ForceStressOutput(copy.deepcopy(body)).to(device)
    vector = torch.randn(5, 3, dtype=dtype, device=device)
    a = source({"edge_vectors": vector.detach().requires_grad_(True)})["edge_forces"]
    b = target({"edge_vectors": vector.detach().requires_grad_(True)})["edge_forces"]
    expected = (
        body.stiffness.square().detach()
        * 2
        * vector
        * (1 + 0.2 * vector.square().sum(-1, keepdim=True))
    )
    _compare(a, b, "actual LAMMPS edge gradient", representation_axes=(-1,))
    _compare(expected, b, "positive LAMMPS convention", representation_axes=(-1,))
    assert not b.requires_grad


@pytest.mark.higher_ad
def test_nonperiodic_dummy_volume_and_periodic_invalid_cell():
    from equitorch.convert.models.nequip import convert_atomic_data
    from equitorch.data import SpeciesTable

    frame = dict(
        pos=torch.tensor([[0.0, 0.0, 0.0], [0.4, 0.2, 0.1]], dtype=torch.float64),
        atomic_numbers=torch.ones(2, dtype=torch.long),
        cell=torch.zeros(3, 3, dtype=torch.float64),
        pbc=torch.zeros(3, dtype=torch.bool),
    )
    data = convert_atomic_data(
        frame, r_max=2.0, species=SpeciesTable((1,)), dtype=torch.float64
    )
    assert torch.equal(data["cell"][0], torch.eye(3, dtype=torch.float64))
    assert torch.equal(frame["cell"], torch.zeros_like(frame["cell"]))
    bad = _data(torch.float64, "cpu", "per_graph_cell")
    bad["pos"].requires_grad_(True)
    bad["cell"].zero_()
    with pytest.raises(RuntimeError, match="nonzero cell volume"):
        ForceStressOutput(PairEnergy(torch.float64, "cpu"))(bad)


@pytest.mark.higher_ad
@pytest.mark.parametrize("framework", ["nequip", "allegro"])
def test_actual_network_stress_loss_source_parameter_hvps(framework, dtype, device):
    import importlib
    from equitorch.convert.base.verification import parameter_gradient_check
    from equitorch.tests.utils.allegro import default_dtype
    from equitorch.tests.utils.metrics import _METRICS

    api = importlib.import_module("equitorch.tests.utils." + framework)
    conversion_api = importlib.import_module("equitorch.convert.models." + framework)
    if framework == "nequip":
        cfg = api.default_cfg(
            type_names=["H", "C"],
            num_features=3,
            num_layers=2,
            radial_mlp_width=4,
            num_bessels=4,
        )
    else:
        cfg = api.default_cfg(
            type_names=["H", "C"],
            num_layers=2,
            l_max=1,
            num_tensor_features=2,
            num_scalar_features=3,
            radial_chemical_embed_dim=4,
            scalar_embed_mlp_width=4,
            allegro_mlp_width=4,
            readout_mlp_width=3,
        )
    with default_dtype(dtype):
        source = api.build_reference_model(cfg).to(device).train()
        native = api.build_eqt_model(cfg).to(device).train()
    from equitorch.core import configure_execution

    configure_execution(native, policy="autograd")
    report = conversion_api.convert_weights(source, native)
    frame = dict(
        pos=torch.tensor(
            [[0.1, 0.2, -0.1], [0.7, -0.2, 0.3], [-0.2, 0.8, 0.1]],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 1], device=device),
        cell=torch.eye(3, dtype=dtype, device=device) * 3.0,
        pbc=torch.ones(3, dtype=torch.bool, device=device),
    )
    data = api.fixture_data(frame, cfg, dtype)

    def loss(module, positions, source_format=False):
        sample = dict(data, pos=positions)
        if source_format:
            sample = conversion_api.reference_input(sample)
        output = module(sample)
        return (
            0.4 * output["stress"].square().sum()
            + 0.01 * output["virial"].square().sum()
        )

    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        reference_objective=lambda m, x: loss(m, x, True),
        target_objective=loss,
        parameter_hvp_projections=3,
    )()
    assert any(
        value.reference_norm > 1e-6
        for name, value in metrics.items()
        if name.startswith("parameter_gradient/")
    )
    _METRICS.extend(
        dict(
            name="actual stress-loss " + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )
