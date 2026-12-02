"""Registered energy ownership and renamed physical graph fields.

Energy is invariant, forces/position gradients are polar vectors, cell rows are
vectors, and virial/stress carry two Cartesian indices. Namespace changes have
the identity action on values and derivatives. Finite-strain oracles recompute
periodic displacements from live positions, cells and fixed integer shifts.
Model inputs stay in their declared namespace; no alternate source forward is
used or claimed for the native namespace-equivalence checks.
"""

import copy

import pytest
import torch

from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel
from equitorch.nn.models.mace import MACE, ScaleShiftMACE
from equitorch.core import configure_execution
from equitorch.tests.utils.scale_shift_models_helpers import _graph
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

from equitorch.tests.utils.registered_energy_io_helpers import (
    MAPPING as MAPPING,
)

dtype, device = symmetry.dtype, symmetry.device
AXES = {"total_energy": (), "forces": (-1,), "stress": (-2, -1), "virial": (-2, -1)}


def _make(kind, dtype, device, mapping=None):
    if kind == "ev3":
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
            otf_graph=False,
            regress_stress=True,
            lattice_dtype=None,
        )
        cls = EquiformerV3GradientModel
    else:
        args = dict(
            r_max=4.0,
            num_bessel=3,
            num_polynomial_cutoff=5,
            max_ell=1,
            num_interactions=1,
            num_elements=2,
            hidden_irreps="2x0e+2x1o",
            MLP_irreps="2x0e",
            atomic_energies=[0.2, -0.3],
            avg_num_neighbors=3.0,
            atomic_numbers=[1, 6],
            correlation=2,
            radial_MLP=[3],
        )
        cls = MACE if kind == "mace" else ScaleShiftMACE
        if kind == "scaled":
            args.update(atomic_inter_scale=0.7, atomic_inter_shift=-0.2)
    with default_dtype(dtype):
        model = cls(**args, key_mapping=mapping).to(device)
    configure_execution(model, policy="autograd")
    return model


def _data(dtype, device):
    data = _graph(dtype, device)
    data["head"] = torch.zeros(2, dtype=torch.long, device=device)
    data["atomic_numbers"] = torch.tensor([1, 6, 1, 1, 6, 1], device=device)
    data["cell"] = data["cell"].clone() * 0.55
    data["cell"][0, 0, 1] = 0.2
    data["cell"][1, 1, 2] = -0.15
    data["unit_shifts"][0, 0] = 1
    data["unit_shifts"][1, 0] = -1
    data["unit_shifts"][6, 1] = 1
    data["unit_shifts"][7, 1] = -1
    edge = data["edge_index"]
    shift = torch.einsum(
        "ei,eij->ej", data["unit_shifts"], data["cell"][data["batch"][edge[0]]]
    )
    vector = data["pos"][edge[1]] - data["pos"][edge[0]] + shift
    data.update(
        edge_cell_shift=shift,
        edge_vectors=vector.detach(),
        edge_lengths=vector.norm(dim=-1, keepdim=True).detach(),
    )
    return data


def _renamed(data):
    return {MAPPING.get(key, key): value for key, value in data.items()}


def _loss(output, mapping):
    return sum(
        output[mapping.get(key, key)].square().sum()
        * output[mapping.get(key, key)].new_tensor(scale)
        for key, scale in [("total_energy", 0.1), ("forces", 0.3), ("stress", 0.2)]
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["mace", "scaled", "ev3"])
@pytest.mark.parametrize("training", [False, True])
def test_registered_bodies_and_current_namespace_physical_outputs(
    kind, training, dtype, device
):
    canonical = _make(kind, dtype, device).train(training)
    renamed = _make(kind, dtype, device, MAPPING).train(training)
    renamed.load_state_dict(canonical.state_dict(), strict=True)
    assert dict(renamed.named_modules())["force_out.func"] is renamed.force_out.func
    assert all(not key.startswith("energy_model.") for key in renamed.state_dict())
    data = _data(dtype, device)
    x = data["pos"].detach().requires_grad_()
    cell = data["cell"].detach().requires_grad_()
    data = dict(data, pos=x, cell=cell)
    mapped = _renamed(data)
    before = set(mapped)
    with torch.set_grad_enabled(training):
        a, b = canonical(data), renamed(mapped)
    assert set(mapped) == before and mapped["cached_vectors"] is data["edge_vectors"]
    for key, axes in AXES.items():
        _compare(
            a[key], b[MAPPING[key]], "renamed physical " + key, representation_axes=axes
        )
    if training:
        ga, gb = [
            torch.autograd.grad(_loss(out, mapping), (x, cell), create_graph=True)
            for out, mapping in ((a, {}), (b, MAPPING))
        ]
        for left, right in zip(ga, gb):
            _compare(
                left,
                right,
                "renamed physical geometry gradient",
                representation_axes=(-1,),
            )
        for _ in range(3):
            directions = (torch.randn_like(x), torch.randn_like(cell))
            ha, hb = [
                torch.autograd.grad(
                    sum((g * d).sum() for g, d in zip(gradient, directions)),
                    (x, cell),
                    retain_graph=True,
                )
                for gradient in (ga, gb)
            ]
            for left, right in zip(ha, hb):
                _compare(
                    left,
                    right,
                    "renamed physical joint HVP",
                    second=True,
                    representation_axes=(-1,),
                )


@pytest.mark.contract
@pytest.mark.parametrize("real_offsets", [False, True])
def test_ev3_periodic_stress_matches_independent_live_strain(
    real_offsets, dtype, device
):
    model = _make("ev3", dtype, device).train()
    data = _data(dtype, device)
    if real_offsets:
        data.pop("unit_shifts")
    actual = model(data)
    raw = _data(dtype, device)
    displacement = torch.zeros(2, 3, 3, dtype=dtype, device=device, requires_grad=True)
    strain = (displacement + displacement.transpose(-1, -2)) * 0.5
    pos = raw["pos"] + torch.einsum("ni,nij->nj", raw["pos"], strain[raw["batch"]])
    cell = raw["cell"] + raw["cell"] @ strain
    edge = raw["edge_index"]
    vectors = (
        pos[edge[1]]
        - pos[edge[0]]
        + torch.einsum("ei,eij->ej", raw["unit_shifts"], cell[raw["batch"][edge[0]]])
    )
    energy = model.force_out.func(
        dict(
            raw,
            pos=pos,
            cell=cell,
            edge_vectors=vectors,
            edge_lengths=vectors.norm(dim=-1, keepdim=True),
        )
    )["total_energy"]
    expected = torch.autograd.grad(energy.sum(), displacement, create_graph=True)[0]
    expected = expected / torch.linalg.det(raw["cell"]).abs()[:, None, None]
    assert expected.norm() > 0
    _compare(
        expected,
        actual["stress"],
        "periodic EV3 live-strain stress",
        representation_axes=(-2, -1),
    )


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["mace", "ev3"])
def test_registered_namespace_copy_reload_and_parameter_gradients(kind, dtype, device):
    model = _make(kind, dtype, device, MAPPING).train()
    clone = copy.deepcopy(model)
    clone.load_state_dict(model.state_dict())
    assert dict(clone.named_modules())["force_out.func"] is clone.force_out.func
    data = _renamed(_data(dtype, device))
    a, b = model(data), clone(data)
    ga = torch.autograd.grad(
        _loss(a, MAPPING), tuple(model.parameters()), allow_unused=True
    )
    gb = torch.autograd.grad(
        _loss(b, MAPPING), tuple(clone.parameters()), allow_unused=True
    )
    for left, right in zip(ga, gb):
        if left is None or right is None:
            assert left is right is None
        else:
            _compare(
                left,
                right,
                "registered body parameter gradient",
                representation_axes=tuple(range(left.ndim)),
            )
