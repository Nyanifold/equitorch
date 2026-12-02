"""Actual source edge readout and screened-pair physical contracts.

Vectors/forces/coordinate corrections transform with R, rank-two virials with
R W R^T. Energy and type labels are invariant. Scalar loss gradients/HVPs are
covariant. Node/edge permutations transport both scatter domains explicitly.
"""

import importlib
import pytest
import torch
from equitorch.nn.readouts.physical_readout import ConservativeEdgeReadout
from equitorch.convert.models.dpa4 import from_reference
from equitorch.tests.utils.metrics import _source, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.unit
@pytest.mark.parametrize("correction", [False, True])
def test_actual_edge_derivative_force_virial(correction, dtype, device):
    _source("norm")
    source = importlib.import_module(
        "deepmd.pt.model.model.transform_output"
    ).edge_energy_deriv
    target = ConservativeEdgeReadout(reduction_dtype=torch.float64)
    edges = torch.tensor(
        [[1, 2, 0, 2, 5, 6, 4, 6], [0, 1, 2, 0, 4, 5, 6, 4]], device=device
    )
    batch = torch.arange(2, device=device).repeat_interleave(4)
    keep = torch.tensor([1, 1, 0, 1, 1, 1, 0, 1], device=device, dtype=torch.bool)
    vector = torch.randn(8, 3, dtype=dtype, device=device)
    corr = torch.randn(8, 3, dtype=dtype, device=device) if correction else None

    def energy(value):
        r = value.square().sum(-1)
        per = (r.sin() + 0.2 * r.square()) * keep.to(r)
        return torch.stack((per[:4].sum(), per[4:].sum()))[:, None]

    raw = (-vector).detach().requires_grad_(True)
    canonical = vector.detach().requires_grad_(True)
    a = source(
        energy(raw),
        raw,
        edges[0],
        edges[1],
        keep,
        2,
        4,
        True,
        extended_coord_corr=None if corr is None else corr.reshape(2, 4, 3),
    )
    b = target(
        energy(canonical),
        canonical,
        edges,
        batch,
        keep,
        2,
        create_graph=True,
        coordinate_correction=corr,
    )
    for index, (left, right) in enumerate(zip(a, b)):
        if index == 0:
            left, right = left.reshape(8, 3, 1, 1), right[:, :, None, None]
            axes = (-3,)
        else:
            left, right = left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)
            axes = (-2, -1)
        _compare(left, right, "physical_readout", representation_axes=axes)
    ga = torch.autograd.grad(sum(v.square().sum() for v in a), raw, create_graph=True)[
        0
    ]
    gb = torch.autograd.grad(
        sum(v.square().sum() for v in b), canonical, create_graph=True
    )[0]
    _compare((-ga)[:, :, None, None], gb[:, :, None, None], "physical_input_gradient")
    for _ in range(3):
        direction = torch.randn_like(vector)
        ha = torch.autograd.grad((ga * (-direction)).sum(), raw, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), canonical, retain_graph=True)[
            0
        ]
        _compare(
            (-ha)[:, :, None, None], hb[:, :, None, None], "physical_HVP", second=True
        )


@pytest.mark.unit
def test_actual_screened_pair_virtual_mask(dtype, device):
    _source("norm")
    source = (
        importlib.import_module("deepmd.pt.model.model.sezm_model")
        .InterPotential(["H", "O"])
        .to(device)
    )
    target, report = from_reference(source)
    types = torch.tensor([0, 1, 2, 3], device=device)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 0, 1]], device=device)
    keep = torch.tensor([1, 0, 1, 1], device=device, dtype=torch.bool)
    vector = torch.randn(4, 3, dtype=dtype, device=device, requires_grad=True)
    a = source(vector, edges, types, keep, 4, real_type_count=2).reshape(4, 1, 1, 1)
    b = target(vector, edges, types, keep)[:, None, None]
    _compare(a, b, "screened_pair_energy")
    ga = torch.autograd.grad(a.sum(), vector, create_graph=True)[0]
    gb = torch.autograd.grad(b.sum(), vector, create_graph=True)[0]
    _compare(ga[:, :, None, None], gb[:, :, None, None], "screened_pair_gradient")
    assert torch.count_nonzero(b[2:]) == 0 and report.complete


@pytest.mark.unit
@pytest.mark.parametrize("vmap", [False, True])
def test_actual_uma_force_stress_hessian(vmap, dtype, device):
    import equitorch.tests.utils.fairchem  # noqa: F401 - load actual framework namespace

    source = importlib.import_module("fairchem.core.models.uma.outputs")
    from equitorch.nn.models.fairchem import outputs as native

    positions = torch.randn(4, 3, dtype=dtype, device=device)
    cells = torch.eye(3, dtype=dtype, device=device).expand(2, 3, 3).clone() * 4
    batch = torch.tensor([0, 0, 1, 1], device=device)

    def energy(p, c):
        distance = (p[::2] - p[1::2]).square().sum(-1)
        return distance.sin() + 0.1 * distance.square() + 0.2 * c.square().sum((-2, -1))

    values = []
    for api in (source, native):
        p = positions.detach().requires_grad_(True)
        c = cells.detach().requires_grad_(True)
        force, stress = api.compute_forces_and_stress(
            energy(p, c), p, c, batch, training=True
        )
        hessian = api.compute_hessian(force, p, vmap=vmap, training=True)
        values.append((force, stress, hessian))
    _compare(
        values[0][0][:, :, None, None], values[1][0][:, :, None, None], "UMA_force"
    )
    _compare(
        values[0][1].reshape(-1, 3, 3),
        values[1][1].reshape(-1, 3, 3),
        "UMA_stress",
        representation_axes=(-2, -1),
    )
    _compare(
        values[0][2],
        values[1][2],
        "UMA_Hessian",
        second=True,
        representation_axes=(-2, -1),
    )
