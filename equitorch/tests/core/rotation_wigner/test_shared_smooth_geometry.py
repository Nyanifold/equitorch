"""Actual SeZM local-Z quaternion/gauge construction and shared input AD.

Quaternions use wxyz frame coordinates; their four components are compared
together by L2. Cartesian edges/dual edge gradients have three components;
external lengths and their duals are invariant scalars. The fixed quaternion
covector objective is a source-coordinate probe, not a claim of gauge-independent
SO(3) invariance. Random rolls retain the actual source byte-state consumption.
"""

import pytest
import torch

from equitorch.nn.geometry import smooth_edge_quaternion
from equitorch.tests.utils.metrics import _source, _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _source_pair(dtype, device):
    calculator = (
        _source("wignerd").WignerDCalculator(lmax=1, eps=0.03, dtype=dtype).to(device)
    )
    return _source("edge_cache")._build_edge_wigner, calculator


def _vectors(dtype, device):
    return torch.tensor(
        [
            [0.3, 0.7, -0.5],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
            [1e-4, -2e-4, 1.0],
            [-1e-4, 2e-4, -1.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=dtype,
        device=device,
    )


@pytest.mark.unit
@pytest.mark.cuda
@pytest.mark.parametrize("length_mode", ["recompute", "external", "presmoothed"])
@pytest.mark.parametrize("roll", [False, True])
def test_actual_smooth_roll_rng_lengths_and_joint_hvps(
    length_mode, roll, dtype, device
):
    original, calculator = _source_pair(dtype, device)
    raw = _vectors(dtype, device)
    values, variables, states = [], [], []
    for source in (True, False):
        v = raw.clone().requires_grad_(True)
        inputs = [v]
        length = None
        if length_mode == "external":
            length = raw.norm(dim=-1, keepdim=True).detach().requires_grad_(True)
            inputs.append(length)
        elif length_mode == "presmoothed":
            length = torch.sqrt(v.square().sum(-1, keepdim=True) + 0.03**2)
        torch.manual_seed(1704)
        q = (
            original(
                edge_vec=v,
                edge_len=length,
                eps=0.03,
                random_gamma=roll,
                wigner_calc=calculator,
            )[2]
            if source
            else smooth_edge_quaternion(
                v, edge_len=length, epsilon=0.03, random_roll=roll
            )
        )
        values.append(q)
        variables.append(inputs)
        states.append(
            (
                torch.get_rng_state().clone(),
                torch.cuda.get_rng_state().clone() if device == "cuda" else None,
            )
        )
    assert torch.equal(states[0][0], states[1][0])
    if device == "cuda":
        assert torch.equal(states[0][1], states[1][1])
    _compare(
        values[0],
        values[1],
        "actual smooth gauge quaternion",
        representation_axes=(-1,),
    )
    probe = torch.randn_like(values[0])

    def loss(q):
        return (q * probe).sum(-1).sin().sum() + 0.1 * q[..., 1].pow(3).sum()

    gradients = [
        torch.autograd.grad(loss(q), inputs, create_graph=True)
        for q, inputs in zip(values, variables)
    ]
    assert torch.linalg.vector_norm(gradients[0][0]) > 1e-3
    for a, b in zip(*gradients):
        _compare(
            a, b, "actual smooth geometry joint gradient", representation_axes=(-1,)
        )
    for _ in range(3):
        directions = tuple(torch.randn_like(x) for x in variables[0])
        hvps = [
            torch.autograd.grad(
                sum((g * d).sum() for g, d in zip(grad, directions)),
                inputs,
                retain_graph=True,
            )
            for grad, inputs in zip(gradients, variables)
        ]
        for a, b in zip(*hvps):
            _compare(
                a,
                b,
                "actual smooth geometry joint HVP",
                second=True,
                representation_axes=(-1,),
            )


@pytest.mark.unit
@pytest.mark.cuda
@pytest.mark.parametrize("roll", [False, True])
def test_actual_smooth_empty_edges_do_not_advance_rng(roll, dtype, device):
    original, calculator = _source_pair(dtype, device)
    v, length = (
        torch.empty(0, 3, dtype=dtype, device=device),
        torch.empty(0, 1, dtype=dtype, device=device),
    )
    torch.manual_seed(2104)
    before = (
        torch.get_rng_state().clone(),
        torch.cuda.get_rng_state().clone() if device == "cuda" else None,
    )
    expected = original(
        edge_vec=v, edge_len=length, eps=0.03, random_gamma=roll, wigner_calc=calculator
    )[2]
    actual = smooth_edge_quaternion(v, edge_len=length, epsilon=0.03, random_roll=roll)
    assert expected.shape == actual.shape == (0, 4)
    assert torch.equal(before[0], torch.get_rng_state())
    if device == "cuda":
        assert torch.equal(before[1], torch.cuda.get_rng_state())


@pytest.mark.unit
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_shared_smooth_geometry_cuda_fullgraph_materialized_joint_hvp(dtype):
    v = _vectors(dtype, "cuda").requires_grad_(True)
    length = torch.sqrt(
        v.detach().square().sum(-1, keepdim=True) + 0.03**2
    ).requires_grad_(True)
    directions = (torch.randn_like(v), torch.randn_like(length))
    probe = torch.randn(6, 4, dtype=dtype, device="cuda")

    def execute(vectors, lengths, dv, dl):
        q = smooth_edge_quaternion(vectors, edge_len=lengths, epsilon=0.03)
        loss = (q * probe).sum(-1).sin().sum()
        gradient = torch.autograd.grad(
            loss, (vectors, lengths), create_graph=True, retain_graph=True
        )
        hvp = torch.autograd.grad(
            (gradient[0] * dv).sum() + (gradient[1] * dl).sum(),
            (vectors, lengths),
            create_graph=True,
        )
        return q, *gradient, *hvp

    expected = execute(v, length, *directions)
    actual = torch.compile(execute, fullgraph=True)(v, length, *directions)
    for a, b in zip(expected, actual):
        _compare(
            a,
            b,
            "compiled smooth joint derivative",
            second=True,
            representation_axes=(-1,),
        )


@pytest.mark.unit
def test_shared_smooth_geometry_rejects_undeclared_storage():
    with pytest.raises(ValueError, match=r"floating shape \(E,3\)"):
        smooth_edge_quaternion(torch.ones(2, 3, dtype=torch.long))
    with pytest.raises(ValueError, match=r"floating shape \(E,3\)"):
        smooth_edge_quaternion(torch.ones(3))
    with pytest.raises(ValueError, match="random_roll must be bool"):
        smooth_edge_quaternion(torch.ones(2, 3), random_roll=1)
    with pytest.raises(ValueError, match="edge_len must have shape"):
        smooth_edge_quaternion(torch.ones(2, 3), edge_len=torch.ones(2))
