"""Separate true normalization curvature from frame/AD failures.

Feature and Cartesian directions are transported with their representations;
the scalar norm loss and directional derivatives are invariant. This fp64 CPU
diagnostic uses a fixed topology. Changed epsilons are explicit native ablations,
not source equivalence oracles or changes to model defaults. The isolated norm
check calls the untouched actual source preset and an analytic 2/epsilon result.
"""
import pytest

import copy

import torch

from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel
from equitorch.nn.models.equiformer_v3.layer_norm import get_normalization_layer
from equitorch.nn.feature_normalization import SphericalNorm, ScalarNorm
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import equiformer_v3 as utils


@pytest.mark.model
def test_actual_zero_feature_norm_curvature_matches_analytic_epsilon():
    for epsilon in (1e-5, 0.01):
        with utils.default_dtype(torch.float64):
            source = utils.REF["layer_norm"].get_normalization_layer(
                "sep_layer_norm", lmax=1, num_channels=2, eps=epsilon
            )
            target = get_normalization_layer(
                "sep_layer_norm", lmax=1, num_channels=2, eps=epsilon
            )
        direction = torch.zeros(2, 4, 2, dtype=torch.float64)
        direction[0, 1, 0] = 1
        expected = torch.tensor(2 / epsilon, dtype=torch.float64)
        for module in (source, target):
            s = torch.zeros((), dtype=torch.float64, requires_grad=True)
            loss = module(s * direction).square().sum()
            gradient = torch.autograd.grad(loss, s, create_graph=True)[0]
            curvature = torch.autograd.grad(gradient, s)[0]
            _compare(
                expected,
                curvature,
                "actual zero-feature 2/epsilon curvature",
                representation_axes=(),
            )


@pytest.mark.model
def test_axis_model_curvature_converges_in_gradient_finite_difference():
    torch.manual_seed(82)
    with utils.default_dtype(torch.float64):
        model = EquiformerV3EnergyModel(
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
            otf_graph=True,
            # Resolve the small-step cell direction in native FP64 arithmetic.
            lattice_dtype=None,
        ).eval()
    pos = torch.tensor(
        [[0.1, 0.1, 0.2], [0.2, 0.1, 0.2], [0.6, 0.1, 0.2], [0.7, 0.1, 0.2]],
        dtype=torch.float64,
    )
    cell = torch.diag(torch.tensor([1.0, 3.0, 3.0], dtype=torch.float64)).repeat(
        3, 1, 1
    )
    cell[1, 0, 0] = 1.2
    cell[1, 1, 1] = 0.4
    data = dict(
        pos=pos,
        cell=cell,
        batch=torch.tensor([0, 1, 0, 1]),
        ptr=torch.tensor([0, 2, 4, 4]),
        atomic_numbers=torch.tensor([1, 6, 1, 6]),
        pbc=torch.tensor([[True, False, False], [True, True, False], [False] * 3]),
    )
    model(data)
    model.otf_graph = False
    data.pop("edge_vectors")
    data.pop("edge_lengths")
    torch.manual_seed(83)
    dp, dc = torch.randn_like(pos), torch.randn_like(cell)

    def derivatives(module, offset):
        s = torch.tensor(offset, dtype=torch.float64, requires_grad=True)
        out = module(dict(data, pos=pos + s * dp, cell=cell + s * dc))
        loss = out["total_energy"].square().sum() + out["forces"].square().sum()
        gradient = torch.autograd.grad(loss, s, create_graph=True)[0]
        return gradient, torch.autograd.grad(gradient, s)[0]

    _, curvature = derivatives(model, 0.0)
    assert curvature.norm() > 1e6  # Expose a genuinely large signal, not a zero check.
    errors = []
    for step in (1e-5, 1e-7, 1e-9):
        plus, _ = derivatives(model, step)
        minus, _ = derivatives(model, -step)
        numerical = (plus - minus) / (2 * step)
        errors.append(
            torch.linalg.vector_norm((numerical - curvature).reshape(1)).item()
        )
    assert errors[2] < errors[1] < errors[0]
    _compare(
        curvature,
        numerical,
        "axis model AD versus converged gradient FD",
        second=True,
        representation_axes=(),
    )

    changed_frame = copy.deepcopy(model)
    changed_frame.edge_frame.epsilon = 0.001
    _, frame_curvature = derivatives(changed_frame, 0.0)
    assert 0.95 < (frame_curvature / curvature).item() < 1.05
    changed_norm = copy.deepcopy(model)
    for module in changed_norm.modules():
        if isinstance(module, (SphericalNorm, ScalarNorm)):
            module.epsilon = 0.01
        if isinstance(module, torch.nn.LayerNorm):
            module.eps = 0.01
    _, norm_curvature = derivatives(changed_norm, 0.0)
    assert norm_curvature.norm() < curvature.norm() * 1e-3
    # Ablations did not modify the declared production/source preset.
    assert model.edge_frame.epsilon == 1e-7
    assert all(
        module.epsilon == 1e-5
        for module in model.modules()
        if isinstance(module, SphericalNorm)
    )
