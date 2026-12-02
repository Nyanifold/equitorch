"""Actual EV3 scalar arithmetic and nonlinear composition beyond dropout state.

SO(3) acts on feature coefficient axes; scalar gates, labels and parameter
coordinates are invariant. Source-coordinate tests keep the same probes and
RNG snapshots. Finite nonlinear grid aliasing is retained, not claimed as exact
rotation equivariance. L2/Frobenius comparisons keep representation axes.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert import ConversionError
from equitorch.convert.models.equiformer_v3 import (
    convert_attention,
    convert_ffn,
    convert_transformer,
)
from equitorch.core.activations import SwiGLU, PairProduct
from equitorch.tests.utils.stochastic_contracts_helpers import _pair
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "problem",
    [
        "scalar_tanh",
        "gate_silu",
        "degree_route",
        "grid_tanh",
        "scalar_composition",
        "scalar_order",
        "scalar_swiglu_scale",
        "grid_swiglu_scale",
        "scalar_pair_formula",
        "gated_grid_product",
        "mlp_gate_formula",
    ],
)
@pytest.mark.parametrize("whole_block", [False, True])
def test_ev3_scalar_and_composition_mismatch_rejects_before_state_write(
    problem, whole_block
):
    mode = "gate"
    grid = False
    if problem == "grid_tanh":
        mode = "s2"
    elif problem in (
        "scalar_composition",
        "scalar_order",
        "scalar_swiglu_scale",
        "grid_swiglu_scale",
        "scalar_pair_formula",
    ):
        mode, grid = "sep-merge_s2_swiglu", True
    elif problem in ("gated_grid_product", "mlp_gate_formula"):
        mode, grid = "sep-merge_gates2_swiglu", problem == "mlp_gate_formula"
    source, target, _ = _pair(torch.float64, "cpu", activation=mode, grid=grid)
    original, native, convert = source.ffn, target.ffn, convert_ffn
    if problem == "scalar_tanh":
        native.act.scalar_act[0] = nn.Tanh()
    elif problem == "gate_silu":
        native.act.gate_act[0] = nn.SiLU()
    elif problem == "degree_route":
        native.act.tensor_gate.gate_indices.copy_(
            native.act.tensor_gate.gate_indices.flip(0)
        )
    elif problem == "grid_tanh":
        native.act.activation[0] = nn.Tanh()
    elif problem in ("scalar_composition", "scalar_order"):
        original, native, convert = source.ga, target.ga, convert_attention
        if problem == "scalar_composition":
            native.act.scalar_mode = "replace"
        else:
            native.act.scalar_first = not native.act.scalar_first
    elif problem == "scalar_swiglu_scale":
        native.scalar_mlp[0].act.scale = 2.0
    elif problem == "grid_swiglu_scale":
        native.grid_mlp[0].act.scale = 0.5
    elif problem == "scalar_pair_formula":
        native.scalar_mlp[0].act = PairProduct()
    elif problem == "gated_grid_product":
        native.act.grid_operation = SwiGLU()
    else:
        native.grid_mlp.gate_act = nn.SiLU()
    if whole_block:
        original, native, convert = source, target, convert_transformer
    before = {key: value.clone() for key, value in native.state_dict().items()}
    with pytest.raises(ConversionError) as caught:
        convert(original, native)
    assert caught.value.report.unsupported and not caught.value.report.complete
    assert all(
        torch.equal(value, native.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize(
    "mode,grid",
    [
        ("gate", False),
        ("s2", False),
        ("sep_s2_square", True),
        ("sep-merge_s2_swiglu", True),
        ("sep-merge_gates2_swiglu", False),
        ("sep-merge_gates2_swiglu", True),
    ],
)
def test_ev3_current_scalar_operator_maps_keep_actual_training_values(
    mode, grid, dtype, device
):
    source, target, _ = _pair(dtype, device, activation=mode, grid=grid)
    report = convert_ffn(source.ffn, target.ffn)
    assert report.complete
    x = torch.randn(4, 9, 4, dtype=dtype, device=device, requires_grad=True)
    outputs, states = [], []
    for module in (source.ffn, target.ffn):
        torch.manual_seed(1850)
        outputs.append(module(x))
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
        *outputs, "EV3 actual scalar-policy training forward", representation_axes=(-2,)
    )

    def loss(value):
        norm2 = value.square().sum((-2, -1))
        return (0.1 * norm2).sin().sum() + 0.2 * norm2.sum()

    ga, gb = [
        torch.autograd.grad(loss(value), x, create_graph=True)[0] for value in outputs
    ]
    _compare(ga, gb, "EV3 actual scalar-policy gradient", representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha,
            hb,
            "EV3 actual scalar-policy HVP",
            second=True,
            representation_axes=(-2,),
        )


@pytest.mark.model
@pytest.mark.parity
def test_equal_parameter_free_scalar_ops_need_not_share_python_object_identity():
    source, target, _ = _pair(
        torch.float64, "cpu", activation="sep-merge_s2_swiglu", grid=True
    )
    target.ga.act.scalar_activation = copy.deepcopy(target.ga.act.activation)
    assert target.ga.act.scalar_activation is not target.ga.act.activation
    assert convert_attention(source.ga, target.ga).complete
