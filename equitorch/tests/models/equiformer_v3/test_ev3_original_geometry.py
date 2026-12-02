"""Untouched EV3 graph, direct heads and energy derivatives on periodic cells.

Energy is invariant, force/position axes Cartesian and stress/cell two-index
Cartesian tensors. Parameter coordinates use complete Source Frobenius norms.
Integer topology/offsets are fixed. Source FP32 lattice products and masked
random +Y gradient frames retain their actual precision and AD definitions.
Original Fairchem packages run in isolated children through their real path.
"""

import json
import os
from pathlib import Path
import subprocess

import pytest
import torch

from equitorch.nn import random_edge_frame
from equitorch.nn.models.equiformer_v3 import EquiformerV3GradientModel
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import equiformer_v3 as utils, symmetry

from equitorch.tests.utils.ev3_original_geometry_helpers import (
    _models as _models,
    _data as _data,
    _call as _call,
    _run_profile as _run_profile,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.subprocess
@pytest.mark.parametrize("profile", ["direct", "gradient_stress", "gradient_force"])
def test_untouched_original_periodic_profiles(profile, dtype, device):
    root = Path(__file__).resolve().parents[4]
    env = dict(
        os.environ,
        PYTHONPATH=str(root / "references/equiformer_v3/src")
        + os.pathsep
        + os.environ.get("PYTHONPATH", ""),
    )
    script = (
        "import torch; from equitorch.tests.utils.ev3_original_geometry_helpers import _run_profile; "
        f"_run_profile(torch.{str(dtype).split('.')[-1]}, {device!r}, {profile!r})"
    )
    result = subprocess.run(
        ["uv", "run", "--no-sync", "python", "-c", script],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    line = next(
        s for s in result.stdout.splitlines() if s.startswith("EV3_GEOMETRY_METRICS=")
    )
    _METRICS.extend(json.loads(line.split("=", 1)[1]))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
def test_actual_masked_random_frame_values_rng_and_three_hvps(dtype, device):
    x = torch.tensor(
        [[0.3, 0.7, -0.5], [0.2, -0.4, 1.3], [1e-5, 1.0, -1e-5], [1e-5, -1.0, 1e-5]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    outputs = []
    states = []
    for original in (True, False):
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.manual_seed(73)
            outputs.append(
                utils.REF["edge_rot_mat"].init_edge_rot_mat(x, use_rotation_mask=True)
                if original
                else random_edge_frame(x, rotation_mask=True)
            )
            states.append(
                (
                    torch.get_rng_state().clone(),
                    torch.cuda.get_rng_state().clone() if device == "cuda" else None,
                )
            )
    assert torch.equal(states[0][0], states[1][0])
    if device == "cuda":
        assert torch.equal(states[0][1], states[1][1])
    _compare(*outputs, "masked frame values", representation_axes=(-2, -1))
    probe = torch.randn_like(outputs[0])
    grads = [
        torch.autograd.grad((v * probe).sum(), x, create_graph=True)[0] for v in outputs
    ]
    _compare(*grads, "masked frame gradients", representation_axes=(-1,))
    assert torch.equal(grads[1][2:], torch.zeros_like(grads[1][2:]))
    for _ in range(3):
        d = torch.randn_like(x)
        hvps = [
            torch.autograd.grad((g * d).sum(), x, retain_graph=True)[0] for g in grads
        ]
        _compare(
            *hvps, "masked frame three HVP", second=True, representation_axes=(-1,)
        )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.parametrize("stress", [False, True])
def test_masked_gradient_fullgraph_and_energy_parameter_ad(stress, dtype, device):
    torch._dynamo.reset()
    try:
        with utils.default_dtype(dtype):
            model = (
                EquiformerV3GradientModel(
                    lmax=2,
                    mmax=1,
                    num_channels=3,
                    attn_hidden_channels=4,
                    num_heads=1,
                    attn_alpha_channels=2,
                    attn_value_channels=2,
                    ffn_hidden_channels=4,
                    num_layers=1,
                    max_num_elements=10,
                    num_radial_basis=4,
                    edge_channels=3,
                    cutoff=2.5,
                    attn_activation="gate",
                    ffn_activation="gate",
                    use_grid_mlp=False,
                    norm_type="sep_layer_norm",
                    frame_policy="random_masked",
                    regress_stress=stress,
                    otf_graph=False,
                )
                .to(device)
                .train()
            )
        data = _data(dtype, device)
        data["pos"] = data["pos"].detach().requires_grad_()
        compiled = torch.compile(model, fullgraph=True)
        expected = _call(model, data, data["pos"], data["cell"], False, device)
        candidate = compiled
        actual = _call(candidate, data, data["pos"], data["cell"], False, device)
        for key in ["total_energy", "forces"] + (
            ["stress", "virial"] if stress else []
        ):
            _compare(
                expected[key],
                actual[key],
                "masked compiled " + key,
                representation_axes=() if key == "total_energy" else (-1,),
                comparison_dtype=torch.float32
                if key in ("stress", "virial")
                else dtype,
            )
        ga = torch.autograd.grad(
            model(dict(data))["total_energy"].square().sum(),
            tuple(model.parameters()),
            allow_unused=True,
        )
        gb = torch.autograd.grad(
            actual["total_energy"].square().sum(),
            tuple(candidate.parameters()),
            allow_unused=True,
        )
        for x, y in zip(ga, gb):
            assert (x is None) == (y is None)
            if x is not None:
                _compare(
                    x,
                    y,
                    "masked compiled energy parameter AD",
                    representation_axes=tuple(range(x.ndim)),
                )
    finally:
        torch._dynamo.reset()
