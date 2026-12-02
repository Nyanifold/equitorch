"""Untouched EV2 top-level/OCP graph versus native canonical geometry.

Energy is invariant, direct force and position gradients are Cartesian vectors.
Cell rows transform as Cartesian vectors, offsets/topology are discrete, and
matrix/cell gradients and joint HVPs carry dual Cartesian axes. OCP computes
lattice translations in FP32 even for FP64 positions. Parameter errors use full
Source-coordinate Frobenius norms. Source classes and forwards remain unchanged.
"""

import copy
import inspect
from functools import partial
from pathlib import Path

import pytest
import torch

from equitorch.convert import ConversionError
from equitorch.convert.base.graphs import _ocp_position_geometry
from equitorch.convert.models.equiformer_v2 import (
    convert_output,
    convert_weights,
    run_reference_model,
    to_reference_data,
    verify_conversion,
)
from equitorch.nn import GaussianSmearing
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import equiformer_v2 as utils, symmetry

dtype, device = symmetry.dtype, symmetry.device


def _models(dtype, device):
    module = utils.load_original_model()
    cfg = utils.default_cfg(
        lmax=2,
        mmax=1,
        sphere_channels=3,
        attn_hidden_channels=4,
        num_heads=1,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=4,
        edge_channels=3,
        max_num_elements=10,
        num_distance_basis=600,
        use_gate_act=True,
        cutoff=2.5,
        avg_num_nodes=module._AVG_NUM_NODES,
        avg_degree=module._AVG_DEGREE,
    )
    with utils.default_dtype(dtype):
        source = module.EquiformerV2_OC20(
            None,
            None,
            1,
            use_pbc=True,
            otf_graph=False,
            num_layers=1,
            sphere_channels=3,
            attn_hidden_channels=4,
            num_heads=1,
            attn_alpha_channels=2,
            attn_value_channels=2,
            ffn_hidden_channels=4,
            lmax_list=[2],
            mmax_list=[1],
            max_num_elements=10,
            edge_channels=3,
            use_gate_act=True,
            alpha_drop=0.0,
            drop_path_rate=0.0,
            proj_drop=0.0,
            max_radius=cfg["cutoff"],
        ).to(device)
        cfg["distance_expansion_factory"] = partial(
            GaussianSmearing, 0.0, cfg["cutoff"], 600, 2.0
        )
        target = utils.build_eqt_model(cfg).to(device)
    return source, target, cfg, convert_weights(source, target)


def _data(cfg, dtype, device, periodic):
    return utils.fixture_data(
        {
            "pos": torch.tensor(
                [[0.0, 0.0, 0.0], [0.8, 0.1, 0.2], [0.1, 0.9, -0.2]],
                dtype=dtype,
                device=device,
            ),
            "atomic_numbers": torch.tensor([1, 6, 8], device=device),
            "cell": torch.tensor(
                [[2.137, 0.217, 0.109], [0.0, 3.731, 0.151], [0.0, 0.0, 3.913]],
                dtype=dtype,
                device=device,
            ),
            "pbc": periodic,
        },
        cfg,
        dtype,
    )


def _seeded(call, device):
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device == "cuda" else []
    ):
        torch.manual_seed(819)
        return call()


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("periodic", [False, True])
def test_actual_original_top_graph_complete_conversion(periodic, dtype, device):
    with utils.default_dtype(dtype):
        source, target, cfg, conversion = _models(dtype, device)
        data = _data(cfg, dtype, device, periodic)
        assert (
            "equiformer_v2_oc20.py"
            in inspect.unwrap(type(source).forward).__code__.co_filename
        )
        origin = Path(type(source).generate_graph.__code__.co_filename)
        assert origin == utils._REF_DIR.parents[2] / "ocp/ocpmodels/models/base.py"
        actual_graph = source.generate_graph(to_reference_data(data))
        _compare(
            -actual_graph[2],
            data["edge_vectors"],
            "actual OCP vector direction",
            representation_axes=(-1,),
        )
        report = verify_conversion(
            source,
            target,
            data,
            conversion=conversion,
            reference_forward=run_reference_model,
        )
        assert report.fully_verified
        expected = _seeded(lambda: run_reference_model(source, data), device)
        actual = _seeded(lambda: target(dict(data)), device)
        wrong = _seeded(
            lambda: target(dict(data, edge_vectors=-data["edge_vectors"])), device
        )
        _compare(
            expected["forces"],
            actual["forces"],
            "original top direct force",
            representation_axes=(-1,),
        )
        assert torch.linalg.vector_norm(expected["forces"] - wrong["forces"]) > 1e-5
        energy, forces = convert_output(actual)
        assert energy is actual["total_energy"] and forces is actual["forces"]
        prepared = to_reference_data(data)
        assert prepared.pos is data["pos"]
        assert torch.equal(prepared.cell_offsets, -data["unit_shifts"])


@pytest.mark.model
@pytest.mark.parity
def test_original_top_position_cell_gradients_and_three_hvps(dtype, device):
    with utils.default_dtype(dtype):
        source, target, cfg, _ = _models(dtype, device)
        data = _data(cfg, dtype, device, True)
        pos = data["pos"].detach().requires_grad_()
        cell = data["cell"].detach().requires_grad_()
        graph = dict(data, pos=pos, cell=cell)
        expected = _seeded(lambda: run_reference_model(source, graph), device)
        actual = _seeded(lambda: target(_ocp_position_geometry(graph, pos)), device)
        losses = [
            value["total_energy"].sin().sum() + 0.03 * value["forces"].square().sum()
            for value in (expected, actual)
        ]
        gradients = [
            torch.autograd.grad(loss, (pos, cell), create_graph=True) for loss in losses
        ]
        for a, b, precision in zip(*gradients, (dtype, torch.float32)):
            _compare(
                a,
                b,
                "OCP position/cell gradient",
                representation_axes=(-1,),
                comparison_dtype=precision,
            )
        for _ in range(3):
            directions = (torch.randn_like(pos) * 0.1, torch.randn_like(cell) * 0.1)
            hvps = [
                torch.autograd.grad(
                    sum((g * v).sum() for g, v in zip(grad, directions)),
                    (pos, cell),
                    retain_graph=True,
                )
                for grad in gradients
            ]
            for a, b in zip(*hvps):
                _compare(
                    a,
                    b,
                    "OCP joint three HVP",
                    second=True,
                    representation_axes=(-1,),
                    comparison_dtype=torch.float32,
                )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("problem", ["energy_scale", "degree_scale", "gaussian_width"])
def test_original_top_nonparameter_mismatch_is_atomic(problem):
    source, target, _, _ = _models(torch.float64, "cpu")
    if problem == "energy_scale":
        target.avg_num_nodes *= 2
    elif problem == "degree_scale":
        target.edge_degree_embedding.rescale_factor *= 2
    else:
        target.distance_expansion.coeff *= 2
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError):
        convert_weights(source, target)
    assert all(
        torch.equal(value, target.state_dict()[name]) for name, value in before.items()
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_original_top_native_compile_and_reload(dtype, device):
    torch._dynamo.reset()
    try:
        with utils.default_dtype(dtype):
            source, target, cfg, _ = _models(dtype, device)
            data = _data(cfg, dtype, device, True)
            compiled = torch.compile(target, fullgraph=True)
            restored = copy.deepcopy(target)
            restored.load_state_dict(target.state_dict())
            for module in (compiled, restored):
                a = _seeded(lambda: run_reference_model(source, data), device)
                b = _seeded(lambda: module(dict(data)), device)
                _compare(
                    a["total_energy"],
                    b["total_energy"],
                    "actual top compiled energy",
                    representation_axes=(),
                )
                _compare(
                    a["forces"],
                    b["forces"],
                    "actual top compiled force",
                    representation_axes=(-1,),
                )
    finally:
        torch._dynamo.reset()
