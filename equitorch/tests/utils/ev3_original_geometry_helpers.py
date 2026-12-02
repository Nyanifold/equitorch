"""Shared ev3 original geometry helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import copy
import importlib.util
import inspect
import json
from pathlib import Path
import sys
import pytest
import torch
from equitorch.convert import ConversionError
from equitorch.convert.models.equiformer_v3 import (
    convert_atomic_data,
    convert_weights,
    run_reference_model,
    run_reference_energy,
    to_reference_data,
    verify_conversion,
)
from equitorch.convert.base.graphs import _ocp_position_geometry
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.equiformer_v3 import (
    EquiformerV3EnergyModel,
    EquiformerV3GradientModel,
)
from equitorch.tests.utils.metrics import _compare, _METRICS


def _models(dtype, device, profile, **overrides):
    from equitorch.tests.utils import equiformer_v3 as utils

    utils.load_output_block()
    name = "_ref_ev3_e2e.equiformer_v3"
    spec = importlib.util.spec_from_file_location(
        name, utils._REF_DIR / "equiformer_v3.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    direct, stress = profile == "direct", profile != "gradient_force"
    cfg = dict(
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
        attn_activation="gate",
        ffn_activation="gate",
        use_grid_mlp=False,
        norm_type="sep_layer_norm",
        alpha_drop=0.0,
        attn_mask_rate=0.0,
        attn_weights_drop=0.0,
        value_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
        ffn_drop=0.0,
        avg_num_nodes=1.0,
        avg_degree=1.0,
        regress_stress=stress,
    )
    cfg.update(overrides)
    with utils.default_dtype(dtype):
        source = (
            module.EquiformerV3_OC(
                **cfg,
                max_radius=2.5,
                otf_graph=False,
                use_pbc=True,
                direct_prediction=direct,
            )
            .to(device)
            .train()
        )
        cls = EquiformerV3EnergyModel if direct else EquiformerV3GradientModel
        target = (
            cls(
                **cfg,
                cutoff=2.5,
                otf_graph=False,
                frame_policy="random_detached" if direct else "random_masked",
            )
            .to(device)
            .train()
        )
    return source, target, convert_weights(source, target)


def _data(dtype, device):
    return convert_atomic_data(
        dict(
            pos=torch.tensor(
                [[0.0, 0.0, 0.0], [0.8, 0.1, 0.2], [0.1, 0.9, -0.2]],
                dtype=dtype,
                device=device,
            ),
            atomic_numbers=torch.tensor([1, 6, 8], device=device),
            cell=torch.tensor(
                [[2.137, 0.217, 0.109], [0.0, 3.731, 0.151], [0.0, 0.0, 3.913]],
                dtype=dtype,
                device=device,
            ),
            pbc=True,
        ),
        2.5,
        dtype,
    )


def _call(model, data, pos, cell, original, device, cached=True):
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device == "cuda" else []
    ):
        torch.manual_seed(119)
        graph = dict(data, pos=pos, cell=cell)
        if original:
            return run_reference_model(model, graph)
        graph = _ocp_position_geometry(graph, pos)
        if not cached:
            graph.pop("edge_vectors")
            graph.pop("edge_lengths")
        return model(graph)


def _run_profile(dtype, device, profile):
    from equitorch.tests.utils import equiformer_v3 as utils

    _METRICS.clear()
    torch.manual_seed(831)
    with utils.default_dtype(dtype):
        source, target, conversion = _models(dtype, device, profile)
        data = _data(dtype, device)
        origin = Path(inspect.unwrap(type(source).generate_graph).__code__.co_filename)
        assert origin == utils._REF_DIR / "equiformer_v3.py"
        graph = source.generate_graph(to_reference_data(data))
        _compare(
            -graph[2],
            data["edge_vectors"],
            "EV3 actual graph vectors",
            representation_axes=(-1,),
        )
        pos, cell = (
            data["pos"].detach().requires_grad_(),
            data["cell"].detach().requires_grad_(),
        )
        a = _call(source, data, pos, cell, True, device)
        b = _call(target, data, pos, cell, False, device)
        required = ["total_energy", "forces"] + (
            ["stress"] if profile != "gradient_force" else []
        )
        for key in required:
            x, y = a[key], b[key]
            if key == "stress":
                x, y = x.reshape(-1, 9), y.reshape(-1, 9)
            _compare(
                x,
                y,
                "EV3 original " + key,
                representation_axes=() if key == "total_energy" else (-1,),
            )
        c = _call(target, data, pos, cell, False, device, cached=False)
        for key in required:
            _compare(
                b[key],
                c[key],
                "EV3 cached/rebuilt " + key,
                representation_axes=() if key == "total_energy" else (-1,),
            )
        if profile == "gradient_force":
            assert "stress" not in b and "virial" not in b
        else:
            if profile != "direct":
                _compare(
                    a["virial"],
                    b["virial"],
                    "EV3 original virial",
                    representation_axes=(-2, -1),
                )
        grads = [
            torch.autograd.grad(
                v["total_energy"].sin().sum(), (pos, cell), create_graph=True
            )
            for v in (a, b)
        ]
        for x, y, precision in zip(*grads, (dtype, torch.float32)):
            _compare(
                x,
                y,
                "EV3 position/cell gradient",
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
                for grad in grads
            ]
            for x, y in zip(*hvps):
                _compare(
                    x,
                    y,
                    "EV3 joint three HVP",
                    second=True,
                    representation_axes=(-1,),
                    comparison_dtype=torch.float32,
                )
        checked = parameter_gradient_check(
            conversion,
            source,
            target,
            variable=pos,
            parameter_hvp_projections=3,
            reference_objective=lambda m, p: (
                _call(m, data, p, cell, True, device)["total_energy"].sin().sum()
            ),
            target_objective=lambda m, p: (
                _call(m, data, p, cell, False, device)["total_energy"].sin().sum()
            ),
        )()
        _METRICS.extend(
            dict(
                name="EV3 original parameter " + k,
                dtype=str(dtype),
                worst_l2=v.worst_l2,
                reference_norm=v.reference_norm,
            )
            for k, v in checked.items()
        )
        verified = verify_conversion(
            source,
            target,
            data,
            conversion=conversion,
            reference_forward=run_reference_model,
            reference_energy=run_reference_energy if profile != "direct" else None,
        )
        assert verified.fully_verified
        if profile != "direct":
            assert "declared source energy graph" in verified.parameter_objective
        if profile == "gradient_force":
            plain = convert_atomic_data(
                dict(
                    pos=pos.detach(), atomic_numbers=data["atomic_numbers"], pbc=False
                ),
                2.5,
                dtype,
            )
            zero_cell = torch.zeros_like(plain["cell"])
            a_zero = _call(source, plain, pos, zero_cell, True, device)
            b_zero = _call(target, plain, pos, zero_cell, False, device)
            _compare(
                a_zero["forces"],
                b_zero["forces"],
                "force-only zero-volume cell",
                representation_axes=(-1,),
            )
            assert "stress" not in b_zero
        # Namespace and declared execution metadata survive ordinary copying.
        restored = copy.deepcopy(target)
        restored.load_state_dict(target.state_dict())
        out = _call(restored, data, pos, cell, False, device)
        _compare(
            b["total_energy"],
            out["total_energy"],
            "EV3 reload energy",
            representation_axes=(),
        )
        search_body = restored if profile == "direct" else restored.force_out.func
        search_body.otf_graph = True
        searched = _call(restored, data, pos, cell, False, device)
        for key in required:
            _compare(
                out[key],
                searched[key],
                "EV3 precomputed/searched " + key,
                representation_axes=() if key == "total_energy" else (-1,),
            )
        body = target if profile == "direct" else target.force_out.func
        for field, value in [("lattice_dtype", None), ("frame_policy", "smooth")]:
            old = getattr(body, field)
            setattr(body, field, value)
            before = copy.deepcopy(target.state_dict())
            try:
                with pytest.raises(ConversionError):
                    convert_weights(source, target)
                assert all(
                    torch.equal(v, target.state_dict()[k]) for k, v in before.items()
                )
            finally:
                setattr(body, field, old)
    print("EV3_GEOMETRY_METRICS=" + json.dumps(_METRICS), flush=True)
