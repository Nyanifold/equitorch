"""Shared ev3 model stochastic helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib.util
import json
import sys
import pytest
import torch
from equitorch.convert.models.equiformer_v3 import convert_weights
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _METRICS


def _cfg(grid=False):
    from equitorch.tests.utils import equiformer_v3 as utils

    return utils.default_cfg(
        lmax=2,
        mmax=1,
        num_channels=4,
        attn_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=6,
        num_layers=2,
        max_num_elements=10,
        num_radial_basis=4,
        edge_channels=4,
        attn_grid_resolution=[8, 8],
        ffn_grid_resolution=[8, 8],
        attn_activation="sep-merge_gates2_swiglu" if grid else "gate",
        ffn_activation="sep-merge_gates2_swiglu" if grid else "gate",
        use_grid_mlp=grid,
        use_attn_renorm=not grid,
        norm_type="merge_layer_norm_attn_rms_norm" if grid else "sep_layer_norm",
        use_gate_force_head=not grid,
        softcap=1.7,
        attn_eps=0.03,
        alpha_drop=0.2,
        attn_mask_rate=0.15,
        attn_weights_drop=0.1,
        value_drop=0.25,
        ffn_drop=0.2,
        drop_path_rate=0.2,
        proj_drop=0.15,
        regress_stress=True,
    )


def _pair(cfg, dtype, device, training):
    from equitorch.tests.utils import equiformer_v3 as utils

    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device).train(training)
        target = utils.build_eqt_model(cfg).to(device).train(training)
    source.blocks[0].ga.alpha_dot.requires_grad_(False)
    target.blocks[0].ga.alpha_dot.requires_grad_(False)
    report = convert_weights(source, target)
    assert report.complete
    assert not target.blocks[0].ga.alpha_dot.requires_grad
    return source, target, report


def _verify_original_top(dtype, device, *, checkpoint_blocks=None, memory_names=False):
    """Run untouched top-level source forward with its actual graph mixin."""
    from equitorch.tests.utils import equiformer_v3 as utils

    from equitorch.convert.models.equiformer_v3 import (
        convert_output,
        to_reference_data,
        run_reference_model,
        verify_conversion,
    )

    utils.load_output_block()
    name = "_ref_ev3_e2e.equiformer_v3"
    spec = importlib.util.spec_from_file_location(
        name, utils._REF_DIR / "equiformer_v3.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    torch.manual_seed(842)
    _METRICS.clear()
    for grid in (False, True):
        cfg = _cfg(grid)
        cfg["gradient_checkpointing_block_list"] = checkpoint_blocks
        if grid and memory_names:
            cfg.update(
                attn_activation="sep-merge_gates2_swiglu_mem",
                ffn_activation="sep-merge_gates2_swiglu_mem",
            )
        options = {
            key: cfg[key]
            for key in (
                "lmax",
                "mmax",
                "num_channels",
                "attn_hidden_channels",
                "num_heads",
                "attn_alpha_channels",
                "attn_value_channels",
                "ffn_hidden_channels",
                "num_layers",
                "max_num_elements",
                "num_radial_basis",
                "edge_channels",
                "use_atom_edge_embedding",
                "use_envelope",
                "attn_activation",
                "ffn_activation",
                "use_grid_mlp",
                "use_attn_renorm",
                "use_add_merge",
                "use_rad_l_parametrization",
                "use_gate_force_head",
                "norm_type",
                "softcap",
                "attn_eps",
                "alpha_drop",
                "attn_mask_rate",
                "attn_weights_drop",
                "value_drop",
                "ffn_drop",
                "drop_path_rate",
                "proj_drop",
                "avg_num_nodes",
                "avg_degree",
                "regress_stress",
                "gradient_checkpointing_block_list",
            )
        }
        options.update(
            max_radius=cfg["cutoff"],
            otf_graph=False,
            use_pbc=grid,
            attn_grid_resolution_list=cfg["attn_grid_resolution"],
            ffn_grid_resolution_list=cfg["ffn_grid_resolution"],
        )
        with utils.default_dtype(dtype):
            source = module.EquiformerV3_OC(**options).to(device).train()
            target = utils.build_eqt_model(cfg).to(device).train()
        conversion = convert_weights(source, target)
        assert conversion.complete
        assert type(source.stress_block).__name__ == "FeedForwardNetworkStressHead"
        source.otf_graph = True
        try:
            with pytest.raises(ValueError, match="otf_graph=False"):
                run_reference_model(source, {})
        finally:
            source.otf_graph = False
        frame = dict(
            pos=torch.tensor(
                [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
                dtype=dtype,
                device=device,
            ),
            atomic_numbers=torch.tensor([1, 6, 8], device=device),
        )
        if grid:
            frame.update(
                cell=torch.diag(
                    torch.tensor([3.5, 6.0, 6.0], dtype=dtype, device=device)
                ),
                pbc=torch.ones(3, dtype=torch.bool, device=device),
            )
        data = utils.fixture_data([frame, frame], cfg, dtype)
        if grid:
            assert torch.count_nonzero(data["unit_shifts"]) > 0
        graph = source.generate_graph(to_reference_data(data))
        assert torch.equal(graph[0], data["edge_index"])
        _compare(
            graph[1][:, None],
            data["edge_lengths"],
            "original graph distance",
            representation_axes=(),
        )
        _compare(
            graph[2],
            -data["edge_vectors"],
            "original graph vector sign",
            representation_axes=(-1,),
        )
        x = data["pos"].detach().requires_grad_(True)
        devices = [torch.cuda.current_device()] if device == "cuda" else []

        def call(model, pos, original):
            with torch.random.fork_rng(devices=devices), utils.default_dtype(dtype):
                torch.manual_seed(643)
                if original:
                    out = run_reference_model(model, dict(data, pos=pos))
                else:
                    inputs = dict(data, pos=pos)
                    inputs.pop("edge_vectors")
                    inputs.pop("edge_lengths")
                    out = model(inputs)
                rng = (
                    torch.get_rng_state().clone(),
                    torch.cuda.get_rng_state().clone() if device == "cuda" else None,
                )
                return out, rng

        a, ra = call(source, x, True)
        b, rb = call(target, x, False)
        mapped = convert_output(b)
        assert "total_energy" not in mapped and mapped["energy"] is b["total_energy"]
        assert torch.equal(ra[0], rb[0])
        if device == "cuda":
            assert torch.equal(ra[1], rb[1])
        probes = {}
        for key, axes in [
            ("total_energy", ()),
            ("forces", (-1,)),
            ("stress", (-2, -1)),
        ]:
            probes[key] = torch.randn_like(a[key])
            left, right = a[key], b[key]
            if key == "stress":
                left, right = left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)
            _compare(
                left, right, "original top forward " + key, representation_axes=axes
            )

        def objective(out):
            score = sum((out[key] * probe).sum() for key, probe in probes.items())
            return 0.2 * score.sin() + 0.03 * sum(
                out[key].square().sum() for key in probes
            )

        ga = torch.autograd.grad(objective(a), x, create_graph=True)[0]
        gb = torch.autograd.grad(objective(b), x, create_graph=True)[0]
        _compare(ga, gb, "original top input gradient", representation_axes=(-1,))
        for _ in range(3):
            direction = torch.randn_like(x)
            ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
            hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
            assert ha.norm() > 1e-5
            _compare(
                ha, hb, "original top input HVP", second=True, representation_axes=(-1,)
            )
        checked = parameter_gradient_check(
            conversion,
            source,
            target,
            variable=x,
            reference_objective=lambda m, v: objective(call(m, v, True)[0]),
            target_objective=lambda m, v: objective(call(m, v, False)[0]),
            parameter_hvp_projections=3,
        )()
        _METRICS.extend(
            dict(
                name="original top " + k,
                dtype=str(dtype),
                worst_l2=v.worst_l2,
                reference_norm=v.reference_norm,
            )
            for k, v in checked.items()
        )
        with utils.default_dtype(dtype):
            verified = verify_conversion(
                source,
                target,
                data,
                conversion=conversion,
                reference_forward=run_reference_model,
            )
        assert verified.fully_verified
    print("EV3_ORIGINAL_METRICS=" + json.dumps(_METRICS))


def _compiled_model_case(grid, dtype, *, attn_eps=0.03, checkpoint_blocks=None):
    from equitorch.tests.utils import equiformer_v3 as utils

    cfg = _cfg(grid)
    cfg.update(
        frame_policy="smooth",
        norm_type="merge_layer_norm",
        use_attn_renorm=True,
        use_gate_force_head=True,
        attn_eps=attn_eps,
        gradient_checkpointing_block_list=checkpoint_blocks,
    )
    with utils.default_dtype(dtype):
        model = utils.build_eqt_model(cfg).cuda()
    frame = dict(
        pos=torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device="cuda",
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device="cuda"),
    )
    data = utils.fixture_data([frame, frame], cfg, dtype)
    data.pop("edge_vectors")
    data.pop("edge_lengths")
    return model, data


def _verify_compiled_training(grid, *, checkpoint_blocks=None, random_seeds=(834,)):
    # Inductor and eager may sample different masks. Replay the compiled RNG
    # itself and check its backward independently by fourth-order differences.
    # Smooth frames are differentiated, so position differences include geometry.
    torch._dynamo.reset()
    torch.manual_seed(840)
    # At eps>0, detached maxima define source stop-gradient AD, distinct from
    # differentiating a forward that recomputes max during finite differences.
    # With eps=0 the shift cancels, so replayed-mask differences test true AD.
    model, data = _compiled_model_case(
        grid, torch.float64, attn_eps=0.0, checkpoint_blocks=checkpoint_blocks
    )
    model.train()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(dict(data))
    x = data["pos"].detach().requires_grad_(True)
    probes = {
        k: torch.randn_like(v)
        for k, v in model(dict(data)).items()
        if k in ("total_energy", "forces", "stress")
    }

    def loss(pos):
        with torch.random.fork_rng(devices=[torch.cuda.current_device()]):
            torch.manual_seed(mask_seed)
            out = compiled(dict(data, pos=pos))
        score = sum((out[k] * probe).sum() for k, probe in probes.items())
        return score.sin() + 0.1 * sum(out[k].square().sum() for k in probes)

    params = tuple(model.parameters())
    for mask_seed in random_seeds:
        baseline = loss(x)
        repeated = loss(x)
        _compare(
            baseline, repeated, "compiled training mask replay", representation_axes=()
        )
        gradients = torch.autograd.grad(baseline, (x, *params))
        assert gradients[0].norm() > 1e-5
        saved = tuple(p.detach().clone() for p in params)
        h = 1e-3
        for _ in range(3):
            direction = torch.randn_like(x)
            direction = direction / direction.norm()
            fd_h = (loss(x + h * direction) - loss(x - h * direction)) / (2 * h)
            fd_half = (loss(x + h / 2 * direction) - loss(x - h / 2 * direction)) / h
            expected = (gradients[0] * direction).sum()
            _compare(
                expected,
                (4 * fd_half - fd_h) / 3,
                "compiled training position Richardson derivative",
                second=True,
                representation_axes=(),
            )
            directions = tuple(torch.randn_like(p) for p in params)
            size = sum(d.square().sum() for d in directions).sqrt()
            directions = tuple(d / size for d in directions)

            def shifted(amount):
                with torch.no_grad():
                    for p, saved_value, d in zip(params, saved, directions):
                        p.copy_(saved_value + amount * d)
                return loss(x)

            try:
                fd_h = (shifted(h) - shifted(-h)) / (2 * h)
                fd_half = (shifted(h / 2) - shifted(-h / 2)) / h
            finally:
                with torch.no_grad():
                    for p, saved_value in zip(params, saved):
                        p.copy_(saved_value)
            expected = sum((g * d).sum() for g, d in zip(gradients[1:], directions))
            _compare(
                expected,
                (4 * fd_half - fd_h) / 3,
                "compiled training parameter Richardson derivative",
                second=True,
                representation_axes=(),
            )
