"""Shared regularization unification helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import json
import pytest
import torch
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check


_METRICS = []


@pytest.fixture(autouse=True)
def _record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("regularization_comparisons", json.dumps(_METRICS))


def _compare(a, b, name, *, axes=(-2,), second=False):
    metric = compare_tensor(
        a,
        b,
        representation_axes=axes,
        name=name,
        atol=(1e-8 if second else 1e-10)
        if a.dtype == torch.float64
        else (1e-4 if second else 1e-5),
        rtol=(1e-6 if second else 1e-8)
        if a.dtype == torch.float64
        else (1e-3 if second else 1e-4),
    )
    _METRICS.append({"name": name, "dtype": str(a.dtype), "worst_l2": metric.worst_l2})


def _rng():
    return (
        torch.random.get_rng_state(),
        torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
    )


def _restore(state):
    torch.random.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1])


def _paired(source, target, x, *, axes=(-2,), input_axes=None):
    state = _rng()
    a = source(x)
    after = _rng()
    _restore(state)
    b = target(x)
    target_after = _rng()
    assert torch.equal(after[0], target_after[0])
    if after[1] is not None:
        assert torch.equal(after[1], target_after[1])
    _compare(a, b, "actual training masks", axes=axes)
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    input_axes = axes if input_axes is None else input_axes
    _compare(ga, gb, "actual input gradient", axes=input_axes)
    direction = torch.randn_like(x)
    ha = torch.autograd.grad((ga * direction).sum(), x)[0]
    hb = torch.autograd.grad((gb * direction).sum(), x)[0]
    _compare(ha, hb, "actual HVP", axes=input_axes, second=True)


def verify_actual_whole_network_training_regularization(
    family, dtype, device, m_share_rad=None
):
    utils = importlib.import_module("equitorch.tests.utils." + family)
    converter = importlib.import_module("equitorch.convert.models." + family)
    cfg = utils.default_cfg(drop_path_rate=0.25, proj_drop=0.3, num_layers=2)
    if m_share_rad is not None:
        cfg["use_m_share_rad"] = m_share_rad
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device).train()
        target = utils.build_eqt_model(cfg).to(device).train()
    report = converter.convert_weights(source, target)
    assert report.complete
    frame = {
        "pos": torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device=device,
        ),
        "atomic_numbers": torch.tensor([1, 6, 8], device=device),
    }
    data = utils.fixture_data(
        [frame, {"pos": frame["pos"] + 0.2, "atomic_numbers": frame["atomic_numbers"]}],
        cfg,
        dtype,
    )

    def output(model, pos):
        d = {key: value.clone() for key, value in data.items()}
        d["pos"] = pos
        e = d["edge_index"]
        d["edge_vectors"] = pos[e[1]] - pos[e[0]] + d["edge_cell_shift"]
        d["edge_lengths"] = d["edge_vectors"].norm(dim=-1, keepdim=True)
        return model(d)

    def objective(model, pos):
        out = output(model, pos)
        return (
            out["total_energy"].sum()
            + (
                out["forces"]
                * torch.linspace(
                    0.2, 0.9, out["forces"].numel(), device=device, dtype=dtype
                ).reshape_as(out["forces"])
            ).sum()
        )

    x = data["pos"].detach().requires_grad_(True)
    with utils.default_dtype(dtype):
        _paired(
            lambda value: output(source, value)["total_energy"],
            lambda value: output(target, value)["total_energy"],
            x,
            axes=(),
            input_axes=(-1,),
        )
        _paired(
            lambda value: output(source, value)["forces"],
            lambda value: output(target, value)["forces"],
            x,
            axes=(-1,),
        )
        checked = parameter_gradient_check(
            report,
            source,
            target,
            reference_objective=objective,
            target_objective=objective,
            variable=x,
        )()
        assert checked
        for name, metric in checked.items():
            _METRICS.append(
                {"name": name, "dtype": str(dtype), "worst_l2": metric.worst_l2}
            )
    assert source.training and target.training
