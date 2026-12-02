"""Actual model affine readouts, physical gradients and parameter coordinates.

Energy/type/head coefficients are invariant; positions/forces/input gradients
are Cartesian vectors. Virial/stress are rank two. Affine scale may be zero,
and atomic baselines are excluded from MACE interaction scaling. Losses pair
complete physical tensors and use exact source-coordinate derivative maps.
"""

import importlib
import pytest
import torch
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.scale_shift_models_helpers import (
    _graph as _graph,
    _mace as _mace,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.contract
@pytest.mark.parametrize("multi,pair", [(False, False), (True, False), (True, True)])
def test_actual_scaled_mace_physical_model(multi, pair, dtype, device):
    from equitorch.convert.models.mace import reference_input

    source, target, report = _mace(dtype, device, multi=multi, pair=pair)
    source.train()
    target.train()
    from equitorch.core import configure_execution

    assert configure_execution(target, policy="autograd") > 0
    data = _graph(dtype, device)
    if not multi:
        data["head"].zero_()

    def rc(m, x):
        return m(
            reference_input(dict(data, pos=x)),
            training=True,
            compute_force=True,
            compute_virials=True,
            compute_stress=True,
        )

    def tc(m, x):
        return m(dict(data, pos=x))

    a, b = rc(source, data["pos"]), tc(target, data["pos"])
    for sk, tk, axes in (
        ("energy", "total_energy", ()),
        ("node_energy", "atomic_energy", ()),
        ("interaction_energy", "interaction_energy", ()),
        ("forces", "forces", (-1,)),
        ("virials", "virial", (-2, -1)),
        ("stress", "stress", (-2, -1)),
    ):
        assert a[sk].dtype == b[tk].dtype, (sk, a[sk].dtype, b[tk].dtype)
        _compare(
            a[sk].to(dtype),
            b[tk].to(dtype),
            "scaled MACE " + sk,
            representation_axes=axes,
        )
    if multi:
        baseline = data["node_attrs"][:3] @ torch.tensor(
            [0.2, 0.5], dtype=dtype, device=device
        )
        _compare(
            baseline.double() + 0.4,
            b["atomic_energy"][:3],
            "unscaled atomic baseline",
            representation_axes=(),
        )
        assert torch.count_nonzero(b["forces"][:3]) == 0

    def loss(ret, reference=False):
        energy = ret["energy"] if reference else ret["total_energy"]
        return (
            energy.to(dtype).square().sum() / 2
            + 0.2 * ret["forces"].to(dtype).square().sum() / 6
        )

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: loss(rc(m, x), True),
        target_objective=lambda m, x: loss(tc(m, x)),
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="scaled MACE " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.contract
@pytest.mark.parametrize("framework", ["nequip", "allegro"])
@pytest.mark.parametrize(
    "train_scale,train_shift",
    [(True, False), (False, True), (True, True), (False, False)],
)
def test_full_type_affine_independent_coordinates(
    framework, train_scale, train_shift, dtype, device
):
    utils = importlib.import_module("equitorch.tests.utils." + framework)
    conversion = importlib.import_module("equitorch.convert.models." + framework)
    if framework == "nequip":
        cfg = utils.default_cfg(
            type_names=["H", "C", "O"],
            num_features=3,
            num_layers=2,
            num_bessels=4,
            radial_mlp_width=4,
        )
    else:
        cfg = utils.default_cfg(
            type_names=["H", "C", "O"],
            num_layers=2,
            l_max=1,
            num_tensor_features=3,
            num_scalar_features=4,
            radial_chemical_embed_dim=4,
            scalar_embed_mlp_width=4,
            allegro_mlp_width=4,
            readout_mlp_width=4,
        )
    cfg.update(
        per_type_energy_scales={"H": 0.0, "C": -1.2, "O": 1.4},
        per_type_energy_shifts={"H": 0.1, "C": -0.2, "O": 0.3},
        per_type_energy_scales_trainable=train_scale,
        per_type_energy_shifts_trainable=train_shift,
    )
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        target = utils.build_eqt_model(cfg).to(device)
    from equitorch.core import configure_execution

    count = configure_execution(target, policy="autograd")
    assert count > 0 if framework == "nequip" else count == 0
    frame = dict(
        pos=torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    data = utils.fixture_data(frame, cfg, dtype)
    report = conversion.convert_weights(source, target)
    assert report.complete

    def rc(m, x):
        return m(dict(data, pos=x))

    def tc(m, x):
        return m(dict(data, pos=x))

    a, b = rc(source, data["pos"]), tc(target, data["pos"])
    for key in ("total_energy", "atomic_energy", "forces"):
        assert a[key].dtype == b[key].dtype
        _compare(
            a[key].to(dtype),
            b[key].to(dtype),
            "full affine " + framework + " " + key,
            representation_axes=(-1,) if key == "forces" else (),
        )

    def loss(ret):
        return (
            ret["total_energy"].to(dtype).square().sum()
            + 0.2 * ret["forces"].to(dtype).square().sum() / 3
        )

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: loss(rc(m, x)),
        target_objective=lambda m, x: loss(tc(m, x)),
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="full affine " + framework + " " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.contract
def test_execution_policy_keeps_plan_state_and_derivative_domain(dtype, device):
    import copy
    from equitorch.core import configure_execution

    source, target, report = _mace(dtype, device, multi=True)
    data = _graph(dtype, device)
    before = {name: value.clone() for name, value in target.state_dict().items()}
    identities = {name: id(p) for name, p in target.named_parameters()}
    auto = target.force_out.func(dict(data))["total_energy"]
    assert configure_execution(target, policy="autograd") > 0
    ordinary = target.force_out.func(dict(data))["total_energy"]
    _compare(auto, ordinary, "executor policy energy", representation_axes=())
    assert identities == {name: id(p) for name, p in target.named_parameters()}
    assert all(
        torch.equal(before[name], value) for name, value in target.state_dict().items()
    )
    clone = copy.deepcopy(target).to(device=device, dtype=dtype)
    from equitorch.core._execution import RebuildableExecution

    assert all(
        module.execution_policy == "autograd"
        for module in clone.modules()
        if isinstance(module, RebuildableExecution)
    )
    _compare(
        ordinary,
        clone.force_out.func(dict(data))["total_energy"],
        "executor policy copy/move",
        representation_axes=(),
    )
    assert report.complete
