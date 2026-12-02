"""Actual MACE stress protection and explicit disconnected-gradient policies.

Energy is scalar; position/force axes are Cartesian vectors, cell rows are
vectors and virial/stress have two Cartesian axes. Scalar-loss geometry
gradients and HVPs carry the corresponding dual axes; parameter coordinates use
Frobenius norms. The prescribed-strain fixture uses explicit nonlinear parameter
coordinates for a rank-two strain coefficient and checks AD in those coordinates.
MACE's componentwise extreme-value guard itself is not rotation invariant, so
its boundary tests assert source semantics rather than claim equivariance of
clipping or of that parameterization. Full physical models use invariant energy.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.verification import compare_tensor, parameter_gradient_check
from equitorch.nn.readouts.gradient import ForceStressOutput
from equitorch.core import configure_execution
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.scale_shift_models_helpers import _graph, _mace
from equitorch.tests.utils import mace as utils
from equitorch.tests.utils import symmetry
from mace.modules.utils import compute_forces_virials, get_symmetric_displacement

dtype, device = symmetry.dtype, symmetry.device
LIMIT = 1e10


class PrescribedStrainEnergy(nn.Module):
    """Scalar strain fixture with exact threshold values and live coefficients."""

    def __init__(self, dtype, device):
        super().__init__()
        self.coefficients = nn.Parameter(
            torch.tensor(
                [[[0.5, 1, 1.5], [1, -0.5, -1], [1.5, -1, -1.5]]],
                dtype=dtype,
                device=device,
            )
        )

    def forward(self, data):
        energy = (data["_displacement"] * (LIMIT * self.coefficients.pow(3))).sum(
            (-2, -1)
        )
        return dict(data, total_energy=energy)


def _source_strain(body, data, training):
    _, _, displacement = get_symmetric_displacement(
        data["pos"],
        data["unit_shifts"],
        data["cell"],
        data["edge_index"],
        data["ptr"].shape[0] - 1,
        data["batch"],
    )
    result = body(dict(data, _displacement=displacement))
    force, virial, stress = compute_forces_virials(
        result["total_energy"],
        data["pos"],
        displacement,
        data["cell"],
        training=training,
        compute_stress=True,
    )
    return dict(result, forces=force, virial=virial, stress=stress)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("training", [False, True])
def test_actual_mace_strict_stress_boundary_and_derivatives(training, dtype, device):
    source = PrescribedStrainEnergy(dtype, device)
    native = ForceStressOutput(
        copy.deepcopy(source), stress_limit=LIMIT, allow_unused=True
    ).train(training)
    data = _graph(dtype, device)
    data["cell"] = torch.eye(3, dtype=dtype, device=device).repeat(2, 1, 1)
    data["pos"].requires_grad_(True)
    a, b = _source_strain(source, data, training), native(data)
    raw = (LIMIT * source.coefficients.pow(3)).expand(2, 3, 3)
    expected = torch.where(raw.abs() < LIMIT, raw, torch.zeros_like(raw))
    assert torch.count_nonzero(expected) == 4
    assert torch.count_nonzero(raw.abs() == LIMIT) == 8
    for name, axes in [("forces", (-1,)), ("virial", (-2, -1)), ("stress", (-2, -1))]:
        _compare(a[name], b[name], "MACE boundary " + name, representation_axes=axes)
    _compare(
        expected,
        b["stress"],
        "strict threshold definition",
        representation_axes=(-2, -1),
    )
    _compare(-raw, b["virial"], "unmasked virial", representation_axes=(-2, -1))
    assert b["stress"].requires_grad == training
    if not training:
        return

    def loss(out):
        return (out["stress"] / LIMIT).square().sum()

    ga = torch.autograd.grad(loss(a), source.coefficients, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), native.func.coefficients, create_graph=True)[0]
    _compare(
        ga, gb, "guarded stress parameter gradient", representation_axes=(-3, -2, -1)
    )
    assert torch.count_nonzero(gb) == 2
    for _ in range(3):
        direction = torch.randn_like(ga)
        ha = torch.autograd.grad(
            (ga * direction).sum(), source.coefficients, retain_graph=True
        )[0]
        hb = torch.autograd.grad(
            (gb * direction).sum(), native.func.coefficients, retain_graph=True
        )[0]
        _compare(
            ha,
            hb,
            "guarded stress parameter HVP",
            second=True,
            representation_axes=(-3, -2, -1),
        )


class GeometryIndependentEnergy(nn.Module):
    """A learned atomic baseline with deliberately unused geometry inputs."""

    def __init__(self, dtype, device):
        super().__init__()
        self.baseline = nn.Parameter(torch.tensor(0.7, dtype=dtype, device=device))

    def forward(self, data):
        count = data["ptr"].shape[0] - 1
        return dict(data, total_energy=self.baseline.square().expand(count))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("training", [False, True])
def test_actual_mace_unused_geometry_and_strict_default(training, dtype, device):
    source = GeometryIndependentEnergy(dtype, device)
    native = ForceStressOutput(
        copy.deepcopy(source), stress_limit=LIMIT, allow_unused=True
    ).train(training)
    data = _graph(dtype, device)
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    a, b = _source_strain(source, data, training), native(data)
    for name, axes in [("forces", (-1,)), ("stress", (-2, -1))]:
        _compare(a[name], b[name], "unused geometry " + name, representation_axes=axes)
    # Actual source fallback is torch.zeros((1,3,3)) without dtype/device.
    # Native zeros retain canonical batch shape, dtype and device explicitly.
    assert a["virial"].shape == (1, 3, 3) and a["virial"].device.type == "cpu"
    for name, shape in [
        ("forces", (6, 3)),
        ("virial", (2, 3, 3)),
        ("stress", (2, 3, 3)),
    ]:
        assert b[name].shape == shape
        assert b[name].dtype == dtype and b[name].device == data["pos"].device
        assert torch.count_nonzero(b[name]) == 0
        assert not b[name].requires_grad
    with pytest.raises(RuntimeError, match="not have been used"):
        ForceStressOutput(copy.deepcopy(source))(data)
    gradient = torch.autograd.grad(b["total_energy"].sum(), native.func.baseline)[0]
    _compare(
        gradient,
        4 * native.func.baseline,
        "live baseline gradient",
        representation_axes=(),
    )


def _models(scaled, dtype, device):
    if scaled:
        return _mace(dtype, device, multi=False)
    cfg = utils.default_cfg(
        num_elements=2,
        num_layers=2,
        l_max=1,
        num_features=3,
        num_bessel=4,
        correlation=2,
        radial_MLP=[4],
        avg_num_neighbors=3.0,
    )
    with utils.default_dtype(dtype):
        source = utils.build_reference_model(cfg).to(device)
        native = utils.build_eqt_model(cfg).to(device)
    return source, native, utils.convert_weights(source, native)


def _original(module, data, training=True):
    return module(
        utils.reference_input(data),
        training=training,
        compute_force=True,
        compute_virials=True,
        compute_stress=True,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("extreme", [False, True])
def test_actual_full_mace_stress_loss(scaled, extreme, dtype, device):
    torch.manual_seed(985)
    source, native, report = _models(scaled, dtype, device)
    source.train()
    native.train()
    assert configure_execution(native, policy="autograd") > 0
    data = _graph(dtype, device)
    data["head"].zero_()
    if not extreme:
        data["cell"] = data["cell"] * 0.4
        data["unit_shifts"][[0, 6], 0] = 1
        data["unit_shifts"][[2, 8], 0] = -1
    if extreme:
        baseline = _original(source, data, training=False)
        # Scale actual output weights, leaving nonlinear hidden activations
        # unchanged. A larger second cell provides an unmasked stress signal.
        maximum = baseline["stress"][0].abs().max()
        assert maximum > 0
        factor = 2 * LIMIT / maximum
        with torch.no_grad():
            source.readouts[0].linear.weight.mul_(factor)
            source.readouts[1].linear_2.weight.mul_(factor)
        report = utils.convert_weights(source, native)
        data["cell"][1] *= 10
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    a, b = _original(source, data), native(dict(data))
    for sk, tk, axes in [
        ("energy", "total_energy", ()),
        ("forces", "forces", (-1,)),
        ("virials", "virial", (-2, -1)),
        ("stress", "stress", (-2, -1)),
    ]:
        _compare(a[sk], b[tk], "actual MACE stress " + sk, representation_axes=axes)
    if extreme:
        raw = -a["virials"] / torch.linalg.det(data["cell"]).abs()[:, None, None]
        masked = raw.abs() >= LIMIT
        assert masked.any() and (~masked).any()
        assert torch.count_nonzero(b["stress"][masked]) == 0

    def loss(out):
        scale = LIMIT if extreme else 1.0
        return (out["stress"] / scale).square().sum()

    joint = (data["pos"], data["cell"])
    ga, gb = [
        torch.autograd.grad(loss(out), joint, create_graph=True) for out in (a, b)
    ]
    for pa, pb in zip(ga, gb):
        _compare(
            pa,
            pb,
            "MACE stress geometry gradient",
            second=True,
            representation_axes=(-1,),
        )
    for _ in range(3):
        directions = tuple(torch.randn_like(x) for x in joint)
        ha, hb = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(grad, directions)),
                joint,
                retain_graph=True,
            )
            for grad in (ga, gb)
        ]
        for pa, pb in zip(ha, hb):
            _compare(
                pa,
                pb,
                "MACE stress geometry HVP",
                second=True,
                representation_axes=(-1,),
            )

    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: loss(_original(m, dict(data, pos=x))),
        target_objective=lambda m, x: loss(m(dict(data, pos=x))),
    )()
    assert any(
        value.reference_norm > 1e-12
        for name, value in metrics.items()
        if name.startswith("parameter_gradient/")
    )
    _METRICS.extend(
        dict(
            name="MACE stress " + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )
    if not extreme:
        _physical_transformations(source, native, data, a, b)


def _physical_transformations(source, native, data, original, converted):
    rotation = symmetry.rotation_matrix(data["pos"].dtype, data["pos"].device)
    perm = torch.tensor([2, 0, 1, 4, 5, 3], device=data["pos"].device)
    inverse = torch.argsort(perm)
    samples = {
        "rotation": dict(
            data, pos=data["pos"] @ rotation.T, cell=data["cell"] @ rotation.T
        ),
        "translation": dict(
            data, pos=data["pos"] + data["pos"].new_tensor([0.31, -0.47, 0.19])
        ),
        "permutation": dict(
            data,
            pos=data["pos"][perm],
            node_attrs=data["node_attrs"][perm],
            atom_types=data["atom_types"][perm],
            batch=data["batch"][perm],
            edge_index=inverse[data["edge_index"]],
        ),
    }
    for transformation, sample in samples.items():
        for baseline, actual in [
            (original, _original(source, sample)),
            (converted, native(dict(sample))),
        ]:
            for name in ("stress", "virials" if baseline is original else "virial"):
                expected = baseline[name]
                if transformation == "rotation":
                    expected = rotation @ expected @ rotation.T
                compare_tensor(
                    expected,
                    actual[name],
                    name="physical MACE " + transformation + " " + name,
                    representation_axes=(-2, -1),
                    atol=1e-12 if expected.dtype == torch.float64 else 1e-10,
                    rtol=1e-10 if expected.dtype == torch.float64 else 1e-5,
                )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("setting", ["limit", "unused"])
def test_mace_conversion_rejects_stress_policy_without_writes(setting):
    source, native, _ = _models(False, torch.float64, "cpu")
    if setting == "limit":
        native.force_out.stress_limit = None
    else:
        native.force_out.allow_unused = False
    before = {name: value.clone() for name, value in native.state_dict().items()}
    with pytest.raises(ConversionError, match="protection policy") as caught:
        utils.convert_weights(source, native)
    assert not caught.value.report.complete
    assert all(
        torch.equal(value, native.state_dict()[name]) for name, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("limit", [0, -1, float("inf"), float("nan"), True])
def test_invalid_stress_limit_is_rejected(limit):
    with pytest.raises(ValueError, match="finite and positive"):
        ForceStressOutput(nn.Identity(), stress_limit=limit)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("disconnected", [False, True])
def test_mace_readout_cuda_fullgraph_and_state_policy(dtype, disconnected):
    body = (GeometryIndependentEnergy if disconnected else PrescribedStrainEnergy)(
        torch.float64, "cpu"
    )
    wrapper = ForceStressOutput(body, stress_limit=LIMIT, allow_unused=True).train()
    restored = copy.deepcopy(wrapper)
    restored.load_state_dict(wrapper.state_dict(), strict=True)
    restored.to(device="cuda", dtype=dtype)
    assert restored.stress_limit == LIMIT and restored.allow_unused is True
    data = _graph(dtype, "cuda")
    data["cell"] = torch.eye(3, dtype=dtype, device="cuda").repeat(2, 1, 1)
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    eager = restored(data)
    compiled = torch.compile(restored, fullgraph=True)(data)
    for name, axes in [("forces", (-1,)), ("virial", (-2, -1)), ("stress", (-2, -1))]:
        _compare(
            eager[name],
            compiled[name],
            "compiled MACE " + name,
            representation_axes=axes,
        )
    name = "total_energy" if disconnected else "stress"
    scale = 1.0 if disconnected else LIMIT
    parameter = next(restored.parameters())
    ga, gb = [
        torch.autograd.grad((out[name] / scale).square().sum(), parameter)[0]
        for out in (eager, compiled)
    ]
    _compare(
        ga,
        gb,
        "compiled MACE policy gradient",
        second=True,
        representation_axes=tuple(range(ga.ndim)),
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("scaled", [False, True])
def test_actual_mace_cuda_fullgraph_stress_loss(dtype, scaled):
    source, native, _ = _models(scaled, dtype, "cuda")
    native.train()
    configure_execution(native, policy="autograd")
    data = _graph(dtype, "cuda")
    data["head"].zero_()
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    original = _original(source, data)
    eager = native(dict(data))
    compiled = torch.compile(native, fullgraph=True)(dict(data))
    for sk, tk, axes in [
        ("energy", "total_energy", ()),
        ("forces", "forces", (-1,)),
        ("virials", "virial", (-2, -1)),
        ("stress", "stress", (-2, -1)),
    ]:
        _compare(
            original[sk],
            compiled[tk],
            "actual compiled MACE " + sk,
            representation_axes=axes,
        )
    variables = [data["pos"], data["cell"]] + list(native.parameters())
    ga, gb = [
        torch.autograd.grad(out["stress"].square().sum(), variables, allow_unused=True)
        for out in (eager, compiled)
    ]
    assert any(value is not None and torch.count_nonzero(value) for value in ga[2:])
    for index, (a, b) in enumerate(zip(ga, gb)):
        if a is None or b is None:
            assert a is None and b is None
            continue
        _compare(
            a,
            b,
            "actual compiled MACE stress gradient",
            second=True,
            representation_axes=(-1,) if index < 2 else tuple(range(a.ndim)),
        )
