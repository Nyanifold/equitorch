"""Original GGNN projected SC networks retain energy/force/stress contracts.

Energy is invariant; force/edge gradients/HVPs carry Cartesian vectors; stress
carries two Cartesian axes. Parameters and type ids are invariant. Source/native
forward and source-coordinate parameter derivatives use original budgets.
"""

import copy

import pytest
import torch

from equitorch.convert.models.ggnn import convert_weights, verify_conversion, convert_atomic_data
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.ggnn import EquFlash
from equitorch import Irreps
from equitorch.tests.utils.ggnn_model_helpers import _cfg
from equitorch.tests.utils.metrics import _record_metrics, _METRICS, _compare  # noqa: F401
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils.ggnn import build_reference_equflash
from equitorch.tests.utils.symmetry import rotation_matrix


def _setup(
    feed_forward,
    bias,
    dtype,
    *,
    repeated=False,
    convolution_channels=1,
    conv_type="e3nn",
    parity=True,
):
    cfg = _cfg(num_layers=2, lmax=2, channel=2)
    cfg.update(
        symmetric_contraction=True,
        feed_forward=feed_forward,
        use_bias_in_linear=bias,
        weight_nn_hidden_neurons=[3],
        train_denominator=True,
        scale=1.3,
        shift=0.17,
        convolution_channels=convolution_channels,
        conv_kwargs={"conv_type": conv_type},
        is_parity=parity,
    )
    if repeated:
        edge_parity = "o" if parity else "e"
        cfg["irreps_manual"] = ["2x0e", f"2x0e+2x0e+2x1{edge_parity}", "2x0e"]
    with default_dtype(dtype):
        source = build_reference_equflash(copy.deepcopy(cfg)).cuda()
        target = EquFlash(cfg).cuda()
    with torch.no_grad():
        for name, parameter in source.named_parameters():
            if name.endswith(".bias") and parameter.numel():
                parameter.uniform_(-0.07, 0.09)
    report = convert_weights(source, target)
    data = dict(
        atomic_numbers=torch.tensor([1, 6, 7, 8, 1], device="cuda"),
        pos=torch.randn(5, 3, dtype=dtype, device="cuda"),
        edge_index=torch.tensor(
            [[0, 1, 2, 0, 1, 2, 3, 4], [1, 2, 0, 2, 0, 1, 4, 3]], device="cuda"
        ),
        batch=torch.tensor([0, 0, 0, 1, 1], device="cuda"),
        natoms=torch.tensor([3, 2], device="cuda"),
        cell=torch.eye(3, dtype=dtype, device="cuda").repeat(2, 1, 1),
    )
    data["edge_vec"] = (
        data["pos"][data["edge_index"][1]] - data["pos"][data["edge_index"][0]]
    )
    assert torch.equal(
        data["batch"][data["edge_index"][0]], data["batch"][data["edge_index"][1]]
    )
    return source, target, report, convert_atomic_data(data, species=target.node_embedding.species)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Original cuEq model requires CUDA"
)
@pytest.mark.parametrize("repeated", [False, True])
@pytest.mark.parametrize("parity", [True, False])
def test_actual_cueq_convolution_uses_shared_copy_plan(repeated, parity):
    torch.manual_seed(817)
    source, target, report, data = _setup(
        False, True, torch.float32, repeated=repeated, conv_type="cueq", parity=parity
    )
    assert report.complete
    verified = verify_conversion(source, target, data, conversion=report)
    assert verified.fully_verified
    _METRICS.extend(
        dict(
            name=k,
            dtype="torch.float32",
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in verified.comparisons.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Original projected SC requires CUDA"
)
@pytest.mark.parametrize("feed_forward", [False, True])
@pytest.mark.parametrize("convolution_channels", [1, 2])
def test_actual_repeated_irrep_complete_model(feed_forward, convolution_channels):
    torch.manual_seed(817)
    source, target, report, data = _setup(
        feed_forward,
        True,
        torch.float32,
        repeated=True,
        convolution_channels=convolution_channels,
    )
    assert report.complete
    assert target.interaction_blocks[0].act.contraction.irreps_in == Irreps("2x0e+1x1o")
    assert target.interaction_blocks[0].act.C == 2

    def objective(module, edges):
        values = module.node_embedding(dict(data, edge_vec=edges))
        values = module.edge_embedding(values)
        for block in module.interaction_blocks:
            values = block(values)
        energy = module.atomic_reduce(values)["total_energy"]
        return energy.sum().sin() + 0.03 * energy.square().sum()

    check = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["edge_vec"],
        reference_objective=objective,
        target_objective=objective,
        parameter_hvp_projections=3,
    )
    verified = verify_conversion(source, target, data, parameter_check=check)
    assert verified.fully_verified and not verified.not_checked
    _METRICS.extend(
        dict(
            name=k,
            dtype="torch.float32",
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in verified.comparisons.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="Original cuEq SC requires CUDA"
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "feed_forward,bias", [(False, False), (True, False), (False, True), (True, True)]
)
def test_actual_projected_sc_complete_ggnn(feed_forward, bias, dtype):
    torch.manual_seed(938)
    source, target, report, data = _setup(feed_forward, bias, dtype)
    assert report.complete
    if dtype == torch.float64:
        # The untouched original one-hot embedding explicitly calls .float(),
        # while its actual Linear is FP64. Keep that source failure visible.
        with pytest.raises(RuntimeError, match="both inputs should have same dtype"):
            source(dict(data))
        pytest.xfail("Original GGNN one-hot FP32 hardcast cannot execute an FP64 model")

    def energy(module, edges):
        values = dict(data, edge_vec=edges)
        values = module.node_embedding(values)
        values = module.edge_embedding(values)
        for block in module.interaction_blocks:
            values = block(values)
        output = module.atomic_reduce(values)["total_energy"]
        return output.sum().sin() + 0.03 * output.square().sum()

    check = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["edge_vec"],
        reference_objective=energy,
        target_objective=energy,
        parameter_hvp_projections=3,
    )
    with default_dtype(dtype):
        verified = verify_conversion(source, target, data, parameter_check=check)
    assert verified.fully_verified and not verified.not_checked
    assert verified.comparisons["forces"].reference_norm > 1e-4
    assert verified.comparisons["stress"].reference_norm > 1e-5
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in verified.comparisons.items()
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projected_sc_complete_native_fullgraph(dtype):
    torch.manual_seed(938)
    _, model, _, data = _setup(True, True, dtype)
    torch._dynamo.reset()

    def energy(edges):
        return model.forward_energy(dict(data, edge_vec=edges))["total_energy"]

    x = data["edge_vec"].detach().requires_grad_()
    compiled = torch.compile(energy, fullgraph=True, dynamic=False)
    compiled(x)
    a, b = compiled(x), energy(x)
    _compare(a, b, "projected full model compiled energy", representation_axes=())
    variables = (x, *[p for p in model.parameters() if p.requires_grad])
    for i, (u, v) in enumerate(
        zip(
            torch.autograd.grad(a.square().sum(), variables),
            torch.autograd.grad(b.square().sum(), variables),
        )
    ):
        _compare(
            u,
            v,
            "projected full model compiled input/parameter gradient",
            representation_axes=(-1,) if i == 0 else tuple(range(u.ndim)),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA conversion oracle unavailable"
)
@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projected_complete_native_group_derivatives_and_state(device, dtype):
    torch.manual_seed(938)
    _, model, _, data = _setup(True, True, dtype)
    model = model.to(device)
    data = {k: v.to(device) for k, v in data.items()}
    base = model(dict(data))

    def compare(a, b, label):
        for name in ("energy", "atomic_energy", "forces", "stress"):
            x, y = a[name], b[name]
            if name == "stress":
                x, y = x.reshape(2, 3, 3), y.reshape(2, 3, 3)
            _compare(
                x,
                y,
                label + "/" + name,
                representation_axes=(-2, -1)
                if name == "stress"
                else (-1,)
                if name == "forces"
                else (),
            )

    for improper in (False, True):
        Q = rotation_matrix(dtype, device) * (-1 if improper else 1)
        moved = dict(data, pos=data["pos"] @ Q.T + 0.2, edge_vec=data["edge_vec"] @ Q.T)
        # Only the positive volume enters this nonperiodic prepared graph;
        # keep it invariant for proper/improper Cartesian actions.
        expected = dict(
            base,
            forces=base["forces"] @ Q.T,
            stress=(Q @ base["stress"].reshape(2, 3, 3) @ Q.T).reshape(2, 9),
        )
        compare(model(moved), expected, "projected whole O3")
        tangent = torch.randn_like(data["edge_vec"]) * 0.1

        def derivatives(edges, direction):
            edges = edges.detach().requires_grad_()
            energy = model.forward_energy(dict(data, edge_vec=edges))["total_energy"]
            loss = energy.sum().sin() + 0.03 * energy.square().sum()
            g = torch.autograd.grad(loss, edges, create_graph=True)[0]
            h = torch.autograd.grad((g * direction).sum(), edges)[0]
            return g, h

        a = derivatives(data["edge_vec"], tangent)
        b = derivatives(moved["edge_vec"], tangent @ Q.T)
        for i, (u, v) in enumerate(zip(a, b)):
            _compare(
                u @ Q.T,
                v,
                "projected whole O3 gradient/HVP",
                second=i == 1,
                representation_axes=(-1,),
            )
    order = torch.tensor([2, 0, 1, 4, 3], device=device)
    inverse = torch.argsort(order)
    moved = dict(
        data,
        atomic_numbers=data["atomic_numbers"][order],
        atom_types=data["atom_types"][order],
        pos=data["pos"][order],
        batch=data["batch"][order],
        edge_index=inverse[data["edge_index"]],
    )
    expected = dict(
        base, atomic_energy=base["atomic_energy"][order], forces=base["forces"][order]
    )
    compare(model(moved), expected, "projected whole permutation")
    restored = copy.deepcopy(model)
    saved = copy.deepcopy(model.state_dict())
    restored.float().to(dtype=dtype, device=device)
    restored.load_state_dict(saved, strict=True)
    compare(
        model(dict(data)), restored(dict(data)), "projected whole state/dtype rebuild"
    )
