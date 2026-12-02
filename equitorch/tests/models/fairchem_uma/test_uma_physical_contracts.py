"""Actual UMA EFS composition, extensive derivatives and physical loss AD.

Energy/graph conditions are invariant, position/force/cell-row axes Cartesian
vectors, stress carries two Cartesian axes and node embeddings their declared
SO(3) coefficient axis. Scalar-loss geometry gradients and joint HVPs carry the
corresponding dual axes; learned parameter coordinates use full Frobenius norms.
Source mean energy is intensive, while force/stress/Hessian differentiate its
unnormalized energy_part. All comparisons retain representation L2 axes.
"""

import copy
import importlib

import pytest
import torch
from torch import nn

from equitorch.convert.models.fairchem import convert_gradient_model
from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.verification import (
    compare_tensor,
    parameter_gradient_check,
    finite_difference_jvp,
)
from equitorch.nn.models.fairchem import FairchemGradientModel
from equitorch.nn.models.fairchem import outputs as native_outputs
from equitorch.tests.utils.dataset_expert_head_helpers import HeadData
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.uma_physical_contracts_helpers import (
    _models as _models,
    _data as _data,
    _native_data as _native_data,
    _outputs as _outputs,
    _compare_outputs as _compare_outputs,
    _loss as _loss,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("reduction", ["sum", "mean"])
@pytest.mark.parametrize("stress", [False, True])
def test_actual_uma_composed_physical_loss_and_mean_contract(
    reduction, stress, dtype, device
):
    _physical_loss_check(dtype, device, reduction=reduction, stress=stress, experts=0)


@pytest.mark.model
@pytest.mark.parity
def test_actual_routed_uma_mean_stress_parameter_coordinates(dtype, device):
    _physical_loss_check(dtype, device, reduction="mean", stress=True, experts=3)


def _physical_loss_check(dtype, device, *, reduction, stress, experts):
    source, native, report = _models(
        dtype, device, reduction=reduction, stress=stress, experts=experts
    )
    source.train()
    native.train()
    data = _data(dtype, device)
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)

    def rc(model, pos):
        values = {
            name: value.to(dtype=pos.dtype)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for name, value in data.items()
        }
        return model(HeadData(**dict(values, pos=pos)))

    def tc(model, pos):
        return _outputs(model(_native_data(dict(data, pos=pos))))

    a, b = rc(source, data["pos"]), tc(native, data["pos"])
    _compare_outputs(a, b, dtype, device)
    assert not b["embeddings"].requires_grad
    direct_force = -torch.autograd.grad(
        a["energy"].sum(), data["pos"], retain_graph=True
    )[0]
    if reduction == "mean":
        direct_force = direct_force * data["natoms"][data["batch"]][:, None]
    _compare(
        direct_force,
        b["forces"],
        "UMA extensive physical derivative",
        representation_axes=(-1,),
    )

    joint = (data["pos"], data["cell"])
    gradients = [
        torch.autograd.grad(_loss(out), joint, create_graph=True) for out in (a, b)
    ]
    assert all(torch.linalg.vector_norm(value) > 1e-3 for value in gradients[0])
    for pa, pb in zip(*gradients):
        _compare(
            pa,
            pb,
            "UMA physical geometry gradient",
            second=True,
            representation_axes=(-1,),
        )
    # Source LayerNorm has a defective third input derivative. Observe its
    # valid first geometry-loss gradient in fp64 and differentiate by FD.
    states = {}
    owners = {}
    for name, value in (
        *source.named_parameters(remove_duplicate=False),
        *source.named_buffers(remove_duplicate=False),
    ):
        if id(value) not in owners:
            owners[id(value)] = (
                value.detach()
                .to(dtype=torch.float64 if value.is_floating_point() else value.dtype)
                .clone()
                .requires_grad_(value.requires_grad)
            )
        states[name] = owners[id(value)]

    def source_geometry_gradient(pos, cell):
        sample = {
            name: value.to(dtype=torch.float64)
            if isinstance(value, torch.Tensor) and value.is_floating_point()
            else value
            for name, value in data.items()
        }
        sample.update(pos=pos, cell=cell)
        output = torch.func.functional_call(
            source, dict(states), (HeadData(**sample),), tie_weights=True
        )
        values = torch.autograd.grad(_loss(output), (pos, cell))
        return torch.cat((values[0], values[1].reshape(-1, 3)))

    for _ in range(3):
        directions = tuple(torch.randn_like(x) for x in joint)
        observed = finite_difference_jvp(
            source_geometry_gradient,
            tuple(value.detach().double().requires_grad_() for value in joint),
            tuple(value.double() for value in directions),
        ).to(dtype)
        source_hvp = (
            observed[: joint[0].shape[0]],
            observed[joint[0].shape[0] :].reshape_as(joint[1]),
        )
        native_hvp = torch.autograd.grad(
            sum((g * v).sum() for g, v in zip(gradients[1], directions)),
            joint,
            retain_graph=True,
        )
        hvps = (source_hvp, native_hvp)
        for pa, pb in zip(*hvps):
            _compare(
                pa,
                pb,
                "UMA physical geometry HVP",
                second=True,
                representation_axes=(-1,),
            )
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: _loss(rc(m, x)),
        target_objective=lambda m, x: _loss(tc(m, x)),
        reference_second_order="finite_difference",
        reference_dtype=torch.float64,
        reference_fd_dtype=torch.float64,
    )()
    assert any(
        value.reference_norm > 1e-10
        for name, value in metrics.items()
        if name.startswith("parameter_gradient/")
    )
    _METRICS.extend(
        dict(
            name="UMA physical " + name,
            dtype=str(dtype),
            worst_l2=value.worst_l2,
            reference_norm=value.reference_norm,
        )
        for name, value in metrics.items()
    )

    for training in (True, False):
        source.train(training)
        native.train(training)
        with torch.no_grad():
            expected, actual = rc(source, data["pos"]), tc(native, data["pos"])
            assert not torch.is_grad_enabled()
        _compare_outputs(expected, actual, dtype, device)
        assert actual["forces"].requires_grad == training
    if stress:
        _physical_transformations(source, native, data, dtype, device)


def _physical_transformations(source, native, data, dtype, device):
    rotation = symmetry.rotation_matrix(dtype, device)
    perm = torch.tensor([1, 0, 4, 2, 3], device=device)
    inverse = torch.argsort(perm)
    samples = {
        "rotation": dict(
            data, pos=data["pos"] @ rotation.T, cell=data["cell"] @ rotation.T
        ),
        "translation": dict(
            data, pos=data["pos"] + data["pos"].new_tensor([0.31, -0.29, 0.47])
        ),
        "permutation": dict(
            data,
            pos=data["pos"][perm],
            atomic_numbers=data["atomic_numbers"][perm],
            batch=data["batch"][perm],
            batch_full=data["batch"][perm],
            edge_index=inverse[data["edge_index"]],
        ),
    }
    for source_format, model in [(True, source), (False, native)]:

        def call(sample):
            return (
                model(HeadData(**dict(sample)))
                if source_format
                else _outputs(model(_native_data(sample)))
            )

        original = call(data)
        for transformation, sample in samples.items():
            actual = call(sample)
            for key in ("energy", "forces", "stress"):
                expected = original[key]
                if transformation == "rotation":
                    if key == "forces":
                        expected = expected @ rotation.T
                    elif key == "stress":
                        tensor_rotation = rotation.to(expected)
                        expected = (
                            tensor_rotation
                            @ expected.reshape(-1, 3, 3)
                            @ tensor_rotation.T
                        ).flatten(-2)
                elif transformation == "permutation" and key == "forces":
                    expected = expected[perm]
                compare_tensor(
                    expected.to(dtype),
                    actual[key].to(dtype),
                    name="UMA physical " + transformation + " " + key,
                    representation_axes=() if key == "energy" else (-1,),
                    atol=1e-12 if dtype == torch.float64 else 1e-7,
                    rtol=1e-10 if dtype == torch.float64 else 1e-5,
                )


@pytest.mark.model
@pytest.mark.parity
def test_energy_reduction_rejects_undeclared_mode_in_both_helpers():
    import equitorch.tests.utils.fairchem  # noqa: F401 - actual source imports

    source = importlib.import_module("fairchem.core.models.uma.outputs")
    embedding = dict(node_embedding=torch.randn(5, 4, 3))
    readout = nn.Linear(3, 1)
    batch, natoms = torch.tensor([0, 0, 1, 1, 1]), torch.tensor([2, 3])
    for helper in (
        source.compute_energy,
        native_outputs.compute_energy,
        native_outputs.compute_energy_and_part,
    ):
        with pytest.raises(ValueError, match="sum or mean"):
            helper(embedding, readout, batch, 2, natoms=natoms, reduce="median")
        with pytest.raises(ValueError, match="natoms must be provided"):
            helper(embedding, readout, batch, 2, reduce="mean")


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "policy", ["reduce", "regression", "activation", "config_identity"]
)
def test_uma_composed_conversion_policy_rejection_preserves_state(policy):
    source, native, _ = _models(torch.float64, "cpu")
    if policy == "reduce":
        native.head.reduce = "mean"
    elif policy == "regression":
        native.head.regress_config.stress = False
    elif policy == "activation":
        native.head.energy_block[1] = nn.Tanh()
    else:
        native.head.regress_config = copy.deepcopy(native.head.regress_config)
    before = {key: value.clone() for key, value in native.state_dict().items()}
    with pytest.raises(ConversionError) as caught:
        convert_gradient_model(source, native)
    assert not caught.value.report.complete and caught.value.report.unsupported
    assert all(
        torch.equal(value, native.state_dict()[key]) for key, value in before.items()
    )


@pytest.mark.model
@pytest.mark.parity
def test_actual_uma_mean_hessian_in_eval(dtype, device):
    source, native, _ = _models(dtype, device, reduction="mean")
    for model in (source, native):
        model.head.regress_config.hessian = True
        model.eval()
    assert convert_gradient_model(source, native).complete
    data = _data(dtype, device)
    for key in ("pos", "atomic_numbers", "batch", "batch_full"):
        data[key] = data[key][:2]
    for key in ("cell", "natoms", "nedges", "charge", "spin"):
        data[key] = data[key][:1]
    data["edge_index"] = data["edge_index"][:, :2]
    data["cell_offsets"] = data["cell_offsets"][:2]
    original = source(HeadData(**dict(data)))
    actual = _outputs(native(_native_data(data)))
    _compare_outputs(original, actual, dtype, device)
    assert actual["hessian"].shape == (1, 6, 6)
    assert torch.linalg.matrix_norm(actual["hessian"]) > 1e-10


@pytest.mark.model
@pytest.mark.parity
def test_uma_energy_only_composition_preserves_caller_mode(dtype, device):
    source, native, _ = _models(dtype, device, reduction="mean", stress=False)
    for model in (source, native):
        model.head.regress_config.forces = False
    assert convert_gradient_model(source, native).complete
    data = _data(dtype, device)
    before = dict(data)
    for enabled in (True, False):
        with torch.set_grad_enabled(enabled):
            a = source(HeadData(**dict(data)))
            raw = native(_native_data(data))
            b = _outputs(raw)
            _compare_outputs(a, b, dtype, device)
            assert torch.is_grad_enabled() == enabled
        assert set(b) == {"energy", "embeddings"}
        assert b["energy"].requires_grad == enabled
    assert all(data[key] is value for key, value in before.items())


@pytest.mark.model
@pytest.mark.parity
def test_uma_node_domain_rejection_in_eager():
    _, model, _ = _models(torch.float64, "cpu")
    data = _native_data(_data(torch.float64, "cpu"))
    invalid = dict(data, batch_full=data["batch"][:-1])
    with pytest.raises(ValueError, match="one declared node domain"):
        model(invalid)
    invalid = dict(data, batch_full=torch.zeros_like(data["batch"]))
    with pytest.raises(RuntimeError, match="one declared node domain"):
        model(invalid)


@pytest.mark.model
@pytest.mark.parity
def test_uma_explicit_fields_and_provided_readout():
    source, initial, _ = _models(torch.float64, "cpu", reduction="mean")
    fields = {
        "pos": "coordinates",
        "cell": "lattice",
        "batch": "systems",
        "natoms": "counts",
        "total_energy": "predicted_energy",
        "forces": "predicted_forces",
        "stress": "predicted_stress",
    }
    native = FairchemGradientModel(
        initial.backbone,
        reduce="mean",
        key_mapping=fields,
        energy_block=copy.deepcopy(source.head.energy_block),
    )
    assert convert_gradient_model(source, native).complete
    data = _data(torch.float64, "cpu")
    graph = _native_data(data)
    for key in ("pos", "cell", "batch", "natoms"):
        graph[fields[key]] = graph.pop(key)
    before = dict(graph)
    a, b = source(HeadData(**dict(data))), native(graph)
    for sk, tk, axes in [
        ("energy", "total_energy", ()),
        ("forces", "forces", (-1,)),
        ("stress", "stress", (-1,)),
    ]:
        _compare(
            a[sk], b[fields[tk]], "explicit UMA field " + sk, representation_axes=axes
        )
    assert all(graph[key] is value for key, value in before.items())


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("experts", [0, 3])
@pytest.mark.parametrize("loss_profile", ["efs", "force_stress"])
def test_uma_composed_cuda_fullgraph_physical_loss(
    dtype, experts, loss_profile, record_property
):
    source, native, _ = _models(dtype, "cuda", reduction="mean", experts=experts)
    source.train()
    native.train()
    data = _data(dtype, "cuda")
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    graph = _native_data(data)
    saved = copy.deepcopy(native.state_dict())
    native.load_state_dict(saved, strict=True)
    original = source(HeadData(**dict(data)))
    expected = _outputs(native(graph))
    actual = _outputs(torch.compile(native, fullgraph=True)(graph))
    _compare_outputs(original, actual, dtype, "cuda")
    named = [(name, p) for name, p in native.named_parameters() if p.requires_grad]
    variables = [data["pos"], data["cell"], *(p for _, p in named)]

    def loss(out):
        return _loss(out) + (
            0.01 * out["energy"].square().sum() if loss_profile == "efs" else 0
        )

    gradients = [
        torch.autograd.grad(loss(out), variables, allow_unused=True)
        for out in (expected, actual)
    ]
    assert any(
        value is not None and torch.linalg.vector_norm(value) > 0
        for value in gradients[0][2:]
    )
    materialized = []
    for index, (a, b) in enumerate(zip(*gradients)):
        if a is None or b is None:
            if a is None and b is not None:
                assert torch.count_nonzero(b) == 0
                materialized.append(named[index - 2][0])
            else:
                assert a is None and b is None
        else:
            _compare(
                a,
                b,
                "compiled UMA physical gradient",
                second=True,
                representation_axes=(-1,) if index < 2 else tuple(range(a.ndim)),
            )
    record_property("compiled_materialized_zero_gradients", ",".join(materialized))
    if materialized:
        assert loss_profile == "force_stress" and materialized == [
            "head.energy_block.4.bias"
        ]
        pytest.xfail(
            "AOT materializes zero for unused energy-output bias in force/stress-only loss"
        )
