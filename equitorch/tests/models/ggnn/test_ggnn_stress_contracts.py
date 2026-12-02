"""Actual GGNN V1/V2 edge readouts with explicit stress and AD policies.

Edge vectors and forces transform as Cartesian vectors. The prescribed
anisotropic energy also receives a rank-two Cartesian coefficient, rotated
with the vectors. Scalar controls and their derivatives use full Frobenius
norms. Stress/virial have two Cartesian axes under SO(3). Because these source
readouts divide by signed det(cell), a Cartesian reflection without a lattice
basis relabeling gives an extra determinant sign in stress. Joint vector/cell
gradients and HVPs are compared on their corresponding Cartesian dual axes.
"""

import copy
import importlib

import pytest
import torch

from equitorch.convert.models.ggnn import convert_atomic_data, convert_weights
from equitorch.data import SpeciesTable
from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.ggnn import EquFlash
from equitorch.nn.models.ggnn.force_output import ForceStressOutputFromEdge
from equitorch.core import configure_execution
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.ggnn_model_helpers import _cfg
from equitorch.tests.utils.ggnn_v2_helpers import build, configuration
from equitorch.tests.utils.ggnn import (
    build_reference_equflash,
    import_reference_equflash,
    import_reference_equflash_v2,
)
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.allegro import default_dtype

dtype, device = symmetry.dtype, symmetry.device


def _original(version):
    (import_reference_equflash_v2 if version == 2 else import_reference_equflash)()
    name = "EquFlashV2" if version == 2 else "EquFlash"
    return importlib.import_module(
        f"GGNN.model.{name}.nn.force_output"
    ).ForceStressOutputFromEdge


def _geometry(dtype, device):
    pos = torch.tensor(
        [
            [0.1, 0.2, -0.1],
            [0.8, -0.2, 0.3],
            [-0.2, 0.7, 0.4],
            [0.3, 0.1, 0.2],
            [0.6, 0.5, -0.3],
            [-0.4, 0.8, 0.1],
        ],
        dtype=dtype,
        device=device,
    )
    edge = torch.tensor([[0, 1, 2, 1, 2, 0], [1, 2, 0, 0, 1, 2]], device=device)
    cell = torch.tensor(
        [[2.1, 0.1, 0], [0, 2.3, 0.2], [0.1, 0, 2.5]], dtype=dtype, device=device
    ).repeat(3, 1, 1)
    cell[2, 0] *= -1
    shifts = torch.zeros(12, 3, dtype=dtype, device=device)
    shifts[[0, 6], 0], shifts[[3, 9], 0] = 1, -1
    return dict(
        pos=pos,
        edge_index=torch.cat((edge, edge + 3), 1),
        cell=cell,
        batch=torch.tensor([0, 0, 0, 2, 2, 2], device=device),
        natoms=torch.tensor([3, 0, 3], device=device),
        atomic_numbers=torch.tensor([1, 6, 8, 1, 6, 8], device=device),
        unit_shifts=shifts,
    )


def _vectors(data):
    receiver, sender = data["edge_index"]
    cells = data["cell"][data["batch"][receiver]]
    return (
        data["pos"][sender]
        - data["pos"][receiver]
        + torch.einsum("ei,eij->ej", data["unit_shifts"], cells)
    )


def _energy(data, weights, matrix):
    value = data["edge_vec"]
    radius2 = value.square().sum(-1)
    anisotropic = (value @ matrix * value).sum(-1)
    edge_energy = (
        weights[0].square() * anisotropic.sin() + weights[1].square() * radius2.square()
    )
    return value.new_zeros(3).index_add(
        0, data["batch"][data["edge_index"][0]], edge_energy
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "version,per_graph", [(1, True), (1, False), (2, True), (2, False)]
)
@pytest.mark.parametrize("training", [False, True])
def test_actual_edge_stress_symmetry_signed_volume_and_joint_hvps(
    version, per_graph, training, dtype, device
):
    source = _original(version)().train(training)
    source._is_batch_data = per_graph
    native = ForceStressOutputFromEdge(
        symmetrize=version == 2, per_graph=per_graph
    ).train(training)
    data = _geometry(dtype, device)
    matrix = torch.tensor(
        [[0.8, 0.2, -0.1], [0.2, 1.3, 0.3], [-0.1, 0.3, 0.4]],
        dtype=dtype,
        device=device,
    )
    results, variables = [], []
    for readout in (source, native):
        vector = _vectors(data).detach().requires_grad_(True)
        cell = data["cell"].detach().clone().requires_grad_(True)
        weights = vector.new_tensor([0.7, -0.2]).requires_grad_(True)
        sample = dict(data, edge_vec=vector, cell=cell)
        sample["total_energy"] = _energy(sample, weights, matrix)
        results.append(readout(sample))
        variables.append((vector, cell, weights))
    for index, (a, b) in enumerate(zip(*results)):
        _compare(a, b, "GGNN physical output", representation_axes=(-1,))
        assert a.requires_grad == b.requires_grad
        if index == 1:
            stress = b.reshape(3, 3, 3)
            antisymmetric = torch.linalg.vector_norm(stress - stress.mT)
            assert antisymmetric == 0 if version == 2 else antisymmetric > 1e-3
            if per_graph:
                assert torch.count_nonzero(stress[1]) == 0
    if not training:
        return

    def loss(outputs):
        return 0.1 * outputs[0].square().sum() + outputs[1].square().sum()

    gradients = [
        torch.autograd.grad(loss(out), var, create_graph=True)
        for out, var in zip(results, variables)
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        _compare(
            a,
            b,
            "GGNN physical joint gradient",
            second=True,
            representation_axes=(-1,) if index < 2 else (0,),
        )
    for _ in range(3):
        directions = tuple(torch.randn_like(value) for value in variables[0])
        hvps = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(grad, directions)),
                var,
                retain_graph=True,
            )
            for grad, var in zip(gradients, variables)
        ]
        for index, (a, b) in enumerate(zip(*hvps)):
            _compare(
                a,
                b,
                "GGNN physical joint HVP",
                second=True,
                representation_axes=(-1,) if index < 2 else (0,),
            )

    # The native and actual readout must obey the same tensor law, including
    # the source's signed-volume reflection behavior without basis relabeling.
    for improper in (False, True):
        rotation = symmetry.rotation_matrix(dtype, device)
        if improper:
            rotation = -rotation
        moved = dict(
            data,
            edge_vec=variables[1][0] @ rotation.T,
            cell=variables[1][1] @ rotation.T,
        )
        moved["total_energy"] = _energy(
            moved, variables[1][2], rotation @ matrix @ rotation.T
        )
        actual = native(moved)
        _compare(
            results[1][0] @ rotation.T,
            actual[0],
            "GGNN physical rotated force",
            representation_axes=(-1,),
        )
        expected = rotation @ results[1][1].reshape(3, 3, 3) @ rotation.T
        if improper:
            expected = -expected
        _compare(
            expected,
            actual[1].reshape(3, 3, 3),
            "GGNN signed stress transformation",
            representation_axes=(-2, -1),
        )


def _models(version, dtype, device):
    if version == 2:
        source, native = build(configuration(), dtype, device)
    else:
        cfg = _cfg(lmax=1, channel=3)
        cfg["weight_nn_hidden_neurons"] = [4]
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            source = build_reference_equflash(copy.deepcopy(cfg)).to(device)
            native = EquFlash(copy.deepcopy(cfg)).to(device)
        finally:
            torch.set_default_dtype(previous)
    return source, native, convert_weights(source, native)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("version", [1, 2])
def test_actual_ggnn_periodic_physical_loss_source_parameter_coordinates(
    version, dtype, device
):
    torch.manual_seed(947)
    source, native, report = _models(version, dtype, device)
    configure_execution(native, policy="autograd")
    data = _geometry(dtype, device)
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    data = convert_atomic_data(dict(data, edge_vec=_vectors(data)), species=native.node_embedding.species)

    def call(model, vector):
        # Keep source helper allocations in the declared execution precision.
        with default_dtype(dtype):
            return model(dict(data, edge_vec=vector))

    if version == 1 and dtype == torch.float64:
        with pytest.raises(RuntimeError, match="same dtype"):
            call(source, data["edge_vec"])
        pytest.xfail(
            "Original GGNN V1 hard-casts one_hot to float32 before float64 Linear"
        )
    a, b = call(source, data["edge_vec"]), call(native, data["edge_vec"])
    for name in ("energy", "atomic_energy", "forces", "stress"):
        _compare(
            a[name],
            b[name],
            "actual GGNN " + name,
            representation_axes=(-1,) if name in ("forces", "stress") else (),
        )
    assert torch.count_nonzero(b["stress"][1]) == 0
    direct_force = -torch.autograd.grad(
        a["energy"].sum(), data["pos"], retain_graph=True
    )[0]
    _compare(
        direct_force,
        a["forces"],
        "actual GGNN physical force sign",
        representation_axes=(-1,),
    )

    def loss(out):
        return out["forces"].square().sum() + 0.2 * out["stress"].square().sum()

    joint = (data["pos"], data["cell"])
    gradients = [
        torch.autograd.grad(loss(out), joint, create_graph=True) for out in (a, b)
    ]
    for pa, pb in zip(*gradients):
        _compare(
            pa,
            pb,
            "actual GGNN geometry gradient",
            second=True,
            representation_axes=(-1,),
        )
    for _ in range(3):
        directions = tuple(torch.randn_like(value) for value in joint)
        hvps = [
            torch.autograd.grad(
                sum((g * v).sum() for g, v in zip(grad, directions)),
                joint,
                retain_graph=True,
            )
            for grad in gradients
        ]
        for pa, pb in zip(*hvps):
            _compare(
                pa,
                pb,
                "actual GGNN geometry HVP",
                second=True,
                representation_axes=(-1,),
            )
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["edge_vec"],
        parameter_hvp_projections=3,
        reference_objective=lambda model, x: loss(call(model, x)),
        target_objective=lambda model, x: loss(call(model, x)),
    )()
    assert any(
        value.reference_norm > 1e-10
        for name, value in metrics.items()
        if name.startswith("parameter_gradient/")
    )
    _METRICS.extend(
        dict(
            name="GGNN physical " + name,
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
            pa, pb = call(source, data["edge_vec"]), call(native, data["edge_vec"])
            assert not torch.is_grad_enabled()
        for name in ("energy", "forces", "stress"):
            _compare(
                pa[name],
                pb[name],
                "GGNN outer no_grad " + name,
                representation_axes=(-1,) if name != "energy" else (),
            )
            assert pa[name].requires_grad == pb[name].requires_grad
        assert pb["forces"].requires_grad == training


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("policy", ["symmetry", "reduction"])
def test_ggnn_readout_policy_mismatch_rejects_without_writes(version, policy):
    source, native, _ = _models(version, torch.float64, "cpu")
    if policy == "symmetry":
        native.force_output.symmetrize = not native.force_output.symmetrize
    else:
        native.force_output.per_graph = False
    before = {name: value.clone() for name, value in native.state_dict().items()}
    with pytest.raises(ConversionError, match="symmetry/reduction policy") as caught:
        convert_weights(source, native)
    assert not caught.value.report.complete and caught.value.report.unsupported
    assert all(
        torch.equal(value, native.state_dict()[name]) for name, value in before.items()
    )
    if policy == "reduction":
        source.force_output._is_batch_data = False
        assert convert_weights(source, native).complete


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("version", [1, 2])
def test_actual_ggnn_unused_edge_source_failure_and_canonical_zero(
    version, dtype, device
):
    data = _geometry(dtype, device)
    data["edge_vec"] = _vectors(data).detach().requires_grad_(True)
    data["cell"].requires_grad_(True)
    baseline = data["pos"].new_tensor(0.7).requires_grad_(True)
    data["total_energy"] = baseline.square().expand(3)
    with pytest.raises(UnboundLocalError):
        _original(version)()(data)
    output = ForceStressOutputFromEdge(symmetrize=version == 2)(data)
    for value, shape in zip(output, [(6, 3), (3, 9)]):
        assert (
            value.shape == shape
            and value.dtype == dtype
            and value.device == data["pos"].device
        )
        assert torch.count_nonzero(value) == 0 and not value.requires_grad


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("version", [1, 2])
def test_ggnn_cuda_fullgraph_stress_loss_and_state(version, dtype):
    source, native, _ = _models(version, dtype, "cuda")
    configure_execution(native, policy="autograd")
    restored = copy.deepcopy(native)
    restored.load_state_dict(native.state_dict(), strict=True)
    assert restored.force_output.symmetrize == (version == 2)
    assert restored.force_output.per_graph is True
    data = _geometry(dtype, "cuda")
    data["edge_vec"] = _vectors(data).detach().requires_grad_(True)
    data["cell"].requires_grad_(True)
    data = convert_atomic_data(data, species=native.node_embedding.species)
    a, b = restored(dict(data)), torch.compile(restored, fullgraph=True)(dict(data))
    for name in ("energy", "atomic_energy", "forces", "stress"):
        _compare(
            a[name],
            b[name],
            "compiled GGNN " + name,
            representation_axes=(-1,) if name in ("forces", "stress") else (),
        )
    parameters = [value for value in restored.parameters() if value.requires_grad]
    variables = [data["edge_vec"], data["cell"], *parameters]
    gradients = [
        torch.autograd.grad(
            out["forces"].square().sum() + out["stress"].square().sum(),
            variables,
            allow_unused=True,
        )
        for out in (a, b)
    ]
    for index, (pa, pb) in enumerate(zip(*gradients)):
        if pa is None or pb is None:
            assert pa is None and pb is None
        else:
            _compare(
                pa,
                pb,
                "compiled GGNN physical gradient",
                second=True,
                representation_axes=(-1,) if index < 2 else tuple(range(pa.ndim)),
            )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("version", [1, 2])
def test_ggnn_anisotropic_cuda_fullgraph_source_readout(version, dtype):
    source = _original(version)()
    native = ForceStressOutputFromEdge(symmetrize=version == 2)
    data = _geometry(dtype, "cuda")
    vector = _vectors(data).detach().requires_grad_(True)
    cell = data["cell"].detach().requires_grad_(True)
    weights = vector.new_tensor([0.7, -0.2]).requires_grad_(True)
    matrix = torch.diag(vector.new_tensor([0.8, 1.3, 0.4]))

    def call(readout, v, c, w):
        sample = dict(data, edge_vec=v, cell=c)
        return readout(dict(sample, total_energy=_energy(sample, w, matrix)))

    expected = call(source, vector, cell, weights)
    actual = torch.compile(lambda v, c, w: call(native, v, c, w), fullgraph=True)(
        vector, cell, weights
    )
    for a, b in zip(expected, actual):
        _compare(a, b, "compiled anisotropic GGNN output", representation_axes=(-1,))
    gradients = [
        torch.autograd.grad(
            out[0].square().sum() + out[1].square().sum(), (vector, cell, weights)
        )
        for out in (expected, actual)
    ]
    for index, (a, b) in enumerate(zip(*gradients)):
        _compare(
            a,
            b,
            "compiled anisotropic GGNN gradient",
            second=True,
            representation_axes=(-1,) if index < 2 else (0,),
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "field",
    ["atomic_numbers", "pos", "edge_vec", "edge_index", "batch", "natoms", "cell"],
)
def test_ggnn_prepared_input_requires_declared_geometry_and_counts(field):
    data = _geometry(torch.float64, "cpu")
    data["edge_vec"] = _vectors(data)
    del data[field]
    with pytest.raises(ValueError, match="requires fields: " + field):
        convert_atomic_data(data, species=SpeciesTable.from_type_map(_cfg()["type_map"]))


@pytest.mark.model
@pytest.mark.parity
def test_ggnn_prepared_periodic_input_preserves_counts_and_live_vectors():
    data = _geometry(torch.float64, "cpu")
    data["pos"].requires_grad_(True)
    data["cell"].requires_grad_(True)
    data["edge_vec"] = _vectors(data)
    # Source graph backends have different offset sign conventions; the actual
    # prepared vector is authoritative, even when another offset field is present.
    data["cell_offsets"] = -data["unit_shifts"]
    converted = convert_atomic_data(data, species=SpeciesTable.from_type_map(_cfg()["type_map"]))
    assert converted is not data and all(
        converted[key] is value for key, value in data.items()
    )
    assert torch.equal(converted["natoms"], torch.tensor([3, 0, 3]))
    vector = converted["edge_vec"]
    expected = data["pos"][data["edge_index"][1]] - data["pos"][data["edge_index"][0]]
    assert torch.linalg.vector_norm(vector - expected) > 1
    gradients = torch.autograd.grad(vector.square().sum(), (data["pos"], data["cell"]))
    assert all(torch.linalg.vector_norm(value) > 0 for value in gradients)
