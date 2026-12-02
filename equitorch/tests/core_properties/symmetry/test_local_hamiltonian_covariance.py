"""轨道矩阵 H_dst,src 按 D_dst H D_src^T 变换。

位置及其不变损失梯度为向量，轨道掩码和权重为标量。置换重排节点与 pair。
"""

import json
import pytest
import torch
from equitorch.nn.models.qhnet_v2 import QHNetV2
from equitorch.nn.models.deeph2 import DeepH2
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.symmetry import dtype, device, rotation_matrix


from equitorch.tests.utils.local_hamiltonian_models_helpers import (
    orbital_matrix as orbital_matrix,
)

_METRICS = []


@pytest.fixture(autouse=True)
def record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("local_hamiltonian_metrics", json.dumps(_METRICS))


def check(first, second, axes, name):
    double = first.dtype == torch.float64
    metric = compare_tensor(
        first,
        second,
        representation_axes=axes,
        name=name,
        atol=1e-10 if double else 1e-5,
        rtol=1e-8 if double else 1e-4,
    )
    _METRICS.append(dict(name=name, dtype=str(first.dtype), worst_l2=metric.worst_l2))
    return metric


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["qhnetv2", "deeph2"])
def test_matrix_equivariance_gauge_and_derivatives(kind, dtype, device):
    torch.manual_seed(519)
    constructor = QHNetV2 if kind == "qhnetv2" else DeepH2
    model = constructor(layers=2, radial_width=4).to(device=device, dtype=dtype)
    position = torch.tensor(
        [[0.0, 0.1, 0.2], [1.1, -0.2, 0.3], [-0.3, 0.9, -0.4]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    data = model.prepare(
        dict(pos=position, atomic_numbers=torch.tensor([8, 8, 1], device=device))
    )
    coefficients = []
    hooks = [
        module.register_forward_hook(
            lambda module, arguments, value: coefficients.append(value)
        )
        for module in (model.readout.onsite.linear, model.readout.offsite.linear)
    ]
    first = model(data)
    r = rotation_matrix(dtype, device)
    second = model(
        {**data, "pos": position @ r.T + position.new_tensor([0.7, -0.4, 0.9])}
    )
    for hook in hooks:
        hook.remove()
    d = orbital_matrix(model.readout.orbital_irreps, r)
    raw = [model.readout.onsite.expand(value) for value in coefficients]
    check(d @ raw[0] @ d.T, raw[2], (-2, -1), "raw onsite")
    check(d @ raw[1] @ d.T, raw[3], (-2, -1), "raw offsite")
    for key in ("onsite_blocks", "offsite_blocks"):
        check(d @ first[key] @ d.T, second[key], (-2, -1), key)
        assert first[key][..., 2:, 2:].square().sum() > 1e-12
    roll1 = torch.linspace(
        0.2, 1.3, data["edge_index"].shape[1], device=device, dtype=dtype
    )
    roll2 = torch.linspace(
        -0.7, 0.5, data["pair_index"].shape[1], device=device, dtype=dtype
    )
    gauge = model(
        data, edge_roll=roll1, **({"pair_roll": roll2} if kind == "qhnetv2" else {})
    )
    for key in ("onsite_blocks", "offsite_blocks"):
        check(first[key], gauge[key], (-2, -1), "gauge " + key)
    pair = data["pair_index"]
    check(
        first["offsite_blocks"],
        first["offsite_blocks"][data["pair_reverse"]].transpose(-1, -2),
        (-2, -1),
        "transpose",
    )
    gradients = []
    for output in (first, second):
        loss = sum(
            output[key].square().sum() for key in ("onsite_blocks", "offsite_blocks")
        )
        gradients.append(torch.autograd.grad(loss, position, retain_graph=True)[0])
    check(*gradients, (-1,), "position gradient")


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["qhnetv2", "deeph2"])
def test_isolated_nodes_and_atomic_permutations(kind, dtype, device):
    torch.manual_seed(809)
    constructor = QHNetV2 if kind == "qhnetv2" else DeepH2
    model = constructor(layers=1, radial_width=3).to(device=device, dtype=dtype)
    positions = torch.tensor(
        [[0.0, 0.0, 0.0], [0.9, 0.2, 0.3], [-0.2, 1.0, 0.4], [40.0, 0.0, 0.0]],
        device=device,
        dtype=dtype,
    )
    numbers = torch.tensor([8, 1, 8, 1], device=device)
    data = model.prepare(dict(pos=positions, atomic_numbers=numbers))
    first = model(data)
    permutation = torch.tensor([2, 0, 3, 1], device=device)
    permuted = model.prepare(
        dict(pos=positions[permutation], atomic_numbers=numbers[permutation])
    )
    second = model(permuted)
    check(
        first["onsite_blocks"][permutation],
        second["onsite_blocks"],
        (-2, -1),
        "permuted onsite",
    )
    keys = {
        (int(permutation[a]), int(permutation[b])): i
        for i, (a, b) in enumerate(permuted["pair_index"].T.cpu().tolist())
    }
    order = torch.tensor(
        [keys[tuple(pair)] for pair in data["pair_index"].T.cpu().tolist()],
        device=device,
    )
    check(
        first["offsite_blocks"],
        second["offsite_blocks"][order],
        (-2, -1),
        "permuted offsite",
    )
    isolated = model(dict(pos=positions[:1], atomic_numbers=numbers[:1]))
    assert isolated["offsite_blocks"].shape == (0, 5, 5)
    assert torch.isfinite(isolated["onsite_blocks"]).all()


@pytest.mark.equivariance
def test_deeph2_periodic_matrices_and_nonzero_d_orbitals(dtype, device):
    torch.manual_seed(171)
    model = DeepH2(
        hidden_irreps="3x0+1x1+1x2+1x3+1x4",
        layers=1,
        heads=2,
        radial_width=3,
        orbitals={8: "1x0+1x1+1x2"},
    ).to(device=device, dtype=dtype)
    pos = torch.tensor([[0.0, 0.1, 0.2], [0.8, -0.2, 0.3]], device=device, dtype=dtype)
    cell = torch.tensor(
        [[2.7, 0.1, 0.2], [0.0, 3.1, 0.3], [0.2, 0.1, 3.3]], device=device, dtype=dtype
    )
    index = torch.tensor([[0, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0]], device=device)
    shifts = torch.tensor(
        [[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
        device=device,
        dtype=dtype,
    )
    data = model.prepare(
        dict(
            pos=pos,
            cell=cell,
            atomic_numbers=torch.tensor([8, 8], device=device),
            edge_index=index,
            unit_shifts=shifts,
        )
    )
    first = model(data)
    rotation = rotation_matrix(dtype, device)
    second = model({**data, "pos": pos @ rotation.T, "cell": cell @ rotation.T})
    orbital = orbital_matrix(model.readout.orbital_irreps, rotation)
    for key in ("onsite_blocks", "offsite_blocks"):
        check(
            orbital @ first[key] @ orbital.T, second[key], (-2, -1), "periodic " + key
        )
        assert first[key][..., 4:, 4:].square().sum() > 1e-10
    assert torch.equal(
        data["pair_reverse"][data["pair_reverse"]], torch.arange(6, device=device)
    )


@pytest.mark.equivariance
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["qhnetv2", "deeph2"])
def test_prepared_hamiltonian_models_cuda_fullgraph(kind):
    from equitorch.core import configure_execution

    torch.manual_seed(1107)
    constructor = QHNetV2 if kind == "qhnetv2" else DeepH2
    options = dict(hidden_irreps="2x0+1x1+1x2", layers=1, radial_width=3)
    if kind == "qhnetv2":
        options["pair_irreps"] = "4x0+2x1+1x2"
    model = constructor(**options).cuda()
    configure_execution(model, policy="autograd")
    data = model.prepare(
        dict(
            pos=torch.tensor(
                [[0.0, 0.1, 0.2], [0.9, -0.2, 0.3], [-0.3, 0.8, 0.1]], device="cuda"
            ),
            atomic_numbers=torch.tensor([8, 8, 1], device="cuda"),
        )
    )
    position = data["pos"].detach().requires_grad_()

    def call(pos):
        output = model({**data, "pos": pos})
        return torch.cat((output["onsite_blocks"], output["offsite_blocks"]))

    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    expected = call(position)
    output = compiled({**data, "pos": position})
    actual = torch.cat((output["onsite_blocks"], output["offsite_blocks"]))
    check(expected, actual, (-2, -1), "compiled matrix")
    variables = (position, *model.parameters())
    gradients = [
        torch.autograd.grad(value.square().mean(), variables, allow_unused=True)
        for value in (expected, actual)
    ]
    for i, (first, second) in enumerate(zip(*gradients)):
        if first is None or second is None:
            assert first is None and second is None
        else:
            check(first, second, (-1,) if i == 0 else (), "compiled gradient")


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["qhnetv2", "deeph2"])
@pytest.mark.parametrize("angle", [1.213, 3.141592653589793])
def test_batched_tied_neighbors_and_checkpoint(kind, angle, dtype, device):
    torch.manual_seed(527)
    constructor = QHNetV2 if kind == "qhnetv2" else DeepH2
    model = constructor(layers=1, radial_width=3).to(device=device, dtype=dtype)
    position = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [0.2, 0.4, 0.8]],
        device=device,
        dtype=dtype,
    )
    numbers = torch.tensor([1, 8, 8, 1], device=device)
    batch = torch.tensor([0, 0, 0, 1], device=device)
    data = model.prepare(dict(pos=position, atomic_numbers=numbers, batch=batch))
    first = model(data)
    rotation = rotation_matrix(dtype, device, angle=angle, axis=(-4.0, 1.0, 2.0))
    transformed = model({**data, "pos": position @ rotation.T})
    orbital = orbital_matrix(model.readout.orbital_irreps, rotation)
    for key in ("onsite_blocks", "offsite_blocks"):
        check(
            orbital @ first[key] @ orbital.T, transformed[key], (-2, -1), "tied " + key
        )
    standalone = model(dict(pos=position[:3], atomic_numbers=numbers[:3]))
    check(
        first["onsite_blocks"][:3],
        standalone["onsite_blocks"],
        (-2, -1),
        "batch independence",
    )
    clone = constructor(**model.config).to(device=device, dtype=dtype)
    clone.load_state_dict(model.state_dict())
    recovered = clone(data)
    for key in ("onsite_blocks", "offsite_blocks"):
        check(first[key], recovered[key], (-2, -1), "checkpoint " + key)


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["qhnetv2", "deeph2"])
def test_molecular_d_shell_blocks(kind, dtype, device):
    torch.manual_seed(205)
    constructor = QHNetV2 if kind == "qhnetv2" else DeepH2
    options = dict(
        hidden_irreps="3x0+1x1+1x2+1x3+1x4",
        layers=1,
        radial_width=3,
        orbitals={8: "1x0+1x1+1x2"},
    )
    if kind == "qhnetv2":
        options["pair_irreps"] = "5x0+4x1+3x2+2x3+1x4"
    model = constructor(**options).to(device=device, dtype=dtype)
    data = model.prepare(
        dict(
            pos=torch.tensor(
                [[0.0, 0.2, 0.1], [1.0, -0.3, 0.4], [-0.2, 0.8, 0.7]],
                device=device,
                dtype=dtype,
            ),
            atomic_numbers=torch.tensor([8, 8, 8], device=device),
        )
    )
    first = model(data)
    rotation = rotation_matrix(dtype, device, angle=0.913, axis=(1.0, 2.0, -4.0))
    second = model({**data, "pos": data["pos"] @ rotation.T})
    orbital = orbital_matrix(model.readout.orbital_irreps, rotation)
    for key in ("onsite_blocks", "offsite_blocks"):
        check(
            orbital @ first[key] @ orbital.T,
            second[key],
            (-2, -1),
            "molecular d " + key,
        )
        assert first[key][..., 4:, 4:].square().sum() > 1e-10
