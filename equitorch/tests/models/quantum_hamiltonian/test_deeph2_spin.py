"""轨道—自旋矩阵按 (D_orb⊗U) H (D_orb⊗U)† 变换。

输入系数及其梯度按整数阶 SO(3) 作用，位置梯度为笛卡尔向量。
Pauli 算子基承载 0⊕1，参数为不变量。Hermitian 共轭同时交换轨道和自旋。
"""

import json
import math
import pytest
import torch

from equitorch import Irreps, RepresentationAction, RepresentationMatrix
from equitorch.nn import DeepH2
from equitorch.nn.readouts.operator_readout import OperatorBlockReadout
from equitorch.tests.utils.local_hamiltonian_models_helpers import orbital_matrix
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.symmetry import dtype, device, rotation_matrix

_METRICS = []


@pytest.fixture(autouse=True)
def record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("spin_metrics", json.dumps(_METRICS))


def check(first, second, axes, name):
    double = first.dtype in (torch.float64, torch.complex128)
    result = compare_tensor(
        first,
        second,
        representation_axes=axes,
        name=name,
        atol=1e-10 if double else 1e-5,
        rtol=1e-8 if double else 1e-4,
    )
    _METRICS.append(dict(name=name, dtype=str(first.dtype), worst_l2=result.worst_l2))


def spin_rotation(dtype, device, angle=0.731, axis=(2.0, -3.0, 5.0)):
    """用解析 SU(2) 指数构造独立自旋旋转，基序 ↑、↓。"""
    unit = torch.tensor(axis, dtype=dtype, device=device)
    unit = unit / unit.norm()
    real = torch.stack(
        (torch.stack((unit[2], unit[0])), torch.stack((unit[0], -unit[2])))
    )
    imaginary = torch.stack(
        (torch.stack((unit[0] * 0, -unit[1])), torch.stack((unit[1], unit[0] * 0)))
    )
    sigma = torch.complex(real, imaginary)
    return (
        math.cos(angle / 2) * torch.eye(2, device=device, dtype=sigma.dtype)
        - 1j * math.sin(angle / 2) * sigma
    )


@pytest.mark.model
@pytest.mark.parity
def test_spin_operator_irreps_and_raw_readout(dtype, device):
    torch.manual_seed(119)
    irreps = Irreps("3x0+2x1+2x2+1x3")
    head = OperatorBlockReadout(irreps, irreps, {8: "1x0+1x1"}, spinful=True).to(
        device=device, dtype=dtype
    )
    nodes = torch.randn(2, irreps.dim, device=device, dtype=dtype, requires_grad=True)
    pairs = torch.randn(2, irreps.dim, device=device, dtype=dtype, requires_grad=True)
    data = dict(
        atomic_numbers=torch.tensor([8, 8], device=device),
        pair_index=torch.tensor([[0, 1], [1, 0]], device=device),
        pair_reverse=torch.tensor([1, 0], device=device),
        pair_shifts=torch.zeros(2, 3, device=device, dtype=dtype),
    )
    rotation = rotation_matrix(dtype, device)
    action = RepresentationAction(irreps).to(device=device, dtype=dtype)
    rep = RepresentationMatrix(irreps).to(device=device, dtype=dtype)(rotation)
    transformed_nodes, transformed_pairs = action(nodes, rep), action(pairs, rep)
    orbital = orbital_matrix(head.orbital_irreps, rotation)
    spin = spin_rotation(dtype, device)
    joint = torch.kron(orbital.to(spin.dtype).contiguous(), spin.contiguous())
    raw1 = head.offsite(pairs)
    raw2 = head.offsite(transformed_pairs)
    check(joint @ raw1 @ joint.mH, raw2, (-2, -1), "raw orbital-spin readout")
    first, second = (
        head(nodes, pairs, data),
        head(transformed_nodes, transformed_pairs, data),
    )
    for key in ("onsite_blocks", "offsite_blocks"):
        check(joint @ first[key] @ joint.mH, second[key], (-2, -1), "spin " + key)
        check(
            (-joint) @ first[key] @ (-joint).mH,
            second[key],
            (-2, -1),
            "spinor sign " + key,
        )
    check(
        first["onsite_blocks"], first["onsite_blocks"].mH, (-2, -1), "onsite Hermitian"
    )
    check(
        first["offsite_blocks"],
        first["offsite_blocks"][data["pair_reverse"]].mH,
        (-2, -1),
        "pair Hermitian",
    )
    assert first["offsite_blocks"].imag.square().sum() > 1e-8
    assert first["offsite_blocks"][:, 0::2, 1::2].abs().square().sum() > 1e-8


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("angle", [0.731, math.pi])
def test_deeph2_spin_matrix_gauge_and_gradients(angle, dtype, device):
    torch.manual_seed(224)
    model = DeepH2(spinful=True, layers=2, radial_width=4).to(
        device=device, dtype=dtype
    )
    pos = torch.tensor(
        [[0.0, 0.1, 0.2], [1.0, -0.2, 0.3], [-0.3, 0.8, -0.4]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    data = model.prepare(
        dict(pos=pos, atomic_numbers=torch.tensor([8, 8, 1], device=device))
    )
    first = model(data)
    rotation = rotation_matrix(dtype, device, angle=angle)
    second = model({**data, "pos": pos @ rotation.T})
    spin = spin_rotation(dtype, device, angle=angle)
    orbital = orbital_matrix(model.readout.orbital_irreps, rotation)
    joint = torch.kron(orbital.to(spin.dtype).contiguous(), spin.contiguous())
    roll = torch.linspace(
        0.2, 1.4, data["edge_index"].shape[1], device=device, dtype=dtype
    )
    gauge = model(data, edge_roll=roll)
    for key in ("onsite_blocks", "offsite_blocks"):
        check(joint @ first[key] @ joint.mH, second[key], (-2, -1), "model spin " + key)
        check(first[key], gauge[key], (-2, -1), "model gauge " + key)
        assert torch.isfinite(first[key]).all()
    assert first["offsite_blocks"].imag.square().sum() > 1e-8
    assert first["offsite_blocks"][:, 0::2, 1::2].abs().square().sum() > 1e-8
    assert first["orbital_mask"].shape == (3, 10)
    losses = [
        sum(
            out[k].real.square().sum() + out[k].imag.square().sum()
            for k in ("onsite_blocks", "offsite_blocks")
        )
        for out in (first, second)
    ]
    gradients = [
        torch.autograd.grad(loss, pos, retain_graph=True)[0] for loss in losses
    ]
    check(*gradients, (-1,), "spin position gradients")
    clone = DeepH2(**model.config).to(device=device, dtype=dtype)
    clone.load_state_dict(model.state_dict())
    recovered = clone(data)
    check(
        first["offsite_blocks"],
        recovered["offsite_blocks"],
        (-2, -1),
        "spin checkpoint",
    )


@pytest.mark.model
@pytest.mark.parity
def test_periodic_spinful_d_shells(dtype, device):
    torch.manual_seed(707)
    model = DeepH2(
        spinful=True, orbitals={8: "1x0+1x1+1x2"}, layers=1, radial_width=3, heads=2
    ).to(device=device, dtype=dtype)
    pos = torch.tensor([[0.0, 0.1, 0.2], [0.8, -0.2, 0.3]], device=device, dtype=dtype)
    cell = torch.tensor(
        [[2.7, 0.1, 0.2], [0.0, 3.1, 0.3], [0.2, 0.1, 3.3]], device=device, dtype=dtype
    )
    index = torch.tensor([[0, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0]], device=device)
    shift = torch.tensor(
        [[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]],
        device=device,
        dtype=dtype,
    )
    data = model.prepare(
        dict(
            pos=pos,
            cell=cell,
            edge_index=index,
            unit_shifts=shift,
            atomic_numbers=torch.tensor([8, 8], device=device),
        )
    )
    first = model(data)
    rotation = rotation_matrix(dtype, device)
    second = model({**data, "pos": pos @ rotation.T, "cell": cell @ rotation.T})
    spin = spin_rotation(dtype, device)
    orbital = orbital_matrix(model.readout.orbital_irreps, rotation)
    joint = torch.kron(orbital.to(spin.dtype).contiguous(), spin.contiguous())
    assert model.hidden_irreps.lmax == 5
    for key in ("onsite_blocks", "offsite_blocks"):
        check(
            joint @ first[key] @ joint.mH, second[key], (-2, -1), "periodic spin " + key
        )
        assert first[key][..., 8:, 8:].abs().square().sum() > 1e-8
    check(
        first["offsite_blocks"],
        first["offsite_blocks"][data["pair_reverse"]].mH,
        (-2, -1),
        "periodic Hermitian",
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_spinful_fullgraph_and_all_parameter_gradients(dtype):
    torch.manual_seed(823)
    model = DeepH2(spinful=True, layers=1, heads=2, radial_width=3).to(
        device="cuda", dtype=dtype
    )
    data = model.prepare(
        dict(
            pos=torch.tensor(
                [[0.0, 0.1, 0.2], [1.0, -0.2, 0.3], [-0.3, 0.8, -0.4]],
                device="cuda",
                dtype=dtype,
            ),
            atomic_numbers=torch.tensor([8, 8, 1], device="cuda"),
        )
    )
    position = data["pos"].detach().requires_grad_()
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    expected = model({**data, "pos": position})
    actual = compiled({**data, "pos": position})
    for key in ("onsite_blocks", "offsite_blocks"):
        check(expected[key], actual[key], (-2, -1), "compiled spin " + key)
    losses = [
        sum(
            out[key].real.square().mean() + out[key].imag.square().mean()
            for key in ("onsite_blocks", "offsite_blocks")
        )
        for out in (expected, actual)
    ]
    variables = (position, *model.parameters())
    gradients = [
        torch.autograd.grad(loss, variables, allow_unused=True) for loss in losses
    ]
    for i, (first, second) in enumerate(zip(*gradients)):
        if first is None or second is None:
            assert first is None and second is None
        else:
            check(first, second, (-1,) if i == 0 else (), "compiled spin gradients")


@pytest.mark.model
@pytest.mark.parity
def test_pauli_map_and_spinful_isolated_atom():
    irreps = Irreps("1x0+1x1")
    head = OperatorBlockReadout(irreps, irreps, {1: "1x0"}, spinful=True).double()
    real = torch.tensor([[2.0, 3.0, 4.0, 5.0]], dtype=torch.float64)
    imaginary = torch.tensor([[0.2, 0.3, 0.4, 0.5]], dtype=torch.float64)
    block = head.onsite.expand(real, imaginary)
    coefficients = torch.complex(real, imaginary)[0]
    scalar, y, z, x = coefficients.unbind()
    expected = torch.stack(
        (torch.stack((scalar + z, x - 1j * y)), torch.stack((x + 1j * y, scalar - z)))
    ).unsqueeze(0)
    check(expected, block, (-2, -1), "explicit Pauli map")
    model = DeepH2(spinful=True, layers=1, orbitals={1: "1x0"})
    output = model(dict(pos=torch.zeros(1, 3), atomic_numbers=torch.tensor([1])))
    assert output["onsite_blocks"].shape == (1, 2, 2)
    assert output["offsite_blocks"].shape == (0, 2, 2)
    check(
        output["onsite_blocks"],
        output["onsite_blocks"].mH,
        (-2, -1),
        "isolated Hermitian",
    )
