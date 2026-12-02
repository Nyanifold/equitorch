"""全局输入/输出及其梯度按 SO(3) 表示作用，几何梯度为向量。

局部系数按 SO(2) gauge 作用，路径与网络参数为旋转不变量。
"""

import json
import pytest
import torch
from torch import nn

from equitorch import Irreps, RepresentationAction, RepresentationMatrix
from equitorch.nn.local_frames import LocalFrameMap
from equitorch.nn.gating import SO2GatedMLP
from equitorch.nn.polynomial import SO2Polynomial
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.symmetry import dtype, device, rotation_matrix


_METRICS = []


@pytest.fixture(autouse=True)
def record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("local_hamiltonian_metrics", json.dumps(_METRICS))


def check(reference, target, axes, name):
    double = reference.dtype == torch.float64
    metric = compare_tensor(
        reference,
        target,
        representation_axes=axes,
        name=name,
        atol=1e-9 if double else 2e-5,
        rtol=1e-8 if double else 2e-4,
    )
    _METRICS.append(
        dict(name=name, dtype=str(reference.dtype), worst_l2=metric.worst_l2)
    )
    return metric


@pytest.mark.equivariance
@pytest.mark.parametrize("correlation", [1, 2, 3])
def test_local_operations_global_equivariance_and_gauge(correlation, dtype, device):
    torch.manual_seed(407)
    irreps = Irreps("2x0+1x1+1x2")
    frame = LocalFrameMap(irreps).to(device=device, dtype=dtype)
    local = frame.local_irreps
    network = nn.Sequential(
        SO2Polynomial(local, local, correlation), SO2GatedMLP(local)
    )
    network.to(device=device, dtype=dtype)
    features = (
        torch.randn(4, irreps.dim, device=device, dtype=dtype) * 0.2
    ).requires_grad_()
    vectors = torch.tensor(
        [[1.0, 0.3, -0.2], [-0.4, 1.0, 0.7], [0.0, 0.0, 1.0], [0.0, 0.0, -1.0]],
        device=device,
        dtype=dtype,
    ).requires_grad_()
    forward, inverse = frame.matrices(vectors)
    encoded = frame.to_local(features, forward)
    check(features, frame.to_global(encoded, inverse), (-1,), "frame round trip")
    result = frame.to_global(network(encoded), inverse)
    roll = torch.tensor([0.23, -0.79, 1.17, 2.09], device=device, dtype=dtype)
    a, b = frame.matrices(vectors, roll)
    rolled = frame.to_global(network(frame.to_local(features, a)), b)
    check(result, rolled, (-1,), "gauge")
    rotation = rotation_matrix(dtype, device)
    action = RepresentationAction(irreps).to(device=device, dtype=dtype)
    rep = RepresentationMatrix(irreps).to(device=device, dtype=dtype)(rotation)
    rotated = action(features, rep)
    a, b = frame.matrices(vectors @ rotation.T)
    transformed = frame.to_global(network(frame.to_local(rotated, a)), b)
    check(action(result, rep), transformed, (-1,), "global equivariance")
    # 两个损失都不变，比较反传到同一原始变量的导数。
    gradients = [
        torch.autograd.grad(
            value.square().sum(), (features, vectors), retain_graph=True
        )
        for value in (result, transformed)
    ]
    check(*[pair[0] for pair in gradients], (-1,), "feature gradients")
    check(*[pair[1] for pair in gradients], (-1,), "vector gradients")


@pytest.mark.equivariance
@pytest.mark.parametrize("correlation", [1, 2])
def test_explicit_channels_and_zero_magnitude_norm(correlation, dtype, device):
    from equitorch import ChanneledIrreps
    from equitorch.nn.models.qhnet_v2 import SO2MagnitudeNorm

    spec = ChanneledIrreps(Irreps("2x0+1x1+1x2"), 3)
    frame = LocalFrameMap(spec).to(device=device, dtype=dtype)
    network = nn.Sequential(
        SO2Polynomial(frame.local_irreps, frame.local_irreps, correlation),
        SO2GatedMLP(frame.local_irreps),
    ).to(device=device, dtype=dtype)
    x = torch.randn(2, spec.irreps.dim, 3, device=device, dtype=dtype) * 0.1
    v = torch.randn(2, 3, device=device, dtype=dtype)
    a, b = frame.matrices(v)
    first = frame.to_global(network(frame.to_local(x, a)), b)
    a, b = frame.matrices(v, v.new_tensor([0.5, -0.7]))
    second = frame.to_global(network(frame.to_local(x, a)), b)
    check(first, second, (-2,), "channeled gauge")
    plain = LocalFrameMap(spec.irreps).local_irreps
    norm = SO2MagnitudeNorm(plain).to(device=device, dtype=dtype)
    zero = torch.zeros(3, plain.dim, device=device, dtype=dtype, requires_grad=True)
    output = norm(zero)
    gradient = torch.autograd.grad(output.square().sum(), zero, create_graph=True)[0]
    hessian = torch.autograd.grad(gradient.sum(), zero)[0]
    assert (
        torch.isfinite(output).all()
        and torch.isfinite(gradient).all()
        and torch.isfinite(hessian).all()
    )
