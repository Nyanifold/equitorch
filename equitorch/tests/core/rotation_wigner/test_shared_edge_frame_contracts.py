"""共享坐标架的表示、精度与 roll 契约。

输入为欧氏向量，旋转矩阵作用于对应全局系数基。几何架允许局部 Z 轴
规范自由度，逆向恢复按声明的投影及缩放执行。输入梯度在正常图册内比较。
"""

import pytest
import torch

from equitorch.core import FromEuc, RepresentationMatrix, RotationBlockPlan
from equitorch.core.wigner_d import WignerD
from equitorch.irreps import Irreps
from equitorch.nn import EdgeFrame
from equitorch.nn.models.esen import ESENBackbone, ESENDeNSBackbone, ESENModel, ESENDeNSModel
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils import symmetry


dtype, device = symmetry.dtype, symmetry.device


def check(a, b):
    double = a.dtype == torch.float64
    return compare_tensor(
        a,
        b,
        representation_axes=tuple(range(a.ndim)),
        atol=2e-11 if double else 3e-6,
        rtol=2e-10 if double else 2e-5,
    )


@pytest.mark.equivariance
@pytest.mark.parametrize("reference", ["least_aligned", "euler", "smooth"])
def test_formats_explicit_roll_and_batch_prefix(reference, dtype, device):
    irreps = Irreps("2x0+3x1+1x2")
    calculator = WignerD(2, irreps=irreps).to(device=device, dtype=dtype)
    options = dict(
        reference=reference, compute_dtype=torch.float64, inverse_rescale=False
    )
    dense = EdgeFrame(irreps, 2, **options).to(device=device, dtype=dtype)
    packed = EdgeFrame(irreps, 2, matrix_format="packed", **options).to(
        device=device, dtype=dtype
    )
    vectors = torch.tensor(
        [[[0.3, 0.4, 0.8], [-0.4, 0.6, 0.2]], [[0.5, -0.2, 0.7], [0.6, 0.4, -0.3]]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    roll = torch.tensor(
        [[0.3, -0.5], [0.1, 0.8]], dtype=dtype, device=device, requires_grad=True
    )
    a, ai = dense(vectors, calculator, roll)
    b, bi = packed(vectors, calculator, roll)
    assert a.shape == (2, 2, 9, 9) and b.shape == (2, 2, 35)
    plan = RotationBlockPlan(irreps, 2, inverse_rescale=False).to(device)
    check(a, plan.matrix(b))
    check(ai, plan.matrix(bi))
    check(ai @ a, torch.eye(9, device=device, dtype=dtype).expand_as(a))
    probe = torch.sin(torch.arange(a.numel(), device=device, dtype=dtype)).reshape_as(a)
    g = torch.autograd.grad((a * probe).sum(), (vectors, roll), create_graph=True)
    assert all(torch.isfinite(value).all() for value in g)
    h = torch.autograd.grad(sum(value.square().sum() for value in g), (vectors, roll))
    assert all(torch.isfinite(value).all() for value in h)


@pytest.mark.equivariance
@pytest.mark.parametrize("gradient_mode", ["detached", "masked"])
def test_canonical_random_basis_and_gradient_contract(gradient_mode, dtype, device):
    irreps = Irreps("1x1")
    calc = WignerD(1, irreps=irreps).to(device=device, dtype=dtype)
    frame = EdgeFrame(
        irreps,
        1,
        reference="sampled_cartesian",
        gradient_mode=gradient_mode,
        inverse_rescale=False,
    ).to(device)
    vectors = torch.tensor(
        [[0.4, 0.7, -0.2], [-0.5, 0.3, 0.8]],
        dtype=dtype,
        device=device,
        requires_grad=True,
    )
    matrix, inverse = frame(vectors, calc)
    direction = FromEuc(irreps).to(device)(vectors / vectors.norm(dim=-1, keepdim=True))
    expected = direction.new_tensor([0.0, 1.0, 0.0]).expand_as(direction)
    check((matrix @ direction[..., None]).squeeze(-1), expected)
    check(inverse, matrix.transpose(-1, -2))
    assert matrix.requires_grad == (gradient_mode == "masked")


@pytest.mark.equivariance
def test_euler_explicit_roll_matches_shared_rotation(dtype, device):
    ir = Irreps("1x0+1x1+1x2")
    calc = WignerD(2, irreps=ir).to(device=device, dtype=dtype)
    frame = EdgeFrame(ir, 2, roll_mode="explicit", inverse_rescale=False).to(device)
    assert frame.reference == "euler" and frame.global_basis == "canonical"
    vectors = torch.tensor([[0.4, 0.7, 0.9]], dtype=dtype, device=device)
    unit = vectors / vectors.norm(dim=-1, keepdim=True)
    roll = vectors.new_tensor([0.31])
    reference = RepresentationMatrix(ir, mmax=2).to(device=device, dtype=dtype)
    expected = reference.from_eulers(
        roll, -torch.acos(unit[:, 2]), -torch.atan2(unit[:, 1], unit[:, 0])
    )
    with pytest.raises(ValueError, match="requires a roll tensor"):
        frame(vectors, calc)
    check(frame(vectors, calc, roll)[0], expected)


@pytest.mark.equivariance
@pytest.mark.parametrize("denoising", [False, True])
def test_gradient_model_selects_differentiable_frame(denoising, dtype, device):
    """正常模型入口选定几何导数策略，欧氏向量及其梯度携带向量作用。"""
    backbone_type = ESENDeNSBackbone if denoising else ESENBackbone
    model_type = ESENDeNSModel if denoising else ESENModel
    backbone = backbone_type(
        sphere_channels=2,
        hidden_channels=2,
        lmax=1,
        mmax=1,
        edge_channels=2,
        num_distance_basis=3,
        num_layers=1,
        act_type="gate",
        mlp_type="spectral",
    )
    assert backbone.edge_frame.gradient_mode == "detached"
    model_type(backbone, mode="gradient").to(device=device, dtype=dtype)
    assert not backbone.direct_forces
    assert backbone.edge_frame.gradient_mode == "masked"
    assert backbone.edge_frame.reference == "sampled_cartesian"
    vectors = torch.tensor(
        [[0.4, 0.7, -0.2], [-0.5, 0.3, 0.8]],
        device=device,
        dtype=dtype,
        requires_grad=True,
    )
    matrix, _ = backbone.edge_frame(vectors, backbone.rotation.calculator)
    assert matrix.requires_grad


@pytest.mark.equivariance
def test_default_roll_zero_and_independent_uniform_sampling():
    """极向量对齐局部 +Z。随机 roll 的标量只改变横向坐标。"""
    ir = Irreps("1x1")
    vectors = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    calc = WignerD(1, irreps=ir).double()
    fixed = EdgeFrame(ir, 1).double()
    theta = vectors.new_full((2,), torch.pi / 2)
    phi = vectors.new_tensor([0.0, torch.pi / 2])
    matrix = RepresentationMatrix(ir, mmax=1).double()
    expected = matrix.from_eulers(torch.zeros_like(theta), -theta, -phi)
    check(fixed(vectors, calc)[0], expected)

    sampled = EdgeFrame(
        ir, 1, roll_mode="uniform", roll_interval=(0.0, -2 * torch.pi)
    ).double()
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        roll = -2 * torch.pi * torch.rand(2, dtype=vectors.dtype)
        torch.manual_seed(42)
        random_output, _ = sampled(vectors, calc)
        state = torch.random.get_rng_state()
        explicit_output, _ = sampled(vectors, calc, roll)
        assert torch.equal(state, torch.random.get_rng_state())
    check(random_output, explicit_output)
    check(random_output, matrix.from_eulers(roll, -theta, -phi))
