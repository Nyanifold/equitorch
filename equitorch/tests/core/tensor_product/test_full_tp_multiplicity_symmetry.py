"""完整 TP 的表示分量及输入导数按 SO(3)/O(3)/SO(2) 变换。

通道与基础副本为独立不变标签。uuu 保留共同通道，u1u 广播第二输入，
uu1 缩并共同通道并按声明归一化。完整乘积保留每个输入副本对。
"""

import json
import math
import pytest
import torch
from e3nn import o3

from equitorch import (
    Irreps,
    ChanneledIrreps,
    FullTensorProduct,
    SO2RealIrreps,
    SO2FullTensorProduct,
)
from equitorch.core import configure_execution
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.symmetry import dtype, device

_METRICS = []


@pytest.fixture(autouse=True)
def record_metrics(record_property):
    _METRICS.clear()
    yield
    if _METRICS:
        record_property("full_tp_metrics", json.dumps(_METRICS))


def compare(a, b, axis, name):
    double = a.dtype == torch.float64
    result = compare_tensor(
        a,
        b,
        representation_axes=(axis,),
        name=name,
        atol=1e-10 if double else 1e-5,
        rtol=1e-8 if double else 1e-4,
    )
    _METRICS.append(dict(dtype=str(a.dtype), name=name, worst_l2=result.worst_l2))


def explicit_cg_product(module, x, y):
    first, second = module.input_layouts
    copies = {}
    for path in module.plan.copy_paths:
        blocks = [
            layout.blocks[i] for layout, i in zip((first, second), path.input_blocks)
        ]
        a = x[:, blocks[0].start : blocks[0].stop].unflatten(
            1, (blocks[0].irrep.dim, blocks[0].multiplicity)
        )
        a = a[:, :, path.input_copies[0]]
        b = y[:, blocks[1].start : blocks[1].stop].unflatten(
            1, (blocks[1].irrep.dim, blocks[1].multiplicity)
        )
        b = b[:, :, path.input_copies[1]]
        cg = (
            o3.wigner_3j(*(ir.l for ir in path.irreps), dtype=x.dtype, device=x.device)
            * path.wigner3j_scale
        )
        if module.mode == "u1u":
            value = torch.einsum("nac,nb,abk->nkc", a, b, cg)
        elif module.mode == "uuu":
            value = torch.einsum("nac,nbc,abk->nkc", a, b, cg)
        else:
            value = torch.einsum("nac,nbc,abk->nk", a, b, cg).unsqueeze(-1)
        copies[path.output] = value
    parts = []
    for block in module.plan.output_layout.blocks:
        parts.append(
            torch.stack(
                [copies[k] for k in range(block.copy_start, block.copy_stop)], 2
            ).flatten(1, 2)
        )
    result = torch.cat(parts, 1)
    return result if module.output_channeled else result.squeeze(-1)


@pytest.mark.equivariance
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
@pytest.mark.parametrize("parity", [False, True])
def test_grouped_so3_full_tp_against_explicit_copy_cg(mode, parity, dtype, device):
    torch.manual_seed(1147)
    first = Irreps("3x0e+1x1e+2x1o+1x2e" if parity else "3x0+2x1+1x2")
    second = Irreps("2x0e+1x1o" if parity else "2x0+1x1")
    module = FullTensorProduct(
        ChanneledIrreps(first, 3),
        second if mode == "u1u" else ChanneledIrreps(second, 3),
        mode=mode,
    ).to(device=device, dtype=dtype)
    descriptor = module.backend._poly.operations[0][1]
    assert descriptor.num_paths == len(module.plan.paths)
    assert descriptor.operands[0].num_segments == len(first)
    assert descriptor.operands[1].num_segments == len(second)
    assert descriptor.num_paths < len(module.plan.copy_paths)
    # strided coefficient/channel inputs exercise packing and its backward.
    x = torch.randn(first.dim, 3, 2, device=device, dtype=dtype).permute(2, 0, 1) * 0.2
    y = (
        torch.randn(second.dim, 2, device=device, dtype=dtype).T
        if mode == "u1u"
        else torch.randn(second.dim, 3, 2, device=device, dtype=dtype).permute(2, 0, 1)
    ) * 0.2
    x.requires_grad_()
    y.requires_grad_()
    actual, expected = module(x, y), explicit_cg_product(module, x, y)
    compare(expected, actual, -2, "grouped CG forward")
    gradients = [
        torch.autograd.grad(v.square().sum(), (x, y), create_graph=True)
        for v in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*gradients)):
        compare(a, b, -1 if i == 1 and mode == "u1u" else -2, "grouped CG gradient")
    tangents = (torch.randn_like(x), torch.randn_like(y))
    hvps = [
        torch.autograd.grad(sum((g * v).sum() for g, v in zip(gs, tangents)), (x, y))
        for gs in gradients
    ]
    for i, (a, b) in enumerate(zip(*hvps)):
        compare(a, b, -1 if i == 1 and mode == "u1u" else -2, "grouped CG HVP")
    empty = module(x[:0], y[:0])
    assert empty.shape == (0, *actual.shape[1:])


@pytest.mark.equivariance
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_large_scalar_block_is_one_group_and_dot_normalization(
    kind, mode, dtype, device
):
    group = Irreps if kind == "so3" else SO2RealIrreps
    full = FullTensorProduct if kind == "so3" else SO2FullTensorProduct
    first, second = group("64x0"), group("3x0")
    module = full(
        ChanneledIrreps(first, 16),
        second if mode == "u1u" else ChanneledIrreps(second, 16),
        mode=mode,
    ).to(device=device, dtype=dtype)
    descriptor = module.backend._poly.operations[0][1]
    assert descriptor.num_paths == 1
    x = torch.randn(2, 64, 16, device=device, dtype=dtype) * 0.2
    y = (
        torch.randn((2, 3) if mode == "u1u" else (2, 3, 16), device=device, dtype=dtype)
        * 0.2
    )
    actual = module(x, y)
    if mode == "u1u":
        expected = (x[:, :, None, :] * y[:, None, :, None]).flatten(1, 2)
    else:
        expected = (x[:, :, None, :] * y[:, None, :, :]).flatten(1, 2)
        if mode == "uu1":
            expected = expected.sum(-1, keepdim=True) / math.sqrt(16)
    compare(expected, actual, -2, "scalar full grouped outer/dot")


@pytest.mark.equivariance
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("kind", ["so3", "so2"])
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_grouped_full_tp_cuda_fullgraph(kind, mode):
    # 独立验证每个配置，避免其它参数化编译测试耗尽同一 forward 的缓存限额。
    torch._dynamo.reset()
    torch.manual_seed(1609)
    group = Irreps if kind == "so3" else SO2RealIrreps
    full = FullTensorProduct if kind == "so3" else SO2FullTensorProduct
    first, second = group("3x0+2x1"), group("2x0+1x1")
    module = full(
        ChanneledIrreps(first, 3),
        second if mode == "u1u" else ChanneledIrreps(second, 3),
        mode=mode,
    ).cuda()
    configure_execution(module, policy="autograd")
    x = torch.randn(2, first.dim, 3, device="cuda", requires_grad=True)
    y = torch.randn(
        (2, second.dim) if mode == "u1u" else (2, second.dim, 3),
        device="cuda",
        requires_grad=True,
    )
    expected = module(x, y)
    actual = torch.compile(module, fullgraph=True, dynamic=False)(x, y)
    compare(expected, actual, -2, "compiled grouped full TP")
    gradients = [
        torch.autograd.grad(v.square().mean(), (x, y)) for v in (expected, actual)
    ]
    for i, (a, b) in enumerate(zip(*gradients)):
        compare(
            a, b, -1 if i == 1 and mode == "u1u" else -2, "compiled grouped gradient"
        )


@pytest.mark.equivariance
@pytest.mark.parametrize("mode", ["uuu", "u1u", "uu1"])
def test_scalar_filtered_vector_inner_products(mode, dtype, device):
    first, second = Irreps("3x1o"), Irreps("2x1o")
    module = FullTensorProduct(
        ChanneledIrreps(first, 3),
        second if mode == "u1u" else ChanneledIrreps(second, 3),
        mode=mode,
        irreps_out_filter=["0e"],
    ).to(device=device, dtype=dtype)
    x = torch.randn(2, 3, 3, 3, device=device, dtype=dtype)
    y = torch.randn(
        (2, 3, 2) if mode == "u1u" else (2, 3, 2, 3), device=device, dtype=dtype
    )
    if mode == "u1u":
        expected = torch.einsum("nmuc,nmv->nuvc", x, y) / math.sqrt(3)
    elif mode == "uuu":
        expected = torch.einsum("nmuc,nmvc->nuvc", x, y) / math.sqrt(3)
    else:
        expected = (torch.einsum("nmuc,nmvc->nuv", x, y) / 3).unsqueeze(-1)
    actual = module(x.flatten(1, 2), y.flatten(1, 2))
    assert str(module.irreps_out) == "6x0e"
    compare(expected.flatten(1, 2), actual, -2, "scalar-filtered full inner products")


@pytest.mark.equivariance
def test_plain_channel_one_full_uu1():
    module = FullTensorProduct(Irreps("2x0"), Irreps("3x0"), mode="uu1")
    x, y = torch.randn(4, 2, 1), torch.randn(4, 3, 1)
    actual = module(x, y)
    assert actual.shape == (4, 6)
    compare(
        (x[:, :, None, :] * y[:, None, :, :]).flatten(1, 2).squeeze(-1),
        actual,
        -1,
        "plain full uu1",
    )
