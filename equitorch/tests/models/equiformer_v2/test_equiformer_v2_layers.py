"""EquiformerV2 NN 层冒烟测试。

规范依据: dev-docs/19-network-migration.md §6（层测试要求）。
本文件验证 equitorch/nn/equiformer_v2/ 中各复刻层的构造、前向、反向与
形状语义。完整 convert 对拍在 equitorch/convert/equiformer_v2.py 完成后接入。
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from equitorch import Irreps
from equitorch.irreps import SphericalLayout
from equitorch.nn.models.equiformer_v2 import (
    SO3_LinearV2,
    SO2_Convolution,
    SO2_Linear,
    make_grid_activation,
    TransBlockV2,
    get_normalization_layer,
)
from equitorch.core.rotation import representation_from_matrix


def _valid_rotation_matrices(n: int) -> torch.Tensor:
    """构造 n 个合法 SO(3) 旋转矩阵（QR 修正行列式）。"""
    A = torch.randn(n, 3, 3)
    Q, _ = torch.linalg.qr(A)
    det = torch.det(Q)
    Q[:, :, 2] *= torch.where(det < 0, -1.0, 1.0).unsqueeze(-1)
    return Q.float()


@pytest.fixture
def mapping():
    return SphericalLayout(2, 1, order="m_block")


@pytest.mark.model
def test_so3_linear_v2_shape_and_backward():
    lin = SO3_LinearV2(in_features=4, out_features=5, lmax=2)
    x = torch.randn(7, 9, 4, requires_grad=True)
    y = lin(x)
    assert y.shape == (7, 9, 5)
    y.pow(2).mean().backward()
    assert x.grad is not None


def _wigner_pair(n, lmax, mmax):
    ir = Irreps(" + ".join(f"1x{degree}" for degree in range(lmax + 1)))
    Q = _valid_rotation_matrices(n)
    F = representation_from_matrix(ir, Q, mmax=mmax)
    inverse = representation_from_matrix(ir, Q, mmax=mmax, inverse=True)
    return F, inverse


@pytest.mark.model
def test_so2_convolution_shape(mapping):
    x = torch.randn(5, 7, 4)  # D_red(lmax=2,mmax=1)=7
    conv = SO2_Convolution(4, 6, [2], [1], mapping, internal_weights=True)
    y = conv(x, None)
    assert y.shape == (5, 7, 6)
    y.pow(2).mean().backward()


@pytest.mark.model
def test_so2_linear_plain_shape(mapping):
    x = torch.randn(5, 7, 4)
    lin = SO2_Linear(4, 6, [2], [1], mapping, internal_weights=True)
    y = lin(x, None)
    assert y.shape == (5, 7, 6)
    y.pow(2).mean().backward()


@pytest.mark.model
def test_s2_activation_shape(mapping):
    x = torch.randn(5, 7, 4, requires_grad=True)
    act = make_grid_activation(lmax=2, mmax=1)
    y = act(x)
    assert y.shape == x.shape
    y.pow(2).mean().backward()


@pytest.mark.model
def test_transblock_v2_shape_and_backward(mapping):
    lmax, mmax = 2, 1
    C = 4
    wigner, wigner_inv = _wigner_pair(10, lmax, mmax)
    N, E = 5, 10
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 1, 2, 3, 4, 0],
            [1, 2, 3, 4, 0, 0, 1, 2, 3, 4],
        ]
    )
    batch = torch.arange(N) // 2
    block = TransBlockV2(
        sphere_channels=C,
        attn_hidden_channels=6,
        num_heads=2,
        attn_alpha_channels=4,
        attn_value_channels=4,
        ffn_hidden_channels=8,
        output_channels=C,
        lmax_list=[lmax],
        mmax_list=[mmax],
        coefficient_layout=mapping,
        max_num_elements=10,
        edge_channels_list=[8, 8],
        use_atom_edge_embedding=True,
        use_m_share_rad=False,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
    )
    x = torch.randn(N, (lmax + 1) ** 2, C)
    atomic_numbers = torch.randint(1, 10, (N,))
    edge_distance = torch.rand(E, 8)
    y = block(
        x,
        atomic_numbers,
        edge_distance,
        edge_index,
        batch,
        wigner=wigner,
        wigner_inv=wigner_inv,
    )
    assert y.shape == x.shape
    y.pow(2).mean().backward()


@pytest.mark.model
def test_normalization_layer():
    norm = get_normalization_layer("rms_norm_sh", lmax=2, num_channels=4)
    x = torch.randn(5, 9, 4)
    y = norm(x)
    assert y.shape == x.shape


@pytest.mark.model
def test_transblock_v2_aligned_wigner_shape_and_backward(mapping):
    lmax, mmax = 2, 1
    C = 4
    wigner, wigner_inv = _wigner_pair(10, lmax, mmax)
    N, E = 5, 10
    edge_index = torch.tensor(
        [
            [0, 1, 2, 3, 4, 1, 2, 3, 4, 0],
            [1, 2, 3, 4, 0, 0, 1, 2, 3, 4],
        ]
    )
    batch = torch.arange(N) // 2
    block = TransBlockV2(
        sphere_channels=C,
        attn_hidden_channels=6,
        num_heads=2,
        attn_alpha_channels=4,
        attn_value_channels=4,
        ffn_hidden_channels=8,
        output_channels=C,
        lmax_list=[lmax],
        mmax_list=[mmax],
        coefficient_layout=mapping,
        max_num_elements=10,
        edge_channels_list=[8, 8],
        use_atom_edge_embedding=True,
        use_m_share_rad=False,
        alpha_drop=0.0,
        drop_path_rate=0.0,
        proj_drop=0.0,
    )
    x = torch.randn(N, (lmax + 1) ** 2, C)
    atomic_numbers = torch.randint(1, 10, (N,))
    edge_distance = torch.rand(E, 8)
    y = block(
        x,
        atomic_numbers,
        edge_distance,
        edge_index,
        batch,
        wigner=wigner,
        wigner_inv=wigner_inv,
    )
    assert y.shape == x.shape
    y.pow(2).mean().backward()


@pytest.mark.model
def test_so2_linear_pure_m_primary_block_independence(mapping):
    """SO2_Linear 是纯 m-primary 操作：m 块之间互不影响。"""
    lin = SO2_Linear(4, 6, [2], [1], mapping, internal_weights=True)
    x = torch.randn(5, 7, 4)
    y = lin(x, None)

    # 清零 m>0 块（最后 4 行） -> m=0 输出不变
    x_m0 = x.clone()
    x_m0[:, 3:, :] = 0
    y_m0 = lin(x_m0, None)
    assert torch.allclose(y_m0[:, :3, :], y[:, :3, :], atol=1e-6)

    # 清零 m=0 块（前 3 行） -> m>0 输出不变
    x_m1 = x.clone()
    x_m1[:, :3, :] = 0
    y_m1 = lin(x_m1, None)
    assert torch.allclose(y_m1[:, 3:, :], y[:, 3:, :], atol=1e-6)


@pytest.mark.model
def test_so2_linear_no_sin_cos_mixing(mapping):
    """SO2_Linear 不混合 sin/cos：m>0 两个行块用同一个 fc 独立变换。"""
    lin = SO2_Linear(4, 6, [2], [1], mapping, internal_weights=True)
    x = torch.randn(5, 7, 4)
    y = lin(x, None)
    fc = lin.so2_m_fc
    # m>0 块：cos 行与 sin 行分别 reshape 为 (B, 2, 8) 后由同一个 fc
    # 独立变换；验证 lin 没有额外混合 cos/sin。
    x_m = x[:, 3:7, :].reshape(5, 2, -1)
    weight = fc.weights.unflatten(-1, fc.weight_shapes[1])
    expected = torch.matmul(x_m, weight.T).view(5, 4, 6)
    assert torch.allclose(y[:, 3:7, :], expected, atol=1e-6)


@pytest.mark.model
def test_so2_linear_boundary_chain_with_so3_so2(mapping):
    """SO2_Linear 前后接 SO3ToSO2 / SO2ToSO3(mmax) 的布局一致性。"""
    from equitorch import SO2RealIrreps, SO2ToSO3, SO3ToSO2

    so3 = Irreps("1x0 + 1x1 + 1x2")
    mmax, B, C = 1, 4, 4
    lin = SO2_Linear(C, 6, [2], [1], mapping, internal_weights=True)
    x_full = torch.randn(B, so3.dim, C)
    x_m = SO3ToSO2((so3, C), mmax=mmax)(x_full)
    y_m = lin(x_m, None)
    y_red = SO2ToSO3((SO2RealIrreps("3x0 + 2x1"), 6), (so3, 6), mmax=mmax)(y_m)
    assert y_m.shape == (B, 7, 6)
    assert y_red.shape == (B, 7, 6)


def _load_reference_ev2_so2_ops():
    """加载参考 EquiformerV2 so2_ops 模块（绕过 nets 包 __init__ 的 ocpmodels 依赖）。"""
    import importlib.util
    import sys
    import types

    ref_dir = str(
        Path(__file__).resolve().parents[4]
        / "references/equiformer_v2/nets/equiformer_v2"
    )
    pkg = types.ModuleType("_ref_ev2_so2")
    pkg.__path__ = [ref_dir]
    sys.modules["_ref_ev2_so2"] = pkg
    for name in ["wigner", "so3", "radial_function", "so2_ops"]:
        spec = importlib.util.spec_from_file_location(
            f"_ref_ev2_so2.{name}", str(Path(ref_dir) / f"{name}.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"_ref_ev2_so2.{name}"] = mod
        spec.loader.exec_module(mod)
    return (sys.modules["_ref_ev2_so2.so3"], sys.modules["_ref_ev2_so2.so2_ops"])


def _ref_embedding(so3_mod, x, lmax, mmax):
    emb = so3_mod.SO3_Embedding(0, [lmax], x.shape[-1], x.device, x.dtype)
    emb.set_embedding(x)
    emb.set_lmax_mmax([lmax], [mmax])
    return emb


@pytest.mark.model
def test_so2_linear_numerical_parity_reference(mapping):
    """SO2_Linear 与参考 EquiformerV2 逐元素对拍（internal_weights=True）。"""
    so3_mod, so2_mod = _load_reference_ev2_so2_ops()
    lmax, mmax = 2, 1
    C, B = 4, 5
    ref_cm = so3_mod.CoefficientMappingModule([lmax], [mmax])
    ref_lin = so2_mod.SO2_Linear(C, 6, [lmax], [mmax], ref_cm, internal_weights=True)
    our_lin = SO2_Linear(C, 6, [lmax], [mmax], mapping, internal_weights=True)

    # 权重 1:1 搬运
    with torch.no_grad():
        our_lin.fc_m0.weight.copy_(ref_lin.fc_m0.weight)
        our_lin.fc_m0.bias.copy_(ref_lin.fc_m0.bias)
        for m, ref_fc in enumerate(ref_lin.so2_m_fc, 1):
            first, last = our_lin.so2_m_fc.weight_offsets[m]
            our_lin.so2_m_fc.weights[first:last].copy_(ref_fc.weight.flatten())

    x_l = torch.randn(B, 7, C)
    x_m = torch.einsum("nac,ba->nbc", x_l, ref_cm.to_m)
    y_m = our_lin(x_m, None)
    y_our_l = torch.einsum("nac,ab->nbc", y_m, ref_cm.to_m)

    ref_emb = _ref_embedding(so3_mod, x_l, lmax, mmax)
    ref_out = ref_lin(ref_emb, torch.zeros(B, 1))
    y_ref_l = ref_out.embedding
    assert torch.allclose(y_our_l, y_ref_l, atol=1e-5)


@pytest.mark.model
def test_so2_convolution_numerical_parity_reference(mapping):
    """SO2_Convolution 与参考 EquiformerV2 逐元素对拍（internal_weights=True）。"""
    so3_mod, so2_mod = _load_reference_ev2_so2_ops()
    lmax, mmax = 2, 1
    C, B = 4, 5
    ref_cm = so3_mod.CoefficientMappingModule([lmax], [mmax])
    ref_conv = so2_mod.SO2_Convolution(
        C, 6, [lmax], [mmax], ref_cm, internal_weights=True
    )
    our_conv = SO2_Convolution(C, 6, [lmax], [mmax], mapping, internal_weights=True)

    # 权重 1:1 搬运（m>0 参考 fc.weight 是 (2*out_half, in)，与 SO2Linear
    # 原语内部对应 m 块的扁平权重布局一致）
    with torch.no_grad():
        our_conv.fc_m0.weight.copy_(ref_conv.fc_m0.weight)
        our_conv.fc_m0.bias.copy_(ref_conv.fc_m0.bias)
        for m in range(1, mmax + 1):
            s, e = our_conv.so2_m_conv.weight_offsets[m]
            our_conv.so2_m_conv.weights[s:e].copy_(
                ref_conv.so2_m_conv[m - 1].fc.weight.data.reshape(-1)
            )

    x_l = torch.randn(B, 7, C)
    x_m = torch.einsum("nac,ba->nbc", x_l, ref_cm.to_m)
    y_m = our_conv(x_m, None)
    y_our_l = torch.einsum("nac,ab->nbc", y_m, ref_cm.to_m)

    ref_emb = _ref_embedding(so3_mod, x_l, lmax, mmax)
    ref_out = ref_conv(ref_emb, torch.zeros(B, 1))
    y_ref_l = ref_out.embedding
    assert torch.allclose(y_our_l, y_ref_l, atol=1e-5)


@pytest.mark.model
def test_equiformer_v2_energy_model_shape_and_backward():
    from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel

    model = EquiformerV2EnergyModel(
        lmax=2,
        mmax=1,
        sphere_channels=4,
        attn_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=8,
        num_layers=1,
        max_num_elements=10,
        edge_channels=4,
        num_distance_basis=4,
        cutoff=3.0,
    )
    N = 4
    pos = torch.randn(N, 3, requires_grad=True)
    edge_index = torch.tensor([[0, 1, 2, 3, 1, 2], [1, 2, 3, 0, 2, 3]])
    edge_vectors = pos[edge_index[1]] - pos[edge_index[0]]
    edge_lengths = edge_vectors.norm(dim=-1, keepdim=True)
    data = {
        "pos": pos,
        "atomic_numbers": torch.tensor([1, 6, 8, 8]),
        "edge_index": edge_index,
        "edge_vectors": edge_vectors,
        "edge_lengths": edge_lengths,
        "batch": torch.tensor([0, 0, 1, 1]),
        "ptr": torch.tensor([0, 2, 4]),
    }
    out = model(data)
    assert out["total_energy"].shape == (2,)
    assert out["forces"].shape == (N, 3)
    (out["total_energy"].pow(2).mean() + out["forces"].pow(2).mean()).backward()
    assert pos.grad is not None
