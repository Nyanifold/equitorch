"""EquiformerV3 NN 层冒烟测试。

覆盖：SO3_Linear / SO2Linear / Norm 全集 / RadialFunction / GraphSoftmax /
基础激活 / EquivariantGraphAttention / FeedForwardNetwork / TransBlockV3。
"""

from __future__ import annotations
import pytest

from equitorch.core.scatter import ScatterSoftmax
import torch

from equitorch.nn.gating import SphericalGate
from equitorch.nn.feature_normalization import SphericalNorm, ScalarNorm, NormalizationPolicy
from equitorch.nn.models.equiformer_v3 import (
    get_activation,
    SO3_Linear,
    SO2Linear,
    GaussianSmearing,
    RadialFunction,
    EquivariantGraphAttention,
    FeedForwardNetwork,
    TransBlockV3,
)


from equitorch.tests.utils.equiformer_v3_layers_helpers import (
    _wigner_pair as _wigner_pair,
)

@pytest.mark.model
def test_so3_linear_shape_and_backward():
    lmax = 3
    lin = SO3_Linear(in_features=4, out_features=5, lmax=lmax)
    x = torch.randn(7, (lmax + 1) ** 2, 4)
    y = lin(x)
    assert y.shape == (7, (lmax + 1) ** 2, 5)
    y.pow(2).mean().backward()


@pytest.mark.model
def test_so2_linear_shape_and_extra_m0():
    lmax, mmax = 3, 2
    C_in, C_out = 4, 5
    lin = SO2Linear(C_in, C_out, lmax, mmax, extra_m0_out_channels=6)
    D_m = (lmax + 1) + sum(2 * (lmax - m + 1) for m in range(1, mmax + 1))
    x = torch.randn(6, D_m, C_in)
    y, extra = lin(x)
    assert y.shape == (6, D_m, C_out)
    assert extra.shape == (6, 6)
    y.pow(2).mean().backward()


@pytest.mark.model
def test_so2_linear_no_extra():
    lmax, mmax = 3, 2
    C_in, C_out = 4, 5
    lin = SO2Linear(C_in, C_out, lmax, mmax)
    D_m = (lmax + 1) + sum(2 * (lmax - m + 1) for m in range(1, mmax + 1))
    x = torch.randn(6, D_m, C_in)
    y = lin(x)
    assert y.shape == (6, D_m, C_out)
    y.pow(2).mean().backward()


@pytest.mark.model
def test_norm_shapes():
    lmax, C = 2, 4
    x = torch.randn(5, (lmax + 1) ** 2, C)
    for norm in [
        SphericalNorm(lmax, C, scope="degree"),
        SphericalNorm(
            lmax, C, scope="higher", policy=NormalizationPolicy(channels_first=True)
        ),
        SphericalNorm(lmax, C, policy=NormalizationPolicy(channels_first=True)),
        SphericalNorm(
            lmax,
            C,
            center_scalar=False,
            policy=NormalizationPolicy(channels_first=True),
        ),
    ]:
        y = norm(x)
        assert y.shape == x.shape
    assert ScalarNorm(C, compute_dtype=torch.float32, cast_before_affine=True)(
        torch.randn(5, C)
    ).shape == (5, C)


@pytest.mark.model
def test_radial_function_expand():
    f = GaussianSmearing(0.0, 4.0, 8, 2.0)
    x = torch.randn(6)
    y = f(x)
    assert y.shape == (6, 8)

    rf = RadialFunction(
        [8, 8, 9], lmax=2, mmax=2, use_rad_l_parametrization=True, use_expand=True
    )
    out = rf(y)
    assert out.shape == (6, 9, 3)


@pytest.mark.model
def test_graph_softmax():
    sm = ScatterSoftmax(epsilon=1e-12, epsilon_mode="add", detach_max=True)
    src = torch.randn(5, 2)
    idx = torch.tensor([0, 0, 1, 1, 1])
    y = sm(src, idx, num_nodes=2)
    assert y.shape == src.shape
    assert torch.allclose(y[idx == 0].sum(0), torch.ones(2), atol=1e-5)
    assert torch.allclose(y[idx == 1].sum(0), torch.ones(2), atol=1e-5)


@pytest.mark.model
def test_activations():
    lmax, mmax, C = 2, 1, 4
    x = torch.randn(5, (lmax + 1) ** 2, C)
    y = get_activation("s2", lmax, lmax, C)(x)
    assert y.shape == x.shape
    scalars = torch.randn(5, C)
    y = get_activation("sep_s2", lmax, lmax, C)(x, scalars.unsqueeze(-2))
    assert y.shape == x.shape
    gate_scalars = torch.randn(5, lmax * C)
    y = SphericalGate(lmax, lmax, C)(x, gate_scalars.unflatten(-1, (lmax, C)))
    assert y.shape == x.shape


@pytest.mark.model
def test_equiformer_graph_attention_shape():
    lmax, mmax, C = 2, 1, 4
    B = 3
    w, w_inv = _wigner_pair(B, lmax, mmax)
    ga = EquivariantGraphAttention(
        num_in_channels=C,
        num_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        num_out_channels=C,
        lmax=lmax,
        mmax=mmax,
        grid_resolution_list=None,
        max_num_elements=10,
        edge_channels_list=[4, 4, 4],
        use_atom_edge_embedding=True,
        activation="sep_s2",
    )
    x = torch.randn(4, (lmax + 1) ** 2, C)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    src_atoms = torch.tensor([1, 2, 3])
    dst_atoms = torch.tensor([2, 3, 4])
    edge_distance = torch.randn(3, 4)
    y = ga(
        x, src_atoms, dst_atoms, edge_distance, edge_index, wigner=w, wigner_inv=w_inv
    )
    assert y.shape == (4, (lmax + 1) ** 2, C)
    y.pow(2).mean().backward()


@pytest.mark.model
def test_transblock_v3_shape():
    lmax, mmax, C = 2, 1, 4
    B = 3
    w, w_inv = _wigner_pair(B, lmax, mmax)
    block = TransBlockV3(
        num_in_channels=C,
        attn_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=8,
        num_out_channels=C,
        lmax=lmax,
        mmax=mmax,
        max_num_elements=10,
        edge_channels_list=[4, 4, 4],
        use_atom_edge_embedding=True,
        attn_activation="sep_s2",
        ffn_activation="sep_s2",
        use_grid_mlp=False,
        norm_type="sep_layer_norm",
    )
    x = torch.randn(4, (lmax + 1) ** 2, C)
    edge_index = torch.tensor([[0, 1, 2], [1, 2, 3]])
    src_atoms = torch.tensor([1, 2, 3])
    dst_atoms = torch.tensor([2, 3, 4])
    edge_distance = torch.randn(3, 4)
    y = block(
        x,
        src_atoms,
        dst_atoms,
        edge_distance,
        edge_index,
        wigner=w,
        wigner_inv=w_inv,
        batch=torch.zeros(4, dtype=torch.long),
    )
    assert y.shape == x.shape
    y.pow(2).mean().backward()
