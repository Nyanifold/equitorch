"""Fairchem UMA 层对拍测试（equitorch 原语实现 vs 参考模块）。"""

from __future__ import annotations

from equitorch.nn.gating import SphericalGate
from equitorch.irreps import SphericalLayout

import sys

import pytest
import torch

sys.path.insert(0, "references/fairchem/src")

from fairchem.core.models.uma.common.so3 import (  # noqa: E402
    SO3_Grid as RefSO3Grid,
)
from fairchem.core.models.uma.common.so3 import (  # noqa: E402
    CoefficientMapping as RefCoefficientMapping,
)
from fairchem.core.models.uma.nn.activation import (  # noqa: E402
    GateActivation as RefGateActivation,
)
from fairchem.core.models.uma.nn.activation import (  # noqa: E402
    S2Activation as RefS2Activation,
)
from fairchem.core.models.uma.nn.so2_layers import (  # noqa: E402
    SO2_Convolution as RefSO2Convolution,
)
from fairchem.core.models.uma.nn.so3_layers import (  # noqa: E402
    SO3_Linear as RefSO3Linear,
)
from fairchem.core.models.uma.escn_md_block import (  # noqa: E402
    Edgewise as RefEdgewise,
)
from fairchem.core.models.uma.common.quaternion.wigner_d_custom_kernels import (  # noqa: E402
    CustomKernelModule,
)
from fairchem.core.models.uma.common.quaternion.wigner_d_hybrid import (  # noqa: E402
    axis_angle_wigner_hybrid,
)
from fairchem.core.models.uma.nn.execution_backends import (  # noqa: E402
    ExecutionBackend as RefExecutionBackend,
)

from equitorch.nn.models.fairchem import (  # noqa: E402
    Edgewise,
    make_grid_activation,
    SO2_Convolution,
    SO3_Linear,
    eSCNMDBackbone,
)


@pytest.mark.model
@pytest.mark.parametrize("lmax,mmax", [(2, 2), (2, 1)])
def test_so3_linear_parity(lmax, mmax):
    torch.manual_seed(0)
    C_in, C_out = 4, 6
    ref = RefSO3Linear(C_in, C_out, lmax)
    ours = SO3_Linear(C_in, C_out, lmax)
    with torch.no_grad():
        ours.linear.weights.copy_(ref.weight.reshape(-1))
        ours.linear.bias.copy_(ref.bias)
    x = torch.randn(5, (lmax + 1) ** 2, C_in)
    assert torch.allclose(ours(x), ref(x), atol=1e-6)


@pytest.mark.model
@pytest.mark.parametrize("lmax,mmax", [(2, 2), (2, 1)])
def test_so2_convolution_internal_parity(lmax, mmax):
    torch.manual_seed(0)
    C, H = 4, 5
    ref_cm = RefCoefficientMapping(lmax, mmax)
    our_cm = SphericalLayout(lmax, mmax, order="m_block")
    ref = RefSO2Convolution(C, H, lmax, mmax, ref_cm, internal_weights=True)
    ours = SO2_Convolution(C, H, lmax, mmax, our_cm, internal_weights=True)
    with torch.no_grad():
        ours.fc_m0.weight.copy_(ref.fc_m0.weight)
        ours.fc_m0.bias.copy_(ref.fc_m0.bias)
        for m in range(mmax):
            ours.so2_m_conv[m].fc.weights.copy_(ref.so2_m_conv[m].fc.weight.reshape(-1))
    D = (lmax + 1) + sum(2 * (lmax - m + 1) for m in range(1, mmax + 1))
    x = torch.randn(7, D, C)
    assert torch.allclose(ours(x), ref(x), atol=1e-6)


@pytest.mark.model
@pytest.mark.parametrize("layout", ["l_major", "m_block"])
def test_gate_activation_parity(layout):
    torch.manual_seed(0)
    lmax, mmax, C = 2, 2, 5
    ref = RefGateActivation(lmax, mmax, C, m_prime=(layout == "m_block"))
    ours = SphericalGate(lmax, mmax, C, order=layout)
    g = torch.randn(5, lmax * C)
    D = (lmax + 1) + sum(2 * (lmax - m + 1) for m in range(1, mmax + 1))
    x = torch.randn(5, D, C)
    assert torch.allclose(ours(x, g.unflatten(-1, (lmax, C))), ref(g, x), atol=1e-6)


@pytest.mark.model
@pytest.mark.parametrize("lmax,mmax", [(2, 2), (2, 1)])
def test_s2_activation_parity(lmax, mmax):
    torch.manual_seed(0)
    C = 4
    ref_grid = {
        "lmax_mmax": RefSO3Grid(
            lmax, mmax, normalization="integral", resolution=None, rescale=True
        )
    }
    ref = RefS2Activation(lmax, mmax, ref_grid)
    ours = make_grid_activation(lmax, mmax, order="l_major")
    D = sum(2 * min(degree, mmax) + 1 for degree in range(lmax + 1))
    x = torch.randn(3, D, C)
    assert torch.allclose(ours(x), ref(x), atol=1e-5)


def _l2_basis_change():
    c = 0.5
    s = 3.0**0.5 / 2.0
    return torch.tensor(
        [
            [0.0, 1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, -c, 0.0, s],
            [1.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -s, 0.0, -c],
        ],
        dtype=torch.float64,
    )


def _ref_to_our_basis(x):
    """reference l-primary -> equitorch l-primary（l=1 逆置换，l=2 B^T）。"""
    out = torch.empty_like(x)
    out[:, 0:1, :] = x[:, 0:1, :]
    out[:, 1:4, :] = x[:, 1:4, :][:, [1, 2, 0], :]
    out[:, 4:9, :] = torch.einsum(
        "nlc,lm->nmc", x[:, 4:9, :], _l2_basis_change().to(x.dtype).T
    )
    return out


def _our_to_ref_basis(x):
    """equitorch l-primary -> reference l-primary（l=1 置换，l=2 B）。"""
    out = torch.empty_like(x)
    out[:, 0:1, :] = x[:, 0:1, :]
    out[:, 1:4, :] = x[:, 1:4, :][:, [2, 0, 1], :]
    out[:, 4:9, :] = torch.einsum(
        "nlc,lm->nmc", x[:, 4:9, :], _l2_basis_change().to(x.dtype)
    )
    return out


@pytest.mark.model
def test_edgewise_end_to_end_parity():
    """端到端 SO3 层对拍：Edgewise（内部封装完整 SO2 路径 + Wigner 旋转）。"""
    torch.manual_seed(0)
    C, H, lmax, mmax, N, E = 4, 5, 2, 2, 5, 6
    ref_cm = RefCoefficientMapping(lmax, mmax)
    our_cm = SphericalLayout(lmax, mmax, order="m_block")
    ref = RefEdgewise(
        C,
        H,
        lmax,
        mmax,
        [7, 7],
        ref_cm,
        None,
        5.0,
        None,
        RefExecutionBackend(),
        act_type="gate",
    )
    ours = Edgewise(
        C,
        H,
        lmax,
        mmax,
        [7, 7],
        our_cm,
        None,
        act_type="gate",
    )

    with torch.no_grad():
        ours.so2_conv_1.fc_m0.weight.copy_(ref.so2_conv_1.fc_m0.weight)
        ours.so2_conv_1.fc_m0.bias.copy_(ref.so2_conv_1.fc_m0.bias)
        ours.so2_conv_2.fc_m0.weight.copy_(ref.so2_conv_2.fc_m0.weight)
        ours.so2_conv_2.fc_m0.bias.copy_(ref.so2_conv_2.fc_m0.bias)
        for m in range(mmax):
            ours.so2_conv_1.so2_m_conv[m].fc.weights.copy_(
                ref.so2_conv_1.so2_m_conv[m].fc.weight.reshape(-1)
            )
            ours.so2_conv_2.so2_m_conv[m].fc.weights.copy_(
                ref.so2_conv_2.so2_m_conv[m].fc.weight.reshape(-1)
            )
        ours.so2_conv_1.rad_func.load_state_dict(ref.so2_conv_1.rad_func.state_dict())

    x_ref = torch.randn(N, 9, C)
    xe = torch.randn(E, 7)
    ei = torch.tensor([[0, 1, 2, 3, 4, 0], [1, 2, 3, 4, 0, 1]])
    edge_vec = torch.randn(E, 3)

    ck = CustomKernelModule()
    w_ref, winv_ref = axis_angle_wigner_hybrid(
        edge_vec,
        lmax,
        gamma=torch.zeros(E),
        coeffs=None,
        U_blocks=None,
        custom_kernels=ck,
    )
    w_ref, winv_ref = RefExecutionBackend.prepare_wigner(w_ref, winv_ref, ref_cm, None)

    bb = eSCNMDBackbone(
        max_num_elements=10,
        sphere_channels=C,
        lmax=lmax,
        mmax=mmax,
        cutoff=5.0,
        edge_channels=3,
        num_distance_basis=8,
        num_layers=1,
        hidden_channels=H,
        use_dataset_embedding=False,
    )
    w_our, winv_our = bb._get_rotmat_and_wigner(edge_vec)

    y_ref = ref(x_ref, xe, ei, w_ref, winv_ref, N)
    x_our = _ref_to_our_basis(x_ref)
    y_our_raw = ours(x_our, xe, ei, w_our, winv_our, N)
    y_our = _our_to_ref_basis(y_our_raw)

    assert torch.allclose(y_our, y_ref, atol=1e-5)
