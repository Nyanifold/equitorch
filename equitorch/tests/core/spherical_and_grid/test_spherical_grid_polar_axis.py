"""S² 采样点为规范笛卡尔向量，球谐和系数沿同一表示基解释。

theta 从 +Z 起算、phi 从 +X 向 +Y。求积权重与布局索引为不变量。
"""

import math
import pytest
import torch

from equitorch import Irreps, SphericalHarmonics, ToSphericalGrid
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils.symmetry import dtype, device


@pytest.mark.equivariance
@pytest.mark.parametrize("grid", ["lebedev", "equiangular"])
@pytest.mark.parametrize("normalization", ["component", "norm", "integral"])
@pytest.mark.parametrize("projection_scale", ["harmonic", "e3nn"])
@pytest.mark.parametrize("order", ["l_major", "m_block", "m_negative"])
def test_grid_columns_sample_native_spherical_harmonics(
    grid, normalization, projection_scale, order, dtype, device
):
    spec = Irreps("2x0+1x1+2x2")
    projector = ToSphericalGrid(
        spec,
        grid=grid,
        normalization=normalization,
        projection_scale=projection_scale,
        order=order,
        mmax=1,
        dtype=dtype,
    ).to(device)
    sampled = SphericalHarmonics(2, normalization=normalization).to(
        device=device, dtype=dtype
    )(projector.points)
    # 使用构造期声明的实际截断维度，频率重排与独立副本同时检查。
    expected = sampled.new_zeros(
        projector.num_points, projector.num_functions, projector.coefficient_dim
    )
    for column, (l, copy, m) in enumerate(projector.layout.components):
        scale = math.sqrt((2 * l + 1) / 3) if l > 1 else 1.0
        if projection_scale == "e3nn":
            if normalization == "component":
                scale /= math.sqrt((2 * l + 1) * 3)
            elif normalization == "norm":
                scale *= math.sqrt((2 * l + 1) / 3)
        expected[:, copy, column] = sampled[:, l * l + l + m] * scale
    expected = expected.flatten(0, 1)
    compare_tensor(
        expected,
        projector.to_grid_mat,
        representation_axes=(-1,),
        atol=1e-12 if dtype == torch.float64 else 1e-6,
        rtol=1e-11 if dtype == torch.float64 else 1e-5,
        name="native SH sampling",
    )


@pytest.mark.equivariance
def test_equiangular_theta_z_phi_xy():
    projector = ToSphericalGrid("1x0+1x1+1x2", grid="equiangular", dtype=torch.float64)
    lat, lon = projector.lat_resolution, projector.long_resolution
    points = projector.points.reshape(lat, lon, 3)
    theta = (torch.arange(lat, dtype=torch.float64) + 0.5) * math.pi / lat
    phi = torch.arange(lon, dtype=torch.float64) * (2 * math.pi / lon)
    expected = torch.stack(
        (
            theta.sin()[:, None] * phi.cos()[None, :],
            theta.sin()[:, None] * phi.sin()[None, :],
            theta.cos()[:, None].expand(lat, lon),
        ),
        -1,
    )
    compare_tensor(
        expected,
        points,
        representation_axes=(-1,),
        atol=1e-14,
        rtol=1e-13,
        name="Z polar sampling geometry",
    )


@pytest.mark.equivariance
@pytest.mark.parametrize("grid", ["lebedev", "equiangular"])
@pytest.mark.parametrize("lmax", [1, 4, 7])
def test_full_basis_matches_native_higher_degrees(grid, lmax, dtype, device):
    irreps = Irreps([(1, (l, None)) for l in range(lmax + 1)])
    projector = ToSphericalGrid(irreps, grid=grid, dtype=dtype).to(device)
    expected = SphericalHarmonics(lmax).to(device=device, dtype=dtype)(projector.points)
    compare_tensor(
        expected,
        projector.to_grid_mat,
        representation_axes=(-1,),
        atol=1e-11 if dtype == torch.float64 else 1e-5,
        rtol=1e-10 if dtype == torch.float64 else 1e-5,
        name="native higher-degree grid basis",
    )
