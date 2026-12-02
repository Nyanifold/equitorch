r"""DeePTB-E3（SLEM / LEM）与 `references/DeePTB` 原实现端到端转换与数值对拍测试。

检验范围（遵循 `dev-docs/00-conventions.md` 与 `04-testing-spec.md`）：
- `ConversionSession` 完整参数与缓冲区覆盖（无未映射参数、无静默忽略）；
- 前向、一阶位置梯度、三方向坐标二阶 HVP、全参数一阶梯度回拉、
  交叉二阶导 $\partial^2 L / (\partial \mathbf{r}\,\partial \theta)$ 与三方向参数 HVP；
- `slem` / `lem`、`factorize=True/False`、`tp_radial_emb=True/False`、
  `polynomial` / `cosine`、标量与字典 `r_max`（含零截断失活边）、`res_update=True/False`、
  `universal=True/False`、字符串与列表异构基组、高阶 `f`/`g` 轨道（$L=8$）、
  非周期批图与周期批图（PBC）、`fp32` / `fp64`、CPU / CUDA。
"""

from __future__ import annotations

import pytest
import torch

from equitorch.convert.models.deeptb_e3 import (
    convert_deeptb_e3_model,
    verify_deeptb_e3_equivalence,
)
from equitorch.tests.utils.deeptb import build_reference_nnenv


def _make_batched_deeptb_graph(
    idp,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    periodic: bool = False,
    include_inactive_edge: bool = True,
    seed: int = 11,
) -> dict[str, torch.Tensor]:
    """构造非平凡批图（B=2, N=6）原版 DeePTB 输入字典（含可选周期晶胞与超截断边）。"""
    g = torch.Generator().manual_seed(seed)
    n_types = len(idp.type_names)
    # 2 graphs of 3 atoms each -> N=6, B=2
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.1, 0.4, -0.3],
            [-0.5, 1.3, 0.6],
            [0.2, -0.1, 0.1],
            [1.4, -0.6, 0.5],
            [-0.8, -0.9, 1.2],
        ],
        dtype=dtype,
    ) + 0.05 * torch.randn(6, 3, generator=g, dtype=dtype)
    if include_inactive_edge:
        # Place atom 2 far enough from atom 0 in graph 0 or add an explicit long edge
        pos = pos.clone()
        pos[2] = torch.tensor([4.8, 3.6, 0.5], dtype=dtype)  # dist(0, 2) > 5.5

    atom_types = torch.tensor([i % n_types for i in range(6)], dtype=torch.long)
    batch = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    # Directed edges [center, neighbor] within each graph (ensuring every node has >= 1 active neighbor)
    # Wait: if atom 2 is far from 0 & 1, make atom 2 close to atom 1 so atom 2 still has active edges!
    if include_inactive_edge:
        pos[1] = torch.tensor([2.4, 1.8, 0.25], dtype=dtype)  # dist(0,1)=3.01, dist(1,2)=3.01, dist(0,2)=6.02!
    edges_g0 = [[0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0]]
    edges_g1 = [[3, 4], [4, 3], [4, 5], [5, 4], [3, 5], [5, 3]]
    edge_index = torch.tensor(edges_g0 + edges_g1, dtype=torch.long).T.contiguous()
    bond_types = atom_types[edge_index[0]] * n_types + atom_types[edge_index[1]]

    data: dict[str, torch.Tensor] = {
        "pos": pos.to(device),
        "edge_index": edge_index.to(device),
        "atom_types": atom_types.unsqueeze(-1).to(device),
        "edge_type": bond_types.unsqueeze(-1).to(device),
        "batch": batch.to(device),
    }
    if periodic:
        cell = torch.tensor(
            [
                [[6.5, 0.3, 0.0], [0.2, 6.2, -0.1], [0.0, 0.1, 6.8]],
                [[7.0, -0.2, 0.1], [0.1, 6.6, 0.2], [-0.1, 0.0, 6.4]],
            ],
            dtype=dtype,
            device=device,
        )
        # Small non-zero lattice shifts on selected edges while keeping every node connected
        # (pos[1]-pos[0] ~ (+2.4, +1.8, +0.25), so shift [-1,0,0] brings it to ~(+0.1, +1.8, +0.25) < r_max)
        shifts = torch.zeros(edge_index.shape[1], 3, dtype=dtype, device=device)
        shifts[0] = torch.tensor([-1.0, 0.0, 0.0], dtype=dtype, device=device)
        shifts[1] = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device)
        shifts[6] = torch.tensor([0.0, 1.0, 0.0], dtype=dtype, device=device)
        shifts[7] = torch.tensor([0.0, -1.0, 0.0], dtype=dtype, device=device)
        # Keep shifted edges well inside cutoff by shrinking cell slightly for shifted pair
        data["cell"] = cell * 0.35
        data["edge_cell_shift"] = shifts
        data["pbc"] = torch.ones(2, 3, dtype=torch.bool, device=device)
    return data


@pytest.mark.parity
@pytest.mark.convert
@pytest.mark.higher_ad
@pytest.mark.parametrize("backbone", ["slem", "lem"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deeptb_e3_full_conversion_and_higher_ad(backbone, dtype):
    basis = {"H": "2s1p", "C": "2s2p1d", "O": "2s2p1d"}
    # Reference Slem UpdateHidden asserts l=0 has only 0e; Lem allows 0o too.
    # Deliberately keep unsorted e3nn order (1o before 1e, 2o before 2e) to test copy permutation.
    irreps_hidden = (
        "3x0e + 2x1o + 1x1e + 1x2o + 2x2e + 1x3o + 1x4e"
        if backbone == "slem"
        else "3x0e + 1x0o + 2x1o + 1x1e + 1x2o + 2x2e + 1x3o + 1x4e"
    )

    ref = build_reference_nnenv(
        basis=basis,
        backbone=backbone,
        n_layers=2,
        n_radial_basis=6,
        r_max=5.0,
        irreps_hidden=irreps_hidden,
        avg_num_neighbors=2.5,
        cutoff_type="polynomial",
        env_embed_multiplicity=2,
        tp_radial_emb=True,
        tp_radial_channels=[6],
        latent_channels=[6],
        latent_dim=6,
        res_update=True,
        res_update_ratios_learnable=True,
        scales_trainable=True,
        shifts_trainable=True,
        transform=True,
        dtype=dtype,
        seed=101 if backbone == "slem" else 202,
    )
    target, report = convert_deeptb_e3_model(ref)
    assert report.complete
    assert len(report.missing_source) == 0
    assert len(report.missing_target) == 0

    src_data = _make_batched_deeptb_graph(
        ref.idp, dtype=dtype, periodic=False, include_inactive_edge=True, seed=19
    )
    vrep = verify_deeptb_e3_equivalence(
        ref,
        target,
        src_data,
        check_parameters=True,
        input_hvp_projections=3,
        parameter_hvp_projections=3,
        seed=31,
    )
    assert vrep.fully_verified
    # Confirm non-trivial 3-dir coord HVP, mixed 2nd derivatives & 3-dir parameter HVPs were checked
    assert "input_hvp/dir_2" in vrep.comparisons
    assert any(k.startswith("input_parameter_mixed/") for k in vrep.comparisons)
    assert any(k.startswith("parameter_hvp/2/") for k in vrep.comparisons)


@pytest.mark.parity
@pytest.mark.convert
@pytest.mark.parametrize(
    "cfg",
    [
        dict(backbone="slem", transform=False, tp_radial_emb=False, cutoff_type="polynomial", r_max=5.0, res_update=True, universal=False, periodic=False),
        dict(backbone="lem", transform=False, tp_radial_emb=True, cutoff_type="cosine", r_max=5.0, res_update=False, universal=False, periodic=False),
        dict(backbone="slem", transform=True, tp_radial_emb=True, cutoff_type="cosine", r_max={"H": 4.2, "C": 5.2, "O": 5.8}, res_update=True, universal=True, periodic=True),
        dict(backbone="lem", transform=True, tp_radial_emb=False, cutoff_type="polynomial", r_max={"H": 4.2, "C": 5.2, "O": 5.8}, res_update=True, universal=True, periodic=True),
    ],
)
def test_deeptb_e3_config_matrix_parity(cfg):
    dtype = torch.float64
    basis = {"H": ["1s", "2s", "2p"], "C": ["2s", "2p", "3d"], "O": ["2s", "2p", "3d"]}
    irreps_hidden = (
        "3x0e + 2x1e + 2x1o + 2x2e + 1x3o + 1x4e"
        if cfg["backbone"] == "slem"
        else "3x0e + 1x0o + 2x1e + 2x1o + 2x2e + 1x3o + 1x4e"
    )

    ref = build_reference_nnenv(
        basis=basis,
        backbone=cfg["backbone"],
        n_layers=2,
        n_radial_basis=5,
        r_max=cfg["r_max"],
        irreps_hidden=irreps_hidden,
        avg_num_neighbors=2.0,
        cutoff_type=cfg["cutoff_type"],
        r_start_cos_ratio=0.75,
        env_embed_multiplicity=2,
        tp_radial_emb=cfg["tp_radial_emb"],
        tp_radial_channels=[6],
        latent_channels=[6],
        latent_dim=6,
        res_update=cfg["res_update"],
        universal=cfg["universal"],
        transform=cfg["transform"],
        dtype=dtype,
        seed=303,
    )
    target, report = convert_deeptb_e3_model(ref)
    assert report.complete
    assert target.factorize is cfg["transform"]

    src_data = _make_batched_deeptb_graph(
        ref.idp, dtype=dtype, periodic=cfg["periodic"], include_inactive_edge=True, seed=23
    )
    vrep = verify_deeptb_e3_equivalence(
        ref,
        target,
        src_data,
        check_parameters=True,
        parameter_hvp_projections=1,
        seed=41,
    )
    assert vrep.passed


@pytest.mark.parity
@pytest.mark.convert
def test_deeptb_e3_high_order_g_orbitals_lmax8_parity():
    """高阶轨道回归：覆盖 s, p, d, f, g（l_orb = 4 -> 耦合 L = 8）。"""
    dtype = torch.float64
    basis = {"La": "1s1p1d1f1g"}
    irreps_hidden = "2x0e + 1x1o + 1x2e + 1x3o + 1x4e + 1x5o + 1x6e + 1x7o + 1x8e"

    ref = build_reference_nnenv(
        basis=basis,
        backbone="slem",
        n_layers=1,
        n_radial_basis=4,
        r_max=5.0,
        irreps_hidden=irreps_hidden,
        avg_num_neighbors=2.0,
        env_embed_multiplicity=2,
        tp_radial_emb=True,
        tp_radial_channels=[6],
        latent_channels=[6],
        latent_dim=6,
        transform=True,
        dtype=dtype,
        seed=505,
    )
    target, report = convert_deeptb_e3_model(ref)
    assert report.complete
    assert target.orbital_spec.max_orbital_l == 4
    assert target.orbital_spec.max_coupled_l == 8

    src_data = _make_batched_deeptb_graph(
        ref.idp, dtype=dtype, periodic=False, include_inactive_edge=False, seed=55
    )
    vrep = verify_deeptb_e3_equivalence(
        ref,
        target,
        src_data,
        check_parameters=False,
        seed=59,
    )
    assert vrep.passed


@pytest.mark.parity
@pytest.mark.convert
@pytest.mark.cuda
@pytest.mark.parametrize("backbone", ["slem", "lem"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deeptb_e3_cuda_parity(backbone, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    basis = {"H": "2s1p", "O": "2s2p1d"}
    irreps_hidden = (
        "3x0e + 2x1e + 2x1o + 2x2e + 1x3o + 1x4e"
        if backbone == "slem"
        else "3x0e + 1x0o + 2x1e + 2x1o + 2x2e + 1x3o + 1x4e"
    )

    ref = build_reference_nnenv(
        basis=basis,
        backbone=backbone,
        n_layers=2,
        n_radial_basis=5,
        r_max=5.0,
        irreps_hidden=irreps_hidden,
        avg_num_neighbors=2.5,
        env_embed_multiplicity=2,
        tp_radial_emb=True,
        tp_radial_channels=[6],
        latent_channels=[6],
        latent_dim=6,
        transform=True,
        dtype=dtype,
        device=device,
        seed=707 if backbone == "slem" else 808,
    )
    target, report = convert_deeptb_e3_model(ref)
    assert report.complete

    src_data = _make_batched_deeptb_graph(
        ref.idp, dtype=dtype, device=device, periodic=True, include_inactive_edge=True, seed=71
    )
    vrep = verify_deeptb_e3_equivalence(
        ref,
        target,
        src_data,
        check_parameters=True,
        parameter_hvp_projections=1,
        seed=73,
    )
    assert vrep.passed
