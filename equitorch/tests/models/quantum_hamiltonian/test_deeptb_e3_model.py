r"""DeePTB-E3（SLEM / LEM）整网契约、对称性、高阶自动微分、CUDA 与 `torch.compile` 测试。

变换律声明：
- `DeePTBE3`（`Slem` / `Lem`）：
  - 全局平移：严格不变（`fp32 < 1e-5`、`fp64 < 1e-10`）；
  - 节点置换：严格等变（`fp32 < 1e-7`、`fp64 < 1e-12`）；
  - $SO(3)$ 旋转：
    - `factorize=False`：节点/边 RME 按 `orbital_spec.orbpair_irreps` 的 $D(R)$ 等变；
    - `factorize=True`：展开轨道矩阵块按双轴 $D_{\mathrm{orb}}(R)\,H\,D_{\mathrm{orb}}(R)^{\mathsf T}$ 等变；
  - 空间反演 $-I$：因核心 `DeePTBSO2Linear` 保留原版无宇称 $SO(2)$ 复数混合而显式不保反演。
"""

from __future__ import annotations

import pytest
import torch

from equitorch.core import RepresentationAction, RepresentationMatrix
from equitorch.irreps import Irreps
from equitorch.nn.models.deeptb_e3 import (
    DeePTBE3,
    OrbitalPairSpec,
    unpack_upper_triangular_blocks,
)
from equitorch.tests.utils.deeptb import default_dtype


def _random_so3(seed: int, dtype: torch.dtype, device: torch.device | str = "cpu") -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(4, generator=g, dtype=dtype)
    q = q / q.norm()
    w, x, y, z = q.unbind(0)
    R = torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]),
        ]
    )
    return R.to(device)


def _make_native_batched_graph(
    spec: OrbitalPairSpec,
    *,
    dtype: torch.dtype,
    device: torch.device | str = "cpu",
    periodic: bool = False,
    include_inactive: bool = True,
    seed: int = 3,
) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [2.1, 1.5, 0.2],
            [4.5, 3.3, 0.4],
            [0.1, -0.2, 0.1],
            [1.4, -0.7, 0.6],
            [-0.7, -0.8, 1.1],
        ],
        dtype=dtype,
    ) + 0.04 * torch.randn(6, 3, generator=g, dtype=dtype)
    if not include_inactive:
        pos[2] = torch.tensor([-0.6, 1.2, 0.8], dtype=dtype)

    atom_types = torch.tensor([i % spec.num_types for i in range(6)], dtype=torch.long)
    atomic_numbers = torch.tensor([spec.atomic_numbers[t] for t in atom_types.tolist()], dtype=torch.long)
    batch = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    # equitorch [src, dst] edges
    edges = [
        [0, 1], [1, 0], [1, 2], [2, 1], [0, 2], [2, 0],
        [3, 4], [4, 3], [4, 5], [5, 4], [3, 5], [5, 3],
    ]
    edge_index = torch.tensor(edges, dtype=torch.long).T.contiguous()
    data: dict[str, torch.Tensor] = {
        "pos": pos.to(device),
        "edge_index": edge_index.to(device),
        "atom_types": atom_types.to(device),
        "atomic_numbers": atomic_numbers.to(device),
        "batch": batch.to(device),
    }
    if periodic:
        cell = torch.tensor(
            [
                [[3.2, 0.1, 0.0], [0.0, 3.1, -0.1], [0.0, 0.1, 3.4]],
                [[3.5, -0.1, 0.0], [0.1, 3.3, 0.1], [-0.1, 0.0, 3.2]],
            ],
            dtype=dtype,
            device=device,
        )
        shifts = torch.zeros(edge_index.shape[1], 3, dtype=dtype, device=device)
        shifts[0] = torch.tensor([1.0, 0.0, 0.0], dtype=dtype, device=device)
        shifts[1] = torch.tensor([-1.0, 0.0, 0.0], dtype=dtype, device=device)
        data["cell"] = cell
        data["unit_shifts"] = shifts
        data["pbc"] = torch.ones(2, 3, dtype=torch.bool, device=device)
    return data


def _orbital_rotation_matrix(spec: OrbitalPairSpec, R: torch.Tensor) -> torch.Tensor:
    """构造公共基组 `(full_basis_norb, full_basis_norb)` 的块对角 Wigner-D 矩阵。"""
    lmax = spec.max_orbital_l
    ir_sph = Irreps.spherical(lmax)
    d_flat = RepresentationMatrix(ir_sph).from_matrix(R)
    d_by_l: dict[int, torch.Tensor] = {}
    off = 0
    for l_val in range(lmax + 1):
        dim = 2 * l_val + 1
        d_by_l[l_val] = d_flat[off : off + dim * dim].reshape(dim, dim)
        off += dim * dim

    D = R.new_zeros((spec.full_basis_norb, spec.full_basis_norb))
    for full_name in spec.full_basis:
        sli = spec.full_orbital_maps[full_name]
        l_val = spec.pair_type_angular_momenta[f"{full_name[-1]}-{full_name[-1]}"][0]
        D[sli, sli] = d_by_l[l_val]
    return D


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("backbone", ["slem", "lem"])
@pytest.mark.parametrize("factorize", [True, False])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deeptb_e3_so3_translation_permutation_equivariance(backbone, factorize, dtype):
    basis = {"H": "2s1p", "C": "2s2p1d", "O": "2s2p1d"}
    irreps_hidden = "3x0e + 1x0o + 2x1e + 2x1o + 2x2e + 1x3o + 1x4e"
    with default_dtype(dtype):
        torch.manual_seed(17 if backbone == "slem" else 23)
        model = DeePTBE3(
            basis=basis,
            backbone=backbone,
            n_layers=2,
            n_radial_basis=6,
            r_max=5.0,
            irreps_hidden=irreps_hidden,
            avg_num_neighbors=2.5,
            env_embed_multiplicity=2,
            tp_radial_emb=True,
            tp_radial_channels=[6],
            latent_channels=[6],
            latent_dim=6,
            factorize=factorize,
        )
        with torch.no_grad():
            model.node_scale_shift.scales.uniform_(0.6, 1.4)
            model.node_scale_shift.shifts.normal_(0.0, 0.2)
            model.edge_scale_shift.scales.uniform_(0.6, 1.4)
            model.edge_scale_shift.shifts.normal_(0.0, 0.2)

    data = _make_native_batched_graph(model.orbital_spec, dtype=dtype, periodic=False, include_inactive=True)
    out0 = model(data)

    tol_rot = 1e-5 if dtype == torch.float32 else 1e-10
    tol_perm = 1e-7 if dtype == torch.float32 else 1e-12

    # 1. Global translation invariance
    shift = torch.tensor([1.7, -2.3, 0.9], dtype=dtype)
    data_t = {**data, "pos": data["pos"] + shift}
    out_t = model(data_t)
    scale_n = max(1.0, out0["node_features"].norm(dim=-1).max().item())
    scale_e = max(1.0, out0["edge_features"].norm(dim=-1).max().item())
    assert (out_t["node_features"] - out0["node_features"]).norm(dim=-1).max().item() < tol_rot * scale_n
    assert (out_t["edge_features"] - out0["edge_features"]).norm(dim=-1).max().item() < tol_rot * scale_e

    # 2. SO(3) rotation equivariance
    R = _random_so3(91, dtype)
    data_r = {**data, "pos": data["pos"] @ R.T}
    out_r = model(data_r)
    if not factorize:
        D_rme = RepresentationMatrix(model.orbital_spec.orbpair_irreps).from_matrix(R)
        act_rme = RepresentationAction(model.orbital_spec.orbpair_irreps)
        err_n = (out_r["node_features"] - act_rme(out0["node_features"], D_rme)).norm(dim=-1).max().item()
        err_e = (out_r["edge_features"] - act_rme(out0["edge_features"], D_rme)).norm(dim=-1).max().item()
        assert err_n < tol_rot * scale_n
        assert err_e < tol_rot * scale_e
    else:
        D_orb = _orbital_rotation_matrix(model.orbital_spec, R)
        for key in ("node_features", "edge_features"):
            H0 = unpack_upper_triangular_blocks(out0[key], model.orbital_spec, symmetrize=False)
            Hr = unpack_upper_triangular_blocks(out_r[key], model.orbital_spec, symmetrize=False)
            for i_idx, io in enumerate(model.orbital_spec.full_basis):
                si = model.orbital_spec.full_orbital_maps[io]
                Di = D_orb[si, si]
                for jo in model.orbital_spec.full_basis[i_idx:]:
                    sj = model.orbital_spec.full_orbital_maps[jo]
                    Dj = D_orb[sj, sj]
                    expected = torch.einsum("ab,nbc,dc->nad", Di, H0[:, si, sj], Dj)
                    ref_scale = max(1.0, expected.norm(dim=(-2, -1)).max().item())
                    err = (Hr[:, si, sj] - expected).norm(dim=(-2, -1)).max().item()
                    assert err < tol_rot * ref_scale, f"{key} {io}-{jo} SO(3) err={err}"

    # 3. Node permutation equivariance
    perm = torch.tensor([2, 0, 1, 5, 3, 4], dtype=torch.long)
    inv_perm = torch.argsort(perm)
    data_p = {
        **data,
        "pos": data["pos"][perm],
        "atom_types": data["atom_types"][perm],
        "atomic_numbers": data["atomic_numbers"][perm],
        "batch": data["batch"][perm],
        "edge_index": inv_perm[data["edge_index"]],
    }
    out_p = model(data_p)
    assert (out_p["node_features"] - out0["node_features"][perm]).norm(dim=-1).max().item() < tol_perm * scale_n
    assert (out_p["edge_features"] - out0["edge_features"]).norm(dim=-1).max().item() < tol_perm * scale_e


@pytest.mark.model
@pytest.mark.equivariance
def test_deeptb_e3_g_orbital_so3_equivariance():
    """高阶 f/g 轨道（L=8）整网 SO(3) 双轴旋转等变验证。"""
    dtype = torch.float64
    basis = {"La": "1s1p1d1f1g"}
    irreps_hidden = "2x0e + 1x1o + 1x2e + 1x3o + 1x4e + 1x5o + 1x6e + 1x7o + 1x8e"
    with default_dtype(dtype):
        torch.manual_seed(61)
        model = DeePTBE3(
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
            factorize=True,
        )
    data = _make_native_batched_graph(model.orbital_spec, dtype=dtype, include_inactive=False)
    out0 = model(data)
    R = _random_so3(109, dtype)
    out_r = model({**data, "pos": data["pos"] @ R.T})
    D_orb = _orbital_rotation_matrix(model.orbital_spec, R)
    for key in ("node_features", "edge_features"):
        H0 = unpack_upper_triangular_blocks(out0[key], model.orbital_spec, symmetrize=False)
        Hr = unpack_upper_triangular_blocks(out_r[key], model.orbital_spec, symmetrize=False)
        for i_idx, io in enumerate(model.orbital_spec.full_basis):
            si = model.orbital_spec.full_orbital_maps[io]
            Di = D_orb[si, si]
            for jo in model.orbital_spec.full_basis[i_idx:]:
                sj = model.orbital_spec.full_orbital_maps[jo]
                Dj = D_orb[sj, sj]
                expected = torch.einsum("ab,nbc,dc->nad", Di, H0[:, si, sj], Dj)
                assert (Hr[:, si, sj] - expected).norm(dim=(-2, -1)).max().item() < 1e-10


@pytest.mark.model
@pytest.mark.contract
@pytest.mark.parametrize("backbone", ["slem", "lem"])
def test_deeptb_e3_contracts_dtype_reload_and_inactive_edge_gradients(backbone):
    basis = {"H": "2s1p", "O": "2s2p1d"}
    irreps_hidden = "3x0e + 2x1o + 2x2e + 1x3o + 1x4e"
    with default_dtype(torch.float32):
        model = DeePTBE3(
            basis=basis,
            backbone=backbone,
            n_layers=2,
            n_radial_basis=5,
            r_max=5.0,
            irreps_hidden=irreps_hidden,
            avg_num_neighbors=2.0,
            env_embed_multiplicity=2,
            latent_channels=[6],
            latent_dim=6,
            tp_radial_emb=True,
            tp_radial_channels=[6],
        )

    # state_dict strict reload
    clone = DeePTBE3(
        basis=basis,
        backbone=backbone,
        n_layers=2,
        n_radial_basis=5,
        r_max=5.0,
        irreps_hidden=irreps_hidden,
        avg_num_neighbors=2.0,
        env_embed_multiplicity=2,
        latent_channels=[6],
        latent_dim=6,
        tp_radial_emb=True,
        tp_radial_channels=[6],
    )
    clone.load_state_dict(model.state_dict(), strict=True)

    # Migrate fp32 -> fp64 via .double() and verify zero-cutoff edge masking & finite gradients
    model = model.double()
    data = _make_native_batched_graph(model.orbital_spec, dtype=torch.float64, include_inactive=True)
    pos = data["pos"].clone().requires_grad_(True)
    data["pos"] = pos
    out = model(data)
    assert out["node_features"].dtype == torch.float64
    assert out["edge_features"].dtype == torch.float64

    inactive = ~out["edge_mask"]
    assert bool(inactive.any())
    assert torch.all(out["edge_features"][inactive] == 0.0)

    loss = out["node_features"].pow(2).sum() + out["edge_features"].pow(2).sum()
    loss.backward()
    assert torch.isfinite(pos.grad).all()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # Auto prepare when edge_index is omitted
    raw_data = {
        "pos": data["pos"].detach(),
        "atomic_numbers": data["atomic_numbers"],
        "batch": data["batch"],
    }
    out_auto = model(raw_data)
    assert "node_features" in out_auto and "edge_features" in out_auto


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("backbone", ["slem", "lem"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_deeptb_e3_torch_compile_cuda_fullgraph(backbone, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    device = torch.device("cuda")
    basis = {"H": "2s1p", "O": "2s2p1d"}
    irreps_hidden = "3x0e + 1x0o + 2x1e + 2x1o + 2x2e + 1x3o + 1x4e"
    with default_dtype(dtype):
        torch.manual_seed(123 if backbone == "slem" else 456)
        model = DeePTBE3(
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
            factorize=True,
        ).to(device)

    data = _make_native_batched_graph(
        model.orbital_spec, dtype=dtype, device=device, periodic=True, include_inactive=True
    )

    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    # Warmup
    with torch.no_grad():
        _ = compiled(data)

    # Eager vs compiled forward + backward
    pos_eager = data["pos"].detach().clone().requires_grad_(True)
    pos_comp = data["pos"].detach().clone().requires_grad_(True)
    model.zero_grad(set_to_none=True)
    out_eager = model({**data, "pos": pos_eager})
    loss_eager = out_eager["node_features"].pow(2).sum() + out_eager["edge_features"].pow(2).sum()
    loss_eager.backward()
    grads_eager = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    out_comp = compiled({**data, "pos": pos_comp})
    loss_comp = out_comp["node_features"].pow(2).sum() + out_comp["edge_features"].pow(2).sum()
    loss_comp.backward()
    grads_comp = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.grad is not None}

    tol = 1e-5 if dtype == torch.float32 else 1e-10
    rtol = 1e-4 if dtype == torch.float32 else 1e-8
    assert (out_comp["node_features"] - out_eager["node_features"]).norm(dim=-1).max().item() <= tol + rtol * out_eager["node_features"].norm(dim=-1).max().item()
    assert (out_comp["edge_features"] - out_eager["edge_features"]).norm(dim=-1).max().item() <= tol + rtol * out_eager["edge_features"].norm(dim=-1).max().item()
    assert (pos_comp.grad - pos_eager.grad).norm(dim=-1).max().item() <= tol + rtol * pos_eager.grad.norm(dim=-1).max().item()
    for name, g_e in grads_eager.items():
        g_c = grads_comp[name]
        assert (g_c - g_e).norm().item() <= tol + rtol * g_e.norm().item(), f"Compiled grad mismatch at {name}"
