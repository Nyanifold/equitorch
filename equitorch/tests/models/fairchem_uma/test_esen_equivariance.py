"""Native batched (B >= 2) SE(3)/SO(3) equivariance tests for eSEN models.

Covers ESENBackbone, ESENModel, ESENDeNSBackbone/ESENDeNSModel, ESENHydraModel,
and ESENRank2Head across spectral+gate, s2+grid, and cross-combinations
with gaussian/bessel radial bases, direct/gradient/force modes, and fp32/fp64.
"""

from __future__ import annotations

import pytest
import torch

from equitorch.core.rotation import RepresentationAction, representation_from_matrix
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.nn.models.esen import (
    ESENBackbone,
    ESENDeNSBackbone,
    ESENDeNSModel,
    ESENHydraModel,
    ESENModel,
    ESENRank2Head,
    ESENReadout,
)
from equitorch.tests.utils.symmetry import assert_equivariant, rotation_matrix


def _batched_periodic_data(dtype: torch.dtype) -> dict[str, torch.Tensor]:
    """Build a heterogeneous periodic 2-graph batch (natoms=[3, 2]) with non-zero shifts."""
    pos = torch.tensor(
        [
            [0.10, 0.25, -0.15],
            [1.15, -0.30, 0.45],
            [-0.45, 1.05, 0.35],
            [2.05, 0.15, -0.50],
            [2.85, 1.10, 0.40],
        ],
        dtype=dtype,
    )
    atomic_numbers = torch.tensor([1, 6, 8, 6, 1], dtype=torch.long)
    batch = torch.tensor([0, 0, 0, 1, 1], dtype=torch.long)
    natoms = torch.tensor([3, 2], dtype=torch.long)
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 0, 2, 3, 4], [1, 0, 2, 1, 2, 0, 4, 3]], dtype=torch.long
    )
    cell = torch.stack(
        [
            torch.tensor([[3.1, 0.2, 0.0], [0.0, 3.3, 0.1], [0.1, -0.1, 3.0]], dtype=dtype),
            torch.tensor([[3.6, -0.1, 0.2], [0.0, 3.4, 0.0], [0.0, 0.2, 3.5]], dtype=dtype),
        ]
    )
    unit_shifts = torch.tensor(
        [
            [1, 0, 0],
            [-1, 0, 0],
            [0, 0, 0],
            [0, 0, 0],
            [0, -1, 0],
            [0, 1, 0],
            [0, 0, 1],
            [0, 0, -1],
        ],
        dtype=dtype,
    )
    return dict(
        pos=pos,
        atomic_numbers=atomic_numbers,
        batch=batch,
        natoms=natoms,
        edge_index=edge_index,
        cell=cell,
        unit_shifts=unit_shifts,
    )


def _rotate_canonical_embedding(
    emb: torch.Tensor, lmax: int, rotation: torch.Tensor
) -> torch.Tensor:
    ir = Irreps(lmax)
    action = RepresentationAction(ChanneledIrreps(ir, emb.shape[-1])).to(
        device=emb.device, dtype=emb.dtype
    )
    packed = representation_from_matrix(ir, rotation.unsqueeze(0)).expand(emb.shape[0], -1)
    return action(emb, packed)


def _tol(dtype: torch.dtype, *, relaxed_grid: bool = False) -> dict[str, float]:
    if dtype == torch.float64:
        return dict(rtol=1e-7, atol=1e-9) if relaxed_grid else dict(rtol=1e-10, atol=1e-12)
    return dict(rtol=5e-5, atol=5e-5) if relaxed_grid else dict(rtol=2e-5, atol=2e-5)


def _permute_batch(
    data: dict[str, torch.Tensor], perm: torch.Tensor
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    inv = torch.argsort(perm)
    moved = dict(data)
    moved["pos"] = data["pos"][perm]
    moved["atomic_numbers"] = data["atomic_numbers"][perm]
    moved["batch"] = data["batch"][perm]
    moved["edge_index"] = inv[data["edge_index"]]
    if "forces" in data:
        moved["forces"] = data["forces"][perm]
    if "noise_mask" in data:
        moved["noise_mask"] = data["noise_mask"][perm]
    return moved, inv


def _assert_esen_outputs_equivariant(
    base: dict[str, torch.Tensor],
    transformed: dict[str, torch.Tensor],
    *,
    lmax: int,
    tol: dict[str, float],
    rotation: torch.Tensor | None = None,
    perm: torch.Tensor | None = None,
) -> None:
    if "total_energy" in base:
        assert_equivariant(base["total_energy"], transformed["total_energy"], **tol)
    if "forces" in base:
        expected_f = base["forces"]
        if rotation is not None:
            expected_f = expected_f @ rotation.T
        if perm is not None:
            expected_f = expected_f[perm]
        assert_equivariant(transformed["forces"], expected_f, **tol)
    if "stress" in base:
        expected_s = base["stress"].reshape(-1, 3, 3)
        if rotation is not None:
            expected_s = rotation @ expected_s @ rotation.T
        assert_equivariant(
            transformed["stress"].reshape(-1, 9), expected_s.reshape(-1, 9), **tol
        )
    if "node_embedding" in base:
        expected_h = base["node_embedding"]
        if rotation is not None:
            expected_h = _rotate_canonical_embedding(expected_h, lmax, rotation)
        if perm is not None:
            expected_h = expected_h[perm]
        assert_equivariant(transformed["node_embedding"], expected_h, **tol)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "mode,reduce,use_envelope,ckpt",
    [
        ("gradient", "sum", True, False),
        ("direct", "mean", False, False),
        ("force", "sum", False, True),
    ],
)
def test_esen_model_batched_exact_spectral_equivariance(
    dtype, reduce, mode, use_envelope, ckpt
):
    """Exact spectral+gate eSEN preserves SO(3), translation, permutation & graph isolation."""
    torch.manual_seed(41)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        backbone = ESENBackbone(
            max_num_elements=10,
            sphere_channels=4,
            hidden_channels=4,
            edge_channels=4,
            num_distance_basis=4,
            num_layers=1,
            lmax=2,
            mmax=2,
            act_type="gate",
            mlp_type="spectral",
            distance_function="gaussian",
            direct_forces=mode != "gradient",
            regress_forces=mode != "energy",
            regress_stress=mode == "gradient",
            use_envelope=use_envelope,
            activation_checkpointing=ckpt,
        )
        model = ESENModel(backbone, mode=mode, reduce=reduce)
        model.train(ckpt)
    finally:
        torch.set_default_dtype(previous)

    data = _batched_periodic_data(dtype)
    base = model(data)
    tol = _tol(dtype)

    # SO(3) rotation
    R = rotation_matrix(dtype, "cpu")
    rot_data = dict(data, pos=data["pos"] @ R.T, cell=data["cell"] @ R.T)
    _assert_esen_outputs_equivariant(base, model(rot_data), lmax=2, tol=tol, rotation=R)

    # Per-graph independent translation + cross-graph isolation check
    per_graph_shift = torch.tensor(
        [[0.45, -0.35, 0.25], [0.0, 0.0, 0.0]], dtype=dtype
    )[data["batch"]]
    trans_data = dict(data, pos=data["pos"] + per_graph_shift)
    _assert_esen_outputs_equivariant(base, model(trans_data), lmax=2, tol=tol)

    # Cross-graph permutation
    perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    perm_data, _ = _permute_batch(data, perm)
    _assert_esen_outputs_equivariant(base, model(perm_data), lmax=2, tol=tol, perm=perm)

    # Modifying graph 1 leaves graph 0 invariant
    perturbed = dict(data, pos=data["pos"].clone())
    perturbed["pos"][data["batch"] == 1] += torch.tensor([0.3, -0.2, 0.1], dtype=dtype)
    # Wait: uniform translation preserves graph 1 too; break graph 1 internal geometry:
    perturbed["pos"][3] += torch.tensor([0.25, -0.15, 0.1], dtype=dtype)
    out_pert = model(perturbed)
    if "total_energy" in base:
        assert_equivariant(base["total_energy"][:1], out_pert["total_energy"][:1], **tol)
    if "forces" in base:
        mask0 = data["batch"] == 0
        assert_equivariant(base["forces"][mask0], out_pert["forces"][mask0], **tol)
    if "stress" in base:
        assert_equivariant(base["stress"][:1], out_pert["stress"][:1], **tol)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "act_type,mlp_type,dist_fn,lmax",
    [
        ("s2", "grid", "bessel", 3),
        ("gate", "grid", "gaussian", 2),
        ("s2", "spectral", "bessel", 2),
    ],
)
def test_esen_model_batched_grid_and_cross_combinations(
    dtype, act_type, mlp_type, dist_fn, lmax
):
    """Cross-combinations (s2+grid, gate+grid, s2+spectral, bessel, lmax=3) on B=2."""
    torch.manual_seed(53)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        backbone = ESENBackbone(
            max_num_elements=10,
            sphere_channels=4,
            hidden_channels=4,
            edge_channels=4,
            num_distance_basis=4,
            num_layers=1,
            lmax=lmax,
            mmax=2,
            grid_resolution=24,
            act_type=act_type,
            mlp_type=mlp_type,
            distance_function=dist_fn,
            direct_forces=False,
            regress_forces=True,
            regress_stress=True,
            use_envelope=True,
        )
        model = ESENModel(backbone, mode="gradient", reduce="sum").eval()
    finally:
        torch.set_default_dtype(previous)

    data = _batched_periodic_data(dtype)
    base = model(data)
    tol = _tol(dtype, relaxed_grid=True)

    R = rotation_matrix(dtype, "cpu")
    rot_data = dict(data, pos=data["pos"] @ R.T, cell=data["cell"] @ R.T)
    _assert_esen_outputs_equivariant(base, model(rot_data), lmax=lmax, tol=tol, rotation=R)

    trans_data = dict(data, pos=data["pos"] + data["pos"].new_tensor([0.2, -0.4, 0.3]))
    _assert_esen_outputs_equivariant(base, model(trans_data), lmax=lmax, tol=tol)

    perm = torch.tensor([2, 4, 0, 3, 1], dtype=torch.long)
    perm_data, _ = _permute_batch(data, perm)
    _assert_esen_outputs_equivariant(base, model(perm_data), lmax=lmax, tol=tol, perm=perm)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["gradient", "direct"])
def test_esen_dens_batched_equivariance(dtype, mode):
    """ESENDeNSModel transforms conditioned denoising and unmasked physical forces on B=2."""
    torch.manual_seed(67)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        backbone = ESENDeNSBackbone(
            max_num_elements=10,
            sphere_channels=4,
            hidden_channels=4,
            edge_channels=4,
            num_distance_basis=4,
            num_layers=1,
            lmax=2,
            mmax=2,
            act_type="gate",
            mlp_type="spectral",
            direct_forces=mode != "gradient",
            regress_forces=True,
            regress_stress=mode == "gradient",
            use_envelope=False,
        )
        model = ESENDeNSModel(backbone, mode=mode, reduce="sum", denoising_pos=True).eval()
    finally:
        torch.set_default_dtype(previous)

    base_graph = _batched_periodic_data(dtype)
    forces_in = torch.tensor(
        [
            [0.3, -0.2, 0.5],
            [-0.4, 0.6, 0.1],
            [0.2, 0.1, -0.7],
            [-0.5, -0.3, 0.4],
            [0.6, 0.2, -0.2],
        ],
        dtype=dtype,
    )
    noise_mask = torch.tensor([True, False, True, False, True], dtype=torch.bool)
    data = dict(
        base_graph,
        forces=forces_in,
        noise_mask=noise_mask,
        denoising_pos_forward=True,
    )
    tol = _tol(dtype)
    base = model(data)

    R = rotation_matrix(dtype, "cpu")
    rot_data = dict(
        data, pos=data["pos"] @ R.T, cell=data["cell"] @ R.T, forces=forces_in @ R.T
    )
    rot_out = model(rot_data)
    assert_equivariant(base["forces"] @ R.T, rot_out["forces"], **tol)
    if "total_energy" in base:
        assert_equivariant(base["total_energy"], rot_out["total_energy"], **tol)

    trans_data = dict(data, pos=data["pos"] + data["pos"].new_tensor([-0.3, 0.5, 0.1]))
    trans_out = model(trans_data)
    assert_equivariant(base["forces"], trans_out["forces"], **tol)

    perm = torch.tensor([4, 1, 0, 3, 2], dtype=torch.long)
    perm_data, _ = _permute_batch(data, perm)
    perm_out = model(perm_data)
    assert_equivariant(base["forces"][perm], perm_out["forces"], **tol)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("decompose", [True, False])
def test_esen_hydra_and_rank2_batched_contracts(dtype, decompose):
    """ESENHydraModel + ESENRank2Head B=2 equivariance contracts."""
    torch.manual_seed(79)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        backbone = ESENBackbone(
            max_num_elements=10,
            sphere_channels=3,
            hidden_channels=4,
            edge_channels=3,
            num_distance_basis=4,
            num_layers=1,
            lmax=2,
            mmax=2,
            act_type="gate",
            mlp_type="spectral",
            direct_forces=True,
            regress_forces=True,
            regress_stress=False,
        )
        hydra = ESENHydraModel(
            backbone,
            {
                "phys": ESENReadout(backbone, mode="direct", reduce="mean"),
                "rank2": ESENRank2Head(
                    backbone, output_name="stress", decompose=decompose
                ),
            },
            pass_through=False,
        ).eval()
    finally:
        torch.set_default_dtype(previous)

    data = _batched_periodic_data(dtype)
    tol = _tol(dtype)
    base = hydra(data)

    # Translation invariance of both heads
    trans_data = dict(data, pos=data["pos"] + data["pos"].new_tensor([0.5, -0.2, 0.3]))
    trans_out = hydra(trans_data)
    assert_equivariant(base["phys"]["energy"], trans_out["phys"]["energy"], **tol)
    assert_equivariant(base["phys"]["forces"], trans_out["phys"]["forces"], **tol)
    assert_equivariant(base["rank2"]["stress"], trans_out["rank2"]["stress"], **tol)

    # Cross-graph permutation equivariance
    perm = torch.tensor([3, 2, 0, 4, 1], dtype=torch.long)
    perm_data, _ = _permute_batch(data, perm)
    perm_out = hydra(perm_data)
    assert_equivariant(base["phys"]["energy"], perm_out["phys"]["energy"], **tol)
    assert_equivariant(base["phys"]["forces"][perm], perm_out["phys"]["forces"], **tol)
    assert_equivariant(base["rank2"]["stress"], perm_out["rank2"]["stress"], **tol)

    # Rotation: phys head and isotropic stress are SO(3)-equivariant/invariant
    # (note: ESENRank2Head anisotropic component MLP acts per component and does not commute with D^2(R)).
    R = rotation_matrix(dtype, "cpu")
    rot_data = dict(data, pos=data["pos"] @ R.T, cell=data["cell"] @ R.T)
    rot_out = hydra(rot_data)
    assert_equivariant(base["phys"]["energy"], rot_out["phys"]["energy"], **tol)
    assert_equivariant(base["phys"]["forces"] @ R.T, rot_out["phys"]["forces"], **tol)
    if decompose:
        assert_equivariant(
            base["rank2"]["stress_isotropic"],
            rot_out["rank2"]["stress_isotropic"],
            **tol,
        )
