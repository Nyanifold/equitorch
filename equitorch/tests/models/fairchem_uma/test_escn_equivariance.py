"""Native batched (B >= 2) SE(3)/SO(3) equivariance tests for eSCN models.

Covers ESCNBackbone (single- and multi-resolution, multiple distance bases,
activation checkpointing), ESCN, and ESCNHydra across fp32 and fp64.
"""

from __future__ import annotations

import pytest
import torch

from equitorch.core.rotation import RepresentationAction, representation_from_matrix
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.nn.models.escn import (
    ESCN,
    ESCNBackbone,
    ESCNEnergyHead,
    ESCNForceHead,
    ESCNHydra,
)
from equitorch.nn.models.fairchem.common import global_basis_matrix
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


def _rotate_escn_node_embedding(
    backbone: ESCNBackbone, emb: torch.Tensor, rotation: torch.Tensor
) -> torch.Tensor:
    """Rotate ESCNBackbone multi-resolution cyclic global coefficients."""
    chunks = []
    offset = 0
    reordered = emb.index_select(1, backbone.grids.full_to_resolution)
    for lmax in backbone.lmax_list:
        width = (lmax + 1) ** 2
        basis = global_basis_matrix(lmax).to(dtype=emb.dtype, device=emb.device)
        ir = Irreps(lmax)
        action = RepresentationAction(ChanneledIrreps(ir, emb.shape[-1])).to(
            dtype=emb.dtype, device=emb.device
        )
        packed = representation_from_matrix(ir, rotation.unsqueeze(0)).expand(
            emb.shape[0], -1
        )
        part = reordered[:, offset : offset + width]
        canonical = torch.einsum("ab,nbc->nac", basis.T, part)
        rotated_canon = action(canonical, packed)
        chunks.append(torch.einsum("ab,nbc->nac", basis, rotated_canon))
        offset += width
    return torch.cat(chunks, dim=1).index_select(1, backbone.grids.full_to_canonical)


def _exact_tol(dtype: torch.dtype) -> dict[str, float]:
    if dtype == torch.float64:
        return dict(rtol=1e-10, atol=1e-12)
    return dict(rtol=2e-5, atol=2e-5)


def _head_rot_tol(dtype: torch.dtype) -> dict[str, float]:
    # ESCNEnergyHead/ForceHead sample discrete Fibonacci sphere points; 512 points
    # converge to ~3e-7 in fp64 (exact backbone equivariance is verified at 1e-10).
    if dtype == torch.float64:
        return dict(rtol=1e-6, atol=1e-6)
    return dict(rtol=2e-5, atol=2e-5)


def _permute_batch(data: dict[str, torch.Tensor], perm: torch.Tensor) -> dict[str, torch.Tensor]:
    inv = torch.argsort(perm)
    moved = dict(data)
    moved["pos"] = data["pos"][perm]
    moved["atomic_numbers"] = data["atomic_numbers"][perm]
    moved["batch"] = data["batch"][perm]
    moved["edge_index"] = inv[data["edge_index"]]
    return moved


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize(
    "lmax_list,mmax_list,dist_fn,ckpt",
    [
        ((2,), (2,), "gaussian", False),
        ((3, 1), (2, 0), "silu", True),
        ((2,), (1,), "linearsigmoid", False),
    ],
)
def test_escn_backbone_batched_equivariance(dtype, lmax_list, mmax_list, dist_fn, ckpt):
    """ESCNBackbone exact SO(3), translation, permutation & batch isolation on B=2."""
    torch.manual_seed(111)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        backbone = ESCNBackbone(
            num_layers=2,
            lmax_list=lmax_list,
            mmax_list=mmax_list,
            sphere_channels=3,
            hidden_channels=4,
            edge_channels=4,
            max_num_elements=10,
            cutoff=4.0,
            distance_function=dist_fn,
            distance_resolution=0.5,
            num_sphere_samples=64,
            resolution=24,
            activation_checkpoint=ckpt,
        )
        backbone.train(ckpt)
    finally:
        torch.set_default_dtype(previous)

    data = _batched_periodic_data(dtype)
    tol = _exact_tol(dtype)
    base = backbone(data)

    # SO(3) rotation on spherical node_embedding
    R = rotation_matrix(dtype, "cpu")
    rot_data = dict(data, pos=data["pos"] @ R.T, cell=data["cell"] @ R.T)
    rot_out = backbone(rot_data)
    expected_emb = _rotate_escn_node_embedding(backbone, base["node_embedding"], R)
    assert_equivariant(rot_out["node_embedding"], expected_emb, **tol)

    # Independent per-graph translation invariance
    per_graph_shift = torch.tensor(
        [[0.4, -0.3, 0.2], [0.0, 0.0, 0.0]], dtype=dtype
    )[data["batch"]]
    trans_out = backbone(dict(data, pos=data["pos"] + per_graph_shift))
    assert_equivariant(trans_out["node_embedding"], base["node_embedding"], **tol)
    assert_equivariant(trans_out["sphere_values"], base["sphere_values"], **tol)

    # Cross-graph permutation equivariance
    perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    perm_out = backbone(_permute_batch(data, perm))
    assert_equivariant(perm_out["node_embedding"], base["node_embedding"][perm], **tol)

    # Modifying graph 1 leaves graph 0 untouched
    perturbed = dict(data, pos=data["pos"].clone())
    perturbed["pos"][3] += torch.tensor([0.25, -0.2, 0.15], dtype=dtype)
    pert_out = backbone(perturbed)
    mask0 = data["batch"] == 0
    assert_equivariant(pert_out["node_embedding"][mask0], base["node_embedding"][mask0], **tol)


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("variant", ["escn", "hydra_mean"])
def test_escn_model_and_hydra_batched_equivariance(dtype, variant):
    """End-to-end ESCN and ESCNHydra SE(3)/SO(3) equivariance on heterogeneous B=2 batch."""
    torch.manual_seed(131)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        backbone = ESCNBackbone(
            num_layers=2,
            lmax_list=(2, 1),
            mmax_list=(2, 1),
            sphere_channels=3,
            hidden_channels=4,
            edge_channels=4,
            max_num_elements=10,
            cutoff=4.0,
            distance_function="gaussian",
            distance_resolution=0.5,
            num_sphere_samples=512,
        )
        if variant == "escn":
            model = ESCN(backbone, regress_forces=True).eval()
        else:
            model = ESCNHydra(
                backbone,
                {
                    "energy": ESCNEnergyHead(backbone.sphere_channels_all, reduce="mean"),
                    "force": ESCNForceHead(backbone.sphere_channels_all),
                },
                pass_through_head_outputs=True,
            ).eval()
    finally:
        torch.set_default_dtype(previous)

    data = _batched_periodic_data(dtype)
    exact = _exact_tol(dtype)
    rot_tol = _head_rot_tol(dtype)
    base = model(data)

    # Exact translation invariance
    trans_out = model(dict(data, pos=data["pos"] + data["pos"].new_tensor([0.5, -0.3, 0.2])))
    assert_equivariant(trans_out["energy"], base["energy"], **exact)
    assert_equivariant(trans_out["forces"], base["forces"], **exact)

    # Exact cross-graph permutation equivariance
    perm = torch.tensor([4, 0, 3, 2, 1], dtype=torch.long)
    perm_out = model(_permute_batch(data, perm))
    assert_equivariant(perm_out["energy"], base["energy"], **exact)
    assert_equivariant(perm_out["forces"], base["forces"][perm], **exact)

    # SO(3) rotation equivariance of energy & forces
    R = rotation_matrix(dtype, "cpu")
    rot_out = model(dict(data, pos=data["pos"] @ R.T, cell=data["cell"] @ R.T))
    assert_equivariant(rot_out["energy"], base["energy"], **rot_tol)
    assert_equivariant(rot_out["forces"], base["forces"] @ R.T, **rot_tol)
