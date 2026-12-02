"""GGNN EquFlash 整网对拍（能量 / 力 / 应力）。"""

from __future__ import annotations

import pytest
import torch

from equitorch.convert.models.ggnn import convert_weights, convert_atomic_data
from equitorch.convert.base.verification import compare_tensor
from equitorch.nn.models.ggnn import EquFlash
from equitorch.tests.utils.ggnn import build_reference_equflash


from equitorch.tests.utils.ggnn_model_helpers import (
    _cfg as _cfg,
    _data as _data,
)

@pytest.mark.model
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize(
    "parity, backend",
    [
        (True, "e3nn"),
        (False, "e3nn"),
        pytest.param(
            False,
            "cueq",
            marks=pytest.mark.skipif(
                not torch.cuda.is_available(), reason="Source cuEq requires CUDA"
            ),
        ),
    ],
)
def test_equflash_model_parity(parity, backend):
    torch.manual_seed(0)
    cfg = _cfg()
    cfg["is_parity"] = parity
    cfg["conv_kwargs"]["conv_type"] = backend
    ref = build_reference_equflash(cfg)
    eq = EquFlash(cfg)
    assert eq.edge_embedding.spherical.irreps_out.has_parity == parity
    assert all(value.has_parity == parity for value in eq.irreps_manual)
    device = "cuda" if backend == "cueq" else "cpu"
    ref, eq = ref.to(device), eq.to(device)
    report = convert_weights(ref, eq)
    assert report.complete

    data = {key: value.to(device) for key, value in _data().items()}
    ref_out = ref({k: v.clone() for k, v in data.items()})
    eq_out = eq(
        convert_atomic_data(
            {k: v.clone() for k, v in data.items()},
            species=eq.node_embedding.species,
        )
    )
    for key in ref_out:
        compare_tensor(
            ref_out[key],
            eq_out[key],
            representation_axes=(-1,) if key in ("forces", "stress") else (),
            atol=1e-5,
            rtol=1e-5,
            name=key,
        )


@pytest.mark.model
@pytest.mark.parity
def test_equflash_model_parity_multi_layer_lmax3():
    torch.manual_seed(1)
    cfg = _cfg(num_layers=3, lmax=3, channel=6)
    ref = build_reference_equflash(cfg)
    eq = EquFlash(cfg)
    report = convert_weights(ref, eq)
    assert report.complete

    data = _data()
    ref_out = ref({k: v.clone() for k, v in data.items()})
    eq_out = eq(convert_atomic_data({k: v.clone() for k, v in data.items()},species=eq.node_embedding.species))
    for key in ref_out:
        assert torch.allclose(ref_out[key], eq_out[key], atol=1e-5, rtol=1e-5), key


@pytest.mark.model
@pytest.mark.parity
def test_equflash_model_parity_batched():
    torch.manual_seed(2)
    cfg = _cfg()
    ref = build_reference_equflash(cfg)
    eq = EquFlash(cfg)
    report = convert_weights(ref, eq)
    assert report.complete

    data = {
        "atomic_numbers": torch.tensor([1, 6, 7, 1, 8, 6]),
        "pos": torch.randn(6, 3),
        "edge_vec": torch.randn(20, 3),
        "edge_index": torch.randint(0, 6, (2, 20)),
        "batch": torch.tensor([0, 0, 0, 1, 1, 1]),
        "natoms": torch.tensor([3, 3]),
        "cell": torch.eye(3).repeat(2, 1, 1),
    }
    ref_out = ref({k: v.clone() for k, v in data.items()})
    eq_out = eq(convert_atomic_data({k: v.clone() for k, v in data.items()},species=eq.node_embedding.species))
    for key in ref_out:
        assert torch.allclose(ref_out[key], eq_out[key], atol=1e-5, rtol=1e-5), key


@pytest.mark.model
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("is_parity", [True, False])
def test_equflash_batched_equivariance(dtype, is_parity):
    """Non-projected EquFlash O(3)/SO(3), translation, permutation & isolation on B=2."""
    from equitorch.tests.utils.allegro import default_dtype
    from equitorch.tests.utils.symmetry import assert_equivariant, rotation_matrix

    torch.manual_seed(211)
    cfg = _cfg(num_layers=2, lmax=2, channel=4)
    cfg["is_parity"] = is_parity
    with default_dtype(dtype):
        model = EquFlash(cfg).eval()

    pos = torch.tensor(
        [
            [0.0, 0.1, 0.0],
            [0.9, -0.2, 0.3],
            [-0.3, 0.8, -0.4],
            [2.0, 0.2, -0.1],
            [2.7, 0.9, 0.5],
        ],
        dtype=dtype,
    )
    edge_index = torch.tensor(
        [[0, 1, 1, 2, 0, 2, 3, 4], [1, 0, 2, 1, 2, 0, 4, 3]], dtype=torch.long
    )
    edge_vec = pos[edge_index[0]] - pos[edge_index[1]]
    raw = {
        "atomic_numbers": torch.tensor([1, 6, 8, 7, 1], dtype=torch.long),
        "pos": pos,
        "edge_vec": edge_vec,
        "edge_index": edge_index,
        "batch": torch.tensor([0, 0, 0, 1, 1], dtype=torch.long),
        "natoms": torch.tensor([3, 2], dtype=torch.long),
        "cell": torch.stack(
            [
                torch.tensor([[3.1, 0.2, 0.0], [0.0, 3.2, 0.1], [0.1, 0.0, 3.0]], dtype=dtype),
                torch.tensor([[3.5, 0.0, 0.2], [-0.1, 3.4, 0.0], [0.0, 0.1, 3.3]], dtype=dtype),
            ]
        ),
    }
    data = convert_atomic_data(raw, species=model.node_embedding.species)
    tol = dict(rtol=1e-10, atol=1e-12) if dtype == torch.float64 else dict(rtol=2e-5, atol=2e-5)
    base = model(dict(data))

    for improper in (False, True) if is_parity else (False,):
        R = rotation_matrix(dtype, "cpu") * (-1 if improper else 1)
        moved = dict(
            data,
            pos=data["pos"] @ R.T,
            edge_vec=data["edge_vec"] @ R.T,
            cell=data["cell"] @ R.T,
        )
        if improper:
            moved["cell"] = moved["cell"][:, [1, 0, 2]]
        out_r = model(moved)
        assert_equivariant(out_r["energy"], base["energy"], **tol)
        assert_equivariant(out_r["atomic_energy"], base["atomic_energy"], **tol)
        assert_equivariant(out_r["forces"], base["forces"] @ R.T, **tol)
        expected_stress = (R @ base["stress"].reshape(-1, 3, 3) @ R.T).reshape(-1, 9)
        assert_equivariant(out_r["stress"], expected_stress, **tol)

    # Translation invariance (edge_vec unchanged; global pos translated)
    out_t = model(dict(data, pos=data["pos"] + data["pos"].new_tensor([0.4, -0.3, 0.2])))
    for key in ("energy", "atomic_energy", "forces", "stress"):
        assert_equivariant(out_t[key], base[key], **tol)

    # Cross-graph permutation equivariance
    perm = torch.tensor([3, 1, 4, 0, 2], dtype=torch.long)
    inv = torch.argsort(perm)
    perm_data = dict(
        data,
        atomic_numbers=data["atomic_numbers"][perm],
        atom_types=data["atom_types"][perm],
        pos=data["pos"][perm],
        batch=data["batch"][perm],
        edge_index=inv[data["edge_index"]],
    )
    out_p = model(perm_data)
    assert_equivariant(out_p["energy"], base["energy"], **tol)
    assert_equivariant(out_p["atomic_energy"], base["atomic_energy"][perm], **tol)
    assert_equivariant(out_p["forces"], base["forces"][perm], **tol)
    assert_equivariant(out_p["stress"], base["stress"], **tol)

    # Perturbing graph 1 leaves graph 0 outputs unchanged
    pert = dict(data, edge_vec=data["edge_vec"].clone())
    pert["edge_vec"][6:] *= 1.15
    out_pert = model(pert)
    mask0 = data["batch"] == 0
    assert_equivariant(out_pert["energy"][:1], base["energy"][:1], **tol)
    assert_equivariant(out_pert["forces"][mask0], base["forces"][mask0], **tol)
    assert_equivariant(out_pert["stress"][:1], base["stress"][:1], **tol)
