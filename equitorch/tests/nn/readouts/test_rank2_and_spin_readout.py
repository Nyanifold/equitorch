"""Tests for equitorch/processing/packing.py, prepare_edge_domain, and Rank2TensorReadout/PairMatrixReadout."""

import pytest
import torch
from equitorch.irreps import Irrep
from equitorch.irreps import Irreps
from equitorch.nn import PairMatrixReadout
from equitorch.nn import Rank2TensorReadout
from equitorch.processing import prepare_edge_domain
from equitorch.processing import spin_matrix_to_irreps
from equitorch.processing import irreps_to_spin_matrix
from equitorch.tests.utils import symmetry

@pytest.mark.equivariance
def test_rank2_and_pair_matrix_readout_equivariance():
    torch.manual_seed(4)
    ir_in = Irreps("6x0e+6x1e+6x2e")
    vec = Irrep(1, -1)
    readout = Rank2TensorReadout(
        ir_in, vec, symmetry="sym", axis_order="cartesian", dtype=torch.float64
    )
    x = torch.randn(5, ir_in.dim, dtype=torch.float64)
    mat = readout(x)
    assert mat.shape == (5, 3, 3)
    assert torch.allclose(mat, mat.transpose(-1, -2))

    # O(3) equivariance in cartesian basis: T(R x) == R T(x) R^T
    R_proper = symmetry.rotation_matrix(dtype=torch.float64)
    for improper in (False, True):
        R_cart = -R_proper if improper else R_proper
        x_rot = symmetry.rotate_features(x, ir_in, improper=improper, element=0)
        mat_rot = readout(x_rot)
        expected = R_cart @ mat @ R_cart.T
        assert torch.allclose(mat_rot, expected, atol=1e-11)

    # PairMatrixReadout for 3x3 Hessian with dense assembly & pair_symmetry
    onsite_mod = Rank2TensorReadout(ir_in, vec, dtype=torch.float64)
    offsite_mod = Rank2TensorReadout(ir_in, vec, dtype=torch.float64)
    pair_ro = PairMatrixReadout(
        onsite_mod, offsite_mod, pair_symmetry="symmetric", assemble_dense=True
    )
    n = 3
    data = prepare_edge_domain(
        {"pos": torch.randn(n, 3, dtype=torch.float64), "atomic_numbers": torch.tensor([1, 6, 8])},
        edge_index_key="pair_index",
        shifts_key=None,
        reverse_key="pair_reverse",
        complete=True,
    )
    nodes = torch.randn(n, ir_in.dim, dtype=torch.float64)
    pairs = torch.randn(data["pair_index"].shape[1], ir_in.dim, dtype=torch.float64)
    res = pair_ro(nodes, pairs, data)
    dense = res["dense_matrix"]
    assert dense.shape == (n, n, 3, 3)
    # Full 3N x 3N Hessian is symmetric
    hess = dense.permute(0, 2, 1, 3).reshape(3 * n, 3 * n)
    assert torch.allclose(hess, hess.T)


@pytest.mark.equivariance
def test_spin_matrix_to_irreps_roundtrip_and_readout_parity():
    from equitorch.nn import OperatorBlockReadout

    torch.manual_seed(5)
    H = torch.complex(
        torch.randn(4, 10, 10, dtype=torch.float64),
        torch.randn(4, 10, 10, dtype=torch.float64),
    )
    real, imag = spin_matrix_to_irreps(H)
    assert real.shape == (4, 5, 5, 4) and imag.shape == (4, 5, 5, 4)
    H_rec = irreps_to_spin_matrix(real, imag)
    assert torch.allclose(H_rec, H, atol=1e-12)
    # Isometry: ||H||_F^2 == 2 * (||real||_F^2 + ||imag||_F^2)
    assert torch.allclose(
        H.abs().square().sum(dim=(-2, -1)),
        2.0 * (real.square().sum(dim=(-3, -2, -1)) + imag.square().sum(dim=(-3, -2, -1))),
    )

    # Parity with OperatorBlockReadout(spinful=True)
    ro = OperatorBlockReadout("2x0+2x1+2x2+2x3", "2x0+2x1+2x2+2x3", {1: "1x0", 6: "1x0+1x1"}, spinful=True).double()
    data = {
        "atomic_numbers": torch.tensor([1, 6]),
        "pair_index": torch.tensor([[0, 1], [1, 0]]),
        "pair_reverse": torch.tensor([1, 0]),
        "pair_shifts": torch.zeros(2, 3),
    }
    out = ro(torch.randn(2, 32, dtype=torch.float64), torch.randn(2, 32, dtype=torch.float64), data)
    on_r, on_i = spin_matrix_to_irreps(out["onsite_blocks"])
    off_r, off_i = spin_matrix_to_irreps(out["offsite_blocks"])
    assert torch.allclose(irreps_to_spin_matrix(on_r, on_i), out["onsite_blocks"], atol=1e-12)
    assert torch.allclose(irreps_to_spin_matrix(off_r, off_i), out["offsite_blocks"], atol=1e-12)

    # Rectangular orbital blocks (O_L != O_R)
    H_rect = torch.complex(
        torch.randn(3, 6, 10, dtype=torch.float64),
        torch.randn(3, 6, 10, dtype=torch.float64),
    )
    rr, ri = spin_matrix_to_irreps(H_rect)
    assert rr.shape == (3, 3, 5, 4) and ri.shape == (3, 3, 5, 4)
    assert torch.allclose(irreps_to_spin_matrix(rr, ri), H_rect, atol=1e-12)
    assert torch.allclose(
        H_rect.abs().square().sum(dim=(-2, -1)),
        2.0 * (rr.square().sum(dim=(-3, -2, -1)) + ri.square().sum(dim=(-3, -2, -1))),
    )

