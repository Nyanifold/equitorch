"""Tests for equitorch/processing/packing.py, prepare_edge_domain, and Rank2TensorReadout/PairMatrixReadout."""

import pytest
import torch
from equitorch.core.scatter import ScatterSum
from equitorch.processing import block_tensor_indices
from equitorch.processing import pack_block_tensor
from equitorch.processing import pack_pair_matrix
from equitorch.processing import pair_matrix_indices
from equitorch.processing import prepare_edge_domain
from equitorch.processing import reverse_edge_rows
from equitorch.processing import unpack_block_tensor
from equitorch.processing import unpack_pair_matrix

@pytest.mark.unit
def test_pack_unpack_roundtrip_projection_adjoint_and_zero_copy():
    torch.manual_seed(0)
    B, d1, d2 = 4, 5, 6
    x = torch.randn(B, d1, d2, dtype=torch.float64, requires_grad=True)
    lengths = torch.tensor([[2, 3], [5, 6], [1, 4], [3, 2]])
    idx = block_tensor_indices(B, (d1, d2), prefix_lengths=lengths, layout="packed")

    packed = pack_block_tensor(x, idx)
    assert packed.shape == (int(idx["nnz"].sum().item()),)

    c = torch.randn_like(packed, requires_grad=True)
    unpacked_c, valid_mask = unpack_block_tensor(c, idx)
    assert torch.allclose(pack_block_tensor(unpacked_c, idx), c)

    unpacked_x, _ = unpack_block_tensor(packed, idx)
    assert torch.allclose(unpacked_x, x * valid_mask.to(x.dtype))

    # Linear adjoint identity: <pack(x), c> == <x, unpack(c)>
    lhs = torch.dot(packed, c)
    rhs = torch.sum(x * unpacked_c)
    assert torch.allclose(lhs, rhs)
    (gx1,) = torch.autograd.grad(lhs, x, retain_graph=True)
    (gx2,) = torch.autograd.grad(rhs, x)
    assert torch.allclose(gx1, gx2)

    # Full-width zero-copy fast path
    full_idx = block_tensor_indices(B, (d1, d2), layout="packed")
    full_packed = pack_block_tensor(x, full_idx)
    assert full_packed.data_ptr() == x.data_ptr()
    assert torch.equal(full_packed, x.reshape(-1))


@pytest.mark.unit
def test_five_nnz_mask_modes_equivalence():
    torch.manual_seed(1)
    B, d = 3, 5
    # 1D: prefix_lengths vs 1D axis_masks vs full_mask
    k1 = torch.tensor([2, 5, 3])
    m1 = torch.tensor(
        [
            [True, True, False, False, False],
            [True, True, True, True, True],
            [True, True, True, False, False],
        ]
    )
    i1 = block_tensor_indices(B, d, prefix_lengths=k1)
    i2 = block_tensor_indices(B, d, axis_masks=m1)
    i3 = block_tensor_indices(B, d, full_mask=m1)
    x1 = torch.randn(B, d, dtype=torch.float64)
    p1, p2, p3 = pack_block_tensor(x1, i1), pack_block_tensor(x1, i2), pack_block_tensor(x1, i3)
    assert torch.equal(p1, p2) and torch.equal(p1, p3)
    assert torch.equal(i1["valid_mask"], i2["valid_mask"])

    # 2D: multi-axis prefix vs axis_masks outer product vs full_mask
    k2 = torch.tensor([[2, 3], [4, 1], [3, 4]])
    row_m = torch.arange(d).unsqueeze(0) < k2[:, 0:1]
    col_m = torch.arange(d).unsqueeze(0) < k2[:, 1:2]
    full_m = row_m[:, :, None] & col_m[:, None, :]
    j1 = block_tensor_indices(B, (d, d), prefix_lengths=k2)
    j2 = block_tensor_indices(B, (d, d), axis_masks=(row_m, col_m))
    j3 = block_tensor_indices(B, (d, d), full_mask=full_m)
    x2 = torch.randn(B, d, d, dtype=torch.float64)
    q1, q2, q3 = pack_block_tensor(x2, j1), pack_block_tensor(x2, j2), pack_block_tensor(x2, j3)
    assert torch.equal(q1, q2) and torch.equal(q1, q3)
    assert torch.equal(j1["valid_mask"], j2["valid_mask"])
    assert torch.equal(j1["valid_mask"], j3["valid_mask"])


@pytest.mark.unit
def test_pack_unpack_pair_matrix_layouts_and_permutation():
    torch.manual_seed(2)
    # Heterogeneous batch: graph 0 has 2 atoms (sizes 2, 3 -> D_0=5), graph 1 has 2 atoms (sizes 3, 4 -> D_1=7)
    d = 4
    ptr = torch.tensor([0, 2, 4])
    pair_index = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]])
    prefix = torch.tensor([2, 3, 3, 4])

    onsite = torch.randn(4, d, d, dtype=torch.float64)
    offsite = torch.randn(4, d, d, dtype=torch.float64)

    # flat
    flat_plan = pair_matrix_indices(pair_index, ptr, block_width=d, prefix_lengths=prefix, layout="flat")
    flat_vec = pack_pair_matrix(onsite, offsite, pair_index, ptr, indices=flat_plan)
    assert flat_vec.shape == (25 + 49,)
    o_f, e_f, om_f, em_f = unpack_pair_matrix(
        flat_vec, pair_index, ptr, block_width=d, indices=flat_plan
    )
    assert torch.allclose(o_f, onsite * om_f.to(onsite.dtype))
    assert torch.allclose(e_f, offsite * em_f.to(offsite.dtype))

    # padded
    pad_mat, pad_mask = pack_pair_matrix(
        onsite, offsite, pair_index, ptr, prefix_lengths=prefix, layout="padded"
    )
    assert pad_mat.shape == (2, 7, 7)
    assert torch.allclose(pad_mat[0, :5, :5], flat_vec[:25].reshape(5, 5))
    assert torch.allclose(pad_mat[1, :7, :7], flat_vec[25:].reshape(7, 7))
    assert torch.all(pad_mat[0, 5:, :] == 0) and torch.all(pad_mat[0, :, 5:] == 0)
    o_p, e_p, _, _ = unpack_pair_matrix(
        pad_mat, pair_index, ptr, block_width=d, prefix_lengths=prefix, layout="padded"
    )
    assert torch.allclose(o_p, o_f) and torch.allclose(e_p, e_f)

    # packed layout for pair_matrix
    pk_vec = pack_pair_matrix(
        onsite, offsite, pair_index, ptr, prefix_lengths=prefix, layout="packed"
    )
    o_pk, e_pk, _, _ = unpack_pair_matrix(
        pk_vec, pair_index, ptr, block_width=d, prefix_lengths=prefix, layout="packed"
    )
    assert torch.allclose(o_pk, o_f) and torch.allclose(e_pk, e_f)

    # stack raises when heterogeneous, succeeds when equal-width
    with pytest.raises(ValueError, match="equal per-graph"):
        pair_matrix_indices(pair_index, ptr, block_width=d, prefix_lengths=prefix, layout="stack")

    # Equal-width self-loop lexicographic packed -> permute -> matrix equivalence
    n = 3
    src = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1, 2])
    dst = torch.tensor([0, 0, 0, 1, 1, 1, 2, 2, 2])
    full_blocks = torch.randn(n * n, d, d, dtype=torch.float64)
    dense_ref = full_blocks.reshape(n, n, d, d).permute(0, 2, 1, 3).reshape(n * d, n * d)
    diag_idx = torch.tensor([0, 4, 8])
    off_idx = torch.tensor([1, 2, 3, 5, 6, 7])
    packed_eq = pack_pair_matrix(
        full_blocks[diag_idx],
        full_blocks[off_idx],
        torch.stack((src[off_idx], dst[off_idx])),
        torch.tensor([0, n]),
        layout="stack",
    )[0]
    assert torch.allclose(packed_eq, dense_ref)


@pytest.mark.unit
def test_sparse_spmv_spmm_and_mcweeny_commute_with_pack():
    torch.manual_seed(3)
    n, d = 3, 4
    ptr = torch.tensor([0, n])
    prefix = torch.tensor([2, 4, 3])
    data = prepare_edge_domain(
        {"pos": torch.randn(n, 3), "atomic_numbers": torch.tensor([1, 6, 8])},
        edge_index_key="pair_index",
        shifts_key=None,
        reverse_key="pair_reverse",
        complete=True,
    )
    pair_index = data["pair_index"]
    src, dst = pair_index[0], pair_index[1]

    # Build valid masks for onsite/offsite/node vector
    node_mask = torch.arange(d).unsqueeze(0) < prefix.unsqueeze(1)
    A_on_raw = torch.randn(n, d, d, dtype=torch.float64)
    A_off_raw = torch.randn(pair_index.shape[1], d, d, dtype=torch.float64)
    A_on = A_on_raw * (node_mask[:, :, None] & node_mask[:, None, :])
    A_off = A_off_raw * (node_mask[dst, :, None] & node_mask[src, None, :])
    x = torch.randn(n, d, dtype=torch.float64) * node_mask

    # 1) Left SpMV: y_i = onsite[i]@x[i] + sum_{dst=i} offsite[e]@x[src]
    scatter = ScatterSum()
    y_left_sparse = torch.einsum("nab,nb->na", A_on, x) + scatter(
        torch.einsum("eab,eb->ea", A_off, x[src]), dst, num_nodes=n
    )
    A_mat = pack_pair_matrix(A_on, A_off, pair_index, ptr, prefix_lengths=prefix, layout="stack")[0]
    x_vec = pack_block_tensor(x, block_tensor_indices(n, d, prefix_lengths=prefix))
    y_left_vec = pack_block_tensor(y_left_sparse, block_tensor_indices(n, d, prefix_lengths=prefix))
    assert torch.allclose(y_left_vec, A_mat @ x_vec)

    # 2) Right SpMV: y_j = onsite[j]^T@x[j] + sum_{src=j} offsite[e]^T@x[dst]
    y_right_sparse = torch.einsum("nba,nb->na", A_on, x) + scatter(
        torch.einsum("eba,eb->ea", A_off, x[dst]), src, num_nodes=n
    )
    y_right_vec = pack_block_tensor(y_right_sparse, block_tensor_indices(n, d, prefix_lengths=prefix))
    assert torch.allclose(y_right_vec, A_mat.T @ x_vec)

    # 3) Symmetrization commutes with pack
    rev = data["pair_reverse"]
    A_on_sym = 0.5 * (A_on + A_on.transpose(-1, -2))
    A_off_sym = 0.5 * (A_off + A_off[rev].transpose(-1, -2))
    A_sym_mat = pack_pair_matrix(
        A_on_sym, A_off_sym, pair_index, ptr, prefix_lengths=prefix, layout="stack"
    )[0]
    assert torch.allclose(A_sym_mat, 0.5 * (A_mat + A_mat.T))

    # 4) Two-hop SpMM (with self-loops included as a single edge list E = n^2) & McWeeny P -> 3PSP - 2PSPSP
    full_data = prepare_edge_domain(
        {"pos": torch.randn(n, 3), "atomic_numbers": torch.tensor([1, 6, 8])},
        edge_index_key="pair_index",
        shifts_key=None,
        complete=True,
        self_loops=True,
    )
    full_ei = full_data["pair_index"]
    e_src, e_dst = full_ei[0], full_ei[1]
    E = full_ei.shape[1]
    lookup = torch.full((n, n), -1, dtype=torch.long)
    lookup[e_dst, e_src] = torch.arange(E)

    # Precompute all two-hop pairs (e1, e2, e_out) where e_src[e1] == e_dst[e2]
    e1_list, e2_list, eo_list = [], [], []
    for e1 in range(E):
        for e2 in range(E):
            if e_src[e1] == e_dst[e2]:
                e1_list.append(e1)
                e2_list.append(e2)
                eo_list.append(int(lookup[e_dst[e1], e_src[e2]]))
    e1_idx = torch.tensor(e1_list)
    e2_idx = torch.tensor(e2_list)
    eo_idx = torch.tensor(eo_list)

    def spmm(M1, M2):
        return scatter(torch.bmm(M1[e1_idx], M2[e2_idx]), eo_idx, num_nodes=E)

    edge_mask = node_mask[e_dst, :, None] & node_mask[e_src, None, :]
    diag_mask = e_src == e_dst
    off_mask = ~diag_mask

    # General matrix-matrix product commutative diagram: pack(spmm(A, B)) == pack(A) @ pack(B)
    B_on_raw = torch.randn(n, d, d, dtype=torch.float64)
    B_off_raw = torch.randn(pair_index.shape[1], d, d, dtype=torch.float64)
    B_on = B_on_raw * (node_mask[:, :, None] & node_mask[:, None, :])
    B_off = B_off_raw * (node_mask[dst, :, None] & node_mask[src, None, :])
    A_blocks = torch.zeros(E, d, d, dtype=torch.float64)
    A_blocks[diag_mask], A_blocks[off_mask] = A_on, A_off
    B_blocks = torch.zeros(E, d, d, dtype=torch.float64)
    B_blocks[diag_mask], B_blocks[off_mask] = B_on, B_off
    AB_blocks = spmm(A_blocks, B_blocks)
    AB_dense = pack_pair_matrix(
        AB_blocks[diag_mask], AB_blocks[off_mask], full_ei[:, off_mask], ptr, prefix_lengths=prefix, layout="stack"
    )[0]
    B_mat = pack_pair_matrix(B_on, B_off, pair_index, ptr, prefix_lengths=prefix, layout="stack")[0]
    assert torch.allclose(AB_dense, A_mat @ B_mat, atol=1e-12)

    # Construct an exact idempotent projector P = C C^T with S = I in valid subspace
    D_eff = int(prefix.sum().item())
    q, _ = torch.linalg.qr(torch.randn(D_eff, D_eff, dtype=torch.float64))
    C = q[:, :4]
    P_dense = C @ C.T
    S_dense = torch.eye(D_eff, dtype=torch.float64)

    diag_mask = e_src == e_dst
    off_mask = ~diag_mask
    P_on_ref, P_off_ref, _, _ = unpack_pair_matrix(
        P_dense.unsqueeze(0), full_ei[:, off_mask], ptr, block_width=d, prefix_lengths=prefix
    )
    S_on_ref, S_off_ref, _, _ = unpack_pair_matrix(
        S_dense.unsqueeze(0), full_ei[:, off_mask], ptr, block_width=d, prefix_lengths=prefix
    )
    P_blocks = torch.zeros(E, d, d, dtype=torch.float64)
    P_blocks[diag_mask] = P_on_ref
    P_blocks[off_mask] = P_off_ref
    P_blocks = (P_blocks * edge_mask).requires_grad_(True)
    S_blocks = torch.zeros(E, d, d, dtype=torch.float64)
    S_blocks[diag_mask] = S_on_ref
    S_blocks[off_mask] = S_off_ref

    PSP = spmm(spmm(P_blocks, S_blocks), P_blocks)
    PSPSP = spmm(PSP, spmm(S_blocks, P_blocks))
    P_next = 3.0 * PSP - 2.0 * PSPSP
    P_next_dense = pack_pair_matrix(
        P_next[diag_mask],
        P_next[off_mask],
        full_ei[:, off_mask],
        ptr,
        prefix_lengths=prefix,
        layout="stack",
    )[0]
    assert torch.allclose(P_next_dense, P_dense, atol=1e-12)


@pytest.mark.unit
def test_prepare_edge_domain_periodic_and_isolated():
    # Periodic triclinic cell
    cell = torch.tensor(
        [[3.0, 0.2, 0.0], [0.1, 3.2, 0.0], [0.0, 0.0, 3.5]], dtype=torch.float64
    )
    pos = torch.tensor([[0.1, 0.1, 0.1], [2.9, 0.1, 0.1]], dtype=torch.float64)
    pbc = torch.tensor([True, True, True])
    per = prepare_edge_domain(
        {"pos": pos, "atomic_numbers": torch.tensor([1, 8]), "cell": cell, "pbc": pbc},
        cutoff=1.2,
        edge_index_key="pair_index",
        shifts_key="pair_shifts",
        reverse_key="pair_reverse",
    )
    assert per["pair_index"].shape[1] > 0
    assert bool(per["pair_shifts"].any())
    assert torch.equal(
        per["pair_reverse"],
        reverse_edge_rows(per["pair_index"], per["pair_shifts"]),
    )

    # Isolated system without pbc defaults to non-periodic
    iso = prepare_edge_domain(
        {"pos": torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), "atoms": torch.tensor([1, 1])},
        cutoff=1.5,
    )
    assert iso["edge_index"].shape == (2, 2)
    assert not bool(iso["unit_shifts"].any())

