r"""DeePTB-E3 轨道规格与基础模块单元、契约、对称性与原版逐模块对拍测试。

对称性变换律声明：
- `DeePTBCutoff`、`DeePTBScalarMLP`：$O(3)$ 不变；
- `SeparableLayerNorm`、`DeePTBGate`、`DeePTBE3ElementLinear`、`DeePTBScaleShift`、
  `DeePTBReadout`、`DeePTBInitLayer`：严格 $O(3)$ 等变（含空间反演 $-I$）；
- `DeePTBSO2Linear`：严格 $SO(3)$ 旋转等变，因局部无宇称 $SO(2)$ 复数混合而显式破坏反演 $-I$。
"""

from __future__ import annotations

import pytest
import torch
from e3nn import o3

from equitorch.core import RadialBasis, RepresentationAction, RepresentationMatrix
from equitorch.irreps import Irreps, IrrepsOrderPlan
from equitorch.nn.models.deeptb_e3 import (
    DeePTBCutoff,
    DeePTBE3ElementLinear,
    DeePTBGate,
    DeePTBInitLayer,
    DeePTBReadout,
    DeePTBSO2Linear,
    DeePTBScalarMLP,
    OrbitalPairSpec,
    SeparableLayerNorm,
    unpack_upper_triangular_blocks,
)
from equitorch.tests.utils.deeptb import default_dtype, import_deeptb_modules


def _random_so3(seed: int, dtype: torch.dtype) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    q = torch.randn(4, generator=g, dtype=dtype)
    q = q / q.norm()
    w, x, y, z = q.unbind(0)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)]),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)]),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]),
        ]
    )


def _inversion_sign_vector(irreps: Irreps, dtype: torch.dtype) -> torch.Tensor:
    signs: list[float] = []
    for mul, ir in irreps:
        val = float(ir.p)
        signs.extend([val] * (mul * ir.dim))
    return torch.tensor(signs, dtype=dtype)


@pytest.mark.unit
def test_orbital_pair_spec_string_and_list_and_g_orbitals():
    spec_str = OrbitalPairSpec({"H": "2s1p", "C": "2s2p1d", "O": "2s2p1d"})
    assert spec_str.type_names == ("H", "C", "O")
    assert spec_str.atomic_numbers == (1, 6, 8)
    assert spec_str.full_basis == ("1s", "2s", "1p", "2p", "1d")
    assert spec_str.full_basis_norb == 13
    assert spec_str.atom_norb == [5, 13, 13]
    assert isinstance(spec_str.atom_norb, list)
    assert all(isinstance(v, list) for v in spec_str.pair_type_canonical_indices.values())
    assert spec_str.max_orbital_l == 2
    assert spec_str.max_coupled_l == 4

    spec_list = OrbitalPairSpec({"O": ["2p", "2s", "3s", "3p", "3d"], "H": ["2s", "1s", "2p"]})
    assert spec_list.type_names == ("H", "O")
    assert spec_list.full_basis == ("1s", "2s", "1p", "2p", "1d")
    assert spec_list.full_basis_norb == 13
    assert spec_list.reduced_matrix_element == spec_str.reduced_matrix_element

    # Higher orbitals up to g (l=4 -> L=8)
    spec_g = OrbitalPairSpec({"La": "1s1p1d1f1g"})
    assert spec_g.max_orbital_l == 4
    assert spec_g.max_coupled_l == 8
    assert spec_g.full_basis_norb == 1 + 3 + 5 + 7 + 9
    assert spec_g.orbpair_irreps.lmax == 8


@pytest.mark.parity
@pytest.mark.unit
@pytest.mark.parametrize(
    "basis",
    [
        {"H": "2s1p", "C": "2s2p1d", "O": "2s2p1d"},
        {"Si": ["3s", "3p", "s*", "3d"], "H": ["1s", "2s"]},
        {"La": "1s1p1d1f1g"},
    ],
)
def test_orbital_pair_spec_parity_with_deeptb(basis):
    mods = import_deeptb_modules()
    idp = mods["transforms"].OrbitalMapper(basis, method="e3tb")
    idp.get_irreps(no_parity=False)
    idp.get_orbital_maps()

    spec = OrbitalPairSpec(basis)
    assert list(spec.type_names) == list(idp.type_names)
    assert spec.chemical_symbol_to_type == idp.chemical_symbol_to_type
    assert list(spec.bond_types) == list(idp.bond_types)
    assert spec.bond_to_type == idp.bond_to_type
    assert list(spec.full_basis) == list(idp.full_basis)
    assert spec.full_basis_norb == idp.full_basis_norb
    assert spec.reduced_matrix_element == idp.reduced_matrix_element
    assert spec.orbpairtype_maps == idp.orbpairtype_maps
    assert spec.orbpair_maps == idp.orbpair_maps
    assert spec.orbital_maps == idp.orbital_maps
    assert spec.atom_norb == idp.atom_norb.tolist()
    assert spec.mask_to_basis == idp.mask_to_basis.tolist()
    assert spec.mask_to_nrme == idp.mask_to_nrme.tolist()
    assert spec.mask_to_erme == idp.mask_to_erme.tolist()

    # Check raw_orbpair_blocks matches idp.orbpair_irreps exactly
    ref_blocks = [(mul, (ir.l, ir.p)) for mul, ir in idp.orbpair_irreps]
    eqt_blocks = [(mul, (ir.l, ir.p)) for mul, ir in spec.raw_orbpair_blocks]
    assert eqt_blocks == ref_blocks


@pytest.mark.parity
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cutoff_type", ["polynomial", "cosine"])
def test_cutoff_and_bessel_parity(dtype, cutoff_type):
    mods = import_deeptb_modules()
    ref_poly = mods["cutoff"].polynomial_cutoff
    ref_cos = mods["cutoff"].cosine_cutoff
    ref_bessel_cls = mods["radial_basis"].BesselBasis

    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-8, 1e-10)
    r_max = 5.0
    r = torch.tensor([0.7, 2.3, 4.1, 4.9, 5.0, 5.8], dtype=dtype, requires_grad=True)
    r_ref = r.detach().clone().requires_grad_(True)

    # Cutoff parity (scalar r_max)
    cut = DeePTBCutoff(r_max, cutoff_type=cutoff_type, polynomial_cutoff_p=6.0, r_start_cos_ratio=0.8)
    y_eqt, mask_eqt = cut(r)
    if cutoff_type == "polynomial":
        y_ref = ref_poly(r_ref, torch.tensor([r_max], dtype=dtype), p=6.0).flatten()
    else:
        y_ref = ref_cos(r_ref, torch.tensor([r_max], dtype=dtype), r_start_cos_ratio=0.8).flatten()

    assert torch.allclose(y_eqt, y_ref, rtol=rtol, atol=atol)
    assert torch.equal(mask_eqt, torch.tensor([True, True, True, True, False, False]))

    w = torch.linspace(0.5, 1.5, r.numel(), dtype=dtype)
    (y_eqt * w).sum().backward()
    (y_ref * w).sum().backward()
    assert torch.isfinite(r.grad).all()
    assert torch.allclose(r.grad, r_ref.grad, rtol=rtol, atol=atol)

    # Per-species r_max dict parity
    spec = OrbitalPairSpec({"H": "1s", "O": "2s1p"})
    r_dict = {"H": 3.5, "O": 5.5}
    cut_dict = DeePTBCutoff(r_dict, orbital_spec=spec, cutoff_type=cutoff_type)
    bond_types = torch.tensor([0, 1, 2, 3, 0, 3], dtype=torch.long)
    y_d, _ = cut_dict(r.detach(), bond_types)
    for idx, bt in enumerate(bond_types.tolist()):
        a, b = spec.bond_types[bt].split("-")
        rc = 0.5 * (r_dict[a] + r_dict[b])
        if cutoff_type == "polynomial":
            expected = ref_poly(r.detach()[idx : idx + 1], torch.tensor([rc], dtype=dtype), p=6.0).item()
        else:
            expected = ref_cos(r.detach()[idx : idx + 1], torch.tensor([rc], dtype=dtype), r_start_cos_ratio=0.8).item()
        assert abs(y_d[idx].item() - expected) < atol

    # BesselBasis parity (forward + grad wrt r and frequencies)
    with default_dtype(dtype):
        b_ref = ref_bessel_cls(r_max=r_max, num_basis=8, trainable=True)
        b_eqt = RadialBasis(
            num_basis=8,
            r_cut=r_max,
            kind="bessel_sin",
            trainable=True,
            amplitude=2.0 / r_max,
            zero_policy="undefined",
        )
    with torch.no_grad():
        b_ref.bessel_weights.add_(0.13)
        b_eqt.frequencies.copy_(b_ref.bessel_weights / r_max)

    r1 = r.detach().clone().requires_grad_(True)
    r2 = r.detach().clone().requires_grad_(True)
    out_ref = b_ref(r1)
    out_eqt = b_eqt(r2)
    assert torch.allclose(out_eqt, out_ref, rtol=rtol, atol=atol)
    g_out = torch.randn_like(out_ref)
    (out_ref * g_out).sum().backward()
    (out_eqt * g_out).sum().backward()
    assert torch.allclose(r2.grad, r1.grad, rtol=rtol, atol=atol)
    assert torch.allclose(b_eqt.frequencies.grad / r_max, b_ref.bessel_weights.grad, rtol=rtol, atol=atol)


@pytest.mark.parity
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("nonlinearity", ["silu", None])
def test_scalar_mlp_parity(dtype, nonlinearity):
    mods = import_deeptb_modules()
    ref_cls = mods["base"].ScalarMLPFunction
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-8, 1e-10)

    with default_dtype(dtype):
        mlp_ref = ref_cls(7, [11, 9], 5, mlp_nonlinearity=nonlinearity, mlp_initialization="uniform")
        mlp_eqt = DeePTBScalarMLP(7, [11, 9], 5, nonlinearity=nonlinearity, initialization="uniform")
    with torch.no_grad():
        for idx, layer in enumerate(mlp_eqt.layers):
            layer.weight.copy_(getattr(mlp_ref._forward, f"_weight_{idx}"))

    x1 = torch.randn(6, 7, dtype=dtype, requires_grad=True)
    x2 = x1.detach().clone().requires_grad_(True)
    y1 = mlp_ref(x1)
    y2 = mlp_eqt(x2)
    assert torch.allclose(y2, y1, rtol=rtol, atol=atol)

    g = torch.randn_like(y1)
    (y1 * g).sum().backward()
    (y2 * g).sum().backward()
    assert torch.allclose(x2.grad, x1.grad, rtol=rtol, atol=atol)
    for idx, layer in enumerate(mlp_eqt.layers):
        ref_w = getattr(mlp_ref._forward, f"_weight_{idx}")
        assert torch.allclose(layer.weight.grad, ref_w.grad, rtol=rtol, atol=atol)


@pytest.mark.parity
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_separable_layer_norm_parity_and_o3_equivariance(dtype):
    mods = import_deeptb_modules()
    ref_cls = mods["norm"].SeperableLayerNorm
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-8, 1e-10)

    # Includes 0e, 0o, 1e, 1o, 2e, 2o to stress parity & balance_degree_weight
    ir_str = "4x0e + 2x0o + 2x1e + 3x1o + 2x2e + 1x2o"
    # Test unsorted e3nn order too (1o before 1e) to exercise copy permutation
    e3_ir = o3.Irreps("4x0e + 2x0o + 3x1o + 2x1e + 2x2e + 1x2o")
    eqt_ir = Irreps(ir_str)
    plan = IrrepsOrderPlan.from_spec([(m, (ir.l, ir.p)) for m, ir in e3_ir], storage="mul_ir")

    with default_dtype(dtype):
        sln_ref = ref_cls(e3_ir, eps=1e-5, affine=True, normalization="component", std_balance_degrees=True, dtype=dtype)
        sln_eqt = SeparableLayerNorm(eqt_ir, eps=1e-5, affine=True, normalization="component", std_balance_degrees=True)

    # Map copy-ordered affine_weight & affine_bias from raw e3_ir order to canonical eqt_ir order
    src_copy_lookup = {}
    cursor = 0
    for (mul, ir), (cs, _ce) in zip(plan.blocks, plan.copy_ranges):
        for c in range(mul):
            src_copy_lookup[(str(ir), cs + c)] = cursor + c
        cursor += mul
    copy_perm = [src_copy_lookup[(str(ir), c)] for mul, ir in eqt_ir for c in range(mul)]

    with torch.no_grad():
        sln_ref.affine_weight.normal_(1.0, 0.2)
        sln_ref.affine_bias.normal_(0.0, 0.2)
        sln_eqt.affine_weight.copy_(sln_ref.affine_weight[:, copy_perm])
        sln_eqt.affine_bias.copy_(sln_ref.affine_bias)

    x_ref = torch.randn(5, e3_ir.dim, dtype=dtype, requires_grad=True)
    x_eqt = x_ref.detach()[:, list(plan.to_canonical)].clone().requires_grad_(True)
    y_ref = sln_ref(x_ref)
    y_eqt = sln_eqt(x_eqt)
    assert torch.allclose(y_eqt[:, list(plan.from_canonical)], y_ref, rtol=rtol, atol=atol)

    g_ref = torch.randn_like(y_ref)
    (y_ref * g_ref).sum().backward()
    (y_eqt * g_ref[:, list(plan.to_canonical)]).sum().backward()
    assert torch.allclose(x_eqt.grad[:, list(plan.from_canonical)], x_ref.grad, rtol=rtol, atol=atol)

    # Zero-input gradient safety (for static-graph masked edges) + affine=False fix
    x_zero = torch.zeros(3, eqt_ir.dim, dtype=dtype, requires_grad=True)
    sln_eqt(x_zero).sum().backward()
    assert torch.isfinite(x_zero.grad).all()
    sln_no_aff = SeparableLayerNorm(eqt_ir, affine=False).to(dtype)
    assert torch.isfinite(sln_no_aff(x_eqt.detach())).all()

    # Strict O(3) equivariance (rotation + inversion)
    R = _random_so3(17, dtype)
    rep_mat = RepresentationMatrix(eqt_ir)
    rep_act = RepresentationAction(eqt_ir)
    D = rep_mat.from_matrix(R)
    inv_sign = _inversion_sign_vector(eqt_ir, dtype)
    x_test = torch.randn(4, eqt_ir.dim, dtype=dtype)
    tol_eq = 1e-5 if dtype == torch.float32 else 1e-10
    diff_rot = (sln_eqt(rep_act(x_test, D)) - rep_act(sln_eqt(x_test), D)).norm(dim=-1).max().item()
    diff_inv = (sln_eqt(x_test * inv_sign) - sln_eqt(x_test) * inv_sign).norm(dim=-1).max().item()
    assert diff_rot < tol_eq
    assert diff_inv < tol_eq


@pytest.mark.parity
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gate_and_e3_element_linear_parity_and_o3(dtype):
    mods = import_deeptb_modules()
    ref_elem_cls = mods["rescale"].E3ElementLinear
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-8, 1e-10)

    ir_out = Irreps("3x0e + 2x0o + 1x1e + 2x1o + 2x2e")
    e3_out = o3.Irreps(str(ir_out))

    # DeePTBGate vs e3nn.nn.Gate
    ir_s = o3.Irreps([(m, ir) for m, ir in e3_out if ir.l == 0]).simplify()
    ir_g = o3.Irreps([(m, ir) for m, ir in e3_out if ir.l > 0]).simplify()
    ir_gates = o3.Irreps([(m, (0, 1)) for m, _ in ir_g]).simplify()
    act = {1: torch.nn.functional.silu, -1: torch.tanh}
    act_g = {1: torch.sigmoid, -1: torch.tanh}
    gate_ref = o3.Irreps  # unused alias check
    _ = gate_ref
    from e3nn.nn import Gate as RefGate

    ref_gate = RefGate(ir_s, [act[ir.p] for _, ir in ir_s], ir_gates, [act_g[ir.p] for _, ir in ir_gates], ir_g)
    eqt_gate = DeePTBGate(ir_out)

    in_plan = IrrepsOrderPlan.from_spec([(m, (ir.l, ir.p)) for m, ir in ref_gate.irreps_in], storage="mul_ir")
    out_plan = IrrepsOrderPlan.from_spec([(m, (ir.l, ir.p)) for m, ir in ref_gate.irreps_out], storage="mul_ir")
    assert in_plan.canonical_irreps == eqt_gate.irreps_in
    assert out_plan.canonical_irreps == eqt_gate.irreps_out

    x_ref = torch.randn(5, ref_gate.irreps_in.dim, dtype=dtype, requires_grad=True)
    x_eqt = x_ref.detach()[:, list(in_plan.to_canonical)].clone().requires_grad_(True)
    y_ref = ref_gate(x_ref)
    y_eqt = eqt_gate(x_eqt)
    assert torch.allclose(y_eqt[:, list(out_plan.from_canonical)], y_ref, rtol=rtol, atol=atol)

    # E3ElementLinear parity
    elem_ref = ref_elem_cls(e3_out, dtype=dtype)
    elem_eqt = DeePTBE3ElementLinear(ir_out)
    assert elem_eqt.weight_numel == elem_ref.weight_numel
    w = torch.randn(5, elem_ref.weight_numel, dtype=dtype, requires_grad=True)
    w2 = w.detach().clone().requires_grad_(True)
    z_ref = torch.randn(5, e3_out.dim, dtype=dtype, requires_grad=True)
    z_eqt = z_ref.detach()[:, list(out_plan.to_canonical)].clone().requires_grad_(True)
    ez_ref = elem_ref(z_ref, w)
    ez_eqt = elem_eqt(z_eqt, w2)
    assert torch.allclose(ez_eqt[:, list(out_plan.from_canonical)], ez_ref, rtol=rtol, atol=atol)
    g = torch.randn_like(ez_ref)
    (ez_ref * g).sum().backward()
    (ez_eqt * g[:, list(out_plan.to_canonical)]).sum().backward()
    assert torch.allclose(w2.grad, w.grad, rtol=rtol, atol=atol)
    assert torch.allclose(z_eqt.grad[:, list(out_plan.from_canonical)], z_ref.grad, rtol=rtol, atol=atol)

    # O(3) equivariance of Gate and E3ElementLinear
    tol_eq = 1e-5 if dtype == torch.float32 else 1e-10
    R = _random_so3(29, dtype)
    D_in = RepresentationMatrix(eqt_gate.irreps_in).from_matrix(R)
    D_out = RepresentationMatrix(ir_out).from_matrix(R)
    act_in = RepresentationAction(eqt_gate.irreps_in)
    act_out = RepresentationAction(ir_out)
    inv_in = _inversion_sign_vector(eqt_gate.irreps_in, dtype)
    inv_out = _inversion_sign_vector(ir_out, dtype)
    assert (eqt_gate(act_in(x_eqt.detach(), D_in)) - act_out(eqt_gate(x_eqt.detach()), D_out)).norm(dim=-1).max().item() < tol_eq
    assert (eqt_gate(x_eqt.detach() * inv_in) - eqt_gate(x_eqt.detach()) * inv_out).norm(dim=-1).max().item() < tol_eq
    assert (elem_eqt(act_out(z_eqt.detach(), D_out), w.detach()) - act_out(elem_eqt(z_eqt.detach(), w.detach()), D_out)).norm(dim=-1).max().item() < tol_eq
    assert (elem_eqt(z_eqt.detach() * inv_out, w.detach()) - elem_eqt(z_eqt.detach(), w.detach()) * inv_out).norm(dim=-1).max().item() < tol_eq


@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("radial_emb", [False, True])
def test_so2_linear_so3_equivariance_and_inversion_boundary(dtype, radial_emb):
    torch.manual_seed(7)
    ir_in = Irreps("4x0e + 2x0o + 2x1e + 3x1o + 2x2e + 1x2o")
    ir_out = Irreps("3x0e + 1x0o + 2x1e + 2x1o + 2x2e")
    with default_dtype(dtype):
        mod = DeePTBSO2Linear(ir_in, ir_out, radial_emb=radial_emb, latent_dim=6, radial_channels=[8])
        with torch.no_grad():
            mod.so2_linear.bias.normal_()

    x = torch.randn(8, ir_in.dim, dtype=dtype)
    r = torch.randn(8, 3, dtype=dtype)
    lat = torch.randn(8, 6, dtype=dtype)

    R = _random_so3(41, dtype)
    D_in = RepresentationMatrix(ir_in).from_matrix(R)
    D_out = RepresentationMatrix(ir_out).from_matrix(R)
    act_in = RepresentationAction(ir_in)
    act_out = RepresentationAction(ir_out)

    y_rot_in = mod(act_in(x, D_in), r @ R.T, lat)
    y_rot_out = act_out(mod(x, r, lat), D_out)
    tol_eq = 1e-5 if dtype == torch.float32 else 1e-10
    assert (y_rot_in - y_rot_out).norm(dim=-1).max().item() < tol_eq

    # Explicitly document & verify that inversion (-I) is broken by SO(2) complex mixing
    inv_in = _inversion_sign_vector(ir_in, dtype)
    inv_out = _inversion_sign_vector(ir_out, dtype)
    y_inv_in = mod(x * inv_in, -r, lat)
    y_inv_out = mod(x, r, lat) * inv_out
    assert (y_inv_in - y_inv_out).norm(dim=-1).max().item() > 1e-2


@pytest.mark.parity
@pytest.mark.equivariance
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_readout_parity_and_o3_equivariance_up_to_g(dtype):
    mods = import_deeptb_modules()
    ref_ham_cls = mods["hamiltonian"].E3Hamiltonian
    ref_idp_cls = mods["transforms"].OrbitalMapper
    rtol, atol = (1e-4, 1e-5) if dtype == torch.float32 else (1e-8, 1e-10)

    basis = {"La": "1s1p1d1f1g"}
    spec = OrbitalPairSpec(basis)
    idp = ref_idp_cls(basis, method="e3tb")
    idp.get_irreps(no_parity=False)

    with default_dtype(dtype):
        ham_ref = ref_ham_cls(idp=idp, dtype=dtype, device=torch.device("cpu"))
        readout = DeePTBReadout(spec, factorize=True)

    N, E = 3, 4
    node_rme_canon = torch.randn(N, spec.reduced_matrix_element, dtype=dtype, requires_grad=True)
    edge_rme_canon = torch.randn(E, spec.reduced_matrix_element, dtype=dtype, requires_grad=True)

    node_rme_raw = node_rme_canon.detach()[:, list(spec.rme_order_plan.from_canonical)].clone().requires_grad_(True)
    edge_rme_raw = edge_rme_canon.detach()[:, list(spec.rme_order_plan.from_canonical)].clone().requires_grad_(True)

    pos = torch.randn(N, 3, dtype=dtype)
    edge_index = torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]], dtype=torch.long)
    ref_data = {
        "pos": pos,
        "edge_index": edge_index,
        "node_features": node_rme_raw.clone(),
        "edge_features": edge_rme_raw.clone(),
    }
    ref_out = ham_ref(ref_data)
    eqt_node, eqt_edge = readout(node_rme_canon, edge_rme_canon)

    assert torch.allclose(eqt_node, ref_out["node_features"], rtol=rtol, atol=atol)
    assert torch.allclose(eqt_edge, ref_out["edge_features"], rtol=rtol, atol=atol)

    # Check O(3) equivariance on unpacked full_basis_norb x full_basis_norb matrix blocks:
    # H(R) = D_orb(R) H D_orb(R)^T and H(-I) = P_orb H P_orb
    orb_irreps = Irreps("1x0e + 1x1o + 1x2e + 1x3o + 1x4e")
    R = _random_so3(53, dtype)
    D_rme = RepresentationMatrix(spec.orbpair_irreps).from_matrix(R)
    act_rme = RepresentationAction(spec.orbpair_irreps)
    D_orb_flat = RepresentationMatrix(orb_irreps).from_matrix(R)
    # Build dense block-diagonal (25, 25) orbital rotation matrix
    D_orb = torch.zeros(spec.full_basis_norb, spec.full_basis_norb, dtype=dtype)
    off_d = 0
    off_m = 0
    for _mul, ir in orb_irreps:
        d = ir.dim
        D_orb[off_m : off_m + d, off_m : off_m + d] = D_orb_flat[off_d : off_d + d * d].reshape(d, d)
        off_d += d * d
        off_m += d

    H0 = unpack_upper_triangular_blocks(readout.expand_tensor(node_rme_canon.detach()), spec, symmetrize=False)
    H_rot_in = unpack_upper_triangular_blocks(
        readout.expand_tensor(act_rme(node_rme_canon.detach(), D_rme)), spec, symmetrize=False
    )
    # Compare upper-triangular shell blocks (l1 <= l2)
    tol_eq = 1e-5 if dtype == torch.float32 else 1e-10
    for i_idx, io in enumerate(spec.full_basis):
        si = spec.full_orbital_maps[io]
        Di = D_orb[si, si]
        for jo in spec.full_basis[i_idx:]:
            sj = spec.full_orbital_maps[jo]
            Dj = D_orb[sj, sj]
            expected = torch.einsum("ab,nbc,dc->nad", Di, H0[:, si, sj], Dj)
            err = (H_rot_in[:, si, sj] - expected).norm(dim=(-2, -1)).max().item()
            assert err < tol_eq, f"O(3) rotation failed on {io}-{jo}: {err}"

    # Spatial inversion -I
    inv_rme = _inversion_sign_vector(spec.orbpair_irreps, dtype)
    H_inv_in = unpack_upper_triangular_blocks(
        readout.expand_tensor(node_rme_canon.detach() * inv_rme), spec, symmetrize=False
    )
    for i_idx, io in enumerate(spec.full_basis):
        si = spec.full_orbital_maps[io]
        pi = (-1.0) ** (spec.pair_type_angular_momenta[f"{io[-1]}-{io[-1]}"][0])
        for jo in spec.full_basis[i_idx:]:
            sj = spec.full_orbital_maps[jo]
            pj = (-1.0) ** (spec.pair_type_angular_momenta[f"{jo[-1]}-{jo[-1]}"][0])
            err = (H_inv_in[:, si, sj] - (pi * pj) * H0[:, si, sj]).norm(dim=(-2, -1)).max().item()
            assert err < tol_eq, f"O(3) inversion failed on {io}-{jo}: {err}"


@pytest.mark.contract
def test_readout_dtype_migration_preserves_fp64_cg_accuracy():
    spec = OrbitalPairSpec({"La": "1s1p1d1f1g"})
    with default_dtype(torch.float32):
        readout = DeePTBReadout(spec, factorize=True)
    # Migrate fp32 -> fp64 via .double() and verify orthogonality of CG basis to fp64 precision
    readout = readout.double()
    for _key, fact in readout.factorizers.items():
        mat = fact.to_irreps
        assert mat.dtype == torch.float64
        eye = torch.eye(mat.shape[0], dtype=torch.float64)
        assert (mat @ mat.T - eye).abs().max().item() < 1e-12


@pytest.mark.equivariance
def test_init_layer_strict_o3_equivariance():
    dtype = torch.float64
    spec = OrbitalPairSpec({"H": "1s", "O": "2s1p"})
    with default_dtype(dtype):
        init = DeePTBInitLayer(
            num_types=2,
            n_radial_basis=6,
            r_max=5.0,
            irreps_sh=Irreps.spherical(2),
            orbital_spec=spec,
            avg_num_neighbors=2.5,
            env_embed_multiplicity=4,
            two_body_latent_channels=[8],
            latent_dim=8,
            with_hidden=True,
        )
    edge_index = torch.tensor([[0, 1, 2, 3, 1, 2], [1, 2, 3, 0, 0, 1]], dtype=torch.long)
    atom_types = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    bond_types = atom_types[edge_index[1]] * 2 + atom_types[edge_index[0]]
    node_oh = torch.nn.functional.one_hot(atom_types, num_classes=2).to(dtype)
    rel_vec = torch.randn(edge_index.shape[1], 3, dtype=dtype)
    edge_len = rel_vec.norm(dim=-1)
    from equitorch.core import SphericalHarmonics

    sh = SphericalHarmonics(2)
    edge_sh = sh(rel_vec)
    lat0, node0, edge0, hid0, _, _ = init(edge_index, atom_types, bond_types, edge_sh, edge_len, node_oh)

    # Rotation R and inversion -I
    R = _random_so3(77, dtype)
    D_out = RepresentationMatrix(init.irreps_out).from_matrix(R)
    act_out = RepresentationAction(init.irreps_out)
    inv_out = _inversion_sign_vector(init.irreps_out, dtype)

    lat_r, node_r, edge_r, hid_r, _, _ = init(edge_index, atom_types, bond_types, sh(rel_vec @ R.T), edge_len, node_oh)
    assert (lat_r - lat0).abs().max().item() < 1e-12
    assert (node_r - act_out(node0, D_out)).norm(dim=-1).max().item() < 1e-10
    assert (edge_r - act_out(edge0, D_out)).norm(dim=-1).max().item() < 1e-10
    assert (hid_r - act_out(hid0, D_out)).norm(dim=-1).max().item() < 1e-10

    lat_i, node_i, edge_i, hid_i, _, _ = init(edge_index, atom_types, bond_types, sh(-rel_vec), edge_len, node_oh)
    assert (lat_i - lat0).abs().max().item() < 1e-12
    assert (node_i - node0 * inv_out).norm(dim=-1).max().item() < 1e-10
    assert (edge_i - edge0 * inv_out).norm(dim=-1).max().item() < 1e-10
    assert (hid_i - hid0 * inv_out).norm(dim=-1).max().item() < 1e-10
