"""Rank-two reconstruction and actual source output heads.

Coefficients carry 0+1+2 irreps (cyclic inputs use the explicitly conjugated
basis), Cartesian outputs transform as R T R^T, and l=1 is ignored. Input
gradients/HVPs carry the dual coefficient action for transported covectors.
Parameter coordinates are invariant; conversion derivatives use the actual
source parameter coordinates. Both Cartesian indices remain in every L2 norm.
"""

import copy
import pytest
import torch

from equitorch.irreps import Irrep
from equitorch.nn.readouts.tensor_readout import SymmetricTensorReadout
from equitorch.core.irreps_product import IrrepsProduct, _one_hot_pairwise_matrix
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.unit
@pytest.mark.parametrize("basis", ["native", "cyclic"])
def test_tensor_matrix_factorization_derivatives(basis, dtype, device):
    torch.manual_seed(82)
    matrix = SymmetricTensorReadout(
        coefficient_basis=basis, execution="matrix", dtype=dtype
    ).to(device)
    factor = SymmetricTensorReadout(
        coefficient_basis=basis, execution="factorized", dtype=dtype
    ).to(device)
    x = torch.randn(7, 9, dtype=dtype, device=device, requires_grad=True)
    a, b = matrix(x).reshape(-1, 3, 3), factor(x).reshape(-1, 3, 3)
    _compare(a, b, "matrix/factorized tensor", representation_axes=(-2, -1))
    _compare(a, a.transpose(-2, -1), "symmetric output", representation_axes=(-2, -1))
    _compare(
        a.diagonal(dim1=-2, dim2=-1).sum(-1),
        x[:, 0] * 3**0.5,
        "scalar normalization",
        representation_axes=(),
    )
    covector = torch.randn_like(a)

    def objective(y):
        return ((y * covector).sum((-2, -1)).sin() + y.square().sum((-2, -1))).sum()

    ga = torch.autograd.grad(objective(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(objective(b), x, create_graph=True)[0]
    _compare(ga, gb, "readout input gradient", representation_axes=(-1,))
    assert torch.count_nonzero(ga[:, 1:4]) == 0
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 0.1
        _compare(ha, hb, "readout input HVP", second=True, representation_axes=(-1,))
    saved = copy.deepcopy(matrix).state_dict()
    assert set(saved) == {"matrix"}
    restored = copy.deepcopy(matrix)
    restored.load_state_dict(saved)
    assert torch.equal(restored(x), matrix(x))


@pytest.mark.unit
@pytest.mark.parametrize("execution", ["matrix", "factorized"])
@pytest.mark.parametrize("improper", [False, True])
def test_tensor_physical_covariance(execution, improper, dtype, device):
    native = SymmetricTensorReadout(execution=execution, dtype=dtype).to(device)
    cyclic = SymmetricTensorReadout(
        coefficient_basis="cyclic", execution=execution, dtype=dtype
    ).to(device)
    x = torch.randn(5, 9, dtype=dtype, device=device)
    moved = symmetry.rotate_features(x, "1x0e+1x1e+1x2e", improper=improper)
    rotation = symmetry.rotation_matrix(dtype, device)
    if improper:
        rotation = -rotation
    expected = rotation @ native(x).reshape(-1, 3, 3) @ rotation.T
    _compare(
        expected,
        native(moved).reshape(-1, 3, 3),
        "rank-two covariance",
        representation_axes=(-2, -1),
    )
    source_x = x @ cyclic.cyclic_basis.to(x).T
    _compare(
        native(x).reshape(-1, 3, 3),
        cyclic(source_x).reshape(-1, 3, 3),
        "explicit cyclic coefficient basis",
        representation_axes=(-2, -1),
    )
    _compare(
        expected,
        cyclic(moved @ cyclic.cyclic_basis.to(x).T).reshape(-1, 3, 3),
        "cyclic rank-two covariance",
        representation_axes=(-2, -1),
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "specs",
    [
        ("2x0e+2x1o", "2x1o+1x2e"),
        ("1x2e", "1x1e"),
    ],
)
def test_explicit_cg_dtype_uses_actual_fulltp_paths(specs, dtype):
    from e3nn import o3
    from equitorch.tests.utils.equiformer_v3 import default_dtype

    # Construct in a different process default; explicit precision must recover
    # the actual requested Wigner coefficients, not promoted rounded buffers.
    with default_dtype(torch.float32):
        tp = o3.FullTensorProduct(*specs)
        actual = _one_hot_pairwise_matrix(
            tp, tp.irreps_in1.dim, tp.irreps_in2.dim, dtype=dtype
        )
    with default_dtype(dtype):
        original = o3.FullTensorProduct(*specs)
        expected = _one_hot_pairwise_matrix(
            original, original.irreps_in1.dim, original.irreps_in2.dim
        )
    _compare(
        expected.to(dtype),
        actual.to(dtype),
        "actual typed FullTP paths",
        representation_axes=(-2, -1),
    )


@pytest.mark.unit
@pytest.mark.parametrize("sym", [None, "sym", "alt", [2, 1]])
def test_explicit_multifactor_basis_precision(sym, dtype):
    from equitorch.tests.utils.equiformer_v3 import default_dtype

    factors = (Irrep(1, 1),) * 3
    with default_dtype(torch.float32):
        actual = IrrepsProduct(*factors, symmetry=sym, dtype=dtype)
    with default_dtype(dtype):
        expected = IrrepsProduct(*factors, symmetry=sym)
    assert actual.irreps_out == expected.irreps_out
    _compare(
        expected.to_irreps,
        actual.to_irreps,
        "typed three-factor basis",
        representation_axes=(-2, -1),
    )


@pytest.mark.unit
def test_tensor_contract_and_empty_batch():
    for execution in ("matrix", "factorized"):
        module = SymmetricTensorReadout(execution=execution)
        assert module(torch.empty(0, 9)).shape == (0, 9)
        with pytest.raises(ValueError, match="full l=0/1/2"):
            module(torch.zeros(2, 6))
        with pytest.raises(ValueError, match="batch axes"):
            module.parts(torch.zeros(2, 1), torch.zeros(3, 5))
    with pytest.raises(ValueError, match="coefficient basis"):
        SymmetricTensorReadout(coefficient_basis="unspecified")
    module = SymmetricTensorReadout(execution="matrix", dtype=torch.float64)
    mathematical_basis = module.cyclic_basis.clone()
    checkpoint_matrix = module.matrix.clone()
    module.float().double()
    assert torch.equal(module.cyclic_basis, mathematical_basis)
    assert torch.equal(module.matrix, checkpoint_matrix.float().double())


@pytest.mark.unit
@pytest.mark.compile
@pytest.mark.cuda
def test_cuda_tensor_readout_compile_export():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    for execution in ("matrix", "factorized"):
        module = SymmetricTensorReadout(execution=execution).cuda()
        x = torch.randn(5, 9, device="cuda", requires_grad=True)
        compiled = torch.compile(module, fullgraph=True)
        a, b = module(x), compiled(x)
        _compare(
            a.reshape(-1, 3, 3),
            b.reshape(-1, 3, 3),
            "compiled tensor",
            representation_axes=(-2, -1),
        )
        ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
        gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
        _compare(ga, gb, "compiled tensor gradient", representation_axes=(-1,))
        # Materialize the supported eager higher-order derivative separately;
        # Inductor double-backward is not silently claimed by this test.
        assert torch.autograd.grad(ga.sum(), x)[0].norm() > 0
        exported = torch.export.export(module, (x.detach(),)).module()
        assert torch.equal(exported(x), module(x))


@pytest.mark.unit
@pytest.mark.parametrize(
    "kind", ["attention", "attention_shifted", "ffn_gate", "ffn_grid"]
)
def test_actual_ev3_stress_head_conversion(kind, dtype, device):
    from equitorch.tests.utils.equiformer_v3 import REF, default_dtype, load_output_block
    from equitorch.nn.models.equiformer_v3 import stress_block
    from equitorch.convert.models.equiformer_v3 import convert_stress_head
    from equitorch.convert.base.verification import parameter_gradient_check

    source = load_output_block()
    torch.manual_seed(193)
    with default_dtype(dtype):
        rotation = REF["so3"].SO3Rotation(2, 1).to(device)
        common = dict(
            num_in_channels=3,
            num_hidden_channels=4,
            num_out_channels=1,
            lmax=2,
            mmax=1,
            grid_resolution_list=[8, 8],
            activation="sep-merge_gates2_swiglu",
        )
        if kind.startswith("attention"):
            common.update(
                num_heads=2,
                attn_alpha_channels=2,
                attn_value_channels=2,
                max_num_elements=10,
                edge_channels_list=[3, 4, 4],
                use_atom_edge_embedding=False,
            )
            reference = source.EquivariantGraphAttentionStressHead(
                **common,
                so3_rotation=rotation,
                **(
                    dict(alpha_drop=0.2, attn_mask_rate=0.1, attn_weights_drop=0.15)
                    if kind == "attention_shifted"
                    else {}
                ),
            ).to(device)
            if kind == "attention_shifted":
                from equitorch.convert.base.report import ConversionError

                mismatched = stress_block.EquivariantGraphAttentionStressHead(
                    **common,
                    alpha_drop=0.2,
                    attn_mask_rate=0.1,
                    attn_weights_drop=0.15,
                ).to(device)
                before = {k: v.clone() for k, v in mismatched.state_dict().items()}
                with pytest.raises(ConversionError, match="epsilon or dropout"):
                    convert_stress_head(reference, mismatched)
                assert all(
                    torch.equal(v, mismatched.state_dict()[k])
                    for k, v in before.items()
                )
                # Inspect the original constructor's actual shifted values.
                assert reference.eps == 0.2
                common.update(eps=0.2, alpha_drop=0.1, attn_mask_rate=0.15)
            target = stress_block.EquivariantGraphAttentionStressHead(**common).to(
                device
            )
        else:
            common["use_grid_mlp"] = kind == "ffn_grid"
            reference = source.FeedForwardNetworkStressHead(**common).to(device)
            target = stress_block.FeedForwardNetworkStressHead(**common).to(device)
    reference.eval(), target.eval()
    report = convert_stress_head(reference, target)
    assert report.complete and not report.parameter_issues()
    assert torch.equal(
        target.tensor_readout.matrix, reference.zero_padded_change_matrix
    )
    # A third, empty graph verifies actual scatter(mean) empty-bin behavior.
    batch = torch.tensor([0, 0, 1, 1], device=device)
    edges = torch.tensor([[0, 1, 2, 3], [1, 0, 3, 2]], device=device)
    z = torch.tensor([1, 6, 8, 1], device=device)
    edge = torch.randn(4, 3, dtype=dtype, device=device)
    if kind.startswith("attention"):
        with default_dtype(dtype):
            rotation.set_wigner(REF["edge_rot_mat"].init_edge_rot_mat(edge))
        radial = torch.randn(4, 3, dtype=dtype, device=device)
        # Original SO3Rotation has already fused reduced-l -> m-primary.
        # The native aligned primitive owns that permutation itself.
        inverse_order = torch.argsort(target.align.perm)
        wigner = rotation.wigner.index_select(1, inverse_order)
        wigner_inv = rotation.wigner_inv.index_select(2, inverse_order)

    def rc(module, value):
        if kind.startswith("attention"):
            return module(
                value,
                z[edges[0]],
                z[edges[1]],
                radial,
                edges,
                batch_size=3,
                batch=batch,
            )
        return module(value, 3, batch)

    def tc(module, value):
        if kind.startswith("attention"):
            return module(
                value,
                z[edges[0]],
                z[edges[1]],
                radial,
                edges,
                wigner,
                wigner_inv,
                batch_size=3,
                batch=batch,
            )
        return module(value, 3, batch)

    x = torch.randn(4, 9, 3, dtype=dtype, device=device, requires_grad=True)
    a, b = rc(reference, x), tc(target, x)
    _compare(
        a.reshape(-1, 3, 3),
        b.reshape(-1, 3, 3),
        "actual EV3 stress",
        representation_axes=(-2, -1),
    )
    assert torch.count_nonzero(a[2]) == torch.count_nonzero(b[2]) == 0
    covector = torch.randn_like(a)

    def loss(y):
        return (y * covector).sum().sin() + y.square().sum()

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, "actual stress input gradient", representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1e-5
        _compare(
            ha, hb, "actual stress input HVP", second=True, representation_axes=(-2,)
        )
    checks = parameter_gradient_check(
        report,
        reference,
        target,
        variable=x,
        reference_objective=lambda m, v: loss(rc(m, v)),
        target_objective=lambda m, v: loss(tc(m, v)),
        parameter_hvp_projections=3,
    )()
    assert any(name.startswith("input_parameter_mixed/") for name in checks)
    assert max(item.reference_norm for item in checks.values()) > 1e-5
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=item.worst_l2,
            reference_norm=item.reference_norm,
        )
        for name, item in checks.items()
    )
    # The table is source state, not a regenerated ideal constant. Preserve
    # perturbed fixed-buffer rounding too, and explicitly fold the basis map.
    reference.zero_padded_change_matrix[0, 0] += 1e-4
    native = copy.deepcopy(target)
    native.tensor_readout.coefficient_basis = "native"
    convert_stress_head(reference, native)
    expected = (
        native.tensor_readout.cyclic_basis.T
        @ reference.zero_padded_change_matrix.double()
    )
    assert torch.equal(native.tensor_readout.matrix, expected.to(dtype))


@pytest.mark.unit
def test_actual_ev3_complete_stress_model_conversion(dtype, device):
    from equitorch.tests.utils import equiformer_v3 as utils
    from equitorch.convert.models.equiformer_v3 import convert_weights, verify_conversion

    cfg = utils.default_cfg(
        num_channels=4,
        attn_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=6,
        regress_stress=True,
    )
    with utils.default_dtype(dtype):
        reference = utils.build_reference_model(cfg).to(device).eval()
        target = utils.build_eqt_model(cfg).to(device).eval()
    conversion = convert_weights(reference, target)
    assert conversion.complete
    frame = dict(
        pos=torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
            dtype=dtype,
            device=device,
        ),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    data = utils.fixture_data(frame, cfg, dtype)
    # The model is assembled from untouched original input/transformer/output
    # classes; the test harness supplies the shared graph dictionary.
    with utils.default_dtype(dtype):
        checked = verify_conversion(
            reference,
            target,
            data,
            conversion=conversion,
        )
    assert checked.fully_verified
    assert "stress" in checked.comparisons
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=item.worst_l2,
            reference_norm=item.reference_norm,
        )
        for name, item in checked.comparisons.items()
    )


@pytest.mark.unit
def test_actual_uma_compose_tensor(dtype, device):
    from equitorch.tests.utils import fairchem  # noqa: F401 - load original package
    from fairchem.core.models.uma.escn_md import compose_tensor
    from equitorch.nn.models.fairchem.common import global_basis_matrix
    from equitorch.tests.utils.equiformer_v3 import default_dtype

    module = SymmetricTensorReadout(dtype=dtype).to(device)
    x = torch.randn(5, 9, dtype=dtype, device=device, requires_grad=True)
    original = x @ global_basis_matrix(2).to(x).T
    with default_dtype(dtype):
        a = compose_tensor(original[:, :1], original[:, 4:])
    b = module.parts(x[:, :1], x[:, 4:])
    _compare(
        a.reshape(-1, 3, 3),
        b.reshape(-1, 3, 3),
        "actual UMA compose_tensor",
        representation_axes=(-2, -1),
    )
    ga = torch.autograd.grad(a.square().sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad(b.square().sum(), x, create_graph=True)[0]
    _compare(ga, gb, "actual UMA compose gradient", representation_axes=(-1,))
    for _ in range(3):
        v = torch.randn_like(x)
        ha = torch.autograd.grad((ga * v).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * v).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1
        _compare(
            ha, hb, "actual UMA compose HVP", second=True, representation_axes=(-1,)
        )


@pytest.mark.unit
def test_ev3_smooth_model_stress_physical_covariance(dtype, device):
    from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel
    from equitorch.tests.utils.equiformer_v3 import default_dtype

    torch.manual_seed(327)
    with default_dtype(dtype):
        model = (
            EquiformerV3EnergyModel(
                lmax=2,
                mmax=1,
                num_channels=4,
                attn_hidden_channels=4,
                num_heads=2,
                attn_alpha_channels=2,
                attn_value_channels=2,
                ffn_hidden_channels=6,
                num_layers=1,
                num_radial_basis=4,
                edge_channels=4,
                max_num_elements=10,
                regress_stress=True,
                attn_activation="sep-merge_gates2_swiglu",
                ffn_activation="sep-merge_gates2_swiglu",
                use_grid_mlp=False,
                frame_policy="smooth",
                otf_graph=False,
            )
            .to(device)
            .eval()
        )
    pos = torch.tensor(
        [[0.1, 0.2, -0.3], [0.8, -0.1, 0.4], [-0.3, 0.6, 0.5]],
        dtype=dtype,
        device=device,
    )
    index = torch.tensor([[0, 1, 0, 2, 1, 2], [1, 0, 2, 0, 2, 1]], device=device)
    data = dict(
        pos=pos,
        edge_index=index,
        ptr=torch.tensor([0, 3], device=device),
        batch=torch.zeros(3, dtype=torch.long, device=device),
        atomic_numbers=torch.tensor([1, 6, 8], device=device),
    )
    r = symmetry.rotation_matrix(dtype, device)
    a = model(dict(data))["stress"].reshape(-1, 3, 3)
    assert a.norm() > 1e-5
    b = model(dict(data, pos=pos @ r.T))["stress"].reshape(-1, 3, 3)
    _compare(
        r @ a @ r.T,
        b,
        "full smooth-model physical stress",
        representation_axes=(-2, -1),
    )
