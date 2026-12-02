"""Actual source SH subsets/copies, Cartesian policies and scalar-weight maps.

Vectors transform as polar/axial Cartesian coordinates; harmonic outputs carry
their declared O(3)/SO(3) m axes. Copies/channels are invariant. A fixed output
probe is a covector in that coefficient basis; gradient/Hessian comparisons
hold its coordinates fixed. Joint input storage is a vector plus four invariant
scalars. Source parameter comparisons retain full Source-coordinate Frobenius
norms. Actual reference forwards and angular routines are never replaced.
"""

import copy

import pytest
import torch
from e3nn import o3

from equitorch import Irreps, IrrepsOrderPlan
from equitorch.nn import SphericalHarmonicEmbedding
from equitorch.nn.models.nequip.embedding import SphericalHarmonicEdgeAttrs
from equitorch.nn.models.allegro.tensorembed import TwoBodySphericalHarmonicTensorEmbed
from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.tests.utils.metrics import _compare, _check, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry, nequip as nq, allegro as al

dtype, device = symmetry.dtype, symmetry.device


def _finish(source, target):
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    return session.finish(
        source_constant=lambda _: None,
        target_constant=lambda name: (
            "Declared harmonic normalization" if name.endswith("_scales") else None
        ),
    )


def _source_order(source):
    return IrrepsOrderPlan(source.sh.irreps_out, storage="mul_ir")


@pytest.mark.parity
@pytest.mark.parametrize(
    "spec,norm,normalize",
    [
        ("1x2e", "component", True),
        ("2x1o+1x3o", "norm", False),
        ("1x3o+1x0e+1x1o", "integral", True),
        ("1x1e+1x2e", "component", True),
    ],
)
def test_actual_nequip_sparse_copies_raw_order_and_three_hvps(
    spec, norm, normalize, dtype, device
):
    torch.manual_seed(189)
    with nq.default_dtype(dtype):
        source = nq.RefSphericalHarmonicEdgeAttrs(spec, norm, normalize).to(device)
        target = SphericalHarmonicEdgeAttrs(spec, norm, normalize).to(device)
    assert _finish(source, target).complete
    order = _source_order(source)
    index = torch.tensor(order.to_canonical, device=device)
    x = torch.randn(6, 3, dtype=dtype, device=device).requires_grad_()
    a = source({"edge_vectors": x})["edge_attrs"].index_select(-1, index)
    b = target({"edge_vectors": x})["edge_attrs"]
    _compare(a, b, "actual sparse SH", representation_axes=(-1,))
    probe = torch.randn_like(a)
    losses = [((v * probe).sum() * 0.1).sin() + 0.03 * v.square().sum() for v in (a, b)]
    gs = [torch.autograd.grad(v, x, create_graph=True)[0] for v in losses]
    _compare(*gs, "sparse SH input gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(x)
        hvps = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in gs
        ]
        _compare(*hvps, "sparse SH three HVP", second=True, representation_axes=(-1,))
    permutation = torch.tensor([4, 0, 5, 2, 1, 3], device=device)
    assert torch.equal(
        target({"edge_vectors": x[permutation]})["edge_attrs"], b[permutation]
    )
    with nq.default_dtype(dtype):
        restored = SphericalHarmonicEdgeAttrs(spec, norm, normalize).to(device)
    for clone in (copy.deepcopy(target), restored):
        clone.load_state_dict(target.state_dict())
        assert torch.equal(clone({"edge_vectors": x})["edge_attrs"], b)


@pytest.mark.parity
@pytest.mark.parametrize(
    "spec,norm,normalize,individual",
    [
        ("1x2e", "component", True, True),
        ("1x3o+1x1o", "norm", False, True),
        ("1x2e+1x0e+1x1o", "integral", True, True),
        ("1x2e+1x0e+1x1o", "component", True, False),
        ("1x2e+1x0e+1x2e", "component", True, True),
        ("1x2e+1x0e+1x2e", "norm", False, False),
    ],
)
def test_actual_allegro_sparse_basis_projection_permutation_and_parameter_hvps(
    spec, norm, normalize, individual, dtype, device
):
    torch.manual_seed(190)
    args = dict(
        irreps_in={"edge_embedding": "4x0e"},
        edge_sh_normalization=norm,
        edge_sh_normalize=normalize,
        weight_individual_irreps=individual,
    )
    with al.default_dtype(dtype):
        source = al.RefTwoBodySphericalHarmonicTensorEmbed(spec, 3, **args).to(device)
        target = TwoBodySphericalHarmonicTensorEmbed(
            spec,
            3,
            **args,
            tensor_basis_out_field="tensor_basis",
            tensor_embedding_out_field="tensor_embedding",
        ).to(device)
    conversion = _finish(source, target)
    if individual and spec.startswith("1x2e+"):
        assert any(
            "SH source irrep order" in t.operation for t in conversion.transforms
        )
    index = torch.tensor(_source_order(source).to_canonical, device=device)
    value = torch.randn(6, 7, dtype=dtype, device=device) * 0.4

    def call(module, x, reference=False):
        result = module(dict(edge_vectors=x[:, :3], edge_embedding=x[:, 3:]))
        basis = result["edge_attrs" if reference else "tensor_basis"]
        if reference:
            basis = basis.index_select(-1, index)
        # Return learned channels plus the actual unweighted basis as one
        # additional invariant channel, so both outputs participate in AD.
        features = result["edge_features" if reference else "tensor_embedding"]
        if reference:
            features = features.index_select(-1, index).transpose(-1, -2)
        return torch.cat((features, basis.unsqueeze(-1)), dim=-1).unsqueeze(-2)

    probe = torch.randn(6, target.irreps_edge_sh.dim, 1, 4, dtype=dtype, device=device)
    _check(
        source,
        target,
        conversion,
        value,
        reference_call=lambda m, x: call(m, x, True),
        target_call=call,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda out: (
            ((out * probe).sum() * 0.1).sin() + out.square().sum() * 0.03
        ),
    )


@pytest.mark.parity
def test_output_dtype_is_actual_construction_policy_after_move():
    with nq.default_dtype(torch.float32):
        source = nq.RefSphericalHarmonicEdgeAttrs("1x2e").double()
        target = SphericalHarmonicEdgeAttrs("1x2e").double()
    assert _finish(source, target).complete
    x = torch.randn(6, 3, dtype=torch.float64)
    a, b = [m({"edge_vectors": x})["edge_attrs"] for m in (source, target)]
    assert a.dtype == b.dtype == torch.float32
    _compare(a, b, "construction output dtype", representation_axes=(-1,))
    with nq.default_dtype(torch.float64):
        wrong = SphericalHarmonicEdgeAttrs("1x2e")
    with pytest.raises(ConversionError, match="dtype policy"):
        _finish(source, wrong)


@pytest.mark.parity
@pytest.mark.parametrize("parity", [-1, 1, None])
def test_shared_basis_group_actions_and_zero_input(parity, dtype, device):
    labels = Irreps([(2, (1, parity)), (1, (3, None if parity is None else parity**3))])
    model = SphericalHarmonicEmbedding(labels, input_parity=parity).to(device)
    # Actual e3nn coefficients on the explicitly permuted coordinate input.
    src = o3.SphericalHarmonics(
        "2x1o+1x3o" if parity != 1 else "2x1e+1x3e", True, "component"
    ).to(device)
    order = IrrepsOrderPlan(src.irreps_out, storage="mul_ir")
    x = torch.randn(6, 3, dtype=dtype, device=device)
    a = src(x[..., [1, 2, 0]])[..., list(order.to_canonical)]
    b = model(x)
    _compare(a, b, "shared native harmonic basis", representation_axes=(-1,))
    rotation = symmetry.rotation_matrix(dtype, device)
    rotated = model(x @ rotation.T)
    expected = symmetry.rotate_features(b, labels)
    symmetry.assert_equivariant(rotated, expected)
    if parity is not None:
        symmetry.assert_equivariant(
            model((-x if parity == -1 else x) @ rotation.T),
            symmetry.rotate_features(b, labels, improper=True),
        )
    assert torch.isfinite(model(torch.zeros_like(x))).all()


@pytest.mark.parity
@pytest.mark.parametrize("problem", ["normalization", "degrees", "basis", "parity"])
def test_conversion_rejects_shape_equal_wrong_sh_policy(problem):
    source = o3.SphericalHarmonics(
        "1x2e" if problem != "parity" else "1x1e", True, "component"
    )
    target = SphericalHarmonicEmbedding(
        "5x0e" if problem == "degrees" else ("1x1o" if problem == "parity" else "1x2e"),
        input_parity=-1,
        cartesian_order=(0, 1, 2) if problem == "basis" else (2, 0, 1),
        normalization="norm" if problem == "normalization" else "component",
    )
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError):
        _finish(source, target)
    assert all(torch.equal(v, target.state_dict()[k]) for k, v in before.items())


@pytest.mark.parity
def test_shared_sh_constructor_rejects_invalid_domains():
    for spec, parity in (
        (Irreps([]), -1),
        ("1x0o", -1),
        ("1x1e", -1),
        ("1x1o", 1),
        ("1x1", -1),
        ("1x1o", None),
    ):
        with pytest.raises(ValueError):
            SphericalHarmonicEmbedding(spec, input_parity=parity)
    for p in (True, 0, 1.0):
        with pytest.raises(ValueError):
            SphericalHarmonicEmbedding("1x1o", input_parity=p)
    for order in ((0, 0, 1), (0, 1), (True, 1, 2), (0.0, 1, 2)):
        with pytest.raises(ValueError):
            SphericalHarmonicEmbedding("1x1o", input_parity=-1, cartesian_order=order)


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
def test_shared_sh_cuda_compile_export_three_hvps(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(192)
    model = SphericalHarmonicEmbedding(
        "2x1o+1x3o", input_parity=-1, cartesian_order=(2, 0, 1)
    ).cuda()
    x = torch.randn(6, 3, device="cuda", dtype=dtype, requires_grad=True)
    compiled = torch.compile(model, fullgraph=True, dynamic=False)
    compiled(x)
    a, b = model(x), compiled(x)
    _compare(a, b, "compiled sparse SH", representation_axes=(-1,))
    probe = torch.randn_like(a)
    ga, gb = [torch.autograd.grad(((v * probe).sum() * 0.1).sin(), x)[0] for v in (a, b)]
    _compare(ga, gb, "compiled sparse SH gradient", representation_axes=(-1,))
    gradient = torch.func.grad(lambda v: ((model(v) * probe).sum() * 0.1).sin())

    def bundle(value, direction):
        second = torch.func.grad(lambda v: (gradient(v) * direction).sum())
        return gradient(value), second(value)

    materialized = torch.compile(bundle, fullgraph=True, dynamic=False)
    for _ in range(3):
        args = (x.detach(), torch.randn_like(x))
        for u, v in zip(bundle(*args), materialized(*args)):
            _compare(
                u, v, "compiled sparse SH 3HVP", second=True, representation_axes=(-1,)
            )
    exported = torch.export.export(model, (x.detach(),))
    _compare(a, exported.module()(x), "exported sparse SH", representation_axes=(-1,))


@pytest.mark.parity
@pytest.mark.parametrize("spec", ["1x0e+1x2e", "1x2e+1x0e+1x2e"])
def test_actual_nequip_full_model_sparse_raw_copies(spec, dtype, device):
    """Trace actual raw SH blocks through TP/linear/Gate and graph energies."""
    torch.manual_seed(191)
    cfg = nq.default_cfg(
        type_names=["H", "O"],
        num_features=3,
        num_layers=2,
        l_max=2,
        num_bessels=4,
        radial_mlp_width=5,
        do_derivatives=False,
    )
    cfg["irreps_edge_sh"] = spec
    with nq.default_dtype(dtype):
        source = nq.build_reference_model(cfg).to(device)
        target = nq.build_eqt_model(cfg).to(device)
    conversion = nq.convert_weights(source, target)
    data = dict(
        atom_types=torch.tensor([0, 1, 0, 1, 0], device=device),
        batch=torch.tensor([0, 0, 0, 1, 1], device=device),
        ptr=torch.tensor([0, 3, 5], device=device),
        edge_index=torch.tensor(
            [[0, 1, 1, 2, 3, 4], [1, 0, 2, 1, 4, 3]], device=device
        ),
    )
    x = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.4, 0.6, -0.2],
            [-0.3, 0.8, 0.2],
            [2.0, 2.0, 2.0],
            [2.6, 1.8, 2.4],
        ],
        dtype=dtype,
        device=device,
    )

    from equitorch.convert.models.nequip import reference_input

    def energy(module, value, reference=False):
        inputs = dict(data, pos=value)
        return module(reference_input(inputs) if reference else inputs)[
            "total_energy"
        ].reshape(2, 1, 1, 1)

    # Source PerTypeScaleShift accumulates output in fp64 even when the
    # descriptor/weights/positions compute in fp32. Keep actual output dtype
    # checks and use the declared backbone precision's existing budget.
    _check(
        source,
        target,
        conversion,
        x,
        reference_call=lambda m, v: energy(m, v, True),
        target_call=energy,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        comparison_dtype=dtype,
        objective=lambda y: (y.sum() * 0.1).sin() + y.square().sum() * 0.03,
    )
    verified = nq.verify_conversion(
        source,
        target,
        dict(data, pos=x),
        outputs={"total_energy": ()},
        conversion=conversion,
    )
    assert verified.fully_verified


@pytest.mark.parity
def test_source_graph_metadata_uses_explicit_counts_and_preserves_live_data():
    from equitorch.convert.models.nequip import reference_input
    from equitorch.convert.models.allegro import reference_input as allegro_input
    from equitorch.nn.models.nequip.atomwise import AtomwiseReduce

    data = dict(
        pos=torch.randn(4, 3, requires_grad=True),
        cell=torch.eye(3).repeat(3, 1, 1).requires_grad_(),
        unit_shifts=torch.tensor([[1, 0, 0], [0, -1, 0]]),
        edge_vectors=torch.zeros(2, 3),
        edge_lengths=torch.zeros(2, 1),
        batch=torch.tensor([1, 0, 1, 0], dtype=torch.int32),
        ptr=torch.tensor([0, 2, 4, 4]),
        values=torch.randn(4, 2, requires_grad=True),
    )
    source = nq.RefAtomwiseReduce(
        field="values", out_field="sums", reduce="sum", irreps_in={"values": "2x0e"}
    )
    target = AtomwiseReduce(field="values", out_field="sums")
    for prepare in (reference_input, allegro_input):
        prepared = prepare(data)
        assert prepared["pos"] is data["pos"] and prepared["cell"] is data["cell"]
        assert prepared["batch"].dtype == torch.int64
        assert torch.equal(prepared["num_atoms"], torch.tensor([2, 2, 0]))
        assert torch.equal(prepared["edge_cell_shift"], data["unit_shifts"].float())
        assert "edge_vectors" not in prepared and "edge_lengths" not in prepared
        a, b = source(prepared)["sums"], target(dict(data))["sums"]
        _compare(a, b, "actual explicit source graph count", representation_axes=())
        assert a.shape == (3, 2) and torch.equal(a[2], torch.zeros(2))
    assert data["batch"].dtype == torch.int32 and "num_atoms" not in data
    for change in (
        dict(ptr=torch.tensor([0, 3, 4, 4])),
        dict(ptr=torch.tensor([1, 2, 4, 4])),
        dict(batch=torch.tensor([1.0, 0.0, 1.0, 0.0])),
        dict(batch=torch.tensor([2, 0, 1, 0])),
    ):
        with pytest.raises((ValueError, RuntimeError)):
            reference_input(dict(data, **change))
