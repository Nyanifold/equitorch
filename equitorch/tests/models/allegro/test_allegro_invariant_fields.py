"""Actual Allegro invariant input tracks and their construction-time layouts.

Scalar features/parameter coordinates are invariant; tensor coefficients and
their covectors carry O(3). Edge vectors are Cartesian. Scalar/tensor output
norm losses preserve representation L2/Frobenius checks, source-coordinate
mixed derivatives and three HVPs. Illegal representations are metadata tests,
not source equivalence oracles. No source forward is substituted.
"""

import copy

import pytest
import torch
from e3nn import o3

from equitorch import ChanneledIrreps, Irreps
from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.allegro.edgeembed import ProductTypeEmbedding
from equitorch.nn.models.allegro.tensorembed import TwoBodySphericalHarmonicTensorEmbed
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import allegro as utils, symmetry

dtype, device = symmetry.dtype, symmetry.device


def _target(kind, representation="2x0e+4x0e"):
    if kind == "product":
        return ProductTypeEmbedding(
            ["H", "C"], 6, irreps_in={"edge_embedding": representation}
        )
    return TwoBodySphericalHarmonicTensorEmbed(
        1, 3, irreps_in={"edge_embedding": representation}
    )


def _pair(kind, so3, dtype, device):
    with utils.default_dtype(dtype):
        args = dict(irreps_in={"edge_embedding": "2x0e+4x0e"})
        source = (
            utils.RefProductTypeEmbedding(["H", "C"], 6, **args)
            if kind == "product"
            else utils.RefTwoBodySphericalHarmonicTensorEmbed(1, 3, **args)
        ).to(device)
        target = _target(kind, "2x0+4x0" if so3 else "2x0e+4x0e").to(device)
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
        for name in source.state_dict():
            if name in target.state_dict() and not session.has_mapping(name):
                session.add(name, name)
    conversion = session.finish(
        source_constant=lambda _: None,
        target_constant=lambda name: (
            "Fixed SH convention" if name.endswith("sh.harmonics._scales") else None
        ),
    )
    return source, target, conversion


def _data(dtype, device):
    return dict(
        atom_types=torch.tensor([0, 1, 0, 1, 0, 1], device=device),
        edge_index=torch.tensor(
            [[0, 1, 2, 3, 4, 5, 0, 3], [1, 2, 0, 4, 5, 3, 2, 5]], device=device
        ),
        edge_vectors=torch.tensor(
            [
                [0.2, 0.4, 0.7],
                [0.8, -0.3, 0.4],
                [-0.5, 0.2, 0.3],
                [0.3, 0.6, -0.2],
                [-0.2, 0.7, 0.4],
                [0.4, -0.5, 0.3],
                [0.6, 0.2, -0.4],
                [0.2, -0.3, 0.8],
            ],
            dtype=dtype,
            device=device,
        ),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("kind", ["product", "tensor"])
@pytest.mark.parametrize("so3", [False, True])
def test_actual_scalar_field_layout_forward_and_source_hvps(kind, so3, dtype, device):
    source, target, conversion = _pair(kind, so3, dtype, device)
    assert target.input_layout.dim == target.input_layout.num_copies == 6
    assert target.input_layout.channels == 1 and not target.input_layout.channeled
    data = _data(dtype, device)
    x = (torch.randn(8, 6, dtype=dtype, device=device) * 0.3).requires_grad_()

    def call(module, value, reference=False):
        result = module(dict(data, edge_embedding=value))
        output = result["edge_embedding" if kind == "product" else "edge_features"]
        return output.transpose(-1, -2) if reference and kind == "tensor" else output

    a, b = call(source, x, True), call(target, x)
    axes = () if kind == "product" else (-2,)
    _compare(a, b, "actual invariant field forward", representation_axes=axes)

    def loss(value):
        return (value.square().sum() * value.new_tensor(0.1)).sin()

    ga, gb = [torch.autograd.grad(loss(y), x, create_graph=True)[0] for y in (a, b)]
    _compare(ga, gb, "invariant field gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "invariant field three-HVP", second=True, representation_axes=()
        )
    metrics = parameter_gradient_check(
        conversion,
        source,
        target,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: loss(call(m, v, True)),
        target_objective=lambda m, v: loss(call(m, v)),
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("kind", ["product", "tensor"])
@pytest.mark.parametrize(
    "representation",
    ["2x1o", "2x0o", "2x0e+1x1o", Irreps([]), ChanneledIrreps(Irreps("2x0e"), 1)],
)
def test_invariant_field_rejects_invalid_representation(kind, representation):
    with pytest.raises(ValueError, match="scalar|flat"):
        _target(kind, representation)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("kind", ["product", "tensor"])
@pytest.mark.parametrize("shape", [(1, 6), (8, 1), (8, 6, 1)])
def test_invariant_field_rejects_broadcast_rows_and_inferred_axes(kind, shape):
    model = _target(kind)
    data = _data(torch.float32, "cpu")
    with pytest.raises(ValueError):
        model(dict(data, edge_embedding=torch.randn(*shape)))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("kind", ["product", "tensor"])
def test_source_odd_scalar_metadata_is_rejected_atomically(kind):
    source, target, _ = _pair(kind, False, torch.float64, "cpu")
    field = source.in_field if kind == "product" else source.scalar_embedding_in_field
    source.irreps_in[field] = o3.Irreps("6x0o")
    before = copy.deepcopy(target.state_dict())
    session = ConversionSession(source, target)
    with pytest.raises(ConversionError, match="invariant field"):
        with session.planning():
            session.common()
    assert session.report.failures and not session.report.complete
    assert all(
        torch.equal(before[name], value) for name, value in target.state_dict().items()
    )


@pytest.mark.model
@pytest.mark.parity
def test_tensor_cached_vector_has_exact_cartesian_axis():
    model = _target("tensor")
    data = _data(torch.float32, "cpu")
    data.update(edge_embedding=torch.randn(8, 6), edge_vectors=torch.randn(8, 4))
    with pytest.raises(ValueError, match="Edge vectors"):
        model(data)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("kind", ["product", "tensor"])
def test_invariant_layout_cuda_compile_copy_reload_and_hvp(kind, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, _ = _pair(kind, False, dtype, "cuda")
    data = _data(dtype, "cuda")
    with utils.default_dtype(dtype):
        restored = _target(kind).cuda()
    restored.load_state_dict(target.state_dict())
    x = torch.randn(8, 6, dtype=dtype, device="cuda", requires_grad=True) * 0.2
    key = "edge_embedding" if kind == "product" else "edge_features"
    axes = () if kind == "product" else (-2,)

    def output(module, value):
        return module(dict(data, edge_embedding=value))[key]

    expected = output(source, x)
    if kind == "tensor":
        expected = expected.transpose(-1, -2)
    for model in (copy.deepcopy(target), restored):
        assert model.input_layout.dim == 6 and not model.input_layout.channeled
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        output(compiled, x)
        actual = output(compiled, x)
        _compare(
            expected,
            actual,
            "compiled invariant field output",
            representation_axes=axes,
        )

        def loss(value):
            return (value.square().sum() * value.new_tensor(0.1)).sin()

        ga = torch.autograd.grad(loss(expected), x, retain_graph=True)[0]
        gb = torch.autograd.grad(loss(actual), x)[0]
        _compare(
            ga, gb, "compiled invariant field input gradient", representation_axes=()
        )
        gradient = torch.func.grad(lambda value: loss(output(model, value)))

        def bundle(value, direction):
            second = torch.func.grad(lambda v: (gradient(v) * direction).sum())
            return gradient(value), second(value)

        materialized = torch.compile(bundle, fullgraph=True, dynamic=False)
        for _ in range(3):
            args = (x.detach(), torch.randn_like(x))
            for i, (a, b) in enumerate(zip(bundle(*args), materialized(*args))):
                _compare(
                    a,
                    b,
                    "compiled invariant field materialized HVP",
                    second=i == 1,
                    representation_axes=(),
                )
