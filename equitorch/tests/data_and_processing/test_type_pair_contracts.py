"""Discrete endpoint species and actual invariant pair-conditioned operations.

Types/indices are invariant discrete labels, without continuous derivatives.
Node permutations transport indices, edge permutations transport pair columns.
Radial inputs, outputs and their covectors/HVPs are invariant scalars. Source
parameter derivatives retain complete Frobenius coordinates and three probes.
Provided pair tables are authoritative, preserving actual source cache policy.
"""

import copy

import pytest
import torch

from equitorch.data import edge_type_pairs
from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.allegro.edgeembed import ProductTypeEmbedding
from equitorch.nn.models.allegro.scalarembed import TwoBodySplineScalarEmbed
from equitorch.nn.models.allegro.spline import PerClassSpline
from equitorch.nn.models.nequip.embedding import EdgeLengthNormalizer
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry, allegro, nequip

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture
def _compile_scope():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.contract
@pytest.mark.parametrize("integer_dtype", [torch.int32, torch.int64])
def test_pair_domains_order_and_empty_rows(integer_dtype, device):
    types = torch.tensor([2, 0, 1, 2], device=device, dtype=integer_dtype)
    edges = torch.tensor([[0, 1], [2, 3], [1, 2]], device=device, dtype=integer_dtype).T
    expected = torch.tensor([[2, 1, 0], [0, 2, 1]], device=device)
    for labels in (types, types[:, None]):
        assert torch.equal(edge_type_pairs(labels, edges, 3), expected)
    assert torch.equal(edge_type_pairs(types, edges.flip(0), 3), expected.flip(0))
    order = torch.tensor([2, 0, 3, 1], device=device)
    inverse = torch.argsort(order)
    assert torch.equal(
        edge_type_pairs(types[order], inverse[edges.long()], 3), expected
    )
    assert torch.equal(edge_type_pairs(None, None, 3, provided=expected), expected)
    for labels in (types, types[:0]):
        assert edge_type_pairs(labels, edges[:, :0], 3).shape == (2, 0)


def _pair(kind, dtype, device):
    names = ["H", "C", "O"]
    with allegro.default_dtype(dtype):
        if kind == "product":
            args = dict(
                type_names=names,
                initial_embedding_dim=6,
                irreps_in={"edge_embedding": "4x0e"},
            )
            source, target = (
                allegro.RefProductTypeEmbedding(**args),
                ProductTypeEmbedding(**args),
            )
        elif kind == "spline":
            args = dict(
                type_names=names, num_splines=4, spline_span=2, module_output_dim=3
            )
            source, target = (
                allegro.RefTwoBodySplineScalarEmbed(**args),
                TwoBodySplineScalarEmbed(**args),
            )
        else:
            args = dict(
                r_max=5.0,
                type_names=names,
                per_edge_type_cutoff={"H": {"C": 3.0}, "C": {"O": 4.0}},
            )
            source, target = (
                nequip.RefEdgeLengthNormalizer(**args),
                EdgeLengthNormalizer(**args),
            )
    source, target = (
        source.to(device=device, dtype=dtype),
        target.to(device=device, dtype=dtype),
    )
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    return source, target, report


def _call(kind, module, value, *, reference=False, provided=False):
    edges = torch.tensor([[0, 1, 2, 3, 0], [1, 2, 3, 0, 2]], device=value.device)
    types = torch.tensor([0, 1, 2, 0], device=value.device, dtype=torch.int32)
    data = dict(atom_types=types, edge_index=edges, edge_vectors=value.new_ones(5, 3))
    if provided:
        # Deliberately differs from node-derived pairs while remaining valid.
        pairs = torch.tensor(
            [[2, 1, 0, 2, 1], [0, 2, 1, 0, 2]], device=value.device, dtype=torch.int32
        )
        data["edge_type_flat" if reference else "edge_type"] = pairs
    field = (
        "edge_embedding"
        if kind == "product"
        else (
            "edge_lengths"
            if kind == "cutoff"
            else "normed_edge_lengths"
            if reference
            else "norm_length"
        )
    )
    data[field] = value
    output = module(data)
    if provided:
        assert output["edge_type_flat" if reference else "edge_type"] is pairs
    key = (
        ("normed_edge_lengths" if reference else "norm_length")
        if kind == "cutoff"
        else "edge_embedding"
    )
    return output[key]


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["product", "spline", "cutoff"])
def test_actual_pair_conditioned_forward_and_derivatives(kind, dtype, device):
    torch.manual_seed(713)
    source, target, report = _pair(kind, dtype, device)
    x = (
        torch.rand(5, 4 if kind == "product" else 1, dtype=dtype, device=device) * 0.6
        + 0.13
    ).requires_grad_()

    def objective(value):
        return (value.sin() + 0.03 * value.square()).sum()

    for provided in (False, True):
        a = _call(kind, source, x, reference=True, provided=provided)
        b = _call(kind, target, x, provided=provided)
        _compare(a, b, "pair forward", representation_axes=())
        ga, gb = [
            torch.autograd.grad(objective(y), x, create_graph=True)[0] for y in (a, b)
        ]
        _compare(ga, gb, "pair input gradient", representation_axes=())
        for _ in range(3):
            direction = torch.randn_like(x)
            ha, hb = [
                torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
                for g in (ga, gb)
            ]
            _compare(ha, hb, "pair three-HVP", representation_axes=(), second=True)
        checked = parameter_gradient_check(
            report,
            source,
            target,
            variable=x,
            parameter_hvp_projections=3,
            reference_objective=lambda m, v: objective(
                _call(kind, m, v, reference=True, provided=provided)
            ),
            target_objective=lambda m, v: objective(
                _call(kind, m, v, provided=provided)
            ),
        )()
        assert checked
    restored = copy.deepcopy(target)
    restored.load_state_dict(target.state_dict())
    _compare(
        _call(kind, target, x),
        _call(kind, restored, x),
        "pair reload",
        representation_axes=(),
    )


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.parametrize("kind", ["product", "spline", "cutoff"])
@pytest.mark.parametrize("provided", [False, True])
def test_pair_compiled_joint_ad(kind, provided, dtype, device, _compile_scope):
    _, target, _ = _pair(kind, dtype, device)
    x = (
        torch.rand(5, 4 if kind == "product" else 1, dtype=dtype, device=device) * 0.6
        + 0.13
    )
    state = dict(target.named_parameters())

    class Observation(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        def forward(self, inputs):
            return _call(kind, self.model, inputs, provided=provided)

    observation = Observation(target)

    def objective(parameters, value):
        output = torch.func.functional_call(
            observation,
            {"model." + n: p for n, p in parameters.items()},
            (value,),
        )
        return (output.sin() + 0.03 * output.square()).sum()

    def bundle(parameters, value, directions, tangent):
        return torch.func.jvp(
            torch.func.grad(objective, argnums=(0, 1)),
            (parameters, value),
            (directions, tangent),
        )

    directions = {n: torch.randn_like(p) for n, p in state.items()}
    tangent = torch.randn_like(x)
    expected = bundle(state, x, directions, tangent)
    observed = torch.compile(bundle, fullgraph=True)(state, x, directions, tangent)
    for a, b in zip(
        torch.utils._pytree.tree_leaves(expected),
        torch.utils._pytree.tree_leaves(observed),
    ):
        _compare(
            a,
            b,
            "pair compiled joint AD",
            representation_axes=tuple(range(a.ndim)),
            second=True,
        )


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["product", "spline", "cutoff"])
@pytest.mark.parametrize("pair", [(-1, 3), (2, -1), (3, -3)])
def test_invalid_endpoints_cannot_alias_valid_table_rows(kind, pair):
    _, target, _ = _pair(kind, torch.float32, "cpu")
    # For the three-type fixture these invalid endpoints all pack to valid rows.
    pairs = torch.tensor([pair], dtype=torch.long).T
    assert 0 <= int(pairs[0, 0] * 3 + pairs[1, 0]) < 9
    data = dict(edge_type=pairs)
    field = (
        "edge_embedding"
        if kind == "product"
        else "edge_lengths"
        if kind == "cutoff"
        else "norm_length"
    )
    data[field] = torch.ones(1, 4 if kind == "product" else 1)
    data["edge_vectors"] = torch.ones(1, 3)
    before = dict(data)
    with pytest.raises(RuntimeError, match="edge_type outside declared type domain"):
        target(data)
    assert data.keys() == before.keys() and all(data[k] is v for k, v in before.items())


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["product", "spline"])
def test_failed_embedding_does_not_publish_pair_cache(kind):
    _, target, _ = _pair(kind, torch.float32, "cpu")
    field = "edge_embedding" if kind == "product" else "norm_length"
    data = dict(
        atom_types=torch.tensor([0, 1]), edge_index=torch.tensor([[0, 1], [1, 0]])
    )
    data[field] = torch.ones(2, 1 if kind == "product" else 2)
    with pytest.raises(ValueError):
        target(data)
    assert "edge_type" not in data


@pytest.mark.contract
@pytest.mark.parametrize("policy", ["span", "frequency", "output_dtype"])
def test_spline_nonparameter_contract_mismatch_is_atomic(policy):
    with allegro.default_dtype(torch.float32):
        if policy == "output_dtype":
            source = allegro.RefTwoBodySplineScalarEmbed(
                ["H", "C"], num_splines=4, spline_span=2, module_output_dim=3
            ).double()
        else:
            source = allegro.RefPerClassSpline(4, 3, 4, 2, dtype=torch.float64)
    with allegro.default_dtype(torch.float64):
        target = (
            TwoBodySplineScalarEmbed(
                ["H", "C"], num_splines=4, spline_span=2, module_output_dim=3
            )
            if policy == "output_dtype"
            else PerClassSpline(4, 3, 4, 1 if policy == "span" else 2)
        )
    if policy == "frequency":
        source._const *= 1.1
    before = copy.deepcopy(target.state_dict())
    session = ConversionSession(source, target)
    with pytest.raises(ConversionError, match="Spline.*differs"):
        with session.planning():
            session.common()
    assert not session.report.complete
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["product", "spline", "cutoff"])
def test_pair_conditioned_empty_edges(kind, dtype, device):
    _, target, _ = _pair(kind, dtype, device)
    data = dict(
        atom_types=torch.empty(0, dtype=torch.long, device=device),
        edge_index=torch.empty(2, 0, dtype=torch.long, device=device),
        edge_vectors=torch.empty(0, 3, dtype=dtype, device=device),
    )
    field = (
        "edge_embedding"
        if kind == "product"
        else "edge_lengths"
        if kind == "cutoff"
        else "norm_length"
    )
    data[field] = torch.empty(
        0, 4 if kind == "product" else 1, dtype=dtype, device=device
    )
    output = target(data)
    key = "norm_length" if kind == "cutoff" else "edge_embedding"
    assert output[key].shape == (
        0,
        6 if kind == "product" else 3 if kind == "spline" else 1,
    )
    assert output["edge_type"].shape == (2, 0)


@pytest.mark.contract
def test_current_native_spline_metadata_converts_without_alias_fields():
    _, source, _ = _pair("spline", torch.float64, "cpu")
    target = copy.deepcopy(source)
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    report = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert report.complete and target.output_dtype == torch.float64
    assert target.spline.frequency == source.spline.frequency


@pytest.mark.contract
@pytest.mark.parametrize(
    "bad",
    [torch.tensor([[-1], [3]]), torch.ones(2, 1), torch.ones(2, 1, dtype=torch.bool)],
)
def test_pair_validation_happens_before_row_major_packing(bad):
    with pytest.raises((ValueError, RuntimeError), match="integer|domain"):
        edge_type_pairs(None, None, 2, provided=bad)


@pytest.mark.contract
@pytest.mark.parametrize("shape", [(4,), (1, 1), (4, 2)])
def test_spline_rejects_broadcast_and_unshaped_distances(shape):
    spline = PerClassSpline(2, 3, 4, 2)
    with pytest.raises(ValueError, match="Spline inputs"):
        spline(torch.ones(*shape), torch.zeros(4, dtype=torch.long))


@pytest.mark.contract
@pytest.mark.parametrize("kind", ["product", "spline"])
def test_actual_normalizer_cache_is_reused_without_node_fields(kind, dtype, device):
    source_norm, target_norm, _ = _pair("cutoff", dtype, device)
    source_embed, target_embed, _ = _pair(kind, dtype, device)
    initial = dict(
        atom_types=torch.tensor([0, 1, 2], device=device),
        edge_index=torch.tensor([[0, 1, 2, 0], [1, 2, 0, 2]], device=device),
        edge_vectors=torch.ones(4, 3, dtype=dtype, device=device),
        edge_lengths=torch.full((4, 1), 0.7, dtype=dtype, device=device),
    )
    a, b = source_norm(dict(initial)), target_norm(dict(initial))
    source_pairs, target_pairs = a["edge_type_flat"], b["edge_type"]
    assert torch.equal(source_pairs, target_pairs)
    for data in (a, b):
        del data["atom_types"], data["edge_index"]
    if kind == "product":
        values = torch.randn(4, 4, dtype=dtype, device=device)
        a["edge_embedding"], b["edge_embedding"] = values, values
    a, b = source_embed(a), target_embed(b)
    assert a["edge_type_flat"] is source_pairs and b["edge_type"] is target_pairs
    _compare(
        a["edge_embedding"],
        b["edge_embedding"],
        "actual shared pair cache pipeline",
        representation_axes=(),
    )
