"""Explicit condition row domains and canonical dataset routing.

Conditions, ids and parameter coordinates are invariant scalars. Node/graph
permutations transport row domains and indices; continuous gradients/HVPs use
the corresponding scalar coordinates. Source class forward methods remain
untouched, including categorical truncation and unused-table AD policies.
"""

import copy

import pytest
import torch

from equitorch.data import ConditionSpec, LabelRoute, prepare_conditions, prepare_label_route
from equitorch.nn import ScalarConditionEmbedding, AliasedScalarEmbedding
from equitorch.convert.models.mace import condition_specs_from_mace, convert_joint_embedding
from equitorch.convert.models.fairchem import convert_dataset_embedding
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry, mace as utils

dtype, device = symmetry.dtype, symmetry.device


def _specs():
    return {
        "charge": dict(
            type="categorical", per="graph", emb_dim=3, num_classes=7, offset=3
        ),
        "temperature": dict(type="continuous", per="graph", emb_dim=3, in_dim=1),
        "observable": dict(type="continuous", per="atom", emb_dim=4, in_dim=2),
    }


@pytest.mark.contract
def test_actual_condition_embedding_empty_graph_domain_and_derivatives(dtype, device):
    from mace.modules.embeddings import GenericJointEmbedding

    specs = condition_specs_from_mace(_specs())
    with utils.default_dtype(dtype):
        source = GenericJointEmbedding(
            base_dim=5, embedding_specs=_specs(), out_dim=5
        ).to(device)
        target = ScalarConditionEmbedding(specs, 5).to(device)
    conversion = convert_joint_embedding(source, target)
    batch = torch.tensor([0, 2, 0, 2, 2], device=device)
    x = torch.randn(13, dtype=dtype, device=device, requires_grad=True)

    def raw(value):
        return dict(
            charge=torch.tensor([-1.5, 0.4, 1.2], dtype=dtype, device=device),
            temperature=value[:3],
            observable=value[3:].reshape(5, 2),
        )

    def canonical(value):
        return prepare_conditions(
            raw(value), specs, num_nodes=5, num_graphs=3, device=device, dtype=dtype
        )

    assert torch.equal(canonical(x)["charge"], torch.tensor([1, 3, 4], device=device))
    a, b = source(batch, raw(x)), target(batch, canonical(x), num_graphs=3)
    _compare(a, b, "actual explicit graph condition", representation_axes=())

    def loss(value):
        return (value.square().sum() * value.new_tensor(0.1)).sin()

    ga, gb = [
        torch.autograd.grad(loss(value), x, create_graph=True)[0] for value in (a, b)
    ]
    _compare(ga, gb, "condition domain input gradient", representation_axes=())
    assert ga[1] == gb[1] == 0  # The declared empty graph retains its row.
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha, hb, "condition domain three-HVP", second=True, representation_axes=()
        )
    metrics = parameter_gradient_check(
        conversion,
        source,
        target,
        variable=x,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: loss(m(batch, raw(v))),
        target_objective=lambda m, v: loss(m(batch, canonical(v), num_graphs=3)),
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


@pytest.mark.contract
@pytest.mark.parametrize("training", [False, True])
def test_actual_dataset_iterator_and_unused_parameter_connectivity(
    training, dtype, device
):
    from equitorch.tests.utils import fairchem  # noqa: F401 - actual source loader
    from fairchem.core.models.uma.nn.embedding import DatasetEmbedding

    mapping = {"a": "a", "alias": "a", "b": "b", "unused": "b"}
    with utils.default_dtype(dtype):
        source = DatasetEmbedding(4, True, mapping).to(device).train(training)
        target = AliasedScalarEmbedding(4, mapping).to(device).train(training)
    convert_dataset_embedding(source, target)
    labels = ["alias", "b", "a"]
    route = prepare_label_route(iter(labels), mapping, device=device)
    assert route.indices.shape == (3,) and route.table_names == ("a", "b")
    a, b = source(iter(labels)), target(route)
    assert torch.equal(a, b)
    gs, gt = [
        torch.autograd.grad(
            value.square().sum(), tuple(model.parameters()), allow_unused=True
        )
        for value, model in ((a, source), (b, target))
    ]
    for u, v in zip(gs, gt):
        assert (u is None) == (v is None)
        if u is not None:
            _compare(
                u,
                v,
                "iterator dataset parameter gradient",
                representation_axes=tuple(range(u.ndim)),
            )
    for clone in (
        copy.deepcopy(target),
        AliasedScalarEmbedding(4, mapping)
        .to(dtype=dtype, device=device)
        .train(training),
    ):
        clone.load_state_dict(target.state_dict())
        assert torch.equal(clone(route), b)


@pytest.mark.contract
def test_graph_count_and_row_domain_rejection():
    specs = (
        ConditionSpec("x", "continuous", "graph", 3),
        ConditionSpec("y", "categorical", "graph", 2, num_classes=3),
    )
    model = ScalarConditionEmbedding(specs, 4)
    batch = torch.tensor([0, 1])
    features = dict(x=torch.ones(2, 1), y=torch.zeros(2, dtype=torch.long))
    with pytest.raises(TypeError, match="num_graphs"):
        model(batch, features)
    for count in (True, -1, 2.0):
        with pytest.raises(ValueError, match="num_graphs"):
            model(batch, features, num_graphs=count)
    with pytest.raises(ValueError, match="rows/device"):
        model(batch, dict(features, x=torch.ones(3, 1)), num_graphs=2)
    with pytest.raises(RuntimeError, match="graph domain"):
        model(torch.tensor([0, 2]), features, num_graphs=2)
    for rows in (True, -1, 2.0):
        with pytest.raises(ValueError):
            prepare_conditions(
                features,
                specs,
                num_nodes=rows,
                num_graphs=2,
                device="cpu",
                dtype=torch.float32,
            )
    with pytest.raises(ValueError, match="unique"):
        prepare_conditions(
            features,
            (specs[0], specs[0]),
            num_nodes=2,
            num_graphs=2,
            device="cpu",
            dtype=torch.float32,
        )
    with pytest.raises(ValueError, match="dtype"):
        prepare_conditions(
            features, specs, num_nodes=2, num_graphs=2, device="cpu", dtype=torch.int64
        )


@pytest.mark.contract
def test_route_rejects_alias_coordinates_and_unused_active_rows():
    mapping = {"a": "a", "alias": "a", "b": "b"}
    model = AliasedScalarEmbedding(4, mapping).eval()
    with pytest.raises(ValueError):
        model(LabelRoute(("alias",), torch.tensor([0])))
    with pytest.raises(RuntimeError, match="active table"):
        model(LabelRoute(("a", "b"), torch.tensor([0, 0])))
    with pytest.raises(RuntimeError, match="active table"):
        model(LabelRoute(("a",), torch.tensor([-1])))
    with pytest.raises(ValueError):
        LabelRoute(["a"], torch.tensor([0]))
    with pytest.raises(ValueError):
        LabelRoute(("a", "a"), torch.tensor([0]))
    with pytest.raises(ValueError):
        LabelRoute(("a",), torch.tensor([0.0]))
    # Mapping is one-hop, as in Source; a target need not map to itself.
    chain = {"a": "b", "b": "c", "c": "c"}
    route = prepare_label_route(iter(["a", "b"]), chain, device="cpu")
    assert route.table_names == ("b", "c")
    assert AliasedScalarEmbedding(4, chain)(route).shape == (2, 4)


@pytest.mark.contract
def test_empty_declared_domains_preserve_shapes():
    spec = ConditionSpec("x", "continuous", "graph", 3)
    prepared = prepare_conditions(
        {"x": torch.empty(0)},
        (spec,),
        num_nodes=0,
        num_graphs=0,
        device="cpu",
        dtype=torch.float32,
    )
    assert ScalarConditionEmbedding((spec,), 4)(
        torch.empty(0, dtype=torch.long), prepared, num_graphs=0
    ).shape == (0, 4)
    assert AliasedScalarEmbedding(0, {"a": "a"})(
        prepare_label_route([], {"a": "a"}, device="cpu")
    ).shape == (0, 0)
