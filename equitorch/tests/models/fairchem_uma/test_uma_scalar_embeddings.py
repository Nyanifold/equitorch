"""Actual charge/spin/dataset encodings and shared C09 phase kernels.

Charge/spin scalar conditions and dataset ids are invariant under O(3) and
translation. Encoded channels, parameter coordinates and their input/weight
derivatives are scalars. Graph permutations transport input rows and LabelRoute.
Null-spin AD follows the actual piecewise source branch, not a smooth extension.
Comparisons use mean/L2 and worst-vector; no equivariant componentwise abs error.
"""

import copy

import pytest
import torch

from equitorch.data import prepare_label_route, prepare_conditions
from equitorch.nn.conditioning import AliasedScalarEmbedding
from equitorch.nn.models.fairchem.embedding import ChgSpinEmbedding
from equitorch.convert.models.fairchem import (
    convert_charge_spin_embedding,
    convert_dataset_embedding,
)
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "kind,target,trainable",
    [
        (kind, target, flag)
        for kind in ("pos_emb", "lin_emb", "rand_emb")
        for target in ("charge", "spin")
        for flag in (False, True)
    ],
)
def test_actual_charge_spin_scalar_encoding(kind, target, trainable, dtype, device):
    from equitorch.tests.utils.fairchem import RefData  # noqa: F401 - actual package
    from fairchem.core.models.uma.nn.embedding import ChgSpinEmbedding as Original
    from equitorch.convert.base.verification import parameter_gradient_check

    torch.manual_seed(803)
    # Source lin_emb explicitly casts inputs to fp32, regardless of input dtype.
    # Its real parameter dtype must be fp32 for a legal source invocation.
    parameter_dtype = torch.float32 if kind == "lin_emb" else dtype
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(parameter_dtype)
        source = Original(kind, target, 6, grad=trainable, scale=0.7).to(device)
        native = ChgSpinEmbedding(kind, target, 6, grad=trainable, scale=0.7).to(device)
    finally:
        torch.set_default_dtype(previous)
    report = convert_charge_spin_embedding(source, native)
    assert report.complete
    x = torch.tensor(
        [0.0, 0.3, 2.0, 4.0], dtype=dtype, device=device, requires_grad=True
    )
    original = x.detach().clone()

    # The original linear-spin branch mutates its argument, so supply an actual
    # nonleaf clone to its untouched method while comparing the functional map.
    def rc(m, v):
        return m(v.clone())

    def tc(m, v):
        if kind == "rand_emb":
            v = prepare_conditions(
                {target:v}, (m.condition_spec,), num_nodes=0, num_graphs=v.shape[0],
                device=v.device,dtype=v.dtype,
            )[target]
        return m(v)

    a, b = rc(source, x), tc(native, x)
    assert torch.equal(x.detach(), original)
    _compare(a, b, "actual " + kind + " " + target, representation_axes=())
    covector = torch.randn_like(a)

    def objective(y):
        return (y * covector).sum().sin() + 0.2 * y.square().sum()

    if kind != "rand_emb":
        ga = torch.autograd.grad(objective(a), x, create_graph=True)[0]
        gb = torch.autograd.grad(objective(b), x, create_graph=True)[0]
        _compare(ga, gb, "charge/spin input gradient", representation_axes=())
        if target == "spin":
            assert ga[0] == gb[0] == 0
        for _ in range(3):
            direction = torch.randn_like(x)
            ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
            hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
            assert ha.norm() > 1e-5
            _compare(
                ha, hb, "charge/spin input HVP", second=True, representation_axes=()
            )
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=x,
        reference_objective=lambda m, v: objective(rc(m, v)),
        target_objective=lambda m, v: objective(tc(m,v)),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(parameter_dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in metrics.items()
    )
    cloned = copy.deepcopy(native)
    cloned.load_state_dict(native.state_dict())
    assert torch.equal(tc(native,x), tc(cloned,x))


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "trainable,training", [(a, b) for a in (False, True) for b in (False, True)]
)
def test_actual_dataset_alias_parameters_and_training_connectivity(
    trainable, training, dtype, device
):
    from equitorch.tests.utils.fairchem import RefData  # noqa: F401
    from fairchem.core.models.uma.nn.embedding import DatasetEmbedding as Original
    from equitorch.convert.base.verification import parameter_gradient_check

    torch.manual_seed(220)
    mapping = {"b": "b", "alias": "a", "a": "a", "unused": "unused"}
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        source = Original(4, trainable, mapping).to(device).train(training)
        native = (
            AliasedScalarEmbedding(4, mapping, trainable=trainable)
            .to(device)
            .train(training)
        )
    finally:
        torch.set_default_dtype(previous)
    report = convert_dataset_embedding(source, native)
    assert report.complete
    assert len(tuple(source.parameters())) == len(tuple(native.parameters())) == 4
    labels = ["alias", "b", "a"]
    route = prepare_label_route(labels, mapping, device=device)
    assert route.table_names == ("b", "a") and route.indices.tolist() == [1, 0, 1]
    expected, actual = source(labels), native(route)
    assert torch.equal(expected, actual)
    if trainable:
        gs = torch.autograd.grad(
            expected.square().sum(), tuple(source.parameters()), allow_unused=True
        )
        gn = torch.autograd.grad(
            actual.square().sum(), tuple(native.parameters()), allow_unused=True
        )
        for a, b in zip(gs, gn):
            assert (a is None) == (b is None)
            if a is not None:
                _compare(a, b, "dataset parameter connectivity", representation_axes=())
        if training:
            assert all(g is not None for g in gn)
        else:
            assert sum(g is None for g in gn) == 2
    probe = torch.randn(3, 4, dtype=dtype, device=device)
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=probe,
        reference_objective=lambda m, v: (
            (m(labels) * v).sum().sin() + 0.1 * m(labels).square().sum()
        ),
        target_objective=lambda m, v: (
            (m(route) * v).sum().sin() + 0.1 * m(route).square().sum()
        ),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=v.worst_l2,
            reference_norm=v.reference_norm,
        )
        for k, v in metrics.items()
    )
    permutation = [2, 0, 1]
    reordered = prepare_label_route(
        [labels[i] for i in permutation], mapping, device=device
    )
    assert torch.equal(native(reordered), actual[permutation])
    assert torch.equal(copy.deepcopy(native)(route), actual)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    reason="Original linear spin encoding mutates a leaf requiring gradients",
)
def test_original_linear_spin_leaf_input_pending():
    import equitorch.tests.utils.fairchem  # noqa: F401
    from fairchem.core.models.uma.nn.embedding import ChgSpinEmbedding as Original

    source = Original("lin_emb", "spin", 4, grad=True)
    source(torch.tensor([0.0, 1.0], requires_grad=True))


@pytest.mark.model
@pytest.mark.parity
def test_actual_dataset_conditioned_uma_backbone(dtype, device):
    from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data, _basis
    from equitorch.tests.utils.fairchem import RefData
    from equitorch.tests.utils.metrics import _check
    from equitorch.convert.models.fairchem import convert_atomic_data

    mapping = {"a": "a", "alias": "a", "b": "b"}
    source, native, conversion = _pair(dtype, device, dataset_mapping=mapping)
    data = _data(dtype, device)
    data["dataset"] = ["alias", "b"]
    canonical = convert_atomic_data(data, 5.0, dataset_mapping=mapping)
    basis = _basis(dtype, device)

    def rc(module, position):
        return module(RefData(**dict(data, pos=position)))["node_embedding"][:, :, None]

    def tc(module, position):
        return basis(module(dict(canonical, pos=position))["node_embedding"])[
            :, :, None
        ]

    _check(
        source,
        native,
        conversion,
        data["pos"],
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
        input_representation_axes=(-1,),
        objective=lambda output: output.square().sum() / 6,
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_scalar_embedding_fullgraph_phase_and_label_route(dtype, device):
    torch.manual_seed(305)
    module = ChgSpinEmbedding("pos_emb", "spin", 6, grad=True).to(
        device=device, dtype=dtype
    )
    x = torch.tensor([0.0, 0.2, 1.3, -0.1], dtype=dtype, device=device)
    tangent = torch.randn_like(x)

    def bundle(value, direction):
        gradient = torch.func.grad(lambda y: module(y).sin().sum())
        return (
            module(value),
            gradient(value),
            torch.func.jvp(gradient, (value,), (direction,))[1],
        )

    expected = bundle(x, tangent)
    actual = torch.compile(bundle, fullgraph=True)(x, tangent)
    for name, a, b in zip(("phase", "gradient", "HVP"), expected, actual):
        _compare(
            a,
            b,
            "compiled null scalar " + name,
            second=name == "HVP",
            representation_axes=(),
        )
    mapping = {"a": "a", "subset": "a", "b": "b"}
    labels = AliasedScalarEmbedding(4, mapping).to(device=device, dtype=dtype).train()
    route = prepare_label_route(["subset", "b", "a"], mapping, device=device)
    a, b = labels(route), torch.compile(labels, fullgraph=True)(route)
    _compare(a, b, "compiled label route", representation_axes=())
    active = tuple(labels.parameters())
    ga = torch.autograd.grad(a.square().sum(), active)
    gb = torch.autograd.grad(b.square().sum(), active)
    for left, right in zip(ga, gb):
        _compare(
            left,
            right,
            "compiled label parameter",
            representation_axes=tuple(range(left.ndim)),
        )
    exported = torch.export.export(labels, (route,)).module()
    assert torch.equal(exported(route), labels(route))
