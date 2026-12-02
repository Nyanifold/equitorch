"""Graph category preparation and actual NequIP embedding/model contracts.

Category ids, embeddings and parameter coordinates are O(3)/translation
invariant. Node permutations transport types, batch and embedding rows.
Positions/forces transform as Cartesian vectors. Joint parameter errors retain
all Frobenius coordinates, including unused category rows.
"""

import copy

import pytest
import torch
from torch.func import functional_call

from equitorch.data import ConditionSpec, SpeciesTable, prepare_conditions
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.nn.models.nequip.embedding import NodeTypeEmbed
from equitorch.convert import ConversionError
from equitorch.convert.models.nequip import (
    convert_atomic_data,
    convert_weights,
    model_input,
    reference_input,
    verify_conversion,
)
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import nequip as tn, symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture
def _source_global_precision():
    precision = torch.backends.fp32_precision
    default_dtype = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.backends.fp32_precision = precision
        torch.set_default_dtype(default_dtype)


def _config():
    return [
        dict(field="charge", num_features=3, min=-2, max=2),
        dict(field="spin", num_features=2, min=1, max=4),
    ]


@pytest.mark.model
@pytest.mark.parity
def test_actual_embedding_canonical_conditions_and_joint_ad(dtype, device):
    with tn.default_dtype(dtype):
        source = tn.RefNodeTypeEmbed(
            ["O", "H"], 4, categorical_graph_field_embed=_config()
        ).to(device)
        native = NodeTypeEmbed(
            ["O", "H"], 4, categorical_graph_field_embed=_config()
        ).to(device)
    conversion = convert_weights(source, native)
    assert conversion.complete
    types = torch.tensor([0, 1, 0, 1], device=device)
    batch = torch.tensor([0, 2, 2, 0], device=device)
    raw = {
        "charge": torch.tensor([-2, 0, 1], device=device),
        "spin": torch.tensor([1, 4, 2], device=device),
    }
    canonical = prepare_conditions(
        raw,
        native.condition_specs,
        num_nodes=4,
        num_graphs=3,
        device=device,
        dtype=dtype,
    )
    data = {"atom_types": types, "batch": batch, "conditions": canonical}
    expected = source(dict(raw, atom_types=types, batch=batch))["node_features"]
    _compare(
        expected,
        native(dict(data))["node_features"],
        "actual graph categories",
        representation_axes=(),
    )
    permutation = torch.tensor([2, 0, 3, 1], device=device)
    observed = native(
        dict(data, atom_types=types[permutation], batch=batch[permutation])
    )["node_features"]
    assert torch.equal(observed, expected[permutation])
    weights = tuple(native.parameters())
    names = tuple(name for name, _ in native.named_parameters())

    def actual(*values):
        return functional_call(native, dict(zip(names, values)), (dict(data),))[
            "node_features"
        ]

    def definition(a, b, c):
        return torch.cat(
            (a[types], b[canonical["charge"][batch]], c[canonical["spin"][batch]]), -1
        )

    _joint(
        actual,
        definition,
        weights,
        (),
        tuple(tuple(range(value.ndim)) for value in weights),
        "canonical graph tables",
    )
    probe = torch.randn(4, 9, device=device, dtype=dtype)
    metrics = parameter_gradient_check(
        conversion,
        source,
        native,
        variable=probe,
        reference_objective=lambda m, x: (
            (m(dict(raw, atom_types=types, batch=batch))["node_features"] * x)
            .sum()
            .sin()
        ),
        target_objective=lambda m, x: (m(dict(data))["node_features"] * x).sum().sin(),
        parameter_hvp_projections=3,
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
    clone = copy.deepcopy(native)
    clone.load_state_dict(native.state_dict())
    assert torch.equal(clone(dict(data))["node_features"], expected)
    single = {
        "atom_types": types,
        "conditions": {k: v[:1] for k, v in canonical.items()},
    }
    assert native(single)["node_features"].shape == (4, 9)
    empty = {
        "atom_types": types[:0],
        "batch": batch[:0],
        "conditions": {k: v[:0] for k, v in canonical.items()},
    }
    assert native(empty)["node_features"].shape == (0, 9)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("framework", ["nequip", "mace"])
def test_conditioned_graph_iterators_are_consumed_once(framework, dtype, device):
    from equitorch.convert.models.mace import convert_atomic_data as mace_data

    prepare = convert_atomic_data if framework == "nequip" else mace_data
    specs = (
        ConditionSpec("charge", "categorical", "graph", 3, num_classes=5, offset=2),
        ConditionSpec("observable", "continuous", "node", 2, input_dim=2),
    )
    frames = [
        dict(
            pos=torch.tensor(
                [[0.0, 0.0, 0.0], [0.8, 0.2, 0.1]], device=device, dtype=dtype
            ),
            atomic_numbers=torch.tensor([1, 8], device=device),
            charge=q,
            observable=torch.randn(2, 2, device=device, dtype=dtype),
        )
        for q in (-2, 1)
    ]
    data = prepare(
        iter(frames),
        r_max=2.0,
        species=SpeciesTable((8, 1)),
        dtype=dtype,
        condition_specs=iter(specs),
    )
    assert torch.equal(
        data["conditions"]["charge"], torch.tensor([0, 3], device=device)
    )
    assert torch.equal(
        data["conditions"]["observable"], torch.cat([f["observable"] for f in frames])
    )
    if framework == "nequip":
        assert "conditions" in model_input(data)
        original = reference_input(data, condition_specs=specs[:1])
        assert torch.equal(original["charge"], torch.tensor([-2, 1], device=device))


@pytest.mark.model
@pytest.mark.parity
def test_graph_condition_mismatch_rejects_before_state_commit():
    source = tn.RefNodeTypeEmbed(["O", "H"], 4, categorical_graph_field_embed=_config())
    config = _config()
    config[0] = dict(config[0], min=-1, max=3)
    native = NodeTypeEmbed(["O", "H"], 4, categorical_graph_field_embed=config)
    before = copy.deepcopy(native.state_dict())
    with pytest.raises(ConversionError, match="condition declarations"):
        convert_weights(source, native)
    assert all(torch.equal(before[k], v) for k, v in native.state_dict().items())
    with pytest.raises(ValueError, match="unique"):
        NodeTypeEmbed(["O", "H"], 4, categorical_graph_field_embed=_config() * 2)


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_actual_conditioned_nequip_complete_model(dtype, device, _source_global_precision):
    from nequip.model.nequip_models import FullNequIPGNNModel
    from nequip.utils.global_state import set_global_state
    from equitorch.nn.models.nequip.model import build_nequip_model

    set_global_state(allow_tf32=False)
    config = dict(
        r_max=2.0,
        type_names=["O", "H"],
        radial_mlp_depth=[1],
        radial_mlp_width=[5],
        feature_irreps_hidden=["3x0e"],
        irreps_edge_sh=1,
        type_embed_num_features=4,
        categorical_graph_field_embed=_config(),
        num_bessels=3,
        avg_num_neighbors=2.0,
        per_type_energy_scales={"O": 1.0, "H": 1.2},
        per_type_energy_shifts={"O": 0.1, "H": -0.2},
        do_derivatives=True,
    )
    with tn.default_dtype(dtype):
        source = FullNequIPGNNModel(
            **config, seed=931, model_dtype=str(dtype).split(".")[-1]
        ).to(device)
        native = build_nequip_model(
            **dict(config, feature_irreps_hidden=[ChanneledIrreps(Irreps("1x0e"), 3)])
        ).to(device)
    conversion = convert_weights(source, native)
    assert conversion.complete
    specs = native.model.func.type_embed.condition_specs
    frames = [
        dict(
            pos=torch.tensor(
                [[0.0, 0.0, 0.0], [0.8, 0.2, 0.1]], device=device, dtype=dtype
            ),
            atomic_numbers=torch.tensor([8, 1], device=device),
            charge=q,
            spin=s,
        )
        for q, s in ((-2, 1), (1, 3))
    ]
    data = model_input(
        convert_atomic_data(
            iter(frames),
            r_max=2.0,
            species=SpeciesTable((8, 1)),
            dtype=dtype,
            condition_specs=specs,
        )
    )

    def objective(model, positions, reference):
        values = dict(data, pos=positions)
        if reference:
            values = reference_input(values, condition_specs=specs)
        energy = model.model.func(values)["total_energy"]
        return energy.square().sum().sin()

    checks = parameter_gradient_check(
        conversion,
        source,
        native,
        variable=data["pos"],
        reference_objective=lambda m, x: objective(m, x, True),
        target_objective=lambda m, x: objective(m, x, False),
        parameter_hvp_projections=3,
    )
    report = verify_conversion(source, native, data, parameter_check=checks)
    assert report.passed, report
    _METRICS.extend(
        dict(
            name="conditioned full model " + name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in report.comparisons.items()
    )
    torch._dynamo.reset()
    data = dict(data, pos=data["pos"].detach().requires_grad_(True))
    compiled = torch.compile(native, fullgraph=True, dynamic=False)
    eager_output, compiled_output = native(dict(data)), compiled(dict(data))
    for key, axes in (("total_energy", ()), ("forces", (-1,))):
        _compare(
            eager_output[key],
            compiled_output[key],
            "conditioned compiled " + key,
            representation_axes=axes,
            comparison_dtype=dtype,
        )
    parameters = tuple(native.parameters())
    gradients = [
        torch.autograd.grad(
            output["total_energy"].square().sum() + output["forces"].square().sum(),
            parameters,
            allow_unused=True,
        )
        for output in (eager_output, compiled_output)
    ]
    for parameter, a, b in zip(parameters, *gradients):
        assert (a is None) == (b is None)
        if a is not None:
            _compare(
                a,
                b,
                "conditioned compiled force-loss parameter gradient",
                second=True,
                representation_axes=tuple(range(parameter.ndim)),
            )
