"""Canonical scalar conditions versus actual MACE embedding/model classes.

All condition values/ids and encoded channels are invariant under O(3) and
translation. Graph/node permutations transport declared row domains and batch.
Continuous input gradients/HVPs and parameter derivatives are invariant. Full
model positions/forces transform as Cartesian vectors. Numeric checks use
mean/L2 plus worst-vector; scalar channels have no equivariant component axis.
"""

import copy
import importlib
import pytest
import torch

from equitorch.data import ConditionSpec, prepare_conditions
from equitorch.nn.conditioning import ScalarConditionEmbedding
from equitorch.convert.models.mace import (
    condition_specs_from_mace,
    convert_joint_embedding,
    convert_weights,
    reference_input,
    verify_conversion,
)
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _specs():
    return {
        "charge": dict(
            type="categorical", per="graph", num_classes=7, emb_dim=3, offset=3
        ),
        "temperature": dict(
            type="continuous", per="graph", in_dim=1, emb_dim=3, use_bias=False
        ),
        "tag": dict(type="categorical", per="atom", num_classes=3, emb_dim=2),
        "observable": dict(type="continuous", per="atom", in_dim=2, emb_dim=4),
    }


@pytest.mark.parity
def test_actual_joint_embedding_derivatives_permutations_and_state(dtype, device):
    from equitorch.tests.utils.mace import default_dtype
    from mace.modules.embeddings import GenericJointEmbedding
    from equitorch.convert.base.verification import parameter_gradient_check

    torch.manual_seed(309)
    specs = condition_specs_from_mace(_specs())
    with default_dtype(dtype):
        source = GenericJointEmbedding(
            base_dim=5, embedding_specs=_specs(), out_dim=5
        ).to(device)
        target = ScalarConditionEmbedding(specs, 5).to(device)
    source.embedders["charge"].requires_grad_(False)
    target.embedders["charge"].requires_grad_(False)
    report = convert_joint_embedding(source, target)
    assert report.complete
    batch = torch.tensor([0, 1, 0, 1, 1], device=device)
    charge = torch.tensor([-1, 2], device=device)
    tag = torch.tensor([0, 1, 2, 0, 1], device=device)

    def raw(value):
        return dict(
            charge=charge,
            tag=tag,
            temperature=value[:2],
            observable=value[2:].reshape(5, 2),
        )

    def native(value):
        return prepare_conditions(
            raw(value), specs, num_nodes=5, num_graphs=2, device=device, dtype=dtype
        )

    variable = torch.randn(12, dtype=dtype, device=device, requires_grad=True)
    a, b = source(batch, raw(variable)), target(batch, native(variable), num_graphs=2)
    _compare(a, b, "actual scalar embedding", representation_axes=())
    covector = torch.randn_like(a)

    def loss(value):
        return (value * covector).sum().sin() + value.square().sum()

    ga = torch.autograd.grad(loss(a), variable, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), variable, create_graph=True)[0]
    _compare(ga, gb, "scalar condition gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(variable)
        ha = torch.autograd.grad((ga * direction).sum(), variable, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), variable, retain_graph=True)[0]
        assert ha.norm() > 1e-5
        _compare(ha, hb, "scalar condition HVP", second=True, representation_axes=())
    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=variable,
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: loss(m(batch, raw(v))),
        target_objective=lambda m, v: loss(m(batch, native(v), num_graphs=2)),
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for k, m in metrics.items()
    )
    data = native(variable)
    nodes = torch.tensor([4, 1, 3, 0, 2], device=device)
    moved = {
        s.name: data[s.name][nodes] if s.scope == "node" else data[s.name]
        for s in specs
    }
    _compare(
        b[nodes],
        target(batch[nodes], moved, num_graphs=2),
        "condition node permutation",
        representation_axes=(),
    )
    graph_perm = torch.tensor([1, 0], device=device)
    moved = {
        s.name: data[s.name][graph_perm] if s.scope == "graph" else data[s.name]
        for s in specs
    }
    _compare(
        b,
        target(graph_perm[batch], moved, num_graphs=2),
        "condition graph permutation",
        representation_axes=(),
    )
    copied = copy.deepcopy(target)
    copied.load_state_dict(target.state_dict())
    assert torch.equal(copied(batch, data, num_graphs=2), b)
    assert not copied.embedders["charge"].weight.requires_grad


@pytest.mark.parity
@pytest.mark.parametrize(
    "variant,readout", [("base", False), ("base", True), ("scaled", True)]
)
def test_actual_joint_mace_complete_model(variant, readout, dtype, device):
    from e3nn import o3
    from equitorch.tests.utils import mace as utils
    from equitorch.nn.models.mace import MACE, ScaleShiftMACE
    from equitorch.convert.models.mace import convert_atomic_data
    from equitorch.data import SpeciesTable

    torch.manual_seed(401)
    multi = variant == "scaled"
    heads = ["a", "b"] if multi else ["a"]
    specs = condition_specs_from_mace(_specs())
    args = dict(
        r_max=3.0,
        num_bessel=4,
        num_polynomial_cutoff=6,
        max_ell=1,
        num_interactions=2,
        num_elements=2,
        hidden_irreps="3x0e+3x1o",
        MLP_irreps="3x0e",
        atomic_energies=[[0.2, 0.5], [0.7, -0.3]] if multi else [0.2, 0.5],
        avg_num_neighbors=3.0,
        atomic_numbers=[1, 6],
        correlation=2,
        radial_MLP=[4],
        heads=heads,
        use_embedding_readout=readout,
    )
    source_models = importlib.import_module("mace.modules.models")
    blocks = importlib.import_module("mace.modules.blocks")
    source_args = dict(
        args,
        hidden_irreps=o3.Irreps(args["hidden_irreps"]),
        MLP_irreps=o3.Irreps(args["MLP_irreps"]),
        interaction_cls=blocks.RealAgnosticResidualInteractionBlock,
        interaction_cls_first=blocks.RealAgnosticResidualInteractionBlock,
        gate=torch.nn.functional.silu,
        embedding_specs=_specs(),
    )
    with utils.default_dtype(dtype):
        if multi:
            affine = dict(
                atomic_inter_scale=[1.2, -0.7], atomic_inter_shift=[0.3, -0.1]
            )
            source = (
                source_models.ScaleShiftMACE(**source_args, **affine).to(device).train()
            )
            target = (
                ScaleShiftMACE(**args, **affine, condition_specs=specs)
                .to(device)
                .train()
            )
        else:
            source = source_models.MACE(**source_args).to(device).train()
            target = MACE(**args, condition_specs=specs).to(device).train()
    conversion = convert_weights(source, target)
    assert conversion.complete
    frames = []
    for i in range(2):
        frames.append(
            dict(
                pos=torch.tensor(
                    [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]],
                    dtype=dtype,
                    device=device,
                ),
                atomic_numbers=torch.tensor([1, 6, 1], device=device),
                head=heads[i % len(heads)],
                charge=-1 + i,
                temperature=0.2 + 0.1 * i,
                tag=torch.tensor([0, 1, 2], device=device),
                observable=torch.tensor(
                    [[0.1, 0.2], [-0.3, 0.4], [0.5, -0.1]], dtype=dtype, device=device
                ),
            )
        )
    data = convert_atomic_data(
        frames,
        r_max=3.0,
        species=SpeciesTable((1, 6)),
        dtype=dtype,
        condition_specs=specs,
        heads=heads,
    )
    assert torch.equal(data["head"],torch.tensor([0, 1] if multi else [0, 0],device=device))
    with utils.default_dtype(dtype):
        checked = verify_conversion(source, target, data, conversion=conversion)
    assert checked.fully_verified
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for k, m in checked.comparisons.items()
    )
    # Original graph-baseline-only accounting excludes embedding energy from
    # node_energy. Check the exact observed behavior rather than silently
    # claiming that this optional source head is atomwise conservative.
    if readout:
        output = target(dict(data))
        total_nodes = torch.zeros(
            2, dtype=output["atomic_energy"].dtype, device=device
        ).index_add(0, data["batch"], output["atomic_energy"])
        assert (total_nodes - output["total_energy"].to(total_nodes)).norm() > 1e-7
    if variant == "base" and readout:
        from equitorch.core import configure_execution
        from equitorch.convert.base.verification import parameter_gradient_check

        configure_execution(target, policy="autograd")
        continuous = (
            torch.cat(
                (
                    data["conditions"]["temperature"].flatten(),
                    data["conditions"]["observable"].flatten(),
                )
            )
            .detach()
            .requires_grad_(True)
        )

        def condition_data(value):
            conditions = dict(
                data["conditions"],
                temperature=value[:2].reshape(2, 1),
                observable=value[2:].reshape(6, 2),
            )
            return dict(
                data,
                conditions=conditions,
                pos=data["pos"].detach().requires_grad_(True),
            )

        def source_loss(module, value):
            output = module(
                reference_input(condition_data(value), condition_specs=specs),
                training=True,
                compute_force=True,
                compute_virials=False,
                compute_stress=False,
            )
            return (
                output["energy"].square().sum() + 0.05 * output["forces"].square().sum()
            )

        def target_loss(module, value):
            output = module(condition_data(value))
            return (
                output["total_energy"].square().sum()
                + 0.05 * output["forces"].square().sum()
            )

        with utils.default_dtype(dtype):
            ga = torch.autograd.grad(
                source_loss(source, continuous), continuous, create_graph=True
            )[0]
            gb = torch.autograd.grad(
                target_loss(target, continuous), continuous, create_graph=True
            )[0]
            _compare(ga, gb, "model scalar condition gradient", representation_axes=())
            for _ in range(3):
                direction = torch.randn_like(continuous)
                ha = torch.autograd.grad(
                    (ga * direction).sum(), continuous, retain_graph=True
                )[0]
                hb = torch.autograd.grad(
                    (gb * direction).sum(), continuous, retain_graph=True
                )[0]
                assert ha.norm() > 1e-6
                _compare(
                    ha,
                    hb,
                    "model scalar condition HVP",
                    second=True,
                    representation_axes=(),
                )
            metrics = parameter_gradient_check(
                conversion,
                source,
                target,
                variable=continuous,
                reference_objective=source_loss,
                target_objective=target_loss,
                parameter_hvp_projections=3,
                objective_description="joint condition energy+force loss",
            )()
        _METRICS.extend(
            dict(
                name=k,
                dtype=str(dtype),
                worst_l2=m.worst_l2,
                reference_norm=m.reference_norm,
            )
            for k, m in metrics.items()
        )


@pytest.mark.parity
def test_declared_graph_vectors_single_node_and_data_contracts(dtype, device):
    specs = (
        ConditionSpec("vector", "continuous", "graph", 3, input_dim=2),
        ConditionSpec("label", "categorical", "node", 2, num_classes=3, offset=1),
    )
    model = ScalarConditionEmbedding(specs, 4).to(device=device, dtype=dtype)
    canonical = prepare_conditions(
        dict(vector=[[0.2, 0.3]], label=[0]),
        specs,
        num_nodes=1,
        num_graphs=1,
        device=device,
        dtype=dtype,
    )
    assert canonical["vector"].shape == (1, 2) and canonical["label"].shape == (1,)
    assert model(
        torch.zeros(1, dtype=torch.long, device=device), canonical, num_graphs=1
    ).shape == (
        1,
        4,
    )
    with pytest.raises(ValueError, match="Continuous condition storage"):
        model(
            torch.zeros(1, dtype=torch.long, device=device),
            dict(canonical, vector=torch.ones(1, 2, 1, dtype=dtype, device=device)),
            num_graphs=1,
        )
    with pytest.raises(ValueError, match="category id"):
        prepare_conditions(
            dict(vector=[[0.2, 0.3]], label=[-2]),
            specs,
            num_nodes=1,
            num_graphs=1,
            device=device,
            dtype=dtype,
        )


@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    reason="Original GenericJointEmbedding unsqueezes a graph vector before Linear(in_dim)",
)
def test_original_graph_vector_condition_pending():
    import equitorch.tests.utils.mace  # noqa: F401
    from mace.modules.embeddings import GenericJointEmbedding

    source = GenericJointEmbedding(
        base_dim=3,
        embedding_specs={
            "vector": dict(type="continuous", per="graph", in_dim=2, emb_dim=3)
        },
    )
    assert source(torch.tensor([0, 1, 0]), {"vector": torch.randn(2, 2)}).shape == (
        3,
        3,
    )


@pytest.mark.parity
def test_converter_rejects_original_graph_vector_condition():
    import equitorch.tests.utils.mace  # noqa: F401
    from mace.modules.embeddings import GenericJointEmbedding
    from equitorch.convert import ConversionError

    spec = {"vector": dict(type="continuous", per="graph", in_dim=2, emb_dim=3)}
    source = GenericJointEmbedding(base_dim=3, embedding_specs=spec)
    target = ScalarConditionEmbedding(condition_specs_from_mace(spec), 3)
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="invalid singleton axis"):
        convert_joint_embedding(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.parity
@pytest.mark.xfail(
    strict=True, reason="Original node categorical squeeze removes N when N=1"
)
def test_original_single_node_category_shape_pending():
    import equitorch.tests.utils.mace  # noqa: F401
    from mace.modules.embeddings import GenericJointEmbedding

    source = GenericJointEmbedding(
        base_dim=3,
        embedding_specs={
            "tag": dict(type="categorical", per="atom", num_classes=3, emb_dim=3)
        },
    )
    assert source(torch.tensor([0]), {"tag": torch.tensor([1])}).shape == (1, 3)


def _multihead_base_with_embedding():
    from equitorch.tests.utils import mace as utils

    cfg = utils.default_cfg(
        num_elements=2,
        num_features=2,
        num_layers=2,
        l_max=1,
        correlation=2,
        radial_MLP=[3],
    )
    cfg.update(
        atomic_numbers=[1, 6],
        heads=["a", "b"],
        atomic_energies=[[0.2, 0.1], [0.3, 0.4]],
        embedding_specs={
            "temperature": dict(type="continuous", per="graph", in_dim=1, emb_dim=2)
        },
        use_embedding_readout=True,
    )
    source, target = utils.build_reference_model(cfg), utils.build_eqt_model(cfg)
    frame = dict(
        pos=torch.tensor([[0.0, 0.0, 0.0], [0.8, 0.1, 0.2]]),
        atomic_numbers=torch.tensor([1, 6]),
        temperature=0.3,
    )
    data = utils.fixture_data([frame, dict(frame, temperature=0.5)], cfg, torch.float32)
    data["head"] = torch.tensor([0, 1])
    return source, target, data


@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    reason="Original base MACE embedding readout does not gather multi-head node energies",
)
def test_original_base_multihead_embedding_readout_pending():
    source, target, data = _multihead_base_with_embedding()
    result = source(
        reference_input(data, condition_specs=target.force_out.func.condition_specs),
        compute_force=False,
        compute_virials=False,
        compute_stress=False,
    )
    assert result["energy"].shape == (2,)


@pytest.mark.parity
def test_converter_rejects_broken_base_multihead_readout():
    from equitorch.convert import ConversionError

    source, target, _ = _multihead_base_with_embedding()
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="does not select per-node heads"):
        convert_weights(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.parity
@pytest.mark.compile
def test_condition_embedding_fullgraph_and_export(dtype, device):
    torch.manual_seed(887)
    specs = (
        ConditionSpec("vector", "continuous", "graph", 4, input_dim=2, use_bias=False),
        ConditionSpec("label", "categorical", "node", 2, num_classes=3),
    )
    model = ScalarConditionEmbedding(specs, 5).to(device=device, dtype=dtype)
    batch = torch.tensor([0, 1, 1, 0], device=device)
    labels = torch.tensor([0, 1, 2, 1], device=device)
    features = torch.randn(2, 2, dtype=dtype, device=device)

    def bundle(x, tangent):
        def objective(v):
            return (
                model(batch, dict(vector=v, label=labels), num_graphs=2).square().sum()
            )

        gradient = torch.func.grad(objective)
        return (
            model(batch, dict(vector=x, label=labels), num_graphs=2),
            gradient(x),
            torch.func.jvp(gradient, (x,), (tangent,))[1],
        )

    direction = torch.randn_like(features)
    a, b = (
        bundle(features, direction),
        torch.compile(bundle, fullgraph=True)(features, direction),
    )
    for name, left, right in zip(("output", "gradient", "HVP"), a, b):
        assert left.norm() > 1e-5
        _compare(
            left,
            right,
            "compiled scalar condition " + name,
            second=name == "HVP",
            representation_axes=(),
        )
    values = dict(vector=features, label=labels)
    exported = torch.export.export(
        model, (batch, values), kwargs={"num_graphs": 2}
    ).module()
    assert torch.equal(
        exported(batch, values, num_graphs=2), model(batch, values, num_graphs=2)
    )


@pytest.mark.parity
def test_condition_preparation_alias_key_and_encoder_policy_rejection():
    from equitorch.tests.utils.mace import default_dtype
    from mace.modules.embeddings import GenericJointEmbedding
    from equitorch.convert import ConversionError

    spec = ConditionSpec(
        "charge", "categorical", "graph", 2, num_classes=5, offset=2, source_key="raw_q"
    )
    data = prepare_conditions(
        {"raw_q": torch.tensor([-1.0, 1.0])},
        (spec,),
        num_nodes=2,
        num_graphs=2,
        device="cpu",
        dtype=torch.float32,
    )
    assert torch.equal(data["charge"], torch.tensor([1, 3]))
    with default_dtype(torch.float32):
        source = GenericJointEmbedding(base_dim=3, embedding_specs=_specs())
        target = ScalarConditionEmbedding(condition_specs_from_mace(_specs()), 3)
    source.project[1] = torch.nn.Tanh()
    before = copy.deepcopy(target.state_dict())
    with pytest.raises(ConversionError, match="encoder structure"):
        convert_joint_embedding(source, target)
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
def test_joint_mace_full_model_cuda_fullgraph():
    from equitorch.tests.utils import mace as utils

    torch.manual_seed(471)
    cfg = utils.default_cfg(
        num_elements=2,
        num_features=3,
        num_layers=2,
        l_max=1,
        correlation=2,
        num_bessel=4,
        radial_MLP=[4],
    )
    cfg.update(
        atomic_numbers=[1, 6], embedding_specs=_specs(), use_embedding_readout=True
    )
    with utils.default_dtype(torch.float32):
        source = utils.build_reference_model(cfg).cuda().train()
        target = utils.build_eqt_model(cfg).cuda().train()
    convert_weights(source, target)
    frame = dict(
        pos=torch.tensor(
            [[0.1, -0.2, 0.3], [0.8, 0.2, -0.1], [-0.3, 0.9, 0.4]], device="cuda"
        ),
        atomic_numbers=torch.tensor([1, 6, 1], device="cuda"),
        charge=-1,
        temperature=0.2,
        tag=torch.tensor([0, 1, 2], device="cuda"),
        observable=torch.tensor([[0.1, 0.2], [-0.3, 0.4], [0.5, -0.1]], device="cuda"),
    )
    data = utils.fixture_data(frame, cfg, torch.float32)
    compiled = torch.compile(target, fullgraph=True)
    eager = target(dict(data))
    actual = compiled(dict(data))
    _compare(
        eager["total_energy"],
        actual["total_energy"],
        "compiled joint model energy",
        representation_axes=(),
    )
    _compare(
        eager["forces"],
        actual["forces"],
        "compiled joint model forces",
        representation_axes=(-1,),
    )
    active = tuple(p for p in target.parameters() if p.requires_grad)
    ga = torch.autograd.grad(eager["total_energy"].square().sum(), active)
    gb = torch.autograd.grad(actual["total_energy"].square().sum(), active)
    for a, b in zip(ga, gb):
        _compare(
            a,
            b,
            "compiled joint model parameter gradient",
            representation_axes=tuple(range(a.ndim)),
        )
