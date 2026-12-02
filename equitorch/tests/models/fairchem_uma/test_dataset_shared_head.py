"""Actual shared dataset readouts and structural parameter sharing.

Energy/scalar features are invariant, forces Cartesian and stress/Hessian rank
2. Shared head coordinates remain one parameter set across all dataset labels;
masking transports graph/node rows and never expands trainable expert tables.
"""

import copy
import pytest
import torch
from equitorch.nn import ExpertLinear
from equitorch.convert.models.fairchem import convert_dataset_head, convert_dataset_model
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.tests.utils.dataset_expert_head_helpers import (
    _heads,
    _inputs,
    _call,
    _unwrap,
    _compare_outputs,
    HeadData,
)
from equitorch.tests.utils.dataset_expert_model_helpers import (
    OriginalModel,
    _native_data,
    _source_basis,
    _loss,
    _source_graph,
)
from equitorch.nn.models.fairchem import DatasetExpertModel
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "forces,stress,wrap,reduce",
    [
        (False, False, False, "sum"),
        (True, False, True, "mean"),
        (True, True, False, "sum"),
    ],
)
def test_actual_shared_dataset_readout(forces, stress, wrap, reduce, dtype, device):
    source, native, report = _heads(
        dtype,
        device,
        forces=forces,
        stress=stress,
        wrap=wrap,
        reduce=reduce,
        shared=True,
    )
    source.train()
    native.train()
    data = _inputs(dtype, device)
    data["cell"] = data["cell"].detach().requires_grad_(True)
    x = data["pos"].detach().requires_grad_(True)
    a, b = _unwrap(_call(source, data, x), wrap), _unwrap(_call(native, data, x), wrap)
    _compare_outputs(a, b, dtype)
    assert not any(isinstance(m, ExpertLinear) for m in native.modules())
    assert sum(p.numel() for p in source.parameters()) == sum(
        p.numel() for p in native.parameters()
    )
    assert report.complete

    def loss(output):
        return sum(
            t.to(dtype).square().sum() / 6
            for key, t in _unwrap(output, wrap).items()
            if not key.endswith("embeddings")
        )

    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, v: loss(_call(m, data, v)),
        target_objective=lambda m, v: loss(_call(m, data, v)),
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="shared dataset " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
def test_shared_dataset_export_and_required_domains(dtype, device):
    source, native, _ = _heads(dtype, device, shared=True)
    source.eval()
    native.eval()
    data = _inputs(dtype, device)
    data["dataset"] = ["a_subset", "a_subset"]
    state = copy.deepcopy(native.state_dict())
    exported = native.merge_dataset(dataset="a_subset")
    source.merge_MOLE_model(HeadData(**data))
    a, b = _call(source, data, data["pos"]), _call(exported, data, data["pos"])
    for key in a:
        if key.startswith("a_subset_"):
            _compare(
                a[key].to(dtype),
                b[key].to(dtype),
                "actual shared head export",
                representation_axes=(1,) if key.endswith("embeddings") else (),
            )
        else:
            assert torch.equal(torch.isnan(a[key]), torch.isnan(b[key]))
    assert all(torch.equal(state[k], v) for k, v in native.state_dict().items())
    assert set(exported.state_dict()) == set(native.state_dict())
    with pytest.raises(ValueError, match="merged head"):
        _call(exported, dict(data, dataset=["a", "a"]), data["pos"])
    original, _, _ = _heads(dtype, device, shared=True)
    native.output_domains["embeddings"] = "graph"
    with pytest.raises(ValueError, match="output-domain"):
        convert_dataset_head(original, native)


@pytest.mark.model
@pytest.mark.parity
def test_actual_full_shared_dataset_model(dtype, device):
    sh, nh, _, sb, nb = _heads(
        dtype, device, forces=True, stress=True, shared=True, with_backbones=True
    )
    source, native = OriginalModel(sb, sh), DatasetExpertModel(nb, nh)
    report = convert_dataset_model(source, native)
    source.train()
    native.train()
    data = _inputs(dtype, device)
    nd = _native_data(data)
    _compare_outputs(
        source(HeadData(**dict(data))),
        _source_basis(native(dict(nd)), dtype, device),
        dtype,
    )
    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: _loss(
            m(HeadData(**_source_graph(data, x))), x.dtype
        ),
        target_objective=lambda m, x: _loss(m(dict(nd, pos=x)), x.dtype),
        reference_second_order="finite_difference",
        reference_fd_dtype=torch.float64,
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="full shared dataset " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
def test_complete_shared_model_export(dtype, device):
    sh, nh, _, sb, nb = _heads(
        dtype, device, forces=True, shared=True, with_backbones=True
    )
    source, native = OriginalModel(sb, sh), DatasetExpertModel(nb, nh)
    convert_dataset_model(source, native)
    source.eval()
    native.eval()
    data = _inputs(dtype, device)
    data["dataset"] = ["a_subset", "a_subset"]
    data["charge"][1] = data["charge"][0]
    data["spin"][1] = data["spin"][0]
    nd = _native_data(data)
    expected = source(HeadData(**dict(data)))
    exported = native.merge_experts(nd, system=0, dataset="a_subset")
    actual = _source_basis(exported(dict(nd)), dtype, device)
    _compare_outputs(
        {k: v for k, v in expected.items() if k.startswith("a_subset_")},
        {k: v for k, v in actual.items() if k.startswith("a_subset_")},
        dtype,
    )
    assert exported.head.weight_mode == "shared"
    assert not any(isinstance(m, ExpertLinear) for m in exported.modules())
    copy_model = copy.deepcopy(exported)
    copy_model.load_state_dict(exported.state_dict())
    restored = _source_basis(copy_model(dict(nd)), dtype, device)
    _compare_outputs(
        {k: v for k, v in actual.items() if k.startswith("a_subset_")},
        {k: v for k, v in restored.items() if k.startswith("a_subset_")},
        dtype,
    )
