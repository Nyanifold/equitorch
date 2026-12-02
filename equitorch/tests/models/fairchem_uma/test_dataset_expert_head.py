"""Actual dataset MoLE output heads and declared scalar/vector/tensor domains.

Energy/scalar embedding channels are invariant; forces transform as Cartesian
vectors, stress as rank two. Synthetic scalar node features depend on centered
positions and cell Frobenius norm, preserving rotation and translation laws.
Embedding outputs are detached, matching the original head. Dataset ids and
expert coordinates are invariant. Numerical comparisons use complete rep L2.
"""

import copy
import importlib
import pytest
import torch

from equitorch.nn.models.fairchem import (
    DatasetExpertHead,
    Linear_Energy_Head,
    Linear_Force_Head,
    MLP_Stress_Head,
)
from equitorch.convert.models.fairchem import convert_dataset_head
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn import ExpertLinear
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.metrics import _check as _module_check
from equitorch.tests.utils.uma_expert_backbone_helpers import _basis

from equitorch.tests.utils.dataset_expert_head_helpers import (
    HeadData as HeadData,
    _heads as _heads,
    _inputs as _inputs,
    _embedding as _embedding,
    _call as _call,
    _unwrap as _unwrap,
    _compare_outputs as _compare_outputs,
)

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "forces,stress,wrap,reduce,source_kind",
    [
        (False, False, False, "sum", "MLP_EFS_Head"),
        (True, False, True, "mean", "MLP_EFS_Head"),
        (True, True, False, "sum", "MLP_EFS_Head"),
        (False, False, False, "sum", "MLP_Energy_Head"),
    ],
)
def test_actual_dataset_head_forward_and_parameter_derivatives(
    forces, stress, wrap, reduce, source_kind, dtype, device
):
    source, target, report = _heads(
        dtype,
        device,
        forces=forces,
        stress=stress,
        wrap=wrap,
        reduce=reduce,
        source_kind=source_kind,
    )
    source.train()
    target.train()
    data = _inputs(dtype, device)
    data["cell"] = data["cell"].detach().requires_grad_(True)
    pos = data["pos"].detach().requires_grad_(True)
    a = _unwrap(_call(source, data, pos), wrap)
    b = _unwrap(_call(target, data, pos), wrap)
    _compare_outputs(a, b, dtype)
    assert not b["a_embeddings"].requires_grad
    assert report.complete
    assert target.head.energy_block[0].weights.shape[0] == 3
    # The absent a dataset is zero even though its expert is shared by a_subset.
    assert torch.count_nonzero(b["a_energy"]) == 0

    def loss(outputs):
        total = 0
        for name, value in _unwrap(outputs, wrap).items():
            if not name.endswith("_embeddings"):
                total = total + value.to(dtype).square().sum() / 6
        return total

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: loss(_call(m, data, x)),
        target_objective=lambda m, x: loss(_call(m, data, x)),
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="dataset expert " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
def test_dataset_head_merge_masks_aliases_and_state(dtype, device):
    source, target, _ = _heads(dtype, device)
    source.eval()
    target.eval()
    data = _inputs(dtype, device)
    data["dataset"] = ["a_subset", "a_subset"]
    before = copy.deepcopy(target.state_dict())
    merged = target.merge_dataset(dataset="a_subset")
    expected = _call(source, data, data["pos"])
    actual = _call(merged, data, data["pos"])
    _compare_outputs(
        {k: v for k, v in expected.items() if k.startswith("a_subset_")},
        {k: v for k, v in actual.items() if k.startswith("a_subset_")},
        dtype,
    )
    assert not any(isinstance(m, ExpertLinear) for m in merged.modules())
    assert all(torch.equal(before[k], v) for k, v in target.state_dict().items())
    for key, value in actual.items():
        if not key.startswith("a_subset_"):
            assert torch.isnan(value).all()
    # Same expert but a different output namespace must still be rejected.
    changed = dict(data, dataset=["a", "a"])
    with pytest.raises(ValueError, match="merged head"):
        _call(merged, changed, data["pos"])
    data_source = HeadData(**data)
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        source.merge_MOLE_model(data_source)
    finally:
        torch.set_default_dtype(previous)
    source_output = _call(source, data, data["pos"])
    for key in actual:
        if key.startswith("a_subset_"):
            _compare(
                source_output[key].to(dtype),
                actual[key].to(dtype),
                "actual source dataset merge",
                representation_axes=(1,) if key.endswith("embeddings") else (),
            )
        else:
            assert torch.equal(
                torch.isnan(source_output[key]), torch.isnan(actual[key])
            )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "kind,key,domain",
    [
        ("Linear_Energy_Head", "energy", "graph"),
        ("Linear_Force_Head", "forces", "node"),
        ("MLP_Stress_Head", "stress", "graph"),
    ],
)
def test_actual_direct_dataset_heads(kind, key, domain, dtype, device):
    source_backbone, native_backbone, _ = _pair(dtype, device)
    module = importlib.import_module("fairchem.core.models.uma.escn_moe")
    cls = getattr(importlib.import_module("fairchem.core.models.uma.escn_md"), kind)
    name = "eqt_validation_actual_uma_" + kind
    try:
        assert module.registry.get_model_class(name) is cls
    except RuntimeError:
        module.registry.register_model(name)(cls)
    mapping = {"a": "a", "a_subset": "a", "b": "b"}
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        source = module.DatasetSpecificMoEWrapper(
            source_backbone, name, wrap_property=False, dataset_mapping=mapping
        ).to(device)
        native_cls = {
            "Linear_Energy_Head": Linear_Energy_Head,
            "Linear_Force_Head": Linear_Force_Head,
            "MLP_Stress_Head": MLP_Stress_Head,
        }[kind]
        target = DatasetExpertHead(
            native_cls(native_backbone),
            dataset_mapping=mapping,
            output_domains={key: domain},
            wrap_property=False,
        ).to(device)
    finally:
        torch.set_default_dtype(previous)
    report = convert_dataset_head(source, target)
    data = HeadData(**_inputs(dtype, device))
    basis = _basis(dtype, device)

    def rc(m, x):
        previous = torch.get_default_dtype()
        try:
            torch.set_default_dtype(dtype)
            result = m(data, dict(node_embedding=basis(x), batch=data["batch"]))
            return torch.cat([result[name].reshape(-1) for name in sorted(result)])[
                None, :, None, None
            ]
        finally:
            torch.set_default_dtype(previous)

    def tc(m, x):
        result = m(data, dict(node_embedding=x, batch=data["batch"]))
        return torch.cat([result[name].reshape(-1) for name in sorted(result)])[
            None, :, None, None
        ]

    x = torch.randn(6, 9, 4, dtype=dtype, device=device)
    _module_check(
        source,
        target,
        report,
        x,
        reference_call=rc,
        target_call=tc,
        input_hvp_projections=3,
        input_representation_axes=(1,),
        objective=lambda y: y.to(dtype).square().sum() / 6,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("vmap", [False, True])
def test_actual_dataset_hessian_graph_domain(vmap, dtype, device):
    source, target, report = _heads(
        dtype, device, forces=True, stress=True, hessian=True, hessian_vmap=vmap
    )
    source.eval()
    target.eval()
    data = _inputs(dtype, device)
    data.update(
        pos=data["pos"][:3].detach().requires_grad_(True),
        batch=data["batch"][:3],
        batch_full=data["batch"][:3],
        natoms=data["natoms"][:1],
        cell=data["cell"][:1].detach().requires_grad_(True),
        dataset=["a"],
    )
    a = _call(source, data, data["pos"])
    b = _call(target, data, data["pos"])
    for key in a:
        assert a[key].dtype == b[key].dtype
        if key.endswith("hessian"):
            assert a[key].shape == (1, 9, 9)
            _compare(
                a[key].to(dtype),
                b[key].to(dtype),
                "dataset graph Hessian",
                second=True,
                representation_axes=(-2, -1),
            )
    _compare_outputs(
        {k: v for k, v in a.items() if not k.endswith("hessian")},
        {k: v for k, v in b.items() if not k.endswith("hessian")},
        dtype,
    )

    def loss(outputs):
        return sum(
            value.to(dtype).square().sum() / 3
            for key, value in outputs.items()
            if key.endswith("hessian")
        )

    def reference_hessian_loss(module, x):
        # Forward above compares the requested original loop or vmap path.
        # The original loop frees saved forward tensors on its final grad,
        # so higher derivatives use its actual valid vmap implementation.
        previous = module.head.regress_config.hessian_vmap
        try:
            module.head.regress_config.hessian_vmap = True
            return loss(_call(module, data, x))
        finally:
            module.head.regress_config.hessian_vmap = previous

    metrics = parameter_gradient_check(
        report,
        source,
        target,
        variable=data["pos"],
        parameter_hvp_projections=3,
        reference_objective=reference_hessian_loss,
        target_objective=lambda m, x: loss(_call(m, data, x)),
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="dataset Hessian " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    raises=RuntimeError,
    reason="Original Source loop Hessian frees the graph needed for Hessian-loss parameter AD",
)
def test_original_loop_hessian_parameter_ad_pending(dtype, device):
    source, _, _ = _heads(
        dtype, device, forces=True, stress=True, hessian=True, hessian_vmap=False
    )
    source.eval()
    data = _inputs(dtype, device)
    data.update(
        pos=data["pos"][:3].detach().requires_grad_(True),
        batch=data["batch"][:3],
        batch_full=data["batch"][:3],
        natoms=data["natoms"][:1],
        cell=data["cell"][:1].detach().requires_grad_(True),
        dataset=["a"],
    )
    output = _call(source, data, data["pos"])["a_hessian"]
    torch.autograd.grad(
        output.square().sum(),
        tuple(p for p in source.parameters() if p.requires_grad),
        allow_unused=True,
    )


@pytest.mark.model
@pytest.mark.parity
def test_force_only_eval_hessian_matches_actual_training_function(dtype, device):
    source, target, _ = _heads(
        dtype, device, forces=True, hessian=True, hessian_vmap=True
    )
    source.train()
    target.eval()
    data = _inputs(dtype, device)
    data.update(
        pos=data["pos"][:3].detach().requires_grad_(True),
        batch=data["batch"][:3],
        batch_full=data["batch"][:3],
        natoms=data["natoms"][:1],
        cell=data["cell"][:1],
        dataset=["a"],
    )
    # These MLP heads have no stochastic/training-statistic operations. Training
    # keeps source force AD live; the requested native eval Hessian also must.
    _compare_outputs(
        _call(source, data, data["pos"]), _call(target, data, data["pos"]), dtype
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    raises=RuntimeError,
    reason="Original Source force-only eval drops the force graph before computing the Hessian",
)
def test_original_force_only_eval_hessian_pending(dtype, device):
    source, _, _ = _heads(dtype, device, forces=True, hessian=True, hessian_vmap=True)
    source.eval()
    data = _inputs(dtype, device)
    data.update(
        pos=data["pos"][:3].detach().requires_grad_(True),
        batch=data["batch"][:3],
        batch_full=data["batch"][:3],
        natoms=data["natoms"][:1],
        cell=data["cell"][:1],
        dataset=["a"],
    )
    _call(source, data, data["pos"])
