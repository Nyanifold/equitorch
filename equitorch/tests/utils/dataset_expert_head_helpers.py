"""Shared dataset expert head helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from equitorch.nn.models.fairchem import (
    DatasetExpertHead,
    DatasetSharedHead,
    MLP_EFS_Head,
)
from equitorch.convert.models.fairchem import convert_dataset_head
from equitorch.core.scatter import ScatterSum
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _data
from equitorch.tests.utils.metrics import _compare


class HeadData(dict):
    def __getattr__(self, name):
        return self[name]

    def get(self, key, default=None):
        return super().get(key, default)


def _heads(
    dtype,
    device,
    *,
    forces=False,
    stress=False,
    wrap=False,
    reduce="sum",
    with_backbones=False,
    source_kind="MLP_EFS_Head",
    hessian=False,
    hessian_vmap=True,
    experts=3,
    shared=False,
):
    source_backbone, native_backbone, _ = _pair(dtype, device, experts=experts)
    for backbone in (source_backbone, native_backbone):
        backbone.regress_config.direct_forces = False
        backbone.regress_config.forces = forces
        backbone.regress_config.stress = stress
        backbone.regress_config.hessian = hessian
        backbone.regress_config.hessian_vmap = hessian_vmap
    module = importlib.import_module("fairchem.core.models.uma.escn_moe")
    cls = getattr(
        importlib.import_module("fairchem.core.models.uma.escn_md"), source_kind
    )
    registry = module.registry
    name = "eqt_validation_actual_uma_" + source_kind
    try:
        assert registry.get_model_class(name) is cls
    except RuntimeError:
        registry.register_model(name)(cls)
    mapping = {"a": "a", "a_subset": "a", "b": "b"}
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        if shared:
            source = module.DatasetSpecificSingleHeadWrapper(
                source_backbone,
                list(mapping),
                name,
                wrap_property=wrap,
                head_kwargs=dict(wrap_property=False, reduce=reduce),
            ).to(device)
        else:
            source = module.DatasetSpecificMoEWrapper(
                source_backbone,
                name,
                wrap_property=wrap,
                head_kwargs=dict(wrap_property=False, reduce=reduce),
                dataset_mapping=mapping,
            ).to(device)
        domains = {"energy": "graph", "embeddings": "node"}
        if forces or stress:
            domains["forces"] = "node"
        if stress:
            domains["stress"] = "graph"
        if hessian:
            domains["hessian"] = "graph"
        head = MLP_EFS_Head(native_backbone, wrap_property=False, reduce=reduce)
        target = (
            DatasetSharedHead(
                head,
                dataset_names=list(mapping),
                output_domains=domains,
                wrap_property=wrap,
            )
            if shared
            else DatasetExpertHead(
                head,
                dataset_mapping=mapping,
                output_domains=domains,
                wrap_property=wrap,
            )
        ).to(device)
    finally:
        torch.set_default_dtype(previous)
    # Keep both trained and frozen expert coordinates, including the unused
    # third slot introduced by the actual alias mapping's allocation policy.
    source.head.energy_block[0].bias.requires_grad_(False)
    target.head.energy_block[0].bias.requires_grad_(False)
    report = convert_dataset_head(source, target)
    if with_backbones:
        return source, target, report, source_backbone, native_backbone
    return source, target, report


def _inputs(dtype, device):
    data = _data(dtype, device)
    data["batch_full"] = data["batch"]
    data["dataset"] = ["a_subset", "b"]
    return data


def _embedding(data, pos):
    batch = data["batch"]
    center = ScatterSum()(pos, batch, len(data["natoms"])) / data["natoms"][:, None]
    scalar = (pos - center[batch]).square().sum(-1) + 0.01 * data["cell"].square().sum(
        (-2, -1)
    )[batch]
    features = torch.stack((scalar, scalar.square(), scalar.sin(), (-scalar).exp()), -1)
    zeros = features.new_zeros(features.shape[0], 8, features.shape[-1])
    return dict(node_embedding=torch.cat((features[:, None], zeros), 1), batch=batch)


def _call(module, data, pos):
    from equitorch.data import prepare_node_partition

    current = HeadData(**dict(data, pos=pos))
    current["graph_partition"] = prepare_node_partition(
        current["batch"], len(current["natoms"])
    )
    return module(current, _embedding(current, pos))


def _unwrap(outputs, wrap):
    return {
        key: next(iter(value.values())) if wrap else value
        for key, value in outputs.items()
    }


def _compare_outputs(a, b, dtype):
    assert set(a) == set(b)
    for key in a:
        assert a[key].dtype == b[key].dtype
        left, right = a[key].to(dtype), b[key].to(dtype)
        if key.endswith("_hessian"):
            axes = (-2, -1)
        elif key.endswith("_stress"):
            left, right = left.reshape(-1, 3, 3), right.reshape(-1, 3, 3)
            axes = (-2, -1)
        elif key.endswith("_forces"):
            axes = (-1,)
        elif key.endswith("_embeddings"):
            axes = (1,)
        else:
            axes = ()
        _compare(left, right, "dataset head " + key, representation_axes=axes)
