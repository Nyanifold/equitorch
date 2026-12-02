"""Shared uma physical contracts helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from equitorch.data import prepare_graph_partition
from equitorch.convert.models.fairchem import convert_gradient_model
from equitorch.nn.models.fairchem import FairchemGradientModel
from equitorch.tests.utils.dataset_expert_model_helpers import OriginalModel
from equitorch.tests.utils.metrics import _compare
from equitorch.tests.utils.uma_expert_backbone_helpers import _pair, _basis


def _models(dtype, device, *, reduction="sum", stress=True, experts=0):
    from equitorch.tests.utils.allegro import default_dtype

    source_backbone, native_backbone, _ = _pair(dtype, device, experts=experts)
    for backbone in (source_backbone, native_backbone):
        cfg = backbone.regress_config
        cfg.direct_forces, cfg.forces, cfg.stress = False, True, stress
        cfg.direct_stress = cfg.hessian = False
    reference_head = importlib.import_module(
        "fairchem.core.models.uma.escn_md"
    ).MLP_EFS_Head
    with default_dtype(dtype):
        source = OriginalModel(
            source_backbone,
            reference_head(source_backbone, reduce=reduction, wrap_property=False),
        ).to(device)
        native = FairchemGradientModel(native_backbone, reduce=reduction).to(device)
    return source, native, convert_gradient_model(source, native)


def _data(dtype, device):
    positions = torch.tensor(
        [
            [0.1, 0.2, -0.1],
            [0.8, -0.3, 0.4],
            [0.2, 0.1, 0.3],
            [0.7, 0.4, -0.2],
            [-0.3, 0.8, 0.2],
        ],
        dtype=dtype,
        device=device,
    )
    cell = torch.tensor(
        [[2.1, 0.1, 0], [0, 2.4, 0.2], [0.1, 0, 2.7]], dtype=dtype, device=device
    ).repeat(2, 1, 1)
    cell[1, 0] *= -1
    edges = torch.tensor(
        [[1, 0, 3, 4, 2, 4, 2, 3], [0, 1, 2, 2, 3, 3, 4, 4]], device=device
    )
    offsets = torch.zeros(8, 3, dtype=torch.long, device=device)
    offsets[0, 0], offsets[1, 0] = 1, -1
    offsets[2, 1], offsets[4, 1] = 1, -1
    batch = torch.tensor([0, 0, 1, 1, 1], device=device)
    return dict(
        pos=positions,
        cell=cell,
        edge_index=edges,
        cell_offsets=offsets,
        atomic_numbers=torch.tensor([1, 6, 1, 6, 8], device=device),
        batch=batch,
        batch_full=batch,
        natoms=torch.tensor([2, 3], device=device),
        nedges=torch.tensor([2, 6], device=device),
        charge=positions.new_tensor([0, 1]),
        spin=positions.new_tensor([0, 2]),
    )


def _native_data(data):
    graph = dict(data)
    graph["unit_shifts"] = -graph.pop("cell_offsets")
    graph["graph_partition"] = prepare_graph_partition(
        graph["batch"], graph["edge_index"], len(graph["natoms"])
    )
    return graph


def _outputs(output):
    return dict(
        energy=output["total_energy"],
        **{
            key: output[key]
            for key in ("forces", "stress", "hessian", "embeddings")
            if key in output
        },
    )


def _compare_outputs(a, b, dtype, device):
    assert a.keys() == b.keys()
    for key in a:
        actual = _basis(dtype, device)(b[key]) if key == "embeddings" else b[key]
        assert a[key].dtype == actual.dtype
        axes = {
            "forces": (-1,),
            "stress": (-1,),
            "hessian": (-2, -1),
            "embeddings": (1,),
        }.get(key, ())
        # Source reduces fp32 atomic values in fp64; accumulation dtype does not
        # turn the underlying fp32 network into a full fp64 computation.
        _compare(
            a[key].to(dtype),
            actual.to(dtype),
            "UMA composed " + key,
            representation_axes=axes,
        )
        assert a[key].requires_grad == actual.requires_grad


def _loss(output):
    # Keep geometric derivatives above the fixed fp32 absolute-error floor.
    return 1e4 * (
        0.3 * output["forces"].square().sum()
        + (output["stress"].square().sum() if "stress" in output else 0)
    )
