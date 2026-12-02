"""Shared dataset expert model helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from torch import nn
from equitorch.data import prepare_graph_partition
from equitorch.convert.models.fairchem import convert_dataset_output
from equitorch.tests.utils.dataset_expert_head_helpers import (
    HeadData,
)
from equitorch.tests.utils.uma_expert_backbone_helpers import _basis


class OriginalModel(nn.Module):
    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, data):
        current = HeadData(**dict(data))
        emb = self.backbone(current)
        return self.head(current, emb)


def _native_data(data):
    result = dict(data)
    result["unit_shifts"] = -result.pop("cell_offsets")
    result["graph_partition"] = prepare_graph_partition(
        result["batch"], result["edge_index"], len(result["natoms"])
    )
    return result


def _source_graph(data, positions):
    """Prepare actual Source floating graph fields at the oracle input dtype."""
    return {
        key: value.to(dtype=positions.dtype)
        if isinstance(value, torch.Tensor) and value.is_floating_point()
        else value
        for key, value in dict(data, pos=positions).items()
    }


def _loss(outputs, dtype):
    return sum(
        value.to(dtype).square().sum() / 6
        for key, value in outputs.items()
        if not key.endswith("embeddings")
    )


def _source_basis(outputs, dtype, device):
    return convert_dataset_output(
        outputs,
        embedding_keys=("a_embeddings", "a_subset_embeddings", "b_embeddings"),
        basis_change=_basis(dtype, device),
    )
