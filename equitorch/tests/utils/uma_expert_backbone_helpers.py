"""Shared uma expert backbone helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from equitorch.nn.models.fairchem import eSCNMDMoeBackbone
from equitorch.data import prepare_graph_partition
from equitorch.convert.models.fairchem import convert_weights
from equitorch.convert.base.layout import FixedBasisRotation
from equitorch.irreps import Irreps, ChanneledIrreps, IrrepsLayout


def _pair(
    dtype,
    device,
    *,
    composition=False,
    include_self=False,
    normalization="softmax",
    shared=False,
    checkpoint=False,
    dropout=0.0,
    projections="so2",
    experts=3,
    dataset_mapping=None,
    node_partition="nodes",
    ff_type="spectral",
    hidden_channels=5,
    embedding_type="pos_emb",
    balance=False,
):
    cls = importlib.import_module("fairchem.core.models.uma.escn_moe").eSCNMDMoeBackbone
    args = dict(
        max_num_elements=10,
        sphere_channels=4,
        lmax=2,
        mmax=2,
        cutoff=5.0,
        edge_channels=3,
        num_distance_basis=4,
        num_layers=2 if shared else 1,
        hidden_channels=hidden_channels,
        use_dataset_embedding=dataset_mapping is not None,
        dataset_mapping=dataset_mapping,
        otf_graph=False,
        ff_type=ff_type,
        activation_checkpointing=checkpoint,
        chg_spin_emb_type=embedding_type,
        charge_balanced_channels=[0] if balance else None,
        spin_balanced_channels=[1] if balance else None,
    )
    expert = dict(
        num_experts=experts,
        use_composition_embedding=composition,
        moe_expert_coefficient_norm=normalization,
        moe_single=shared,
        moe_type=projections,
        moe_dropout=dropout,
        composition_dropout=dropout,
    )
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(dtype)
        source = cls(
            **args,
            **expert,
            model_version=1.0 if include_self else 2.0,
            radius_pbc_version=1,
            max_neighbors=20,
        ).to(device)
        native = eSCNMDMoeBackbone(
            **args,
            **expert,
            composition_include_self=include_self,
            node_partition=node_partition,
        ).to(device)
    finally:
        torch.set_default_dtype(previous)
    source.eval()
    native.eval()
    if checkpoint:
        source.blocks[0].edge_wise.activation_checkpoint_chunk_size = 4
        native.blocks[0].edge_wise.activation_checkpoint_chunk_size = 4
    report = convert_weights(source, native)
    return source, native, report


def _data(dtype, device):
    pos = torch.tensor(
        [
            [0.1, -0.2, 0.3],
            [0.8, 0.2, -0.1],
            [-0.3, 0.9, 0.4],
            [0.3, 0.1, -0.2],
            [1.2, -0.4, 0.7],
            [-0.6, 0.5, 0.8],
        ],
        device=device,
        dtype=dtype,
    )
    e = torch.tensor([[1, 2, 0, 2, 0, 1], [0, 0, 1, 1, 2, 2]], device=device)
    edges = torch.cat((e, e + 3), 1)
    result = dict(
        pos=pos,
        atomic_numbers=torch.tensor([1, 6, 8, 1, 1, 8], device=device),
        batch=torch.arange(2, device=device).repeat_interleave(3),
        edge_index=edges,
        cell=torch.eye(3, device=device, dtype=dtype).expand(2, 3, 3) * 10,
        cell_offsets=torch.zeros(12, 3, device=device, dtype=torch.long),
        natoms=torch.tensor([3, 3], device=device),
        nedges=torch.tensor([6, 6], device=device),
        charge=torch.tensor([0.0, 1.0], device=device, dtype=dtype),
        spin=torch.tensor([0.0, 2.0], device=device, dtype=dtype),
    )
    result["graph_partition"] = prepare_graph_partition(result["batch"], edges, 2)
    return result


def _basis(dtype, device):
    layout = IrrepsLayout(ChanneledIrreps(Irreps("1x0+1x1+1x2"), 4))
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=torch.float64
    )
    return FixedBasisRotation(layout, rotation).to(device=device, dtype=dtype)
