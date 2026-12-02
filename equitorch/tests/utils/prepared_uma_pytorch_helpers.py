"""Shared prepared uma pytorch helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch.nn.models.fairchem import eSCNMDBackbone
from equitorch.convert.models.fairchem import convert_weights
from equitorch.tests.utils.uma_expert_backbone_helpers import _basis


def _pair(
    dtype, device, *, layers=2, order=1, prepared=True, fast=True, ff_type="spectral"
):
    from equitorch.tests.utils import nequip as utils

    from equitorch.tests.utils.fairchem import RefBackbone

    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings

    args = dict(
        sphere_channels=4,
        hidden_channels=5,
        edge_channels=3,
        num_distance_basis=4,
        max_num_elements=10,
        num_layers=layers,
        lmax=2,
        mmax=order,
        use_dataset_embedding=False,
        ff_type=ff_type,
        otf_graph=False,
    )
    with utils.default_dtype(dtype):
        source = RefBackbone(
            **args,
            execution_mode="umas_fast_pytorch" if fast else "general",
            radius_pbc_version=1,
            max_neighbors=20,
        ).to(device)
        if prepared:
            source.prepare_for_inference(
                None,
                InferenceSettings(
                    activation_checkpointing=False,
                    merge_mole=True,
                    base_precision_dtype=dtype,
                ),
            )
        target = eSCNMDBackbone(
            **args,
            radial_execution="snapshot" if fast else "serial",
            so2_weight_state="snapshot" if fast else "live",
        ).to(device)
    return source, target, convert_weights(source, target) if prepared else None


def _calls(dtype, device, data):
    from equitorch.tests.utils.fairchem import RefData

    basis = _basis(dtype, device)

    def call(module, x, reference=False):
        graph = dict(data, pos=x)
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if x.is_cuda else []
        ):
            torch.manual_seed(594)
            if reference:
                out = module(RefData(**graph))["node_embedding"]
            else:
                graph["unit_shifts"] = -graph.pop("cell_offsets")
                out = basis(module(graph)["node_embedding"])
        return out[:, :, None]

    return call
