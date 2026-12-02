"""Shared mace verification schema helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import torch
from e3nn import o3
from equitorch.convert.models.mace import (
    convert_weights,
)
from equitorch.nn.models.mace import MACE, ScaleShiftMACE
from equitorch.tests.utils.registered_energy_io_helpers import MAPPING
from equitorch.tests.utils.scale_shift_models_helpers import _graph


def _pair(scaled, mapped, dtype, device):
    from equitorch.tests.utils import mace as utils

    args = utils.default_cfg(
        num_elements=2,
        num_features=3,
        num_layers=2,
        l_max=1,
        num_bessel=3,
        correlation=2,
        radial_MLP=[4],
        avg_num_neighbors=3.0,
    )
    args.update(atomic_numbers=[1, 6], atomic_energies=[0.2, -0.3])
    if scaled:
        args.update(atomic_inter_scale=1.7, atomic_inter_shift=-0.2)
    with utils.default_dtype(dtype):
        source_args = dict(args)
        source_args.update(
            hidden_irreps=o3.Irreps(args["hidden_irreps"]),
            MLP_irreps=o3.Irreps(args["MLP_irreps"]),
            interaction_cls=utils.RefInteractionBlock,
            interaction_cls_first=utils.RefInteractionBlock,
            gate=torch.nn.functional.silu,
        )
        source_type = (
            importlib.import_module("mace.modules.models").ScaleShiftMACE
            if scaled
            else utils.RefMACE
        )
        source = source_type(**source_args).to(device).train()
        target = (
            (ScaleShiftMACE if scaled else MACE)(
                **args, key_mapping=MAPPING if mapped else None
            )
            .to(device)
            .train()
        )
    conversion = convert_weights(source, target)
    assert conversion.complete
    data = _graph(dtype, device)
    data["head"].zero_()
    data["cell"] = data["cell"].clone() * 0.6
    data["cell"][0, 0, 1] = 0.2
    data["unit_shifts"][0, 0] = 1
    data["unit_shifts"][1, 0] = -1
    data["unit_shifts"][6, 1] = -1
    data["unit_shifts"][7, 1] = 1
    # Deliberately stale caches must not override the live position endpoint.
    data["edge_vectors"] = data["pos"].new_full((12, 3), 99.0)
    data["edge_lengths"] = data["pos"].new_full((12, 1), 99.0)
    return source, target, conversion, data


def _record(record_property, report):
    import json

    record_property(
        "mace_schema_comparisons",
        json.dumps(
            {
                name: {
                    "worst_l2": metric.worst_l2,
                    "reference_norm": metric.reference_norm,
                }
                for name, metric in report.comparisons.items()
            }
        ),
    )
