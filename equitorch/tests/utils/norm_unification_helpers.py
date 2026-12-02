"""Shared norm unification helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import sys
import os
from pathlib import Path
import torch


def _source(framework):
    if framework == "fairchem":
        importlib.import_module("equitorch.tests.utils.fairchem")
        return importlib.import_module("fairchem.core.models.uma.nn.layer_norm")
    utils = importlib.import_module("equitorch.tests.utils." + framework)
    return (
        utils._REF["layer_norm"]
        if framework == "equiformer_v2"
        else utils.REF["layer_norm"]
    )


def _sezm():
    path = Path(__file__).resolve().parents[3] / "references/deepmd-kit"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    values = {
        "OMP_NUM_THREADS": str(torch.get_num_threads()),
        "DP_INTRA_OP_PARALLELISM_THREADS": str(torch.get_num_threads()),
        "DP_INTER_OP_PARALLELISM_THREADS": str(torch.get_num_interop_threads()),
    }
    before = {key: os.environ.get(key) for key in values}
    try:
        os.environ.update(values)
        module = importlib.import_module("deepmd.pt.model.descriptor.sezm_nn.norm")
    finally:
        for key, value in before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    assert Path(module.__file__).is_relative_to(path)
    return module
