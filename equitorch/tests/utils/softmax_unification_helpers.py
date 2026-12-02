"""Shared softmax unification helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib
import importlib.util
from pathlib import Path


def _ev3():
    import sys

    name = "_actual_equiformer_v3_softmax"
    if name not in sys.modules:
        path = (
            Path(__file__).resolve().parents[3]
            / "references/equiformer_v3/experimental/models/equiformer_v3/softmax.py"
        )
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]
