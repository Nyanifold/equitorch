"""Shared expert unification helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import importlib


def _source(name="mole"):

    return importlib.import_module("fairchem.core.models.uma.nn." + name)
