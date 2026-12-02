"""Import actual GGNN reference modules without executing its training package init.

Registry and conditional_grad come from the real local Fairchem reference.
Only GGNN package containers bypass __init__; neural/math code is unmodified.
"""

from __future__ import annotations

import importlib
import sys
import types
from pathlib import Path


def _load_fairchem_helpers():
    """Load the actual local registry and conditional_grad implementation."""
    path = Path(__file__).resolve().parents[3] / "references" / "fairchem" / "src"
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
    importlib.import_module("fairchem.core.common.registry")
    importlib.import_module("fairchem.core.common.utils")


def _install_ggnn_package_stubs():
    for name, path in [
        ("GGNN", "references/GGNN/GGNN"),
        ("GGNN.model", "references/GGNN/GGNN/model"),
        ("GGNN.model.EquFlash", "references/GGNN/GGNN/model/EquFlash"),
        ("GGNN.model.EquFlash.nn", "references/GGNN/GGNN/model/EquFlash/nn"),
        ("GGNN.model.EquFlashV2", "references/GGNN/GGNN/model/EquFlashV2"),
        ("GGNN.model.EquFlashV2.nn", "references/GGNN/GGNN/model/EquFlashV2/nn"),
    ]:
        if name not in sys.modules:
            mod = types.ModuleType(name)
            mod.__path__ = [path]
            sys.modules[name] = mod


def import_reference_equflash():
    """导入参考 EquFlash 模块（不会执行其 package __init__）。"""
    _load_fairchem_helpers()
    _install_ggnn_package_stubs()
    return importlib.import_module("GGNN.model.EquFlash.equflash")


def build_reference_equflash(cfg: dict):
    mod = import_reference_equflash()
    return mod.EquFlash(cfg)


def import_reference_equflash_v2():
    """Import original V2 modules without running its training-package initializer."""
    _load_fairchem_helpers()
    _install_ggnn_package_stubs()
    return importlib.import_module("GGNN.model.EquFlashV2.equflash_v2")


__all__ = ["import_reference_equflash", "build_reference_equflash"]
