r"""导入固定提交、未经改写的 `references/DeePTB` 原始模块与测试辅助工具。

仅绕过未安装分发元数据的 `dptb/__init__.py`（`importlib.metadata.version("dptb")`）
并将 `torch_runstats.scatter` 委托给已安装的 `torch_scatter`；全部神经网络与数学代码
直接自 `references/DeePTB/dptb/` 原文件导入。
"""

from __future__ import annotations

from contextlib import contextmanager
import importlib
from pathlib import Path
import sys
import types
from typing import Any

import torch


REPO_ROOT = Path(__file__).resolve().parents[3]
DEEPTB_ROOT = REPO_ROOT / "references" / "DeePTB"


def ensure_reference_deeptb() -> Path:
    """将 `references/DeePTB` 挂入 `sys.path` 并准备最小包桩。"""
    if not (DEEPTB_ROOT / "dptb").is_dir():
        raise ImportError(f"references/DeePTB not found at {DEEPTB_ROOT}")
    if str(DEEPTB_ROOT) not in sys.path:
        sys.path.insert(0, str(DEEPTB_ROOT))
    if "dptb" not in sys.modules:
        pkg = types.ModuleType("dptb")
        pkg.__path__ = [str(DEEPTB_ROOT / "dptb")]
        pkg.__version__ = "reference"
        sys.modules["dptb"] = pkg
    if "torch_runstats" not in sys.modules:
        import torch_scatter

        tr_pkg = types.ModuleType("torch_runstats")
        tr_scatter = types.ModuleType("torch_runstats.scatter")
        tr_scatter.scatter = torch_scatter.scatter
        tr_scatter.scatter_mean = torch_scatter.scatter_mean
        tr_scatter.scatter_std = torch_scatter.scatter_std
        tr_pkg.scatter = tr_scatter
        sys.modules["torch_runstats"] = tr_pkg
        sys.modules["torch_runstats.scatter"] = tr_scatter
    return DEEPTB_ROOT


def import_deeptb_modules() -> dict[str, Any]:
    """导入原始 DeePTB-E3 模块集合。"""
    ensure_reference_deeptb()
    return {
        "AtomicDataDict": importlib.import_module("dptb.data.AtomicDataDict"),
        "transforms": importlib.import_module("dptb.data.transforms"),
        "base": importlib.import_module("dptb.nn.base"),
        "cutoff": importlib.import_module("dptb.nn.cutoff"),
        "deeptb": importlib.import_module("dptb.nn.deeptb"),
        "hamiltonian": importlib.import_module("dptb.nn.hamiltonian"),
        "norm": importlib.import_module("dptb.nn.norm"),
        "radial_basis": importlib.import_module("dptb.nn.radial_basis"),
        "rescale": importlib.import_module("dptb.nn.rescale"),
        "tensor_product": importlib.import_module("dptb.nn.tensor_product"),
        "slem": importlib.import_module("dptb.nn.embedding.slem"),
        "lem": importlib.import_module("dptb.nn.embedding.lem"),
    }


@contextmanager
def default_dtype(dtype: torch.dtype):
    """临时切换 `torch.get_default_dtype()` 并保证退出恢复。"""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def build_reference_nnenv(
    *,
    basis: dict[str, str | list[str]],
    backbone: str = "slem",
    n_layers: int = 2,
    n_radial_basis: int = 6,
    r_max: float | dict[str, float] = 5.0,
    irreps_hidden: str = "4x0e + 2x0o + 4x1o + 2x1e + 2x2e + 1x2o",
    avg_num_neighbors: float = 3.0,
    cutoff_type: str = "polynomial",
    r_start_cos_ratio: float = 0.8,
    polynomial_cutoff_p: float = 6.0,
    env_embed_multiplicity: int = 4,
    tp_radial_emb: bool = False,
    tp_radial_channels: list[int] | None = None,
    latent_channels: list[int] | None = None,
    latent_dim: int = 8,
    res_update: bool = True,
    res_update_ratios: float | None = None,
    res_update_ratios_learnable: bool = False,
    universal: bool = False,
    transform: bool = True,
    scales_trainable: bool = False,
    shifts_trainable: bool = False,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    randomize_scale_shift: bool = True,
    seed: int = 0,
):
    """构造原版 `dptb.nn.deeptb.NNENV`（SLEM / LEM + e3tb）。"""
    mods = import_deeptb_modules()
    NNENV = mods["deeptb"].NNENV

    embedding_cfg = {
        "method": backbone,
        "n_layers": n_layers,
        "n_radial_basis": n_radial_basis,
        "r_max": r_max,
        "irreps_hidden": irreps_hidden,
        "avg_num_neighbors": avg_num_neighbors,
        "cutoff_type": cutoff_type,
        "r_start_cos_ratio": r_start_cos_ratio,
        "PolynomialCutoff_p": polynomial_cutoff_p,
        "env_embed_multiplicity": env_embed_multiplicity,
        "tp_radial_emb": tp_radial_emb,
        "tp_radial_channels": list(tp_radial_channels) if tp_radial_channels is not None else [8],
        "latent_channels": list(latent_channels) if latent_channels is not None else [8],
        "latent_dim": latent_dim,
        "res_update": res_update,
        "res_update_ratios": res_update_ratios,
        "res_update_ratios_learnable": res_update_ratios_learnable,
        "universal": universal,
    }
    prediction_cfg = {
        "method": "e3tb",
        "scales_trainable": scales_trainable,
        "shifts_trainable": shifts_trainable,
    }
    with default_dtype(dtype):
        torch.manual_seed(seed)
        model = NNENV(
            embedding=embedding_cfg,
            prediction=prediction_cfg,
            overlap=False,
            basis=basis,
            dtype=dtype,
            device=torch.device(device),
            transform=transform,
        ).to(device=device, dtype=dtype)
        if randomize_scale_shift:
            with torch.no_grad():
                g = torch.Generator(device="cpu").manual_seed(seed + 1001)
                for mod in (model.node_prediction_h, model.edge_prediction_h):
                    s = (0.5 + torch.rand(mod.scales.shape, generator=g, dtype=dtype)).to(device)
                    b = (0.3 * torch.randn(mod.shifts.shape, generator=g, dtype=dtype)).to(device)
                    mod.scales.copy_(s)
                    mod.shifts.copy_(b)
    return model
