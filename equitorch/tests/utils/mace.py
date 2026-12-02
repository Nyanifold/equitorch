"""MACE 网络测试共享工具（04 §6 原始框架对照 / §9 转换四函数 / 19 §6 双体系）。

本模块 import 时把 `references/mace` 加入 `sys.path` 并 import 原始
MACE 类（04 §6 强制：对照必须使用原始实现，禁止自建模拟参考）。
自检（04 §8：原始类在 `sys.modules`）由各测试文件完成。

模型构建注意：参考与 equitorch 模型的浮点 buffer 均按 `torch.get_default_dtype()`
创建，调用方须在 `default_dtype(dtype)` 上下文内构建模型。
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Optional

import torch

from equitorch.data.species import SpeciesTable

# --- references/mace 加入 sys.path（04 §6）---
_REFERENCE_ROOT = Path(__file__).resolve().parents[3] / "references" / "mace"
if str(_REFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_REFERENCE_ROOT))

# --- 原始框架类（04 §6 强制 import 原始实现）---
from mace.modules.blocks import (  # noqa: E402
    AtomicEnergiesBlock as RefAtomicEnergiesBlock,
    EquivariantProductBasisBlock as RefEquivariantProductBasisBlock,
    LinearNodeEmbeddingBlock as RefLinearNodeEmbeddingBlock,
    LinearReadoutBlock as RefLinearReadoutBlock,
    NonLinearReadoutBlock as RefNonLinearReadoutBlock,
    RadialEmbeddingBlock as RefRadialEmbeddingBlock,
    RealAgnosticResidualInteractionBlock as RefInteractionBlock,
)
from mace.modules.gate import GatedEquivariantBlock as RefGatedEquivariantBlock  # noqa: E402
from mace.modules.models import MACE as RefMACE  # noqa: E402
from mace.modules.symmetric_contraction import (  # noqa: E402
    SymmetricContraction as RefSymmetricContraction,
)

# --- equitorch 侧 ---
from equitorch.convert.models.mace import (  # noqa: E402
    convert_atomic_data,
    convert_output,
    convert_weights,
    model_input,
    reference_input,
    verify_conversion,
)
from equitorch.data.fixtures import load_mp, load_qm9  # noqa: E402
from equitorch.data.keys import (  # noqa: E402
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    NODE_ATTRS_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from equitorch.nn.models.mace import MACE as EqtMACE  # noqa: E402
from equitorch.nn.models.mace.blocks import (  # noqa: E402
    EquivariantProductBasisBlock as EqtEquivariantProductBasisBlock,
    GatedEquivariantBlock as EqtGatedEquivariantBlock,
    LinearNodeEmbeddingBlock as EqtLinearNodeEmbeddingBlock,
    LinearReadoutBlock as EqtLinearReadoutBlock,
    NonLinearReadoutBlock as EqtNonLinearReadoutBlock,
    RadialEmbeddingBlock as EqtRadialEmbeddingBlock,
)
from equitorch.nn.models.mace.interaction import (  # noqa: E402
    RealAgnosticResidualInteractionBlock as EqtInteractionBlock,
)


# ---------------------------------------------------------------------------
# 容差（00 §1.1）
# ---------------------------------------------------------------------------


@contextmanager
def default_dtype(dtype: torch.dtype):
    """设置 `torch.get_default_dtype()` 的上下文管理器。"""
    old = torch.get_default_dtype()
    # Reference O3_e3nn.clebsch_gordan consults the ambient torch dtype,
    # while Cue's reduced-basis cache keys omit it. Isolate reference builds
    # when changing precision; never promote an fp32 cached basis to fp64.
    from cuequivariance.group_theory.irreps_array.reduced_tensor_product import (
        _main_cached_recursive,
        _cache_reduce_basis_product,
    )

    _main_cached_recursive.cache_clear()
    _cache_reduce_basis_product.clear()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)
        _main_cached_recursive.cache_clear()
        _cache_reduce_basis_product.clear()


def tolerances(dtype: torch.dtype) -> tuple[dict, dict]:
    """按 dtype 返回 (前向/反向容差, 二阶 HVP 容差)（00 §1.1）。"""
    if dtype == torch.float64:
        return dict(rtol=1e-8, atol=1e-10), dict(rtol=1e-6, atol=1e-8)
    return dict(rtol=1e-4, atol=1e-5), dict(rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# 模型配置与组装
# ---------------------------------------------------------------------------


def default_cfg(
    *,
    num_elements: int = 4,
    num_layers: int = 2,
    l_max: int = 2,
    num_features: int = 32,
    r_max: float = 5.0,
    num_bessel: int = 8,
    num_polynomial_cutoff: int = 6,
    correlation: int = 3,
    avg_num_neighbors: float = 10.0,
    radial_MLP=None,
) -> dict:
    """MACE 网络默认配置（均匀 mul hidden，参考限制见 dev-docs/20）。

    Args:
        num_elements: 元素数。
        num_layers: 交互层数。
        l_max: 边球谐最高角动量。
        num_features: 每 l 通道数（均匀）。
        r_max: 截断半径（Å）。
        num_bessel: Bessel 基函数数。
        num_polynomial_cutoff: 截断多项式阶数。
        correlation: 相关阶。
        avg_num_neighbors: 邻居数归一化常数。
        radial_MLP: 径向 MLP 结构。

    Returns:
        dict: 参考/equitorch 双模型共用的完整配置。
    """
    if radial_MLP is None:
        radial_MLP = [64, 64, 64]
    hidden = " + ".join(
        f"{num_features}x{l}{'e' if l % 2 == 0 else 'o'}" for l in range(l_max + 1)
    )
    return {
        "r_max": r_max,
        "num_bessel": num_bessel,
        "num_polynomial_cutoff": num_polynomial_cutoff,
        "max_ell": l_max,
        "num_interactions": num_layers,
        "num_elements": num_elements,
        "atomic_numbers": (
            [1, 6, 7, 8] + [z for z in range(1, 119) if z not in (1, 6, 7, 8)]
        )[:num_elements],
        "hidden_irreps": hidden,
        "MLP_irreps": f"{num_features}x0e",
        "avg_num_neighbors": avg_num_neighbors,
        "correlation": correlation,
        "radial_MLP": radial_MLP,
    }


def atomic_energies_for(num_elements: int) -> list:
    """参考原子能量表（flat `[E]`——参考按 `atleast_2d(...).T` 取列）。"""
    g = torch.Generator().manual_seed(7)
    return torch.randn(num_elements, generator=g).tolist()


def build_reference_model(cfg: dict):
    """按配置组装**原始 MACE** 参考模型（04 §6）。

    须在 `default_dtype(dtype)` 上下文中调用。energy 模型路径：
    `interaction_cls=interaction_cls_first=RealAgnosticResidualInteractionBlock`、
    `readout_cls=NonLinearReadoutBlock`、`gate=silu`。

    Args:
        cfg: `default_cfg` 输出的完整配置。

    Returns:
        原始 `mace.modules.models.MACE`。
    """
    import torch.nn.functional
    from e3nn import o3

    return RefMACE(
        r_max=cfg["r_max"],
        num_bessel=cfg["num_bessel"],
        num_polynomial_cutoff=cfg["num_polynomial_cutoff"],
        max_ell=cfg["max_ell"],
        interaction_cls=RefInteractionBlock,
        interaction_cls_first=RefInteractionBlock,
        num_interactions=cfg["num_interactions"],
        num_elements=cfg["num_elements"],
        hidden_irreps=o3.Irreps(cfg["hidden_irreps"]),
        MLP_irreps=o3.Irreps(cfg["MLP_irreps"]),
        atomic_energies=cfg.get("atomic_energies")
        or atomic_energies_for(cfg["num_elements"]),
        avg_num_neighbors=cfg["avg_num_neighbors"],
        atomic_numbers=cfg.get(
            "atomic_numbers", list(range(1, cfg["num_elements"] + 1))
        ),
        correlation=cfg["correlation"],
        gate=torch.nn.functional.silu,
        radial_MLP=cfg["radial_MLP"],
        radial_type=cfg.get("radial_type", "bessel"),
        distance_transform=cfg.get("distance_transform", "None"),
        pair_repulsion=cfg.get("pair_repulsion", False),
        use_reduced_cg=cfg.get("use_reduced_cg", True),
        use_agnostic_product=cfg.get("use_agnostic_product", False),
        use_embedding_readout=cfg.get("use_embedding_readout", False),
        heads=cfg.get("heads"),
        embedding_specs=cfg.get("embedding_specs"),
        readout_cls=RefNonLinearReadoutBlock,
    )


def build_eqt_model(cfg: dict):
    """构建 equitorch MACE 模型。"""
    from equitorch.convert.models.mace import condition_specs_from_mace

    return EqtMACE(
        r_max=cfg["r_max"],
        num_bessel=cfg["num_bessel"],
        num_polynomial_cutoff=cfg["num_polynomial_cutoff"],
        max_ell=cfg["max_ell"],
        num_interactions=cfg["num_interactions"],
        num_elements=cfg["num_elements"],
        hidden_irreps=cfg["hidden_irreps"],
        MLP_irreps=cfg["MLP_irreps"],
        atomic_energies=cfg.get("atomic_energies")
        or atomic_energies_for(cfg["num_elements"]),
        avg_num_neighbors=cfg["avg_num_neighbors"],
        atomic_numbers=cfg.get(
            "atomic_numbers", list(range(1, cfg["num_elements"] + 1))
        ),
        correlation=cfg["correlation"],
        radial_MLP=cfg["radial_MLP"],
        radial_type=cfg.get("radial_type", "bessel"),
        distance_transform=cfg.get("distance_transform", "None"),
        pair_repulsion=cfg.get("pair_repulsion", False),
        use_reduced_cg=cfg.get("use_reduced_cg", True),
        use_agnostic_product=cfg.get("use_agnostic_product", False),
        use_embedding_readout=cfg.get("use_embedding_readout", False),
        heads=cfg.get("heads"),
        condition_specs=(
            condition_specs_from_mace(cfg["embedding_specs"])
            if cfg.get("embedding_specs") is not None
            else None
        ),
    )


def convert_and_load(ref_model, eqt_model):
    """Convert all module state and return its report plus empty missing lists."""
    report = convert_weights(ref_model, eqt_model)
    return report, list(report.missing_target), list(report.missing_source)


# ---------------------------------------------------------------------------
# 数据（fixture 结构 → 模型输入 / 图）
# ---------------------------------------------------------------------------


def fixture_data(src: dict, cfg: dict, dtype: torch.dtype) -> dict:
    """fixture 结构 → 模型输入 dict（`model_input` 过滤，pos 需梯度）。"""
    from equitorch.convert.models.mace import condition_specs_from_mace

    graph = convert_atomic_data(
        src,
        r_max=cfg["r_max"],
        species=SpeciesTable(tuple(cfg["atomic_numbers"])),
        dtype=dtype,
        heads=cfg.get("heads"),
        condition_specs=(
            condition_specs_from_mace(cfg["embedding_specs"])
            if cfg.get("embedding_specs") is not None
            else None
        ),
    )
    data = model_input(graph)
    data[POSITIONS_KEY] = data[POSITIONS_KEY].detach().requires_grad_(True)
    return data


def reference_graph_from(data: dict) -> dict:
    """equitorch 图 dict → 参考图构建输出（04 §5 图构建对比）。"""
    ref_in = reference_input(data)
    return {
        "edge_index": ref_in["edge_index"],
        "shifts": ref_in["shifts"],
        "positions": ref_in["positions"],
        "node_attrs": ref_in["node_attrs"],
        "batch": ref_in["batch"],
        "ptr": ref_in["ptr"],
        "cell": ref_in["cell"],
    }


def species_for_source(source, num_types):
    """Declare a model table for a fixture collection, including unused slots."""
    frames = [source] if isinstance(source, dict) else source
    values = sorted(
        {int(z) for frame in frames for z in frame["atomic_numbers"].tolist()}
    )
    if len(values) > num_types:
        raise ValueError("Fixture species exceed model type count")
    values += [z for z in range(1, 119) if z not in values][: num_types - len(values)]
    return SpeciesTable(tuple(values))
