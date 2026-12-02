"""NequIP 网络测试共享工具（04 §6 原始框架对照 / §9 转换四函数 / 19 §6 双体系）。

本模块 import 时把 `references/nequip` 加入 `sys.path` 并 import 原始
NequIP 类（04 §6 强制：对照必须使用原始实现，禁止自建模拟参考）。
自检（04 §8：原始类在 `sys.modules`）由各测试文件完成。

模型构建注意：参考与 equitorch 模型的浮点 buffer 均按 `torch.get_default_dtype()`
创建，调用方须在 `default_dtype(dtype)` 上下文内构建模型（``torch.
set_default_dtype` 非 context manager，本模块提供 `default_dtype`` 助手）。
"""

from __future__ import annotations

from equitorch.data.species import SpeciesTable

import math
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Sequence

import torch
from equitorch.irreps import ChanneledIrreps, Irreps

# --- references/nequip 加入 sys.path（04 §6）---
_REFERENCE_ROOT = Path(__file__).resolve().parents[3] / "references" / "nequip"
if str(_REFERENCE_ROOT) not in sys.path:
    sys.path.insert(0, str(_REFERENCE_ROOT))

# --- 原始框架类（04 §6 强制 import 原始实现）---
from nequip.nn import (  # noqa: E402, F401 - actual source classes are re-exported
    AtomwiseReduce as RefAtomwiseReduce,
    ConvNetLayer as RefConvNetLayer,
    ForceStressOutput as RefForceStressOutput,
    GraphModel as RefGraphModel,
    InteractionBlock as RefInteractionBlock,
    PerTypeScaleShift as RefPerTypeScaleShift,
    ScalarMLP as RefScalarMLP,
    SequentialGraphNetwork as RefSequentialGraphNetwork,
)
from nequip.nn.embedding import (  # noqa: E402
    BesselEdgeLengthEncoding as RefBesselEdgeLengthEncoding,
    EdgeLengthNormalizer as RefEdgeLengthNormalizer,
    NodeTypeEmbed as RefNodeTypeEmbed,
    PolynomialCutoff as RefPolynomialCutoff,
    SphericalHarmonicEdgeAttrs as RefSphericalHarmonicEdgeAttrs,
)
from nequip.nn.misc import ApplyFactor as RefApplyFactor  # noqa: E402
from nequip.data import (  # noqa: E402
    AtomicDataDict,
    compute_neighborlist_,
)

# --- equitorch 侧 ---
from equitorch.convert.models.nequip import (  # noqa: E402, F401 - conversion API re-exports
    convert_atomic_data,
    convert_output,
    convert_weights,
    model_input,
    reference_input,
    verify_conversion,
)
from equitorch.data.fixtures import load_mp, load_qm9  # noqa: E402, F401 - fixture re-exports
from equitorch.data.keys import (  # noqa: E402, F401 - canonical key re-exports
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_CELL_SHIFT_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from equitorch.nn.models.nequip import (  # noqa: E402
    build_nequip_model,
)

# ---------------------------------------------------------------------------
# 容差（00 §1.1）
# ---------------------------------------------------------------------------


@contextmanager
def default_dtype(dtype: torch.dtype):
    """设置 `torch.get_default_dtype()` 的上下文管理器。

    `torch.set_default_dtype` 非 context manager（返回上一值而非管理器），
    测试中模型构建须按默认 dtype 创建浮点 buffer——用本助手包裹并恢复。

    Args:
        dtype: 目标默认 dtype。
    """
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def tolerances(dtype: torch.dtype) -> tuple[dict, dict]:
    """按 dtype 返回 (前向/反向容差, 二阶 HVP 容差)（00 §1.1）。

    Args:
        dtype: 输入 dtype（fp32 / fp64）。

    Returns:
        (fwd_tol, hvp_tol)：`allclose` 的 `rtol/atol` 参数字典。
    """
    if dtype == torch.float64:
        return dict(rtol=1e-8, atol=1e-10), dict(rtol=1e-6, atol=1e-8)
    return dict(rtol=1e-4, atol=1e-5), dict(rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# 模型配置与组装
# ---------------------------------------------------------------------------


def default_cfg(
    *,
    type_names: Sequence[str] = ("H", "C", "N", "O"),
    num_layers: int = 2,
    l_max: int = 1,
    num_features: int = 32,
    r_max: float = 5.0,
    num_bessels: int = 8,
    radial_mlp_depth: int = 1,
    radial_mlp_width: int = 32,
    avg_num_neighbors: float = 10.0,
    convnet_sc: bool = True,
    do_derivatives: bool = True,
) -> dict:
    """NequIP 网络默认配置（参考 `NequIPGNNModel` 超参；debug 对拍同款）。

    Args:
        type_names: 元素符号列表（决定类型嵌入与 Z→类型索引映射）。
        num_layers: 卷积层数。
        l_max: 边球谐最高角动量。
        num_features: 每 l 特征通道数。
        r_max: 截断半径（Å）。
        num_bessels: Bessel 基函数数。
        radial_mlp_depth / radial_mlp_width: 径向 MLP 结构。
        avg_num_neighbors: 邻居数归一化常数。
        convnet_sc: 是否使用自连接（首层恒不用）。
        do_derivatives: 是否计算力/应力。

    Returns:
        dict: 参考/equitorch 双模型共用的完整配置。
    """
    from e3nn import o3 as e3o3

    type_names = list(type_names)
    # 特征 irreps 字符串按 e<o 有序（(l, -p) 排序，2026-08-14 用户确认：
    # equitorch 同 l 时 e 在前，与 e3nn ``Irreps.sort()``（o<e）相反、与 e3nn 保留
    # 输入序一致）——原始 NequIP（e3nn 保留输入序）与 equitorch（构造即排序 e<o）
    # 的块序 1:1 对齐（双 parity 字符串必须有序，否则两侧块序错位）。
    pairs = sorted(
        [(num_features, (degree, p)) for degree in range(l_max + 1) for p in (1, -1)],
        key=lambda x: (x[1][0], -x[1][1]),
    )
    feature_irreps_hidden = repr(e3o3.Irreps(pairs))
    return {
        "num_layers": num_layers,
        "feature_channels": num_features,
        "l_max": l_max,
        "num_features": num_features,
        "type_names": type_names,
        "type_embed_num_features": num_features,
        "irreps_edge_sh": l_max,
        "r_max": r_max,
        "num_bessels": num_bessels,
        "polynomial_cutoff_p": 6,
        "radial_mlp_depth": radial_mlp_depth,
        "radial_mlp_width": radial_mlp_width,
        "avg_num_neighbors": avg_num_neighbors,
        "per_type_energy_scales": 1.0,
        "per_type_energy_shifts": 0.0,
        "convnet_sc": convnet_sc,
        "convnet_resnet": False,
        "nonlinearity_type": "gate",
        "do_derivatives": do_derivatives,
        "feature_irreps_hidden": [feature_irreps_hidden] * (num_layers - 1)
        + [f"{num_features}x0e"],
    }


def build_reference_model(cfg: dict) -> RefGraphModel:
    """按 `FullNequIPGNNModel` 结构组装**原始 NequIP** 参考模型。

    模块名与 state_dict 前缀与 equitorch 1:1（`model.func.type_embed` /
    `layer{i}_convnet` / `per_atom_energy_readout` ...），使
    `convert_weights` 按名映射。须在 `default_dtype(dtype)` 上下文中
    调用（浮点 buffer 按默认 dtype 创建）。

    Args:
        cfg: `default_cfg` 输出的完整配置。

    Returns:
        GraphModel（原始 NequIP 类组装，含 ForceStressOutput 包装）。
    """
    type_names = cfg["type_names"]
    type_embed = RefNodeTypeEmbed(
        type_names=type_names, num_features=cfg["type_embed_num_features"]
    )
    spharm = RefSphericalHarmonicEdgeAttrs(
        irreps_edge_sh=cfg["irreps_edge_sh"], irreps_in=type_embed.irreps_out
    )
    edge_norm = RefEdgeLengthNormalizer(
        r_max=cfg["r_max"],
        type_names=type_names,
        per_edge_type_cutoff=None,
        irreps_in=spharm.irreps_out,
    )
    bessel_encode = RefBesselEdgeLengthEncoding(
        num_bessels=cfg["num_bessels"],
        trainable=False,
        cutoff=RefPolynomialCutoff(cfg["polynomial_cutoff_p"]),
        edge_invariant_field="edge_embedding",
        irreps_in=edge_norm.irreps_out,
    )
    factor = RefApplyFactor(
        in_field="edge_embedding",
        factor=(2 * math.pi) / (cfg["r_max"] ** 2),
        irreps_in=bessel_encode.irreps_out,
    )
    modules = {
        "type_embed": type_embed,
        "spharm": spharm,
        "edge_norm": edge_norm,
        "bessel_encode": bessel_encode,
        "factor": factor,
    }
    prev_irreps_out = factor.irreps_out
    for layer_i in range(cfg["num_layers"]):
        convnet = RefConvNetLayer(
            irreps_in=prev_irreps_out,
            feature_irreps_hidden=cfg["feature_irreps_hidden"][layer_i],
            convolution_kwargs={
                "radial_mlp_depth": cfg["radial_mlp_depth"],
                "radial_mlp_width": cfg["radial_mlp_width"],
                "use_sc": (layer_i != 0) and cfg["convnet_sc"],
                "is_first_layer": layer_i == 0,
                "avg_num_neighbors": cfg["avg_num_neighbors"],
                "type_names": type_names,
            },
            resnet=cfg["convnet_resnet"] if layer_i != 0 else False,
            nonlinearity_type=cfg["nonlinearity_type"],
        )
        prev_irreps_out = convnet.irreps_out
        modules.update({f"layer{layer_i}_convnet": convnet})

    per_atom_energy_readout = RefScalarMLP(
        output_dim=1,
        hidden_layers_depth=0,
        hidden_layers_width=None,
        nonlinearity="silu",
        bias=False,
        forward_weight_init=True,
        field="node_features",
        out_field="atomic_energy",
        irreps_in=prev_irreps_out,
    )
    per_type_energy_scale_shift = RefPerTypeScaleShift(
        type_names=type_names,
        field="atomic_energy",
        out_field="atomic_energy",
        scales=cfg["per_type_energy_scales"],
        shifts=cfg["per_type_energy_shifts"],
        scales_trainable=cfg.get("per_type_energy_scales_trainable", False),
        shifts_trainable=cfg.get("per_type_energy_shifts_trainable", False),
        irreps_in=per_atom_energy_readout.irreps_out,
    )
    modules.update(
        {
            "per_atom_energy_readout": per_atom_energy_readout,
            "per_type_energy_scale_shift": per_type_energy_scale_shift,
            "total_energy_sum": RefAtomwiseReduce(
                irreps_in=per_type_energy_scale_shift.irreps_out,
                reduce="sum",
                field="atomic_energy",
                out_field="total_energy",
            ),
        }
    )
    energy_model = RefSequentialGraphNetwork(modules)
    model = RefForceStressOutput(energy_model, do_derivatives=cfg["do_derivatives"])
    return RefGraphModel(model=model, model_input_fields=model.irreps_in)


def build_eqt_model(cfg: dict, *, feature_irreps_hidden=None):
    """构建 equitorch NequIP 模型，保留显式逐层 irreps 和残差配置。

    Args:
        cfg: `default_cfg` 输出的完整配置。
        feature_irreps_hidden: 可选显式逐层 ChanneledIrreps。

    Returns:
        equitorch `GraphModel`（顶层；state_dict 前缀与参考 1:1）。
    """
    if feature_irreps_hidden is None:
        feature_irreps_hidden = [
            ChanneledIrreps.from_actual(Irreps(spec), cfg["feature_channels"])
            for spec in cfg["feature_irreps_hidden"]
        ]
    return build_nequip_model(
        type_embed_num_features=cfg["type_embed_num_features"],
        radial_mlp_depth=[cfg["radial_mlp_depth"]] * cfg["num_layers"],
        radial_mlp_width=[cfg["radial_mlp_width"]] * cfg["num_layers"],
        feature_irreps_hidden=feature_irreps_hidden,
        irreps_edge_sh=cfg["irreps_edge_sh"],
        convnet_sc=cfg["convnet_sc"],
        convnet_resnet=cfg["convnet_resnet"],
        convnet_nonlinearity_type=cfg["nonlinearity_type"],
        r_max=cfg["r_max"],
        type_names=cfg["type_names"],
        num_bessels=cfg["num_bessels"],
        polynomial_cutoff_p=cfg["polynomial_cutoff_p"],
        avg_num_neighbors=cfg["avg_num_neighbors"],
        per_type_energy_scales=cfg["per_type_energy_scales"],
        per_type_energy_shifts=cfg["per_type_energy_shifts"],
        per_type_energy_scales_trainable=cfg.get(
            "per_type_energy_scales_trainable", False
        ),
        per_type_energy_shifts_trainable=cfg.get(
            "per_type_energy_shifts_trainable", False
        ),
        do_derivatives=cfg["do_derivatives"],
    )


def convert_and_load(ref_model, eqt_model):
    """Convert all module state and return its report plus empty missing lists."""
    report = convert_weights(ref_model, eqt_model)
    report.require_complete()
    return report, [], []


# ---------------------------------------------------------------------------
# 数据（fixture 结构 → 模型输入 / 图）
# ---------------------------------------------------------------------------


def type_names_for(structures: list[dict]) -> list[str]:
    """由结构中的元素集合推导类型名列表（Z 升序符号）。

    Args:
        structures: fixture 结构 dict 列表。

    Returns:
        list[str]: 覆盖全部出现的元素的符号列表（Z 升序）。
    """
    from equitorch.constants.elements import chemical_symbol

    zs = sorted({int(z) for s in structures for z in s["atomic_numbers"].tolist()})
    return [chemical_symbol(z) for z in zs]


def fixture_data(src: dict, cfg: dict, dtype: torch.dtype) -> dict:
    """fixture 结构 → 模型输入 dict（`model_input` 过滤，pos 需梯度）。

    Args:
        src: 单个 fixture 结构 dict。
        cfg: 模型配置（`r_max` / `type_names`）。
        dtype: 输出 dtype。

    Returns:
        dict: pos/atom_types/cell/pbc/batch/edge_index/unit_shifts/
        edge_cell_shift；`pos` 已 `requires_grad_(True)`。
    """
    graph = convert_atomic_data(
        src,
        r_max=cfg["r_max"],
        species=SpeciesTable.from_names(cfg["type_names"]),
        dtype=dtype,
    )
    data = model_input(graph)
    data[POSITIONS_KEY] = data[POSITIONS_KEY].detach().requires_grad_(True)
    return data


def reference_graph(src: dict, r_max: float):
    """参考图构建（04 §5）：`compute_neighborlist_`（ase 后端，与 equitorch 同算法）。

    Args:
        src: fixture 结构 dict。
        r_max: 截断半径。

    Returns:
        (edge_index `(2, E)`, edge_cell_shift `(E, 3)` float,
         edge_vectors `(E, 3)`, edge_lengths `(E, 1)`)。
    """
    pos = src[POSITIONS_KEY]
    pbc = src[PBC_KEY]
    data: dict = {
        AtomicDataDict.POSITIONS_KEY: pos,
        AtomicDataDict.PBC_KEY: pbc.reshape(1, 3),
    }
    has_cell = bool(pbc.any().item())
    if has_cell:
        data[AtomicDataDict.CELL_KEY] = src[CELL_KEY].reshape(1, 3, 3)
    out = compute_neighborlist_(data, r_max, backend="ase")
    edge_index = out[AtomicDataDict.EDGE_INDEX_KEY]
    if AtomicDataDict.EDGE_CELL_SHIFT_KEY in out:
        # 参考仅在有 cell 时写 edge_cell_shift（无 cell 时偏移恒为零）
        shifts = out[AtomicDataDict.EDGE_CELL_SHIFT_KEY]  # (E, 3) float
    else:
        shifts = torch.zeros(edge_index.shape[1], 3, dtype=pos.dtype)
    edge_vec = pos[edge_index[1]] - pos[edge_index[0]]
    if has_cell:
        cell = src[CELL_KEY].reshape(3, 3)
        edge_vec = edge_vec + shifts @ cell
    edge_len = edge_vec.square().sum(1, keepdim=True).sqrt()
    return edge_index, shifts, edge_vec, edge_len
