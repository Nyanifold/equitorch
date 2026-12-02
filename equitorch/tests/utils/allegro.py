"""Allegro 网络测试共享工具（04 §6 原始框架对照 / §9 转换四函数 / 19 §6 双体系）。

本模块 import 时把 `references/allegro` 与 `references/nequip`（Allegro
依赖 nequip）加入 `sys.path` 并 import 原始 Allegro 类（04 §6 强制：
对照必须使用原始实现，禁止自建模拟参考）。自检（04 §8：原始类在
`sys.modules`）由各测试文件完成（断言 `allegro.nn` / `allegro.model`）。

模型构建注意：参考与 equitorch 模型的浮点 buffer 均按 `torch.get_default_dtype()`
创建，调用方须在 `default_dtype(dtype)` 上下文内构建模型。

参考模型构建路径：**raw 路径** `FullAllegroModel.__wrapped__`（绕过
`@model_builder` 包装，返回裸 `ForceStressOutput`，键前缀 `func.*`，
20 号 Allegro E1 实测）——公开 builder（`AllegroModel`）需要
`seed`/`model_dtype` 与 nequip `set_global_state(allow_tf32=False)`
初始化，且会污染 e3nn 全局 `jit_mode`（20 号 E5）；raw 路径更简单、
无副作用，L4/L5 探针两路径均已验证 convert 等价（`convert_weights`
兼容两种前缀）。
"""

from __future__ import annotations

from equitorch.data.species import SpeciesTable

import functools
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Sequence

import torch

# --- references/allegro + references/nequip 加入 sys.path（04 §6）---
_ALLEGRO_ROOT = Path(__file__).resolve().parents[3] / "references" / "allegro"
_NEQUIP_ROOT = Path(__file__).resolve().parents[3] / "references" / "nequip"
for _p in (_ALLEGRO_ROOT, _NEQUIP_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

# --- 原始框架类（04 §6 强制 import 原始实现）---
# 参考/equitorch 层类与 convert 四函数供各测试文件直接引用（re-export；
# 04 §6 原始类 import + 04 §8 自检由引用处完成）。
from allegro.model.allegro_models import (  # noqa: E402, F401
    AllegroModel as RefAllegroModel,
    FullAllegroModel as RefFullAllegroModel,
)
from allegro.nn import (  # noqa: E402, F401
    Allegro_Module as RefAllegroModule,
    EdgewiseReduce as RefEdgewiseReduce,
    ProductTypeEmbedding as RefProductTypeEmbedding,
    TwoBodyBesselScalarEmbed as RefTwoBodyBesselScalarEmbed,
    TwoBodySplineScalarEmbed as RefTwoBodySplineScalarEmbed,
    TwoBodySphericalHarmonicTensorEmbed as RefTwoBodySphericalHarmonicTensorEmbed,
)
from allegro.nn._strided._channels import (  # noqa: E402, F401
    MakeWeightedChannels as RefMakeWeightedChannels,
)
from allegro.nn._strided._contract import (  # noqa: E402, F401
    Contracter as RefContracter,
)
from allegro.nn.spline import (  # noqa: E402, F401
    PerClassSpline as RefPerClassSpline,
)

# --- equitorch 侧 ---
from equitorch.convert.models.allegro import (  # noqa: E402, F401
    ContracterConversionPlan,
    convert_contracter,
    convert_atomic_data,
    convert_output,
    convert_weights,
    model_input,
    reference_input,
    verify_conversion,
)
from equitorch.data.fixtures import load_mp, load_qm9  # noqa: E402, F401
from equitorch.data.keys import (  # noqa: E402, F401
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_INDEX_KEY,
    PBC_KEY,
    POSITIONS_KEY,
)
from equitorch.nn.models.allegro import (  # noqa: E402, F401
    Allegro_Module as EqtAllegroModule,
    Contracter as EqtContracter,
    EdgewiseReduce as EqtEdgewiseReduce,
    FullAllegroModel as EqtFullAllegroModel,
    MakeWeightedChannels as EqtMakeWeightedChannels,
    PerClassSpline as EqtPerClassSpline,
    ProductTypeEmbedding as EqtProductTypeEmbedding,
    TwoBodyBesselScalarEmbed as EqtTwoBodyBesselScalarEmbed,
    TwoBodySplineScalarEmbed as EqtTwoBodySplineScalarEmbed,
    TwoBodySphericalHarmonicTensorEmbed as EqtTwoBodySphericalHarmonicTensorEmbed,
)


# ---------------------------------------------------------------------------
# 容差（00 §1.1）
# ---------------------------------------------------------------------------


@contextmanager
def default_dtype(dtype: torch.dtype):
    """设置 `torch.get_default_dtype()` 的上下文管理器。"""
    old = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(old)


def tolerances(dtype: torch.dtype) -> tuple[dict, dict]:
    """按 dtype 返回 (前向/反向容差, 二阶 HVP 容差)（00 §1.1）。"""
    if dtype == torch.float64:
        return dict(rtol=1e-8, atol=1e-10), dict(rtol=1e-6, atol=1e-8)
    return dict(rtol=1e-4, atol=1e-5), dict(rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# 模型配置与组装
# ---------------------------------------------------------------------------

#: 参考测试（references/allegro/tests/model/test_allegro.py）COMMON_CONFIG
#: 同款默认；无 ``correlation``（Allegro 无此参数）。
def default_cfg(
    *,
    type_names: Sequence[str] = ("H", "C", "O"),
    l_max: int = 2,
    parity: bool = True,
    num_layers: int = 2,
    r_max: float = 4.0,
    avg_num_neighbors: float = 20.0,
    radial_chemical_embed_dim: int = 16,
    num_scalar_features: int = 32,
    num_tensor_features: int = 4,
    scalar_embed_mlp_depth: int = 1,
    scalar_embed_mlp_width: int = 32,
    allegro_mlp_depth: int = 2,
    allegro_mlp_width: int = 32,
    readout_mlp_depth: int = 1,
    readout_mlp_width: int = 8,
    radial_chemical_embed: dict | None = None,
    coupling: bool = True,
    weight_individual_irreps: bool = True,
    per_edge_type_cutoff=None,
    per_type_energy_scales=None,
    per_type_energy_shifts=None,
    per_type_energy_scales_trainable: bool = False,
    per_type_energy_shifts_trainable: bool = False,
    forward_normalize: bool = True,
) -> dict:
    """Allegro 网络默认配置（参考 `COMMON_CONFIG` 同款超参）。

    Args:
        type_names: 元素符号列表（决定类型嵌入与 Z→类型索引映射）。
        l_max: 球谐嵌入最高阶 $\\ell$。
        parity: 张量轨道是否含奇宇称特征（True = 双 parity allowed）。
        num_layers: Allegro 层数。
        r_max: 截断半径（Å）。
        avg_num_neighbors: 邻居数归一化常数。
        radial_chemical_embed_dim: 两体标量嵌入输出维。
        num_scalar_features: 每层标量特征数。
        num_tensor_features: 张量轨道通道数。
        scalar_embed_mlp_depth / _width: 标量嵌入 MLP 结构。
        allegro_mlp_depth / _width: 逐层 latent MLP 结构。
        readout_mlp_depth / _width: 读出头 MLP 结构。
        radial_chemical_embed: 两体标量嵌入 **hydra dict**（参考格式，
            `{"_target_": "allegro.nn.TwoBodyBesselScalarEmbed", ...}`；
            None = 默认 Bessel `num_bessels=8`）。
        coupling: `tp_path_channel_coupling`（TP 权重逐通道/共享通道）。
        weight_individual_irreps: 环境权重逐 irrep 块独立。
        per_edge_type_cutoff: 逐边类型截断（dict）。
        per_type_energy_scales / _shifts: 逐类型能量缩放/平移（float/dict/
            None；equitorch 减除语义等价换算，见 model.py）。
        per_type_energy_scales_trainable / _shifts_trainable: 对应系数可训练。
        forward_normalize: 前向方差保持初始化。

    Returns:
        dict: 参考/equitorch 双模型共用的完整配置（含 `l_max` / `parity` /
        `radial_chemical_embed` 供 `build_*` 消费）。
    """
    if radial_chemical_embed is None:
        radial_chemical_embed = {
            "_target_": "allegro.nn.TwoBodyBesselScalarEmbed",
            "num_bessels": 8,
        }
    return {
        "type_names": list(type_names),
        "l_max": l_max,
        "parity": parity,
        "num_layers": num_layers,
        "r_max": r_max,
        "avg_num_neighbors": avg_num_neighbors,
        "radial_chemical_embed": dict(radial_chemical_embed),
        "radial_chemical_embed_dim": radial_chemical_embed_dim,
        "num_scalar_features": num_scalar_features,
        "num_tensor_features": num_tensor_features,
        "scalar_embed_mlp_hidden_layers_depth": scalar_embed_mlp_depth,
        "scalar_embed_mlp_hidden_layers_width": scalar_embed_mlp_width,
        "scalar_embed_mlp_nonlinearity": "silu",
        "allegro_mlp_hidden_layers_depth": allegro_mlp_depth,
        "allegro_mlp_hidden_layers_width": allegro_mlp_width,
        "allegro_mlp_nonlinearity": "silu",
        "tp_path_channel_coupling": coupling,
        "readout_mlp_hidden_layers_depth": readout_mlp_depth,
        "readout_mlp_hidden_layers_width": readout_mlp_width,
        "readout_mlp_nonlinearity": "silu",
        "weight_individual_irreps": weight_individual_irreps,
        "per_edge_type_cutoff": per_edge_type_cutoff,
        "per_type_energy_scales": per_type_energy_scales,
        "per_type_energy_shifts": per_type_energy_shifts,
        "per_type_energy_scales_trainable": per_type_energy_scales_trainable,
        "per_type_energy_shifts_trainable": per_type_energy_shifts_trainable,
        "forward_normalize": forward_normalize,
    }


def _sh_str(l_max: int) -> str:
    """SH irreps 字符串（参考侧；l 升序，parity = (-1)^l）。"""
    return "+".join(
        f"{ll}{'e' if ll % 2 == 0 else 'o'}" for ll in range(l_max + 1)
    )


def _allowed_str(l_max: int, parity: bool) -> str:
    """`tensor_track_allowed_irreps` 字符串（参考侧，输入序 e<o）。"""
    if not parity:
        return _sh_str(l_max)
    return "+".join(
        f"{ll}{p}" for ll in range(l_max + 1) for p in ("e", "o")
    )


def _sh_eqt(l_max: int):
    """SH irreps（equitorch 侧；列表形式避免 '<mul>x' 字符串前缀差异）。"""
    return [(1, (ll, 1 if ll % 2 == 0 else -1)) for ll in range(l_max + 1)]


def _allowed_eqt(l_max: int, parity: bool):
    """`tensor_track_allowed_irreps`（equitorch 侧；构造即排序 e<o，集合与
    参考一致——块序差异由 IrrepsOrderPlan/ContracterConversionPlan 处理）。"""
    if not parity:
        return _sh_eqt(l_max)
    return [(1, (ll, p)) for ll in range(l_max + 1) for p in (1, -1)]


def _radial_eqt_cls(hydra_cfg: dict):
    """hydra dict → equitorch 两体标量嵌入类/partial（`equitorch` 接受模块类本身）。

    Args:
        hydra_cfg: `{"_target_": "allegro.nn.<Embed>", **kwargs}`。

    Returns:
        模块类（Bessel）或 `functools.partial`（Spline，带 kwargs）。
    """
    target = hydra_cfg["_target_"]
    kwargs = {k: v for k, v in hydra_cfg.items() if k != "_target_"}
    if target == "allegro.nn.TwoBodyBesselScalarEmbed":
        return EqtTwoBodyBesselScalarEmbed
    if target == "allegro.nn.TwoBodySplineScalarEmbed":
        return functools.partial(EqtTwoBodySplineScalarEmbed, **kwargs)
    raise ValueError(f"未知 radial_chemical_embed target: {target}")


def build_reference_model(cfg: dict):
    """按配置组装**原始 Allegro** 参考模型（04 §6）。

    **raw 路径**：`FullAllegroModel.__wrapped__`（绕过 `@model_builder`，
    返回裸 `ForceStressOutput`，键前缀 `func.*`）——不消费
    `seed`/`model_dtype`、不污染 e3nn 全局状态（20 号 E5），L4/L5
    探针同款。须在 `default_dtype(dtype)` 上下文中调用。

    Args:
        cfg: `default_cfg` 输出的完整配置。

    Returns:
        原始 `ForceStressOutput`（`FullAllegroModel` raw 路径）。
    """
    kwargs = {k: v for k, v in cfg.items()}
    l_max = kwargs.pop("l_max")
    parity = kwargs.pop("parity")
    return RefFullAllegroModel.__wrapped__(
        irreps_edge_sh=_sh_str(l_max),
        tensor_track_allowed_irreps=_allowed_str(l_max, parity),
        **kwargs,
    )


def build_eqt_model(cfg: dict):
    """按配置构建 equitorch `FullAllegroModel`（顶层 `GraphModel` 包装）。

    `radial_chemical_embed` 从 hydra dict 映射为模块类（equitorch 扩展约定，
    见 `equitorch/nn/allegro/model.py` docstring）。须在
    `default_dtype(dtype)` 上下文中调用。

    Args:
        cfg: `default_cfg` 输出的完整配置。

    Returns:
        equitorch `GraphModel`（state_dict 键前缀 `model.func.*`，与参考
        公开 builder 1:1）。
    """
    kwargs = {k: v for k, v in cfg.items()}
    l_max = kwargs.pop("l_max")
    parity = kwargs.pop("parity")
    radial = kwargs.pop("radial_chemical_embed")
    pair = kwargs.get("pair_potential")
    if isinstance(pair, dict):
        from equitorch.nn.models.nequip import ZBL

        if pair.get("_target_") != "nequip.nn.pair_potential.ZBL":
            raise ValueError("Unsupported reference pair-potential test configuration")
        kwargs["pair_potential"] = ZBL(
            type_names=kwargs["type_names"],
            **{name: value for name, value in pair.items() if name != "_target_"},
        )
    return EqtFullAllegroModel(
        irreps_edge_sh=_sh_eqt(l_max),
        tensor_track_allowed_irreps=_allowed_eqt(l_max, parity),
        radial_chemical_embed=_radial_eqt_cls(radial),
        **kwargs,
    )


def convert_and_load(ref_model, eqt_model):
    """Convert all module state and return its report plus empty missing lists."""
    report = convert_weights(ref_model, eqt_model)
    report.require_complete()
    return report, [], []


def audit_missing(missing: list, eqt_state_dict: dict) -> list:
    """missing 审计（20 号 Allegro F5/C8 允许集；返回**真正缺失**的键）。

    允许：e3nn TP 后端常数/空键（`tp.backend` 的 `_w3j_*` /
    `output_mask` / 空 `weight`）、equitorch SH 归一化常数（`sh.harmonics._scales`）、
    空 buffer（`_empty`；coupling=False 时空 `tp.weights`，C8）、
    当前 affine 系数直接逐项映射，禁止通过旧归一化名字宽泛忽略。

    Args:
        missing: `load_state_dict(strict=False)` 返回的缺失键列表。
        eqt_state_dict: equitorch 模型 `state_dict()`（查空 buffer 形状）。

    Returns:
        list: 真正缺失的键（非空、非常量）。空 = 迁移完整。
    """
    allowed_tokens = (
        "tp.backend", "sh.harmonics._scales", "_empty",
    )
    truly = []
    for m in missing:
        if any(tok in m for tok in allowed_tokens):
            continue
        if m in eqt_state_dict and eqt_state_dict[m].numel() == 0:
            continue  # 空 buffer（如 coupling=False 的 tp.weights）
        truly.append(m)
    return truly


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
        src, r_max=cfg["r_max"], species=SpeciesTable.from_names(cfg["type_names"]), dtype=dtype
    )
    data = model_input(graph)
    data[POSITIONS_KEY] = data[POSITIONS_KEY].detach().requires_grad_(True)
    return data


def reference_graph(src: dict, r_max: float):
    """参考图构建（04 §5）：`compute_neighborlist_`（ase 后端，与 equitorch
    同算法，20 号 L5 图对拍实测 edge_vectors 逐位一致）。

    Args:
        src: fixture 结构 dict。
        r_max: 截断半径。

    Returns:
        (edge_index `(2, E)`, edge_cell_shift `(E, 3)` float,
         edge_vectors `(E, 3)`, edge_lengths `(E, 1)`)。
    """
    from nequip.data import AtomicDataDict, compute_neighborlist_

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
