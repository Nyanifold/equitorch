r"""NequIP 的类型、球谐与径向图字段嵌入。

参考 [embedding](https://github.com/mir-group/nequip/tree/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/embedding) 和 [misc.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/misc.py)。
edge_index 第零端点接收、第一端点发送，位移为后一端减前一端。
球谐通过 (z,x,y) 输入坐标顺序使用参考 e3nn 系数基。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch
import torch.nn as nn

from ....data.species import validate_type_indices, edge_type_pairs
from ....data.conditions import ConditionSpec
from ....core._indexing import gather_axis
from ....data.keys import (
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_ATTRS_KEY,
    EDGE_CUTOFF_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_TYPE_KEY,
    EDGE_VECTORS_KEY,
    NODE_ATTRS_KEY,
    NODE_FEATURES_KEY,
    NORM_LENGTH_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from ....irreps.o3 import Irreps
from ....core.radial_functions import sinc
from ...spherical_harmonics import SphericalHarmonicEmbedding, _edge_harmonic_irreps
from ....processing import edge_displacements
from ...mlp import _resolve_keys


# ---------------------------------------------------------------------------
# 图几何辅助（参考 nequip/nn/utils.py::with_edge_vectors_）
# ---------------------------------------------------------------------------


def with_edge_vectors_(
    data: dict,
    keys: dict[str, str],
    with_lengths: bool = True,
) -> dict:
    r"""按缓存与周期几何字段准备边向量和可选长度。

    数学定义为

    $$
     v_e=r_{edge[1,e]}-r_{edge[0,e]}+s_eA_{b(e)},\qquad d_e=\|v_e\|_2.
    $$

    已有 edge_vectors 时直接使用，只在要求长度且长度缺少时补算。
    向量缺少时从位置重建，with_lengths=True 时同时更新长度。

    Args:
        data: 工作字典，缓存名由 keys 给出。缺少向量时读取 pos、edge_index，
            存在 cell 时读取 unit_shifts 与可选 batch。
        keys: 已解析逻辑名到字段名的映射，包含 edge_vectors、edge_length、
            edge_index、pos、cell、unit_shifts、batch。
        with_lengths: 是否确保 edge_length 字段存在。

    Returns:
        原位补充 edge_vectors (E,3) 和可选 edge_length (E,1) 的同一字典。

    Note:
        默认实际长度键为 edge_lengths。缓存的数值和几何图依赖由准备方维护。
    """
    if keys["edge_vectors"] in data:
        if with_lengths and keys["edge_length"] not in data:
            data[keys["edge_length"]] = (
                data[keys["edge_vectors"]].square().sum(1, keepdim=True).sqrt()
            )
        return data

    pos = data[keys["pos"]]
    edge_index = data[keys["edge_index"]]
    if keys["cell"] in data:
        batched = keys["batch"] in data
        edge_vec = edge_displacements(
            pos,
            edge_index,
            unit_shifts=data[keys["unit_shifts"]],
            cell=data[keys["cell"]],
            batch=data[keys["batch"]] if batched else None,
            matrix_execution="baddbmm" if batched else "sum",
        )
    else:
        edge_vec = edge_displacements(pos, edge_index)
    data[keys["edge_vectors"]] = edge_vec
    if with_lengths:
        data[keys["edge_length"]] = edge_vec.square().sum(1, keepdim=True).sqrt()
    return data


# ---------------------------------------------------------------------------
# NodeTypeEmbed（参考 embedding/node.py::NodeTypeEmbed）
# ---------------------------------------------------------------------------


class NodeTypeEmbed(nn.Module):
    r"""将原子类型和可选图类别映射为偶标量节点属性。

    数学定义为

    $$
     h_i=E_Z[z_i]\oplus\bigoplus_kE_k[q_{k,b(i)}].
    $$

    类型先验证并转为 long。图类别按 batch 收集，无 batch 时按单图广播。
    公开 condition_specs 声明类别准备时的范围和原点偏移。

    字典接口

    - 读取 atom_types，展平后包含 N 个模型类型编号。
    - 配置图类别时读取固定 conditions[field] (B,)，有 batch 时按节点收集。
    - 写 node_attrs (N,C_total)，set_features=True 时将同一张量写 node_features。
    - 更新并返回传入字典，原子图键经过 key_mapping 解析。
    - conditions 外层和内部条件名直接使用准备后的名称。

    Args:
        type_names: 模型类型顺序。
        num_features: 原子类型嵌入宽度。
        type_embed_init: uniform、zero、near_zero 或 None，None 使用 PyTorch 初始化。
        set_features: 是否同时写 node_features。
        categorical_graph_field_embed: 各项包含 field、num_features、min、max，
            可用 init 配置该嵌入表的初始化。
        key_mapping: 本模块图字段名的重映射。

    Attributes:
        num_features: 原子类型和全部图类别嵌入的总宽度 C_total。
        condition_specs: 数据准备所需的图类别声明元组。
    """

    def __init__(
        self,
        type_names: Sequence[str],
        num_features: int,
        type_embed_init: Optional[str] = None,
        set_features: bool = True,
        categorical_graph_field_embed: Optional[list[dict]] = None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.num_types = len(type_names)
        self.set_features = set_features
        self.type_embed_init = type_embed_init
        self._keys = _resolve_keys(
            key_mapping,
            {
                "atom_types": ATOM_TYPE_KEY,
                "node_attrs": NODE_ATTRS_KEY,
                "node_features": NODE_FEATURES_KEY,
                "batch": BATCH_KEY,
            },
        )

        self.embed_module = nn.Embedding(self.num_types, num_features)
        self._init_embedding(self.embed_module, init=self.type_embed_init)

        # === categorical graph field embedding ===
        total_features = num_features
        self.categorical_graph_field_embed_modules = nn.ModuleDict()
        condition_specs = []
        self.do_categorical_graph_field_embed = False
        if categorical_graph_field_embed is not None:
            self.do_categorical_graph_field_embed = True
            for field_embed_dict in categorical_graph_field_embed:
                field = str(field_embed_dict["field"])
                f_num_features = int(field_embed_dict["num_features"])
                f_min = int(field_embed_dict["min"])
                f_max = int(field_embed_dict["max"])
                assert f_max >= f_min
                if field in self.categorical_graph_field_embed_modules:
                    raise ValueError(
                        "Categorical graph condition fields must be unique"
                    )
                condition_specs.append(
                    ConditionSpec(
                        field,
                        "categorical",
                        "graph",
                        f_num_features,
                        num_classes=f_max - f_min + 1,
                        offset=-f_min,
                    )
                )
                field_init = field_embed_dict.get("init", None)
                embed_module = nn.Embedding(f_max - f_min + 1, f_num_features)
                self._init_embedding(embed_module, init=field_init)
                self.categorical_graph_field_embed_modules.update({field: embed_module})
                total_features += f_num_features
        self.condition_specs = tuple(condition_specs)
        self.num_features = total_features

    @staticmethod
    def _init_embedding(module: nn.Embedding, init: Optional[str]) -> None:
        if init is None:
            return
        if init == "uniform":
            nn.init.uniform_(module.weight, -math.sqrt(3.0), math.sqrt(3.0))
        elif init == "zero":
            nn.init.zeros_(module.weight)
        elif init == "near_zero":
            nn.init.normal_(module.weight, mean=0.0, std=1e-5)
        else:
            raise ValueError(
                f"unsupported embedding init mode `{init}`. supported modes: "
                "('uniform', 'zero', 'near_zero') or None"
            )

    def forward(self, data: dict) -> dict:
        r"""读取类型与图类别并生成节点标量嵌入。

        Args:
            data: 含 atom_types 及配置的 conditions、可选 batch 的工作字典。

        Returns:
            写入 node_attrs 及可选 node_features 后的同一字典对象。
        """
        atom_types = validate_type_indices(
            data[self._keys["atom_types"]].view(-1), self.num_types
        )
        embedding = self.embed_module(atom_types)

        if self.do_categorical_graph_field_embed:
            embeddings = [embedding]
            for field, module in self.categorical_graph_field_embed_modules.items():
                values = data["conditions"][field]
                if values.ndim != 1:
                    raise ValueError("Canonical graph categories require (B,) storage")
                values = validate_type_indices(values, module.num_embeddings, name=field)
                if self._keys["batch"] in data:
                    batch = data[self._keys["batch"]]
                    if batch.shape != atom_types.shape:
                        raise ValueError("Condition batch must declare one id per node")
                    torch._assert_async(
                        ((batch >= 0) & (batch < values.shape[0])).all(),
                        "Condition batch id outside declared graph rows",
                    )
                    categorical_graph_field = gather_axis(
                        values,
                        batch,
                        dim=0,
                    )
                else:
                    categorical_graph_field = values.expand(
                        (atom_types.size(0),)
                    )
                categorical_graph_field_embedding = module(categorical_graph_field)
                embeddings.append(categorical_graph_field_embedding)
            embedding = torch.cat(embeddings, dim=1)

        data[self._keys["node_attrs"]] = embedding
        if self.set_features:
            data[self._keys["node_features"]] = embedding
        return data


# ---------------------------------------------------------------------------
# EdgeLengthNormalizer（参考 embedding/_edge.py::EdgeLengthNormalizer）
# ---------------------------------------------------------------------------


class EdgeLengthNormalizer(nn.Module):
    r"""按全局或端点类型截止半径生成归一化距离。

    数学定义为

    $$
     x_e=d_e/r_{c,z_{edge[0,e]},z_{edge[1,e]}}.
    $$

    字典接口

    - 由 with_edge_vectors_ 读取或生成 edge_vectors、edge_lengths。
    - 逐类型分支优先验证读取 edge_type (2,E)，否则读取 atom_types 和 edge_index。
    - 写 norm_length (E,1)，逐类型分支通过 setdefault 补入 edge_type。
    - 更新并返回传入字典，各键经过 key_mapping 解析。

    Args:
        r_max: 全局截止半径及逐类型表未配置项的缺省值。
        type_names: 类型编号顺序。
        per_edge_type_cutoff: 第零端点类型名到整行截止标量或逐第二类型字典的映射。
        key_mapping: 本模块图字段名的重映射。

    Attributes:
        _rmax_recip: 持久截止倒数缓冲区，全局标量或展平的类型对矩阵。
    """

    def __init__(
        self,
        r_max: float,
        type_names: Sequence[str],
        per_edge_type_cutoff: Optional[dict] = None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.r_max = float(r_max)
        self.num_types = len(type_names)
        self._keys = _resolve_keys(
            key_mapping,
            {
                "norm_length": NORM_LENGTH_KEY,
                "edge_length": EDGE_LENGTH_KEY,
                "edge_type": EDGE_TYPE_KEY,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_index": EDGE_INDEX_KEY,
                "pos": POSITIONS_KEY,
                "cell": CELL_KEY,
                "unit_shifts": UNIT_SHIFTS_KEY,
                "batch": BATCH_KEY,
                "atom_types": ATOM_TYPE_KEY,
            },
        )

        self._per_edge_type = False
        if per_edge_type_cutoff is not None:
            self._per_edge_type = True
            # 构造 (n_type, n_type) 截断矩阵并展平为 (n_type²,)
            cutoff_mat = torch.full((self.num_types, self.num_types), self.r_max)
            for ti, tn in enumerate(type_names):
                entry = per_edge_type_cutoff.get(tn, self.r_max)
                if isinstance(entry, dict):
                    for tj, tj_name in enumerate(type_names):
                        if tj_name in entry:
                            cutoff_mat[ti, tj] = float(entry[tj_name])
                else:
                    cutoff_mat[ti, :] = float(entry)
            rmax_recip = cutoff_mat.reciprocal().view(-1)
        else:
            rmax_recip = torch.as_tensor(1.0 / self.r_max)
        self.register_buffer("_rmax_recip", rmax_recip)

    def forward(self, data: dict) -> dict:
        r"""准备几何并写入全局或类型对归一化长度。

        Args:
            data: 含几何缓存或当前位置/周期输入的工作字典。

        Returns:
            写入 norm_length 和所需几何/类型缓存后的同一字典对象。
        """
        data = with_edge_vectors_(data, self._keys, with_lengths=True)
        r = data[self._keys["edge_length"]].view(-1, 1)
        rmax_recip = self._rmax_recip
        if self._per_edge_type:
            edge_type = edge_type_pairs(
                data.get(self._keys["atom_types"]),
                data.get(self._keys["edge_index"]),
                self.num_types,
                provided=data.get(self._keys["edge_type"]),
            )
            edge_type_flat = edge_type[0] * self.num_types + edge_type[1]
            rmax_recip = torch.index_select(rmax_recip, 0, edge_type_flat).unsqueeze(-1)
            data.setdefault(self._keys["edge_type"], edge_type)
        data[self._keys["norm_length"]] = r * rmax_recip
        return data


# ---------------------------------------------------------------------------
# 2026-08-11：cutoff 使用原语层 equitorch.core.radials.PolynomialCutoff
# （距离→权重纯函数，r_max 归一化；构造见 model.py）
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# BesselEdgeLengthEncoding（参考 embedding/_edge.py::BesselEdgeLengthEncoding）
# ---------------------------------------------------------------------------


class BesselEdgeLengthEncoding(nn.Module):
    r"""在归一化距离上计算 sinc 型径向基与多项式包络。

    数学定义为

    $$
     R_n(x)=b_n\operatorname{sinc}(\pi xb_n)c(x),\qquad
     \operatorname{sinc}(u)=\sin(u)/u.
    $$

    b_n 初始为 1 到 num_bessels，零点通过共享 sinc 的连续延拓计算。
    实际包络调用 cutoff(x*cutoff.r_max)。

    字典接口

    - 读取 norm_length (E,1)。
    - 写 edge_cutoff (E,1) 和已乘包络的 edge_embedding (E,num_bessels)。
    - 更新并返回传入字典，各键经过 key_mapping 解析。

    Args:
        cutoff: 提供 r_max 属性的距离截止模块，工厂使用 PolynomialCutoff。
        num_bessels: 径向基宽度。
        trainable: 将 bessel_weights 注册为可训练参数，否则为持久缓冲区。
        key_mapping: 本模块图字段名的重映射。
    """

    def __init__(
        self,
        cutoff: nn.Module,
        num_bessels: int = 8,
        trainable: bool = False,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.cutoff = cutoff
        self.num_bessels = num_bessels
        self.trainable = trainable
        self._keys = _resolve_keys(
            key_mapping,
            {
                "edge_embedding": EDGE_EMBEDDING_KEY,
                "edge_cutoff": EDGE_CUTOFF_KEY,
                "norm_length": NORM_LENGTH_KEY,
            },
        )

        # === bessel weights ===
        bessel_weights = torch.linspace(
            start=1.0,
            end=self.num_bessels,
            steps=self.num_bessels,
        ).unsqueeze(0)  # (1, num_bessel)
        if self.trainable:
            self.bessel_weights = nn.Parameter(bessel_weights)
        else:
            self.register_buffer("bessel_weights", bessel_weights)

    def forward(self, data: dict) -> dict:
        r"""在归一化边长上计算基函数和包络。

        Args:
            data: 含 norm_length (E,1) 的工作字典。

        Returns:
            写入 edge_embedding 与 edge_cutoff 后的同一字典对象。
        """
        x = data[self._keys["norm_length"]]  # (E, 1)
        bessel = sinc(math.pi * (x * self.bessel_weights)) * self.bessel_weights
        # 原语层 PolynomialCutoff 输入原始距离（2026-08-11）；norm_length
        # 为归一化距离 x = r/r_max，乘 r_max 还原
        cutoff = self.cutoff(x * self.cutoff.r_max)
        data[self._keys["edge_cutoff"]] = cutoff
        data[self._keys["edge_embedding"]] = bessel * cutoff
        return data


# ---------------------------------------------------------------------------
# SphericalHarmonicEdgeAttrs（参考 embedding/_edge.py::SphericalHarmonicEdgeAttrs）
# ---------------------------------------------------------------------------


class SphericalHarmonicEdgeAttrs(nn.Module):
    r"""以参考 e3nn 系数基生成球谐边属性。

    共享 SphericalHarmonicEmbedding 使用 cartesian_order=(2,0,1)，
    将物理 xyz 位移送入原语的 (z,x,y) 坐标顺序。各阶变换为该系数基的 Wigner-D，
    自然宇称球谐在反演下乘 $(-1)^l$。

    数学定义为

    $$
     a_e^{lm}=Y^l_m(\widehat v_e).
    $$

    上式对应 edge_sh_normalize=True，False 使用对应实齐次多项式。

    字典接口

    - 优先读 edge_vectors (E,3)，缺少时按几何助手读取 pos、edge_index 及周期字段。
    - 写规范 (m,copy) 展平的 edge_attrs (E,D_SH)，缺少时还写 edge_vectors。
    - 更新并返回传入字典，各键经过 key_mapping 解析。

    Args:
        irreps_edge_sh: 最高阶整数或显式球谐表示，支持稀疏阶数和基础副本。
        edge_sh_normalization: component、norm 或 integral。
        edge_sh_normalize: 是否先单位化输入。
        key_mapping: 本模块图字段名的重映射。

    Note:
        输出 dtype 固定为构造时 torch.get_default_dtype()。
        模块的 dtype 迁移保留该输出策略。
    """

    def __init__(
        self,
        irreps_edge_sh: Union[int, str, Irreps],
        edge_sh_normalization: str = "component",
        edge_sh_normalize: bool = True,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self._keys = _resolve_keys(
            key_mapping,
            {
                "edge_attrs": EDGE_ATTRS_KEY,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_length": EDGE_LENGTH_KEY,
                "edge_index": EDGE_INDEX_KEY,
                "pos": POSITIONS_KEY,
                "cell": CELL_KEY,
                "unit_shifts": UNIT_SHIFTS_KEY,
                "batch": BATCH_KEY,
            },
        )

        self.irreps_edge_sh, parity = _edge_harmonic_irreps(irreps_edge_sh)
        self.sh = SphericalHarmonicEmbedding(
            self.irreps_edge_sh,
            input_parity=parity,
            cartesian_order=(2, 0, 1),
            normalization=edge_sh_normalization,
            normalize_input=edge_sh_normalize,
        )
        self._output_dtype = torch.get_default_dtype()

    def forward(self, data: dict) -> dict:
        r"""准备边位移并写入声明系数基的球谐。

        Args:
            data: 含边向量缓存或可生成该向量的几何字段。

        Returns:
            写入 edge_attrs 及所需 edge_vectors 后的同一字典对象。
        """
        data = with_edge_vectors_(data, self._keys, with_lengths=False)
        edge_vec = data[self._keys["edge_vectors"]]
        data[self._keys["edge_attrs"]] = self.sh(edge_vec).to(self._output_dtype)
        return data


# ---------------------------------------------------------------------------
# ApplyFactor（参考 misc.py::ApplyFactor）
# ---------------------------------------------------------------------------


class ApplyFactor(nn.Module):
    r"""对指定图字段乘固定实标量。

    数学定义为

    $$
     y=\alpha x.
    $$

    读取 in_field，写入同形状的 out_field，None 时覆盖输入字段。
    更新并返回传入字典，字段名经过 key_mapping 解析。

    Args:
        in_field: 输入字段名。
        factor: 固定 Python 浮点缩放因子。
        out_field: 输出字段名，None 使用 in_field。
        key_mapping: 本模块字段名的重映射。
    """

    def __init__(
        self,
        in_field: str,
        factor: float,
        out_field: Optional[str] = None,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        self.factor = float(factor)
        self._keys = _resolve_keys(
            key_mapping, {"in_field": in_field, "out_field": out_field or in_field}
        )

    def forward(self, data: dict) -> dict:
        r"""按指定字段名读取张量并写入缩放结果。

        Args:
            data: 含输入字段的工作字典。

        Returns:
            写入同形状输出后的同一字典对象。
        """
        data[self._keys["out_field"]] = self.factor * data[self._keys["in_field"]]
        return data
