r"""NequIP 的原子图能量模型工厂。

对应 [nequip_models.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/model/nequip_models.py) 的完整与便捷构建器。
节点/边嵌入、方向消息、非线性、原子读出和图归约组成能量流水线，
ForceStressOutput 组织导数，GraphModel 过滤入口字段。
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Union

import torch.nn as nn

from ....data.keys import (
    EDGE_EMBEDDING_KEY,
    NODE_FEATURES_KEY,
    PER_ATOM_ENERGY_KEY,
    TOTAL_ENERGY_KEY,
)
from ....irreps.o3 import Irreps
from ....irreps.channeled import ChanneledIrreps, channeled_coerce
from ....core.radials import PolynomialCutoff
from ...readouts.scaling import AtomwiseAffine
from .atomwise import AtomwiseReduce, ScalarMLP
from .convnetlayer import ConvNetLayer
from .embedding import (
    ApplyFactor,
    BesselEdgeLengthEncoding,
    EdgeLengthNormalizer,
    NodeTypeEmbed,
    SphericalHarmonicEdgeAttrs,
)
from ...readouts.gradient import ForceStressOutput
from ...graph_model import GraphModel, SequentialGraphNetwork


def build_nequip_model(
    r_max: float,
    type_names: Sequence[str],
    # convnet params
    radial_mlp_depth: Sequence[int],
    radial_mlp_width: Sequence[int],
    feature_irreps_hidden: Sequence[ChanneledIrreps],
    # irreps and dims
    irreps_edge_sh: Union[int, str, Irreps],
    type_embed_num_features: int,
    categorical_graph_field_embed: Optional[list[dict]] = None,
    # readout
    readout_mlp_hidden_layers_depth: int = 0,
    readout_mlp_hidden_layers_width: Optional[int] = None,
    readout_mlp_nonlinearity: Optional[str] = "silu",
    # edge length encoding
    per_edge_type_cutoff: Optional[dict] = None,
    num_bessels: int = 8,
    bessel_trainable: bool = False,
    polynomial_cutoff_p: int = 6,
    # edge sum normalization
    avg_num_neighbors: Optional[Union[float, dict[str, float]]] = None,
    # per atom energy params
    per_type_energy_scales=None,
    per_type_energy_shifts=None,
    per_type_energy_scales_trainable: bool = False,
    per_type_energy_shifts_trainable: bool = False,
    # derivatives
    do_derivatives: bool = True,
    # convnet
    convnet_sc: bool = True,
    convnet_resnet: bool = False,
    convnet_nonlinearity_type: str = "gate",
    convnet_nonlinearity_scalars=None,
    convnet_nonlinearity_gates=None,
    model_input_fields: Optional[dict] = None,
    pair_potential: Optional[nn.Module] = None,
) -> GraphModel:
    r"""构造逐层显式表示的 NequIP 能量与导数模型。

    节点从偶标量嵌入出发。每层按 CG 可达性筛选目标表示，最后一层需要偶标量
    以连接能量读出。节点字段采用规范扁平布局，基础副本和独立通道由
    ChanneledIrreps 声明。逐层径向配置须与隐藏表示列表等长且非空。

    数学定义为

    $$
     e_i=\operatorname{Affine}_{z_i}\!\left[\operatorname{MLP}(h_i^{last})\right]
     +e_i^{pair},\qquad E_b=\sum_{i:b(i)=b}e_i.
    $$

    注册结构为 GraphModel.model、ForceStressOutput.func 及按名注册的图模块。
    内部几何采用第零端点接收、第一端点发送，位移为后一端减前一端。

    Args:
        r_max: 全局截止半径，距离单位为 Å。
        type_names: 非空模型类型名序列，名称由字母数字字符组成。
        radial_mlp_depth: 各卷积径向 MLP 的隐藏层数。
        radial_mlp_width: 各卷积径向 MLP 的隐藏宽度。
        feature_irreps_hidden: 逐层 ChanneledIrreps 或 `(Irreps,C)`。
            最后声明应只含偶标量，实际输出以各层 irreps_out 为准。
        irreps_edge_sh: 球谐表示或最高阶整数，整数生成自然宇称球谐。
        type_embed_num_features: 原子类型嵌入宽度。
        categorical_graph_field_embed: 附加图类别嵌入配置，含 field、num_features、min、max。
        readout_mlp_hidden_layers_depth: 原子能量读出的隐藏层数。
        readout_mlp_hidden_layers_width: 读出隐藏宽度，None 使用最后实际节点维数。
        readout_mlp_nonlinearity: 读出隐藏激活，None 使用恒等映射。
        per_edge_type_cutoff: 逐第零端点类型的截止表，可给整行标量或逐第二类型字典。
        num_bessels: 径向基宽度。
        bessel_trainable: 是否将径向频率注册为参数。
        polynomial_cutoff_p: 多项式截止指数。
        avg_num_neighbors: 必须显式给出正平均邻居数或覆盖所有类型的字典。
        per_type_energy_scales (float | int | dict[str,float] | None): 类型能量尺度，None 跳过该乘法。
        per_type_energy_shifts (float | int | dict[str,float] | None): 类型能量平移，None 跳过该加法。
        per_type_energy_scales_trainable: 是否训练尺度。
        per_type_energy_shifts_trainable: 是否训练平移。
        do_derivatives: 是否启用 ForceStressOutput 的力与应力计算。
        convnet_sc: 是否启用第二层起的属性双线性自连接。
        convnet_resnet: 是否请求第二层起的外层残差，实际表示相同时生效。
        convnet_nonlinearity_type: `gate` 或 `norm`。
        convnet_nonlinearity_scalars (dict[str,str] | None): 按 e/o 指定标量激活，缺省为 SiLU/tanh。
        convnet_nonlinearity_gates (dict[str,str] | None): 门激活配置，O(3) 门使用 e 分支。
        model_input_fields: GraphModel 的输入键白名单，可为键序列或字典。
        pair_potential: 类型仿射之后、能量求和之前执行的图模块。

    Returns:
        注册能量流水线和可选物理导数的 GraphModel。

    Shape:
        - 输入 pos `(N,3)`、atom_types `(N,)`、edge_index `(2,E)`。
        - 批模式输入 batch `(N,)`、ptr `(B+1,)`，周期几何还需 cell 与 unit_shifts。
        - 输出 atomic_energy `(N,1)`、total_energy `(B,1)`，默认仿射计算为 FP64。
        - 位置导数分支输出 forces `(N,3)`、应变分支输出 virial `(B,3,3)`。
        提供 cell 时 stress 为 `(B,3,3)`，缺少 cell 时 stress 为空张量。

    Note:
        位置导数入口须预先启用 pos 的 requires_grad。提供 cell 时，晶胞体积须有限且非零。
        已有 edge_vectors 会选择边导数分支。几何缓存和字段副作用见各子模块。
    """
    assert all(tn.isalnum() for tn in type_names)
    assert len(radial_mlp_depth) == len(radial_mlp_width) == len(feature_irreps_hidden)
    num_layers = len(radial_mlp_depth)
    feature_irreps_hidden = [
        channeled_coerce(spec, group=Irreps) for spec in feature_irreps_hidden
    ]
    assert all(degree == 0 for degree in feature_irreps_hidden[-1].irreps.ls), (
        "last convnet layer output must only contain scalars"
    )

    if convnet_nonlinearity_scalars is None:
        convnet_nonlinearity_scalars = {"e": "silu", "o": "tanh"}
    if convnet_nonlinearity_gates is None:
        convnet_nonlinearity_gates = {"e": "silu", "o": "tanh"}

    # === encode and embed features ===
    type_embed = NodeTypeEmbed(
        type_names=type_names,
        num_features=type_embed_num_features,
        categorical_graph_field_embed=categorical_graph_field_embed,
    )
    spharm = SphericalHarmonicEdgeAttrs(
        irreps_edge_sh=irreps_edge_sh,
    )
    edge_norm = EdgeLengthNormalizer(
        r_max=r_max,
        type_names=type_names,
        per_edge_type_cutoff=per_edge_type_cutoff,
    )
    bessel_encode = BesselEdgeLengthEncoding(
        num_bessels=num_bessels,
        trainable=bessel_trainable,
        cutoff=PolynomialCutoff(r_max=r_max, p=polynomial_cutoff_p),
    )
    factor = ApplyFactor(
        in_field=EDGE_EMBEDDING_KEY,
        factor=(2 * math.pi) / (r_max * r_max),
    )

    modules: dict[str, nn.Module] = {
        "type_embed": type_embed,
        "spharm": spharm,
        "edge_norm": edge_norm,
        "bessel_encode": bessel_encode,
        "factor": factor,
    }
    # convnet 的 irreps_in：edge_attrs 由 spharm 决定，node_features 逐层推进
    irreps_edge_attr = spharm.irreps_edge_sh
    irreps_node_attrs = Irreps([(type_embed.num_features, (0, 1))])
    irreps_edge_embedding = Irreps([(num_bessels, (0, 1))])

    node_features_irreps = ChanneledIrreps("0e", type_embed.num_features)

    for layer_i in range(num_layers):
        conv_irreps_in = {
            NODE_FEATURES_KEY: node_features_irreps,
            "edge_attrs": irreps_edge_attr,
            "edge_embedding": irreps_edge_embedding,
            "node_attrs": irreps_node_attrs,
        }
        current_convnet = ConvNetLayer(
            irreps_in=conv_irreps_in,
            feature_irreps_hidden=feature_irreps_hidden[layer_i],
            convolution_kwargs={
                "radial_mlp_depth": radial_mlp_depth[layer_i],
                "radial_mlp_width": radial_mlp_width[layer_i],
                "use_sc": (layer_i != 0) and convnet_sc,
                "is_first_layer": layer_i == 0,
                "avg_num_neighbors": avg_num_neighbors,
                "type_names": type_names,
            },
            resnet=convnet_resnet if layer_i != 0 else False,
            nonlinearity_type=convnet_nonlinearity_type,
            nonlinearity_scalars=convnet_nonlinearity_scalars,
            nonlinearity_gates=convnet_nonlinearity_gates,
        )
        node_features_irreps = current_convnet.irreps_out[NODE_FEATURES_KEY]
        modules.update({f"layer{layer_i}_convnet": current_convnet})

    # === readout ===
    if readout_mlp_hidden_layers_width is None:
        readout_mlp_hidden_layers_width = (
            node_features_irreps.irreps.dim * node_features_irreps.num_channels
        )
    per_atom_energy_readout = ScalarMLP(
        input_dim=(
            node_features_irreps.irreps.get_mul(0, 1)
            * node_features_irreps.num_channels
        ),
        output_dim=1,
        hidden_layers_depth=readout_mlp_hidden_layers_depth,
        hidden_layers_width=readout_mlp_hidden_layers_width,
        nonlinearity=readout_mlp_nonlinearity,
        bias=False,
        forward_weight_init=True,
        field=NODE_FEATURES_KEY,
        out_field=PER_ATOM_ENERGY_KEY,
    )

    per_type_energy_scale_shift = AtomwiseAffine(
        PER_ATOM_ENERGY_KEY,
        type_names=type_names,
        scales=per_type_energy_scales,
        shifts=per_type_energy_shifts,
        scales_trainable=per_type_energy_scales_trainable,
        shifts_trainable=per_type_energy_shifts_trainable,
    )

    modules.update(
        {
            "per_atom_energy_readout": per_atom_energy_readout,
            "per_type_energy_scale_shift": per_type_energy_scale_shift,
            "total_energy_sum": AtomwiseReduce(
                field=PER_ATOM_ENERGY_KEY,
                out_field=TOTAL_ENERGY_KEY,
                reduce="sum",
            ),
        }
    )

    if pair_potential is not None:
        total_energy_sum = modules.pop("total_energy_sum")
        modules["pair_potential"] = pair_potential
        modules["total_energy_sum"] = total_energy_sum
    energy_model = SequentialGraphNetwork(modules)
    return GraphModel(
        model=ForceStressOutput(energy_model, do_derivatives),
        model_input_fields=model_input_fields,
    )


def build_simple_nequip_model(
    num_layers: int = 2,
    l_max: int = 1,
    parity: bool = True,
    num_features: Union[int, list[int]] = 32,
    type_embed_num_features: Optional[int] = None,
    radial_mlp_depth: int = 1,
    radial_mlp_width: int = 128,
    r_max: float = 5.0,
    type_names: Sequence[str] = ("H", "C", "O", "N"),
    num_bessels: int = 8,
    avg_num_neighbors: Optional[Union[float, dict[str, float]]] = None,
    per_type_energy_scales=None,
    per_type_energy_shifts=None,
    do_derivatives: bool = True,
    **kwargs,
) -> GraphModel:
    r"""从统一宽度或逐阶宽度构造 NequIP。

    parity=True 请求每阶两种宇称，False 请求自然宇称 $(-1)^l$。
    实际输出仍由层间 CG 可达性决定。最后一层只请求偶标量。
    整数宽度使用每块一个基础副本与共享 C，逐阶列表使用 C=1。

    Args:
        num_layers: 正卷积层数。
        l_max: 隐藏表示和边球谐的最高阶。
        parity: 是否为各阶请求两种宇称。
        num_features: 正整数共享通道数，或长度 l_max+1 的逐阶实际副本数列表。
        type_embed_num_features: 类型嵌入宽度，None 使用零阶宽度。
        radial_mlp_depth: 各层相同的径向隐藏层数。
        radial_mlp_width: 各层相同的径向隐藏宽度。
        r_max: 截止半径，单位为 Å。
        type_names: 模型类型名及其编号顺序。
        num_bessels: 径向基宽度。
        avg_num_neighbors: 必须给出的正平均邻居数或完整逐类型字典。
        per_type_energy_scales (float | int | dict[str, float] | None): 逐类型能量尺度。
        per_type_energy_shifts (float | int | dict[str, float] | None): 逐类型能量平移。
        do_derivatives: 是否启用物理导数。
        **kwargs (Any): 传给 build_nequip_model 的其余配置。

    Returns:
        build_nequip_model 的 GraphModel，具有相同字典与导数契约。
    """
    assert num_layers > 0
    uniform_channels = num_features if isinstance(num_features, int) else 1
    if isinstance(num_features, int):
        if isinstance(num_features, bool) or num_features < 1:
            raise ValueError("num_features must be a positive integer")
        num_features = [num_features] * (l_max + 1)
    assert len(num_features) == l_max + 1

    type_embed_num_features = (
        type_embed_num_features
        if type_embed_num_features is not None
        else num_features[0]
    )

    feature_irreps_hidden = []
    if num_layers > 1:
        base = Irreps.both_parities(l_max) if parity else Irreps.spherical(l_max)
        if uniform_channels == 1:
            base = Irreps([(num_features[ir.l], ir) for _, ir in base])
        hidden = ChanneledIrreps(base, uniform_channels)
        feature_irreps_hidden = [hidden] * (num_layers - 1)
    feature_irreps_hidden.append(
        ChanneledIrreps(f"{num_features[0] // uniform_channels}x0e", uniform_channels)
    )

    return build_nequip_model(
        r_max=r_max,
        type_names=type_names,
        radial_mlp_depth=[radial_mlp_depth] * num_layers,
        radial_mlp_width=[radial_mlp_width] * num_layers,
        feature_irreps_hidden=feature_irreps_hidden,
        irreps_edge_sh=l_max,
        type_embed_num_features=type_embed_num_features,
        num_bessels=num_bessels,
        avg_num_neighbors=avg_num_neighbors,
        per_type_energy_scales=per_type_energy_scales,
        per_type_energy_shifts=per_type_energy_shifts,
        do_derivatives=do_derivatives,
        **kwargs,
    )
