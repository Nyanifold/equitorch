r"""由Allegro两体嵌入、边环境及共享物理读出构造模型。

来源为 allegro/model/allegro_models.py。工厂返回GraphModel，内部注册
ForceStressOutput及其func能量链。标量网络和表示元数据在构造时声明。
"""

from __future__ import annotations

import inspect
from typing import Dict, Optional, Sequence, Union

import torch
from torch import nn
import torch._functorch.config as _functorch_config

from ....data.keys import (
    EDGE_ATTRS_KEY,
    EDGE_EMBEDDING_KEY,
    EDGE_ENERGY_KEY,
    EDGE_FEATURES_KEY,
    PER_ATOM_ENERGY_KEY,
    TOTAL_ENERGY_KEY,
)
from ....irreps.o3 import Irreps
from ...readouts.gradient import ForceStressOutput
from ..nequip.atomwise import AtomwiseReduce, ScalarMLP
from ..nequip.embedding import EdgeLengthNormalizer
from ...graph_model import GraphModel, SequentialGraphNetwork
from ..nequip.pair_potential import AddRadialCutoffToData
from ...readouts.scaling import AtomwiseAffine
from ._allegro import Allegro_Module
from .edgewise import EdgewiseReduce
from .scalarembed import TwoBodyBesselScalarEmbed
from .tensorembed import TwoBodySphericalHarmonicTensorEmbed

# Register derivative tracing after imports, before constructing any model.
torch._dynamo.allow_in_graph(torch.autograd.grad)
torch._dynamo.config.trace_autograd_ops = True
_functorch_config.donated_buffer = False


def AllegroModel(
    l_max: int,
    parity: bool = True,
    **kwargs,
):
    r"""声明自然宇称球谐与中间表示集合，再构造完整Allegro模型。

    $$
     \mathcal I_{SH}=\bigoplus_{l=0}^{L}(l,(-1)^l).
    $$

    Args:
        l_max (int): 球谐最高角动量L。
        parity (bool): True允许两种宇称中间块，False限制为自然球谐宇称。
        **kwargs (object): FullAllegroModel的半径、物种、标量/张量宽度、交互、读出及导数配置。

    Returns:
        GraphModel: 内部model为ForceStressOutput，其func为能量顺序网络。

    Note:
        两种parity配置均使用O(3)自然宇称球谐，标量latent消费0e。
    """
    irreps_edge_sh = Irreps.spherical(l_max)
    tensor_track_allowed_irreps = (
        Irreps.both_parities(l_max) if parity else irreps_edge_sh
    )

    return FullAllegroModel(
        irreps_edge_sh=irreps_edge_sh,
        tensor_track_allowed_irreps=tensor_track_allowed_irreps,
        **kwargs,
    )


def FullAllegroModel(
    r_max: float,
    type_names: Sequence[str],
    # irreps
    irreps_edge_sh: Union[int, str, Irreps],
    tensor_track_allowed_irreps: Union[str, Irreps],
    # scalar embed
    radial_chemical_embed=TwoBodyBesselScalarEmbed,
    radial_chemical_embed_dim: Optional[int] = None,
    per_edge_type_cutoff: Optional[Dict[str, Union[float, Dict[str, float]]]] = None,
    # scalar embed MLP
    scalar_embed_mlp_hidden_layers_depth: int = 1,
    scalar_embed_mlp_hidden_layers_width: int = 64,
    scalar_embed_mlp_nonlinearity: int = "silu",
    # allegro layers
    num_layers: int = 2,
    num_scalar_features: int = 64,
    num_tensor_features: int = 16,
    allegro_mlp_hidden_layers_depth: int = 1,
    allegro_mlp_hidden_layers_width: int = 64,
    allegro_mlp_nonlinearity: Optional[str] = "silu",
    tp_path_channel_coupling: bool = True,
    # readout
    readout_mlp_hidden_layers_depth: int = 1,
    readout_mlp_hidden_layers_width: int = 32,
    readout_mlp_nonlinearity: Optional[str] = "silu",
    # edge sum normalization
    avg_num_neighbors: Union[float, Dict[str, float]] = None,
    # allegro layers defaults
    weight_individual_irreps: bool = True,
    # per atom energy params
    per_type_energy_scales: Optional[Union[float, Sequence[float]]] = None,
    per_type_energy_shifts: Optional[Union[float, Sequence[float]]] = None,
    per_type_energy_scales_trainable: Optional[bool] = False,
    per_type_energy_shifts_trainable: Optional[bool] = False,
    pair_potential: Optional[nn.Module] = None,
    # derivatives
    do_derivatives: bool = True,
    # weight initialization and normalization
    forward_normalize: bool = True,
) -> ForceStressOutput:
    r"""连接两体嵌入、中心环境、边读出及类型仿射的能量/导数模型。

    $$
     \begin{aligned}
     e_e&=\operatorname{Readout}\!\left(\operatorname{Allegro}
               (\operatorname{TensorEmbed}(\operatorname{ScalarEmbed}(\mathcal G)))\right),\\
     E_b&=\sum_{i\in b}\left[a_{Z_i}\operatorname{EdgeReduce}(e)_i+b_{Z_i}
               +e_i^{pair}\right].
     \end{aligned}
    $$

    字典接口

    - GraphModel按白名单建立工作浅副本，读取pos/atom_types/edge_index及所需周期、批次字段。
    - 能量链写归一化距离、边标量/张量、中心环境、边能量、atomic_energy和total_energy。
    - do_derivatives=True按实际入口追加forces及stress/virial，或预计算向量的edge_forces。
    - 位置导数调用使用当前可微pos和明确ptr，model_input可用于清理几何缓存。

    Args:
        r_max (float): 与位置同单位的全局截断半径。
        type_names (typing.Sequence[str]): 模型全局物种顺序。
        irreps_edge_sh (int | str | Irreps): 基础球谐表示，每块一个副本，环境首块为0e。
        tensor_track_allowed_irreps (str | Irreps): 中间允许的基础表示集合。
        radial_chemical_embed (typing.Callable): 两体标量模块工厂，接受类型、输出宽度、字段及初始化配置。
        radial_chemical_embed_dim (int | None): 两体化学嵌入宽度，None采用num_scalar_features。
        per_edge_type_cutoff (dict | None): 完整或所声明端点类型的截断规则，半径不超过r_max。
        scalar_embed_mlp_hidden_layers_depth (int): 两体标量投影隐藏层数。
        scalar_embed_mlp_hidden_layers_width (int): 两体标量投影隐藏宽度。
        scalar_embed_mlp_nonlinearity (str): 两体标量投影激活名。
        num_layers (int): 环境–边张量交互次数K，至少1。
        num_scalar_features (int): 各层偶标量宽度S。
        num_tensor_features (int): 张量轨迹独立通道C。
        allegro_mlp_hidden_layers_depth (int): 各层latent隐藏层数。
        allegro_mlp_hidden_layers_width (int): 各层latent隐藏宽度。
        allegro_mlp_nonlinearity (str | None): latent激活名。
        tp_path_channel_coupling (bool): 路径参数是否逐独立通道学习。
        readout_mlp_hidden_layers_depth (int): 边能量读出隐藏层数。
        readout_mlp_hidden_layers_width (int): 边能量读出隐藏宽度。
        readout_mlp_nonlinearity (str | None): 边能量读出激活名。
        avg_num_neighbors (float | dict): 必需的正全局或完整逐类型平均邻居统计。
        weight_individual_irreps (bool): 交互环境权重是否逐基础副本独立。
        per_type_energy_scales (float | int | dict[str, float] | None): 按模型类型作用的能量乘法系数。
        per_type_energy_shifts (float | int | dict[str, float] | None): 按模型类型添加的能量偏置。
        per_type_energy_scales_trainable (bool): scale可训练性。
        per_type_energy_shifts_trainable (bool): shift可训练性。
        pair_potential (nn.Module | None): 已构造图对势，在类型仿射之后添加原子贡献。
        do_derivatives (bool): 是否启用共享物理导数封装。
        forward_normalize (bool): 标量网络前向方差初始化。

    Returns:
        GraphModel: 注册路径model.func下为完整能量链，导数封装由model提供。

    Shape:
        atomic_energy(N,1)、total_energy(B,1)，位置导数为forces(N,3)，
        应变分支的virial为(B,3,3)，有cell时stress为(B,3,3)，无cell时为空张量。

    Note:
        默认Bessel化学嵌入的输出宽度为偶数。工厂按实际参数签名传递r_max。
        本模块导入时注册autograd.grad的Dynamo追踪，并配置trace_autograd_ops
        和functorch donated_buffer，以供本包的导数编译入口使用。
    """
    if pair_potential is not None and not isinstance(pair_potential, nn.Module):
        raise TypeError("pair_potential must be a constructed graph module")
    # === two-body scalar embedding ===
    edge_norm = EdgeLengthNormalizer(
        r_max=r_max,
        type_names=type_names,
        per_edge_type_cutoff=per_edge_type_cutoff,
    )
    # 参考: instantiate(radial_chemical_embed, ..., irreps_in=edge_norm.irreps_out)。
    # equitorch: 接受模块类/函数本身，输出宽度显式声明；TwoBodyBesselScalarEmbed
    # 需要 equitorch 扩展参数 r_max（20 号 Allegro A6：PolynomialCutoff 还原
    # 真实距离），按签名检测传入。
    radial_chemical_embed_dim_ = (
        num_scalar_features
        if radial_chemical_embed_dim is None
        else radial_chemical_embed_dim
    )
    _radial_kwargs = dict(
        type_names=type_names,
        module_output_dim=radial_chemical_embed_dim_,
        forward_weight_init=forward_normalize,
        scalar_embed_field=EDGE_EMBEDDING_KEY,
    )
    if "r_max" in inspect.signature(radial_chemical_embed).parameters:
        _radial_kwargs["r_max"] = r_max
    radial_chemical_embed_module = radial_chemical_embed(**_radial_kwargs)

    scalar_embed_mlp = ScalarMLP(
        input_dim=radial_chemical_embed_dim_,
        output_dim=num_scalar_features,
        hidden_layers_depth=scalar_embed_mlp_hidden_layers_depth,
        hidden_layers_width=scalar_embed_mlp_hidden_layers_width,
        nonlinearity=scalar_embed_mlp_nonlinearity,
        bias=False,
        forward_weight_init=forward_normalize,
        field=EDGE_EMBEDDING_KEY,
        out_field=EDGE_EMBEDDING_KEY,
    )

    # === two-body tensor embedding ===
    # 参考: irreps_in=scalar_embed_mlp.irreps_out（edge_embedding =
    # num_scalar_features x 0e）——equitorch 需要显式给出该字段维度
    tensor_embed = TwoBodySphericalHarmonicTensorEmbed(
        irreps_edge_sh=irreps_edge_sh,
        num_tensor_features=num_tensor_features,
        forward_weight_init=forward_normalize,
        scalar_embedding_in_field=EDGE_EMBEDDING_KEY,
        tensor_basis_out_field=EDGE_ATTRS_KEY,
        tensor_embedding_out_field=EDGE_FEATURES_KEY,
        irreps_in={EDGE_EMBEDDING_KEY: Irreps(f"{num_scalar_features}x0e")},
    )

    # === allegro module ===
    # 参考: irreps_in=tensor_embed.irreps_out（edge_attrs = SH、
    # edge_features = SH·C、edge_embedding 由注册表传播）——equitorch 显式给出
    irreps_sh = Irreps(irreps_edge_sh)
    allegro = Allegro_Module(
        num_layers=num_layers,
        num_scalar_features=num_scalar_features,
        num_tensor_features=num_tensor_features,
        tensor_track_allowed_irreps=tensor_track_allowed_irreps,
        avg_num_neighbors=avg_num_neighbors,
        type_names=type_names,
        # MLP
        latent_kwargs={
            "hidden_layers_depth": allegro_mlp_hidden_layers_depth,
            "hidden_layers_width": allegro_mlp_hidden_layers_width,
            "nonlinearity": allegro_mlp_nonlinearity,
            "bias": False,
            "forward_weight_init": forward_normalize,
        },
        tp_path_channel_coupling=tp_path_channel_coupling,
        # best to use defaults for these
        weight_individual_irreps=weight_individual_irreps,
        # fields
        tensor_basis_in_field=EDGE_ATTRS_KEY,
        tensor_features_in_field=EDGE_FEATURES_KEY,
        scalar_in_field=EDGE_EMBEDDING_KEY,
        scalar_out_field=EDGE_FEATURES_KEY,
        irreps_in={
            EDGE_ATTRS_KEY: irreps_sh,
            EDGE_FEATURES_KEY: Irreps(
                [(num_tensor_features, ir) for _, ir in irreps_sh]
            ),
            EDGE_EMBEDDING_KEY: Irreps(f"{num_scalar_features}x0e"),
        },
    )

    modules = {
        "edge_norm": edge_norm,
        "radial_chemical_embed": radial_chemical_embed_module,
        "scalar_embed_mlp": scalar_embed_mlp,
        "tensor_embed": tensor_embed,
        "allegro": allegro,
    }

    # === allegro readout ===
    edge_readout = ScalarMLP(
        input_dim=num_scalar_features * (num_layers + 1),
        output_dim=1,
        hidden_layers_depth=readout_mlp_hidden_layers_depth,
        hidden_layers_width=readout_mlp_hidden_layers_width,
        nonlinearity=readout_mlp_nonlinearity,
        bias=False,
        forward_weight_init=forward_normalize,
        field=EDGE_FEATURES_KEY,
        out_field=EDGE_ENERGY_KEY,
    )
    edge_eng_sum = EdgewiseReduce(
        field=EDGE_ENERGY_KEY,
        out_field=PER_ATOM_ENERGY_KEY,
        avg_num_neighbors=avg_num_neighbors,
        type_names=type_names,
        irreps_in=None,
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
            "edge_readout": edge_readout,
            "edge_eng_sum": edge_eng_sum,
            "per_type_energy_scale_shift": per_type_energy_scale_shift,
        }
    )

    # === pair potentials ===
    if pair_potential is not None:
        modules["cutoff"] = AddRadialCutoffToData()
        modules["pair_potential"] = pair_potential

    # === sum to total energy ===
    total_energy_sum = AtomwiseReduce(
        field=PER_ATOM_ENERGY_KEY,
        out_field=TOTAL_ENERGY_KEY,
        reduce="sum",
    )
    modules.update({"total_energy_sum": total_energy_sum})

    # === finalize model ===
    energy_model = SequentialGraphNetwork(modules)
    force_out = ForceStressOutput(energy_model, do_derivatives)
    # GraphModel 包装（2026-08-14 修复，NequIP 整网同构）：
    # (1) 直接返回 ForceStressOutput 时，compiled（fullgraph）下输出
    #     total_energy 会丢失对输入 pos 的梯度依赖（实测 grad(pos)=None）
    #     ——GraphModel 的输入 dict 过滤包装可消除该现象（见
    #     dev-docs/20-network-migration-issues.md Allegro E5 修正）；
    # (2) state_dict 前缀变为 ``model.func.*``，与参考公开 builder
    #     （@model_builder 包装）1:1（20 号 E1 实测）。
    return GraphModel(force_out)
