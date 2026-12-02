r"""Fairchem MoLE 模型结构转换工具。

参考源码为 [mole_utils.py](https://github.com/FAIR-Chem/fairchem/blob/125140562d1a4e1ec90e159729515145c7ed0871/src/fairchem/core/models/uma/nn/mole_utils.py)。
普通投影使用共享 ExpertLinear，局部复数投影使用 ExpertSO2Linear，
显式声明系统分段并按系统共享混合矩阵。
"""

from __future__ import annotations


import torch
import torch.nn as nn

from ....irreps import ChanneledIrreps
from .mole import MOLE, MOLEGlobals, MOLE_SO2Linear, norm_str_to_fn
from .so2_layers import SO2_Convolution


def _share_expert_coordinates(cache, key, module, member):
    if cache is None:
        return
    if key in cache:
        weight, bias = cache[key]
        setattr(module, member, weight)
        if getattr(module, "bias", None) is not None:
            module.bias = bias
    else:
        cache[key] = (getattr(module, member), getattr(module, "bias", None))


def replace_so2linear_with_mole(
    existing_so2linear, global_mole_tensors, num_experts, cache=None
):
    r"""按单频率SO2Linear表示与存储构造新专家投影。

    Args:
        existing_so2linear (SO2Linear): 单个显式频率块，提供表示、通道和实/复权重模式。
        global_mole_tensors (MOLEGlobals): 逐系统运行上下文。
        num_experts (int): 新专家数P。
        cache (dict | None): 可选共享表，按矩阵宽度及无偏置结构复用坐标。

    Returns:
        MOLE_SO2Linear: 新专家参数的局部投影，实际来源权重由转换会话填充。
    """
    result = MOLE_SO2Linear(
        num_experts=num_experts,
        irreps_in=ChanneledIrreps(
            existing_so2linear.irreps_in, existing_so2linear.C_in
        ),
        irreps_out=ChanneledIrreps(
            existing_so2linear.irreps_out, existing_so2linear.C_out
        ),
        global_mole_tensors=global_mole_tensors,
        mixing=existing_so2linear.mixing,
    )
    shape = next(iter(existing_so2linear.weight_shapes.values()))
    _share_expert_coordinates(
        cache, (shape[1], shape[0], None), result, "expert_weights"
    )
    return result


def replace_linear_with_MOLE(
    existing_linear_module,
    global_mole_tensors,
    num_experts,
    mole_layer_type="pytorch",
    cache=None,
):
    r"""按普通线性的宽度与偏置结构构造新专家投影。

    Args:
        existing_linear_module (nn.Linear): 提供输入/输出宽度和偏置存在性。
        global_mole_tensors (MOLEGlobals): 运行路由上下文。
        num_experts (int): 新专家数P。
        mole_layer_type (str): pytorch。
        cache (dict | None): 可选参数共享表，按宽度和原偏置引用标识坐标。

    Returns:
        MOLE: 新注册的专家参数，由模型转换会话另行填充实际来源权重。
    """
    assert mole_layer_type == "pytorch"
    key = (
        existing_linear_module.in_features,
        existing_linear_module.out_features,
        existing_linear_module.bias,
    )
    result = MOLE(
        num_experts=num_experts,
        in_features=existing_linear_module.in_features,
        out_features=existing_linear_module.out_features,
        global_mole_tensors=global_mole_tensors,
        bias=existing_linear_module.bias is not None,
    )
    _share_expert_coordinates(cache, key, result, "weights")
    return result


def convert_model_to_MOLE_model(
    model,
    num_experts: int = 8,
    mole_dropout: float = 0.0,
    mole_expert_coefficient_norm: str = "softmax",
    act=torch.nn.SiLU,
    layers_mole=None,
    use_composition_embedding: bool = False,
    composition_dropout: float = 0.0,
    mole_layer_type: str = "pytorch",
    mole_single: bool = False,
    mole_type: str = "so2m0",
):
    r"""在指定UMA块中注册路由及新专家投影。

    Args:
        model (nn.Module): 提供blocks、通道、表大小等UMA结构的模块，原位写入专家设施。
        num_experts (int): 专家数P，零时仅设置该值并返回。
        mole_dropout (float): 路由归一化之前的随机失活率。
        mole_expert_coefficient_norm (str): softmax或pnorm。
        act (typing.Callable): 保存的激活工厂，路由网络按其实际SiLU结构构造。
        layers_mole (typing.Sequence[int] | None): 显式块编号，None为全部块。
        use_composition_embedding (bool): 是否注册组成嵌入。
        composition_dropout (float): 训练组成采样的失活率。
        mole_layer_type (str): pytorch投影。
        mole_single (bool): 是否通过共享表复用符合矩阵/偏置结构的专家坐标。
        mole_type (str): so2、so2m0、notso2或all投影选择。

    Returns:
        None: model原位获得路由/上下文及新注册专家参数，实际权重由转换另行填充。

    Note:
        此函数组织参数结构，运行系数、节点/边分段和路由绑定由专家主干管理。
    """
    model.num_experts = num_experts
    if model.num_experts == 0:
        return

    model.mole_type = mole_type
    routing_mlp_dim = (use_composition_embedding + 1) * model.sphere_channels

    model.routing_mlp = nn.Sequential(
        nn.Linear(routing_mlp_dim, num_experts * 2, bias=True),
        nn.SiLU(),
        nn.Linear(num_experts * 2, num_experts * 2, bias=True),
        nn.SiLU(),
        nn.Linear(num_experts * 2, num_experts, bias=True),
        nn.SiLU(),
    )
    model.use_composition_embedding = use_composition_embedding
    model.composition_dropout = composition_dropout
    model.global_mole_tensors = MOLEGlobals(
        expert_mixing_coefficients=None, mole_sizes=None
    )
    model.mole_dropout = torch.nn.Dropout(mole_dropout)
    model.mole_expert_coefficient_norm = norm_str_to_fn(mole_expert_coefficient_norm)
    model.act = act()

    if model.use_composition_embedding:
        model.composition_embedding = nn.Embedding(
            model.max_num_elements, model.sphere_channels
        )

    model.counter = 0

    if mole_type not in ("so2", "so2m0", "notso2", "all"):
        raise ValueError("Unknown expert projection selection")
    model.node_mole_tensors = (
        MOLEGlobals(None, None) if mole_type in ("notso2", "all") else None
    )
    cache = {} if mole_single else None
    selected = range(len(model.blocks)) if layers_mole is None else layers_mole
    for index in selected:
        block = model.blocks[index]
        if mole_type in ("so2", "so2m0", "all"):
            for module in block.edge_wise.modules():
                if isinstance(module, SO2_Convolution):
                    module.fc_m0 = replace_linear_with_MOLE(
                        module.fc_m0,
                        model.global_mole_tensors,
                        model.num_experts,
                        cache=cache,
                    ).to(module.fc_m0.weight)
                    if mole_type in ("so2", "all"):
                        for local in module.so2_m_conv:
                            weight = local.fc.weights
                            local.fc = replace_so2linear_with_mole(
                                local.fc,
                                model.global_mole_tensors,
                                model.num_experts,
                                cache=cache,
                            ).to(weight)
        if mole_type in ("notso2", "all"):
            for path, module in list(block.named_modules(remove_duplicate=False)):
                if not isinstance(module, nn.Linear):
                    continue
                if mole_type == "notso2" and ".so2_conv_" in "." + path:
                    continue
                context = (
                    model.node_mole_tensors
                    if path.startswith("atom_wise.")
                    else model.global_mole_tensors
                )
                replacement = replace_linear_with_MOLE(
                    module, context, model.num_experts, cache=cache
                ).to(module.weight)
                block.set_submodule(path, replacement)


__all__ = [
    "replace_linear_with_MOLE",
    "convert_model_to_MOLE_model",
]
