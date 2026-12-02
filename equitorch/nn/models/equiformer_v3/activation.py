r"""EquiformerV3 球面激活的数学配置、独立标量和重计算策略。
"""

from __future__ import annotations


import torch.nn as nn

from ...gating import SphericalGate
from ....core import activations as scalar_ops
from ....irreps import Irreps
from ...grid import SphericalGridActivation, GatedSphericalGridActivation

_ACTIVATION_NAME_LIST = [
    "gate",
    "s2",
    "sep_s2",
    "s2_swiglu",
    "s2_swiglu_mem",
    "sep_s2_swiglu",
    "sep-merge_s2_swiglu",
    "sep_s2_swiglu_mem",
    "sep-merge_s2_swiglu_mem",
    "sep_s2_square",
    "sep-merge_gates2_swiglu",
    "sep-merge_gates2_swiglu_mem",
]


def _grid_precision(grid_resolution_list):
    if grid_resolution_list is None:
        return None
    if isinstance(grid_resolution_list, (tuple, list)):
        return (int(grid_resolution_list[0]), int(grid_resolution_list[1]))
    return int(grid_resolution_list)


def check_activation_name(act_name):
    """校验激活名属于公开配置集合。

    Args:
        act_name (str): gate、球面SiLU、SwiGLU、PairProduct及门控组合配置名。

    Raises:
        ValueError: 配置名未在公开集合中。
    """
    if act_name not in _ACTIVATION_NAME_LIST:
        raise ValueError(f"Unknown EquiformerV3 activation '{act_name}'")


def has_scalars(act_name):
    """判断已知激活是否消费独立标量输入。

    Args:
        act_name (str): 经公开激活集合校验的配置名。

    Returns:
        bool: s2、s2_swiglu、s2_swiglu_mem为False，其余配置为True。
    """
    check_activation_name(act_name)
    return act_name not in ["s2", "s2_swiglu", "s2_swiglu_mem"]


def get_activation(
    act_name, lmax, mmax, num_channels, grid_resolution_list=None, use_m_primary=False
):
    r"""按球面配置名构造门、网格及独立标量组合。

    $$
     y=A\phi(Sx),\qquad
     y_0\leftarrow s\ \mathrm{或}\ y_0+s.
    $$

    Args:
        act_name (str): 已知激活名，gate选择纯球面门，其他配置选择对应网格数学操作。
        lmax (int): 全局最高阶L。
        mmax (int): 保留局部频率M。
        num_channels (int): 激活后的通道数，SwiGLU/PairProduct生产者提供两倍通道。
        grid_resolution_list (tuple[int, int] | int | None): 网格分辨率。
        use_m_primary (bool): True为m_block，False为l_major系数次序。

    Returns:
        nn.Module: SphericalGate、SphericalGridActivation或GatedSphericalGridActivation。
            sep配置独立标量，merge配置相加，_mem选择对应重计算策略。
    """
    check_activation_name(act_name)
    order = "m_block" if use_m_primary else "l_major"
    if act_name == "gate":
        return SphericalGate(lmax, mmax, num_channels, order=order)
    options = dict(
        grid="equiangular",
        projection_scale="e3nn",
        grid_precision=_grid_precision(grid_resolution_list),
        order=order,
    )
    if "gates2" in act_name:
        return GatedSphericalGridActivation(
            lmax,
            mmax,
            num_channels,
            grid_options=options,
            checkpoint=act_name.endswith("_mem"),
        )
    operation = (
        scalar_ops.PairProduct()
        if "square" in act_name
        else (scalar_ops.SwiGLU() if "swiglu" in act_name else nn.SiLU())
    )
    separate = has_scalars(act_name)
    memory = act_name.endswith("_mem")
    merged = "merge" in act_name
    checkpoint = "all" if memory and merged else ("grid" if memory else "none")
    return SphericalGridActivation(
        Irreps(lmax),
        operation,
        grid_options=dict(options, mmax=mmax),
        scalar_activation=operation if separate else None,
        scalar_mode=("add" if merged else "replace") if separate else None,
        scalar_first=not (memory and merged or "square" in act_name),
        checkpoint=checkpoint,
    )


def add_dropout(act, drop):
    r"""在实际标量/门/网格操作位置附加随机失活。

    Args:
        act (nn.Module): 球面门或网格组合，按其已声明结构配置。
        drop (float): 正值时启用dropout，其他值返回传入组合。

    Returns:
        nn.Module: 使用声明位置随机失活的激活组合。

    Raises:
        TypeError: 组合类型未支持。
    """
    if drop <= 0:
        return act
    if isinstance(act, (SphericalGridActivation, GatedSphericalGridActivation)):
        return act.add_dropout(drop)
    if isinstance(act, SphericalGate):
        act.scalar_act = nn.Sequential(act.scalar_act, nn.Dropout(drop))
        act.gate_act = nn.Sequential(act.gate_act, nn.Dropout(drop))
        return act
    raise TypeError("Unsupported activation composition")


def prepare_activation_forward_param(act_name, inputs, scalars):
    r"""把生产者提供的系数/独立标量连接到激活关键字输入。

    Args:
        act_name (str): 经过公开集合校验的激活名。
        inputs (torch.Tensor): 系数输入。
        scalars (torch.Tensor | None): 按该激活需求组织的独立标量。

    Returns:
        dict: 固定写inputs，has_scalars=True时还写scalars，供act(**mapping)消费。
    """
    output_dict = {"inputs": inputs}
    if has_scalars(act_name):
        output_dict["scalars"] = scalars
    return output_dict


__all__ = [
    "check_activation_name",
    "get_activation",
    "has_scalars",
    "add_dropout",
    "prepare_activation_forward_param",
]
