r"""EquiformerV2的来源图、球面子模块及完整模型状态转换。

来源为 [EquiformerV2 源码](https://github.com/atomicarchitects/equiformer_v2/tree/d5ad4be729b56f74012ebb7f097f77c5b00a1004/nets/equiformer_v2) 中的实际模块。
共享转换桥按表示和构造配置连接SO(3)/SO(2)线性、注意力、FFN及Transformer，
完整模型入口组织同一参数与固定状态会话，数值验证另声明输出和导数目标。

图准备使用共享ASE邻居搜索，规范边为source/target，位移为target减source
加周期偏移。unit_shifts保存晶格系数。OCP来源适配解释相反方向的实际图字段，
连续几何重建沿来源FP32晶格乘法定义，输出按该模型的能量/力结构组织。
"""

from __future__ import annotations

from ..base.report import ConversionReport
from .equiformer import convert_equiformer

from ..base.graphs import atomic_geometries, _ocp_position_geometry
from ..base.verification import (
    parameter_gradient_check,
    required_output_objective,
    VerificationReport,
    canonical_graph_call,
    verify_pair,
)


import torch


# ---------------------------------------------------------------------------
# 图构建
# ---------------------------------------------------------------------------


def build_neighborlist(pos, cutoff, cell=None, pbc=None):
    r"""用共享ASE搜索构建规范有向边及晶格平移系数。

    Args:
        pos (torch.Tensor): 浮点笛卡尔位置(N,3)。
        cutoff (float): 与位置同单位的截断半径。
        cell (torch.Tensor | None): 晶胞(3,3)，晶格向量按行存储。
        pbc (torch.Tensor | typing.Sequence[bool] | None): 三轴周期标志，缺省全部关闭。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 位置设备上的边(2,E)与unit_shifts(E,3)。
            平移系数使用位置dtype，笛卡尔偏移为unit_shifts @ cell。
            边的第零行为source，第一行为target。
    """
    from ...processing.graph import ase_neighborlist

    return ase_neighborlist(pos, cutoff, cell=cell, pbc=pbc)


# ---------------------------------------------------------------------------
# convert_atomic_data
# ---------------------------------------------------------------------------


def convert_atomic_data(src, cutoff: float, dtype: torch.dtype) -> dict:
    r"""从结构帧准备规范几何并按来源FP32晶格算术求值。

    Args:
        src (dict | typing.Sequence[dict]): 单帧字典或帧序列，包含浮点pos、整数atomic_numbers及可选cell/pbc。
        cutoff (float): 与位置同单位的邻居半径。
        dtype (torch.dtype): 输出位置精度，晶格乘积按来源使用FP32。

    Returns:
        dict[str, torch.Tensor]: 新规范图，含pos(N,3)、atomic_numbers(N,)、
            batch(N,)、ptr(B+1,)、cell(B,3,3)、pbc(B,3)、edge_index(2,E)、
            unit_shifts与edge_vectors(E,3)、edge_lengths(E,1)及图计数。
            连续位置和晶胞沿转换与拼接保留实际计算图。
    """
    data = atomic_geometries(
        src, r_max=cutoff, neighborlist=build_neighborlist, dtype=dtype
    )
    return _ocp_position_geometry(data, data["pos"])




# ---------------------------------------------------------------------------
# convert_output
# ---------------------------------------------------------------------------


def convert_output(data: dict, *, regress_forces: bool = True):
    r"""按来源配置返回能量张量或能量/力元组。

    Args:
        data (dict): 含total_energy及按配置存在的forces的原生结果。
        regress_forces (bool): 来源是否声明力输出。

    Returns:
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 图能量(B,)，或其与
            forces(N,3)的二元组，元素直接引用输入中的张量。
    """
    return (data["total_energy"], data["forces"]) if regress_forces else data["total_energy"]


def to_reference_data(data):
    r"""将规范预计算图组织为实际OCP来源的PyG输入。

    Args:
        data (dict): 含pos、atomic_numbers、batch、ptr、edge_index、cell及unit_shifts
            的规范图。

    Returns:
        torch_geometric.data.Data: 位置、元素、节点归属、ptr、边和晶胞引用输入张量。
            natoms由ptr差分生成，cell_offsets=-unit_shifts，neighbors按第一端点
            所属图计数。来源图构造器据这些字段解释实际周期方向。
    """
    from ..base.graphs import _ocp_reference_data

    return _ocp_reference_data(data)


def run_reference_model(reference, data):
    r"""在同一规范预计算图上运行实际完整V2来源模型。

    Args:
        reference (torch.nn.Module): 原始EquiformerV2_OC20，otf_graph=False。
        data (dict): to_reference_data接受的规范图，连续几何对应当前位置。

    Returns:
        dict: 新结果映射，包含total_energy(B,)，来源regress_forces启用时含forces(N,3)。

    Raises:
        ValueError: 来源未采用预计算图入口。
    """
    if reference.otf_graph:
        raise ValueError("run_reference_model requires otf_graph=False")
    result = reference(to_reference_data(data))
    if reference.regress_forces:
        energy, forces = result
        return {"total_energy": energy, "forces": forces}
    return {"total_energy": result}


# ---------------------------------------------------------------------------
# convert_weights
# ---------------------------------------------------------------------------


def convert_weights(reference, target) -> ConversionReport:
    r"""按目标实际类型转换V2独立球面线性或完整模型。

    Args:
        reference (torch.nn.Module): 具有实际表示和构造元数据的来源模块。
        target (torch.nn.Module): 与来源数学作用匹配构造的原生模块。

    Returns:
        ConversionReport: 完成状态覆盖核对和目标加载的可执行参数映射报告。

    Note:
        逐阶SO(3)与局部SO(2)线性按目标类型分派，其余进入完整模型转换。
        独立注意力、FFN和Transformer使用各自convert入口。
        输入对象及输出字段通过数据/输出入口连接，转换目标由调用方先构造。
    """
    from ...nn.models.equiformer_v2.so3 import SO3_LinearV2
    from ...nn.models.equiformer_v2.so2_ops import SO2_Convolution, SO2_Linear
    from .equiformer import convert_equiformer_module

    if isinstance(target, SO3_LinearV2):
        return convert_equiformer_module(reference, target, generation=2, kind="so3")
    if isinstance(target, (SO2_Convolution, SO2_Linear)):
        return convert_equiformer_module(reference, target, generation=2, kind="so2")
    return convert_equiformer(reference, target, generation=2)


# ---------------------------------------------------------------------------
# verify_conversion
# ---------------------------------------------------------------------------


def verify_conversion(
    ref,
    eqt,
    data: dict,
    *,
    outputs=None,
    parameter_check=None,
    conversion=None,
    reference_forward=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""按规范输出声明比较完整模型及位置导数。

    Args:
        ref (torch.nn.Module): 来源模型。
        eqt (torch.nn.Module): 匹配的原生模型。
        data (dict): 包含浮点位置及离散预计算图的规范输入。
        outputs (dict | None): 必需输出键到表示轴的映射，缺省为total_energy与forces。
            纯能量模型显式传入{"total_energy": ()}。
        parameter_check (Callable | None): 显式来源参数检查回调，与conversion择一。
        conversion (ConversionReport | None): 参数坐标报告，给出时自动建立来源参数梯度及混合检查。
        reference_forward (Callable | None): (module,data)到规范输出映射的回调，
            缺省直接调用规范字典模型。实际原始PyG模型使用run_reference_model。
        atol (float | None): 每表示向量的绝对误差预算。
        rtol (float | None): 相应参考范数的相对预算。

    Returns:
        VerificationReport: 已完成的前向、位置梯度及HVP，和声明时的参数检查范围。
            位置探针按实际OCP的FP32晶格算术重建几何。

    Raises:
        ValueError: 同时提供conversion与parameter_check。

    Note:
        自动参数目标投影全部声明输出，输入导数目标为total_energy的元素和。
        当前验证范围、随机状态重放和最大表示L2指标由通用验证接口记录。
    """
    reference_forward = reference_forward or (lambda model, graph: model(graph))
    declaration = eqt._orig_mod if isinstance(eqt, torch._dynamo.OptimizedModule) else eqt
    target_keys = getattr(declaration, "_keys", {})
    def target_forward(model, graph):
        return canonical_graph_call(model, graph, target_keys)
    if outputs is None:
        outputs = {"total_energy": ()}
        outputs["forces"] = (-1,)
    if conversion is not None:
        if parameter_check is not None:
            raise ValueError("Declare conversion or parameter_check, not both")

        def objective(model, pos, forward):
            return required_output_objective(
                forward(model, _ocp_position_geometry(data, pos)), outputs
            )

        parameter_check = parameter_gradient_check(
            conversion,
            ref,
            eqt,
            reference_objective=lambda model, pos: objective(model, pos, reference_forward),
            target_objective=lambda model, pos: objective(model, pos, target_forward),
            variable=data["pos"],
            objective_description="covector(" + ",".join(outputs) + ")",
        )
    return verify_pair(
        ref,
        eqt,
        reference_call=lambda pos: reference_forward(ref, _ocp_position_geometry(data, pos)),
        target_call=lambda pos: target_forward(eqt, _ocp_position_geometry(data, pos)),
        variable=data["pos"],
        outputs=outputs,
        loss_key="total_energy",
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )


def convert_attention(reference, target):
    r"""转换V2的独立注意力组合。

    Args:
        reference (torch.nn.Module): 实际来源注意力模块。
        target (torch.nn.Module): 数学作用与输入输出声明匹配的原生组合。

    Returns:
        ConversionReport: 覆盖径向和局部矩阵、输出投影、激活/网格及随机消费位置的状态及参数映射报告。

    Note:
        来源包装、几何矩阵、图元数据和两端随机状态由调用方按前向契约准备。
    """
    from .equiformer import convert_equiformer_module

    return convert_equiformer_module(reference, target, generation=2, kind="attention")


def convert_ffn(reference, target):
    r"""转换V2的独立前馈组合。

    Args:
        reference (torch.nn.Module): 实际来源前馈模块。
        target (torch.nn.Module): 数学作用与输入输出声明匹配的原生组合。

    Returns:
        ConversionReport: 覆盖两次逐阶矩阵、标量/网格分支及有效激活配置的状态及参数映射报告。

    Note:
        来源包装、几何矩阵、图元数据和两端随机状态由调用方按前向契约准备。
    """
    from .equiformer import convert_equiformer_module

    return convert_equiformer_module(reference, target, generation=2, kind="ffn")


def convert_transformer(reference, target):
    r"""转换V2的独立Transformer组合。

    Args:
        reference (torch.nn.Module): 实际来源Transformer模块。
        target (torch.nn.Module): 数学作用与输入输出声明匹配的原生组合。

    Returns:
        ConversionReport: 覆盖注意力、FFN、捷径投影及残差随机失活的状态及参数映射报告。

    Note:
        来源包装、几何矩阵、图元数据和两端随机状态由调用方按前向契约准备。
    """
    from .equiformer import convert_equiformer_module

    return convert_equiformer_module(
        reference, target, generation=2, kind="transformer"
    )
