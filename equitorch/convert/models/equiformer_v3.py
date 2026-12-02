r"""EquiformerV3的来源图、局部球面模块和直接/梯度模型转换。

来源为 [EquiformerV3 源码](https://github.com/atomicarchitects/equiformer_v3/tree/a7300c58df683dc99cb48027d5bfd4c887486c48/experimental/models/equiformer_v3)。
共享桥核对线性、局部卷积、激活/网格、注意力及FFN结构，独立子模块入口与
完整模型入口复用相同映射。应力头、来源数据准备和纯能量回调各有明确入口，
数值验证按直接头或位置导数模型选择观测和参数目标。

邻居搜索复用EquiformerV2的共享ASE入口，返回规范source/target边及unit_shifts。
来源适配使用实际OCP周期字段和FP32晶格乘法，convert_output将total_energy
映射到来源energy，保留其他已生成字段及其张量引用。
"""

from __future__ import annotations

from ..base.report import ConversionReport
from ..base.graphs import _ocp_position_geometry
from .equiformer import convert_equiformer, convert_equiformer_stress, convert_equiformer_module

from ..base.verification import (
    parameter_gradient_check,
    required_output_objective,
    VerificationReport,
    canonical_graph_call,
    verify_pair,
)


import torch

from .equiformer_v2 import (
    build_neighborlist as _build_neighborlist_v2,
)


# ---------------------------------------------------------------------------
# 图构建 / 数据转换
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
    return _build_neighborlist_v2(pos, cutoff, cell=cell, pbc=pbc)


def convert_atomic_data(src: dict, cutoff: float, dtype: torch.dtype) -> dict:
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
    from ..base.graphs import atomic_geometries

    data = atomic_geometries(src, r_max=cutoff, neighborlist=build_neighborlist, dtype=dtype)
    return _ocp_position_geometry(data, data["pos"])


def convert_output(data: dict) -> dict:
    r"""把原生总能量键组织为来源输出命名。

    Args:
        data (dict): 含total_energy的原生结果。

    Returns:
        dict: 外层浅副本，total_energy重命名为energy，其他字段及张量引用保留。
    """
    result = dict(data)
    result["energy"] = result.pop("total_energy")
    return result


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
    r"""使用规范预计算图运行实际完整V3来源模型。

    Args:
        reference (torch.nn.Module): 原始EquiformerV3_OC，otf_graph=False。
        data (dict): to_reference_data接受的规范图。

    Returns:
        dict: energy改名为total_energy。梯度应力恢复为(B,3,3)，
            同时生成virial=-stress*abs(det(cell))。直接应力沿来源(B,9)布局。

    Raises:
        ValueError: 来源未采用预计算图入口。
    """
    if reference.otf_graph:
        raise ValueError(
            "run_reference_model requires otf_graph=False for the supplied graph"
        )
    result = dict(reference(to_reference_data(data)))
    result["total_energy"] = result.pop("energy")
    if not reference.direct_prediction and reference.regress_stress:
        stress = result["stress"].reshape(-1, 3, 3)
        volume = torch.linalg.det(data["cell"].reshape(-1, 3, 3)).abs().reshape(-1, 1, 1)
        result["stress"] = stress
        result["virial"] = -stress * volume
    return result


def run_reference_energy(reference, data):
    r"""按原始模型的能量图提供位置及参数求导回调。

    Args:
        reference (torch.nn.Module): 采用预计算图的原始完整V3模型。
        data (dict): 包含当前连续几何的规范图。

    Returns:
        dict: 仅含total_energy的新映射，数值来自实际来源完整前向。

    Note:
        调用期间根模块training设为True以保留来源导数图，结束时恢复。
        子模块保留调用方声明的随机模式。该回调用于原始梯度模型的高阶验证，
        物理输出的比较通过run_reference_model接续。
    """
    training = reference.training
    try:
        reference.training = True
        result = run_reference_model(reference, data)
        return {"total_energy": result["total_energy"]}
    finally:
        reference.training = training


# ---------------------------------------------------------------------------
# convert_weights
# ---------------------------------------------------------------------------


def convert_stress_head(reference, target) -> ConversionReport:
    r"""转换独立V3应力头及固定重建表。

    Args:
        reference (torch.nn.Module): 实际来源的注意力或FFN应力头。
        target (torch.nn.Module): 匹配构造并声明系数基的原生应力头。

    Returns:
        ConversionReport: 学习参数及实际固定张量表的完整状态映射，
            输入沿相应球面/图域契约，输出为(B,9)对称张量。
    """
    return convert_equiformer_stress(reference, target)


def convert_weights(reference, target) -> ConversionReport:
    r"""按目标实际类型转换V3独立球面线性或完整模型。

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
    from ...nn.models.equiformer_v3.so2_ops import SO2Linear, SO2MLinear
    from ...nn.models.equiformer_v3.so3 import SO3_Linear

    if isinstance(target, SO3_Linear):
        return convert_equiformer_module(reference, target, generation=3, kind="so3")
    if isinstance(target, (SO2Linear, SO2MLinear)):
        kind = "so2_m" if isinstance(target, SO2MLinear) else "so2"
        return convert_equiformer_module(reference, target, generation=3, kind=kind)
    return convert_equiformer(reference, target, generation=3)


# ---------------------------------------------------------------------------
# verify_conversion
# ---------------------------------------------------------------------------


def _native_verification_contract(model):
    r"""解析实际模型配置对应的规范物理输出及键命名空间。

    Args:
        model: 原生V3能量/直接输出模型或梯度模型封装。

    Returns:
        tuple: 已知模型的输出schema与键映射，其他类型返回(None,None)。
            直接应力使用展平表示轴，梯度应力与virial使用两个笛卡尔轴。

    Raises:
        ValueError: 键映射把不同逻辑字段绑定到同一实际键。
    """
    from ...nn.models.equiformer_v3.model import (
        EquiformerV3EnergyModel,
        EquiformerV3GradientModel,
    )

    declaration = (
        model._orig_mod if isinstance(model, torch._dynamo.OptimizedModule) else model
    )
    if isinstance(declaration, EquiformerV3GradientModel):
        keys = dict(declaration.force_out.func._keys)
        keys.update(declaration.force_out._keys)
        outputs = {"total_energy": ()}
        if declaration.force_out.do_derivatives:
            outputs["forces"] = (-1,)
            if declaration.force_out.compute_stress:
                outputs.update(stress=(-2, -1), virial=(-2, -1))
    elif isinstance(declaration, EquiformerV3EnergyModel):
        keys = dict(declaration._keys)
        outputs = {"total_energy": ()}
        if declaration.direct_prediction and declaration.regress_forces:
            outputs["forces"] = (-1,)
        if declaration.direct_prediction and declaration.regress_stress:
            outputs["stress"] = (-1,)
    else:
        return None, None
    if len(set(keys.values())) != len(keys):
        raise ValueError("Native graph namespace maps distinct fields to the same key")
    return outputs, keys


def verify_conversion(
    ref,
    eqt,
    data: dict,
    *,
    outputs=None,
    parameter_check=None,
    conversion=None,
    reference_forward=None,
    reference_energy=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""按实际输出头和声明能量回调比较完整模型及其导数。

    Args:
        ref (torch.nn.Module): 来源模型。
        eqt (torch.nn.Module): 匹配构造的原生模型。
        data (dict): 当前连续几何及预计算拓扑的规范图。
        outputs (dict | None): 必需规范键到表示轴的映射。缺省按原生直接/梯度配置解析，
            其他模型类型显式声明schema。
        parameter_check (Callable | None): 显式来源参数检查回调，与conversion择一。
        conversion (ConversionReport | None): 可执行来源参数映射，给出时建立自动参数检查。
        reference_forward (Callable | None): (module,data)到规范输出映射的回调。
            原始完整PyG来源使用run_reference_model，缺省直接调用规范字典模型。
        reference_energy (Callable | None): 来源纯能量图回调。原始梯度模型使用
            run_reference_energy，相应目标回调求值force_out.func能量链。
        atol (float | None): 每表示向量的绝对误差预算。
        rtol (float | None): 相应参考范数的相对预算。

    Returns:
        VerificationReport: 前向、位置梯度/HVP及声明参数检查的实际范围，
            passed与fully_verified按其中已完成及未检查项判断。

    Raises:
        ValueError: 未知目标类型缺少outputs，或同时提供conversion与parameter_check。

    Note:
        提供reference_energy时，自动参数目标为sum(total_energy)。
        其余情况使用全部声明输出的固定协向量目标。每次位置探针重建来源
        FP32晶格算术，原生键命名空间由canonical_graph_call处理。
    """
    reference_forward = reference_forward or (lambda module, values: module(values))
    declared_outputs, target_keys = _native_verification_contract(eqt)
    declaration = eqt._orig_mod if isinstance(eqt, torch._dynamo.OptimizedModule) else eqt
    from ...nn.models.equiformer_v3.model import EquiformerV3GradientModel

    body = declaration.force_out.func if isinstance(declaration, EquiformerV3GradientModel) else eqt

    def target_energy_forward(model, graph):
        if reference_energy is not None and isinstance(model, EquiformerV3GradientModel):
            model = model.force_out.func
        return canonical_graph_call(model, graph, target_keys)
    if outputs is None:
        if declared_outputs is None:
            raise ValueError(
                "Declare outputs explicitly for an unknown EV3 verification model"
            )
        outputs = declared_outputs
    if conversion is not None:
        if parameter_check is not None:
            raise ValueError("Declare conversion or parameter_check, not both")

        def objective(model, pos, forward):
            if reference_energy is not None:
                return forward(model, _ocp_position_geometry(data, pos))["total_energy"].sum()
            return required_output_objective(
                forward(model, _ocp_position_geometry(data, pos)), outputs
            )

        parameter_check = parameter_gradient_check(
            conversion,
            ref,
            eqt,
            reference_objective=lambda model, pos: objective(
                model, pos, reference_energy or reference_forward
            ),
            target_objective=lambda model, pos: objective(
                model, pos, target_energy_forward
            ),
            variable=data["pos"],
            objective_description="sum(total_energy) via declared source energy graph"
            if reference_energy is not None else "covector(" + ",".join(outputs) + ")",
        )
    return verify_pair(
        ref,
        eqt,
        reference_call=lambda pos: reference_forward(ref, _ocp_position_geometry(data, pos)),
        target_call=lambda pos: canonical_graph_call(
            eqt, _ocp_position_geometry(data, pos), target_keys
        ),
        variable=data["pos"],
        outputs=outputs,
        loss_key="total_energy",
        reference_energy=None if reference_energy is None else lambda pos: reference_energy(ref, _ocp_position_geometry(data, pos)),
        target_energy=None if reference_energy is None else lambda pos: target_energy_forward(body, _ocp_position_geometry(data, pos)),
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )


def convert_attention(reference, target):
    r"""转换V3的独立注意力组合。

    Args:
        reference (torch.nn.Module): 实际来源注意力模块。
        target (torch.nn.Module): 数学作用与输入输出声明匹配的原生组合。

    Returns:
        ConversionReport: 覆盖径向和局部矩阵、输出投影、激活/网格及随机消费位置的状态及参数映射报告。

    Note:
        来源包装、几何矩阵、图元数据和两端随机状态由调用方按前向契约准备。
    """
    from .equiformer import convert_equiformer_module

    return convert_equiformer_module(reference, target, generation=3, kind="attention")


def convert_ffn(reference, target):
    r"""转换V3的独立前馈组合。

    Args:
        reference (torch.nn.Module): 实际来源前馈模块。
        target (torch.nn.Module): 数学作用与输入输出声明匹配的原生组合。

    Returns:
        ConversionReport: 覆盖两次逐阶矩阵、标量/网格分支及有效激活配置的状态及参数映射报告。

    Note:
        来源包装、几何矩阵、图元数据和两端随机状态由调用方按前向契约准备。
    """
    from .equiformer import convert_equiformer_module

    return convert_equiformer_module(reference, target, generation=3, kind="ffn")


def convert_transformer(reference, target):
    r"""转换V3的独立Transformer组合。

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
        reference, target, generation=3, kind="transformer"
    )
