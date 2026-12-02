r"""Allegro 模型的类型图、边环境及跨步参数转换。

来源为 [allegro](https://github.com/mir-group/allegro/tree/8bd074c87645b3f0c3c0cd45c73db3fea4eb270f) 的模型和nn组件。共享NequIP图准备及物理字段，
公共会话连接标量/球谐嵌入，Contracter计划保持来源路径出现次序和参数自由度。
"""

from __future__ import annotations

from ..base.report import ConversionError, ConversionReport
from ...data.species import SpeciesTable
from ..base.graphs import atomic_graphs, _nequip_reference_input

from ..base.verification import (
    VerificationReport,
    clone_data,
    verify_pair,
    parameter_gradient_check,
)

from typing import Optional

from ..modules.strided import map_contracter, convert_contracter, ContracterConversionPlan  # noqa: F401

import torch

from ...data.keys import (
    PTR_KEY,
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_CELL_SHIFT_KEY,
    EDGE_INDEX_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)


# ---------------------------------------------------------------------------
# 图构建（与参考 ase 邻接表一致；Allegro 与 NequIP 同约定）
# ---------------------------------------------------------------------------


def build_neighborlist(
    pos: torch.Tensor,
    r_max: float,
    cell: Optional[torch.Tensor] = None,
    pbc: Optional[torch.Tensor] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    r"""以ASE来源规则建立接收中心/发送邻居的有向边。

    Args:
        pos (torch.Tensor): 位置(N,3)。
        r_max (float): 半径截断。
        cell (torch.Tensor | None): 晶胞(3,3)，周期轴需要实际晶胞。
        pbc (torch.Tensor | bool | typing.Sequence[bool] | None): 周期轴标志。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: edge_index(2,E)及位置dtype/device的
            整数值晶格平移(E,3)，第零行为中心、第一行为邻居。
    """
    from .nequip import build_neighborlist as _build_neighborlist

    return _build_neighborlist(pos, r_max, cell=cell, pbc=pbc)


def convert_atomic_data(
    source, *, r_max: float, species: SpeciesTable, dtype: torch.dtype | None = None
) -> dict[str, torch.Tensor]:
    r"""按显式物种表建立来源邻接规则的规范几何批次。

    使用atomic_graphs生成pos/atomic_numbers、atom_types/node_attrs、cell/pbc、
    batch/ptr/natoms及edge_index/unit_shifts、笛卡尔偏移/向量/长度与nedges。

    Args:
        source (dict | typing.Iterable[dict]): 单帧或帧序列，含pos/atomic_numbers及可选cell/pbc。
        r_max (float): 与位置同单位的半径截断。
        species (SpeciesTable): 全局模型物种顺序。
        dtype (torch.dtype | None): 可选几何浮点精度。

    Returns:
        dict: 新几何/物种批次，数组形状遵循atomic_graphs。
    """
    result = atomic_graphs(
        source,
        r_max=r_max,
        species=species,
        neighborlist=build_neighborlist,
        dtype=dtype,
    )
    return result


def model_input(data: dict) -> dict:
    r"""选择pos、atom_types、edge_index、cell、pbc、batch、ptr、unit_shifts、edge_cell_shift建立新工作字典。

    Args:
        data (dict): 已准备的规范几何批次。

    Returns:
        dict: 具有所列字段的浅副本，连续张量保持引用共享，位置导数路径由当前几何建立。
    """
    keep = {
        PTR_KEY,
        POSITIONS_KEY,
        ATOM_TYPE_KEY,
        CELL_KEY,
        PBC_KEY,
        BATCH_KEY,
        EDGE_INDEX_KEY,
        UNIT_SHIFTS_KEY,
        EDGE_CELL_SHIFT_KEY,
    }
    return {k: v for k, v in data.items() if k in keep}


def reference_input(data: dict) -> dict:
    r"""由同一规范图准备来源字段及当前连续几何。

    复制外层字典，清理edge_vectors/edge_lengths。来源num_atoms由ptr差分，
    单图缺省计数由位置节点数确定，有cell时来源edge_cell_shift读取unit_shifts。

    Args:
        data (dict): 规范图，带batch时提供ptr，周期输入提供unit_shifts。

    Returns:
        dict: 保留连续位置/晶胞引用的来源工作字典。
    """
    return _nequip_reference_input(data)


# ---------------------------------------------------------------------------
# 权重映射
# ---------------------------------------------------------------------------


def _allegro_constant(name):
    r"""仅对固定CG、球谐及已禁用运算的状态进行分类。
    """
    if (
        name.endswith(("w3j", "output_mask", "_empty", "_scales", "._c", "cst"))
        or ".tp.backend." in name
    ):
        return "Fixed CG/SH/activation constants rebuilt by the target primitives"
    return None


def check_invariant_embedding(session, source, target):
    r"""核对两体嵌入的真实不变字段声明与宽度。

    Args:
        session (ConversionSession): 所属未提交会话。
        source (nn.Module): 实际来源ProductTypeEmbedding/张量嵌入，或同类型equitorch模块。
        target (nn.Module): 具有公开input_layout的对应equitorch嵌入。

    Raises:
        ConversionError: 来源类型、字段表示或扁平标量宽度与目标不同。
    """
    from ...nn.models.allegro.edgeembed import ProductTypeEmbedding, _scalar_field_layout
    from ...nn.models.allegro.tensorembed import TwoBodySphericalHarmonicTensorEmbed

    product = isinstance(target, ProductTypeEmbedding)
    expected = ProductTypeEmbedding if product else TwoBodySphericalHarmonicTensorEmbed
    if isinstance(source, expected):
        layout = source.input_layout
    else:
        name = (
            "ProductTypeEmbedding" if product else "TwoBodySphericalHarmonicTensorEmbed"
        )
        suffix = "._edgeembed" if product else ".tensorembed"
        if type(source).__name__ != name or not type(source).__module__.endswith(
            suffix
        ):
            raise ConversionError(
                "Unsupported Allegro invariant embedding source", session.report
            )
        field = source.in_field if product else source.scalar_embedding_in_field
        try:
            layout = _scalar_field_layout({field: str(source.irreps_in[field])}, field)
        except (ValueError, TypeError, KeyError) as error:
            raise ConversionError(
                "Source invariant field declaration is invalid: " + str(error),
                session.report,
            ) from error
    if layout.channeled or layout.dim != target.input_layout.dim:
        raise ConversionError(
            "Source/native invariant field layouts differ", session.report
        )


def convert_weights(reference, target) -> ConversionReport:
    r"""按Allegro实际模型元数据规划并提交完整状态。

    定位来源func与目标model.func，核对pair拓扑。公共会话处理标量/球谐
    嵌入，逐Contracter登记路径参数，类型能量仿射使用实际乘加坐标。

    Args:
        reference (nn.Module): 保留真实模块、表示/路径、训练状态和固定状态的来源模型。
        target (nn.Module): 按同一数学配置和对应模块路径构造的equitorch模型。

    Returns:
        ConversionReport: 完整覆盖检查及目标加载后生成的可执行参数映射报告。

    Raises:
        ConversionError: 规划、参数共享/自由度、形状、有限值或状态覆盖失败。
    """
    from ..base.session import ConversionSession
    from ...nn.models.allegro.contracter import Contracter

    session = ConversionSession(reference, target)
    with session.planning():
        source_root = reference.model if hasattr(reference, "model") else reference
        source_body = source_root.func
        target_body = target.model.func
        if hasattr(source_body, "pair_potential") != hasattr(target_body, "pair_potential"):
            raise ConversionError("Source/native pair-potential topology differs", session.report)
        session.common(source_body, target_body)
        for name, module in target_body.named_modules():
            if not isinstance(module, Contracter):
                continue
            source = source_body.get_submodule(name)
            map_contracter(session, source, module)
        source = source_body.per_type_energy_scale_shift
        destination = target_body.per_type_energy_scale_shift
        from ..modules.scaling import map_atomwise_affine

        map_atomwise_affine(session, source, destination)
    return session.finish(
        source_constant=_allegro_constant, target_constant=_allegro_constant
    )


# ---------------------------------------------------------------------------
# 产出端逆适配
# ---------------------------------------------------------------------------


def convert_output(eqt_output: dict) -> dict:
    r"""返回物理字段的外层字典浅副本。

    Args:
        eqt_output (dict): 能量、原子能量、力、应力/位力及可选中间字段。

    Returns:
        dict: 保留物理张量引用的新字典。中间等变字段的块序和mul_ir/ir_mul
            布局由调用方按实际表示计划连接。
    """
    return dict(eqt_output)


# ---------------------------------------------------------------------------
# 端到端验证（01 §7 唯一判定）
# ---------------------------------------------------------------------------


def verify_conversion(
    ref_module,
    eqt_module,
    data: dict,
    *,
    outputs=None,
    parameter_check=None,
    conversion=None,
    atol=None,
    rtol=None,
) -> VerificationReport:
    r"""比较声明物理输出、能量的位置梯度及单方向位置HVP。

    默认必需total_energy、atomic_energy、forces。每次探针清理几何缓存，
    前向调用完整模型，输入导数经func纯能量链求值。conversion构造来源参数
    坐标的sum(total_energy)梯度及混合导数检查，参数HVP默认方向数为0。

    Args:
        ref_module (nn.Module): 实际来源完整模型。
        eqt_module (nn.Module): 对应equitorch模型。
        data (dict): 含pos及明确图域、类型与周期字段的规范输入。
        outputs (typing.Mapping[str, typing.Sequence[int]] | None): 必需输出及其表示轴。
        parameter_check (typing.Callable | None): 可选显式参数目标/高阶检查回调。
        conversion (ConversionReport | None): 自动能量参数检查使用的可执行映射。
        atol (float | None): 可选最大表示向量绝对预算。
        rtol (float | None): 可选相应参考表示范数的相对预算。

    Returns:
        VerificationReport: 已完成的前向、位置与来源参数坐标导数范围。

    Raises:
        ValueError: 同时提供conversion与parameter_check。
        VerificationError: 声明输出缺失、形状/有限值或数值预算不满足。
    """
    if outputs is None:
        outputs = {"total_energy": (), "atomic_energy": (), "forces": (-1,)}

    def prepare(pos):
        value = clone_data(data)
        value["pos"] = pos
        value.pop("edge_vectors", None)
        value.pop("edge_lengths", None)
        return value

    def energy_model(model):
        root = model.model if hasattr(model, "model") else model
        return root.func

    def reference_call(pos):
        return ref_module(reference_input(prepare(pos)))

    def target_call(pos):
        return eqt_module(prepare(pos))

    def reference_energy(pos):
        return energy_model(ref_module)(reference_input(prepare(pos)))

    def target_energy(pos):
        return energy_model(eqt_module)(prepare(pos))

    if conversion is not None:
        if parameter_check is not None:
            raise ValueError("Declare conversion or parameter_check, not both")
        parameter_check = parameter_gradient_check(
            conversion,
            ref_module,
            eqt_module,
            reference_objective=lambda model, pos: energy_model(model)(
                reference_input(prepare(pos))
            )["total_energy"].sum(),
            target_objective=lambda model, pos: energy_model(model)(prepare(pos))[
                "total_energy"
            ].sum(),
            variable=data["pos"],
            objective_description="sum(total_energy)",
        )

    return verify_pair(
        ref_module,
        eqt_module,
        reference_call=reference_call,
        target_call=target_call,
        variable=data["pos"],
        outputs=outputs,
        loss_key="total_energy",
        reference_energy=reference_energy,
        target_energy=target_energy,
        parameter_check=parameter_check,
        atol=atol,
        rtol=rtol,
    )
