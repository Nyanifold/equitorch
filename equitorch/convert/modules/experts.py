r"""UMA实际专家矩阵与局部SO(2)专家坐标的状态映射。
"""

from ..base.session import ConversionSession
from ..base.report import ConversionError
from ...nn.experts import ExpertLinear, ExpertSO2Linear
from ...irreps import SO2RealIrreps, ChanneledIrreps


def map_expert_linear(session, source, target):
    r"""核对专家尺寸、共享偏置和应用策略，登记实际(P,O,I)权重。

    MOLE对应linear，MOLEDGL对应matmul。状态中保存相同(P,O,I)坐标，
    系统混合系数及行分段由运行时输入声明。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): 实际UMA MOLE或MOLEDGL。
        target (ExpertLinear): 匹配专家数、尺寸及执行策略的目标。
    """
    kind = type(source).__name__
    execution = {"MOLE": "linear", "MOLEDGL": "matmul"}.get(kind)
    if execution is None or (
        source.num_experts,
        source.in_features,
        source.out_features,
        execution,
    ) != (
        target.num_experts,
        target.in_features,
        target.out_features,
        target.execution,
    ):
        raise ConversionError(
            "Expert matrix dimensions or execution differs", session.report
        )
    if (source.bias is None) != (target.bias is None):
        raise ConversionError("Expert shared bias differs", session.report)
    session.replace_identity(
        session.source_name(source, "weights"),
        session.target_name(target, "weights"),
        operation="P,O,I expert coordinates; DGL transposition is execution only",
        transform=lambda value: value,
    )
    if source.bias is not None:
        session.add(
            session.source_name(source, "bias"), session.target_name(target, "bias")
        )


def map_expert_so2(session, source, target):
    r"""把来源局部复线性专家fc重塑为目标扁平专家权重。

    核对单频m、L-m+1副本、独立输入/输出通道、complex mixing与无偏置。
    来源矩阵为(P,2*(L-m+1)*C_out,(L-m+1)*C_in)。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): fc为实际MOLE/MOLEDGL的SO2_m_Conv。
        target (ExpertSO2Linear): 按单频显式通道布局构造的局部专家。
    """
    if (
        type(source.fc).__name__ not in ("MOLE", "MOLEDGL")
        or source.fc.bias is not None
    ):
        raise ConversionError("SO2 expert projection must have no bias", session.report)
    linear = target.linear
    if source.fc.num_experts != target.num_experts or len(linear.weight_shapes) != 1:
        raise ConversionError("SO2 expert/frequency dimensions differ", session.report)
    m = source.m
    count = source.lmax - m + 1
    irreps = SO2RealIrreps([(count, m)])
    expected = (2 * count * source.m_output_channels, count * source.sphere_channels)
    if (
        linear.mixing != "complex"
        or not linear.input_layout.channeled
        or not linear.output_layout.channeled
        or linear.irreps_in != irreps
        or linear.irreps_out != irreps
        or linear.bias is not None
        or linear.weight_shapes != {m: expected}
        or (linear.input_layout.channels, linear.output_layout.channels)
        != (source.sphere_channels, source.m_output_channels)
    ):
        raise ConversionError(
            "SO2 complex expert parameterization differs", session.report
        )
    session.add(
        session.source_name(source.fc, "weights"),
        session.target_name(target, "expert_weights"),
        operation="P,(Wu;Wv),output_copy*channel,input_copy*channel -> declared expert storage",
        transform=lambda value: value.reshape(target.expert_weights.shape),
    )


def convert_expert_weights(reference, target):
    r"""规划并提交稠密或局部专家矩阵的完整状态。

    Args:
        reference (nn.Module): 实际UMA MOLE/MOLEDGL或含专家fc的SO2_m_Conv。
        target (ExpertLinear | ExpertSO2Linear): 具有匹配维数及执行声明的共享专家。

    Returns:
        ConversionReport: 参数和冻结状态完整覆盖的报告。

    Note:
        混合系数和SegmentPartition是运行时数据，输入/输出行域由调用方声明。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        if isinstance(target, ExpertLinear):
            map_expert_linear(session, reference, target)
        elif isinstance(target, ExpertSO2Linear):
            map_expert_so2(session, reference, target)
        else:
            raise TypeError("Unsupported expert target")
    return session.finish(
        source_constant=lambda name: None, target_constant=lambda name: None
    )


def from_reference(reference):
    r"""依据实际专家元数据构造目标并迁移训练模式与requires_grad。

    Args:
        reference (nn.Module): 实际MOLE/MOLEDGL或含该fc的SO2_m_Conv。

    Returns:
        tuple[ExpertLinear | ExpertSO2Linear,ConversionReport]: 目标模块和完整转换报告。
    """
    if type(reference).__name__ == "SO2_m_Conv":
        if type(reference.fc).__name__ not in ("MOLE", "MOLEDGL"):
            raise TypeError("Local projection does not contain actual expert weights")
        count = reference.lmax - reference.m + 1
        reps = SO2RealIrreps([(count, reference.m)])
        target = ExpertSO2Linear(
            ChanneledIrreps(reps, reference.sphere_channels),
            ChanneledIrreps(reps, reference.m_output_channels),
            reference.fc.num_experts,
        ).to(reference.fc.weights)
        target.expert_weights.requires_grad_(reference.fc.weights.requires_grad)
        target.train(reference.training)
        return target, convert_expert_weights(reference, target)
    if type(reference).__name__ not in ("MOLE", "MOLEDGL"):
        raise TypeError("Expected actual UMA MOLE or MOLEDGL")
    target = ExpertLinear(
        reference.num_experts,
        reference.in_features,
        reference.out_features,
        bias=reference.bias is not None,
        execution="matmul" if type(reference).__name__ == "MOLEDGL" else "linear",
        dtype=reference.weights.dtype,
        device=reference.weights.device,
    )
    target.weights.requires_grad_(reference.weights.requires_grad)
    if target.bias is not None:
        target.bias.requires_grad_(reference.bias.requires_grad)
    target.train(reference.training)
    return target, convert_expert_weights(reference, target)
