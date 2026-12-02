r"""共享注意力组合的查询、归一化与参数坐标映射。
"""

from ..base.session import ConversionSession
from ..base.report import ConversionError


def convert_depth_attention(reference, target):
    r"""规划并提交SeZM深度注意力的查询与键归一化状态。

    Args:
        reference (nn.Module): 具有实际查询/标量归一化元数据的DepthAttnRes。
        target (DepthAttentionResidual): 按相同通道、查询及精度配置构造的共享组合。

    Returns:
        ConversionReport: 查询转置、实际epsilon和归一化状态的完整报告。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_depth_attention(session, reference, target)
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )


def map_depth_attention(session, reference, target):
    r"""在已有会话中核对查询方式并登记深度注意力状态。

    通道、input_dependent和epsilon匹配后调用scalar_norm。输入相关查询
    将来源矩阵转置到标准线性存储，固定查询直接映射pseudo_query。

    Args:
        session (ConversionSession): 当前完整模型会话。
        reference (nn.Module): 实际来源DepthAttnRes。
        target (DepthAttentionResidual): 对应共享深度注意力。
    """
    if (
        reference.channels != target.channels
        or reference.input_dependent != target.input_dependent
    ):
        session.report.unsupported.append(
            "Depth attention query/width configurations differ"
        )
        raise ConversionError(session.report.unsupported[-1], session.report)
    if reference.eps != target.key_norm.epsilon:
        session.report.unsupported.append(
            "Depth attention key normalization epsilon differs"
        )
        raise ConversionError(session.report.unsupported[-1], session.report)
    session.scalar_norm(reference.key_norm, target.key_norm)
    if reference.input_dependent:
        if (reference.query_proj.bias is None) != (target.query.bias is None):
            session.report.unsupported.append(
                "Depth query bias parameterization differs"
            )
            raise ConversionError(session.report.unsupported[-1], session.report)
        session.add(
            session.source_name(reference.query_proj, "weight"),
            session.target_name(target.query, "weight"),
            operation="source in/out to standard linear out/in",
            transform=lambda value: value.T,
        )
        if target.query.bias is not None:
            session.add(
                session.source_name(reference.query_proj, "bias"),
                session.target_name(target.query, "bias"),
            )
    else:
        session.add(
            session.source_name(reference, "adamw_pseudo_query"),
            session.target_name(target, "pseudo_query"),
        )
