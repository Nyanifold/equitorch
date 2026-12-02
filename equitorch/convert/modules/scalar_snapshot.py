"""来源缓冲区所持径向快照的参数映射。"""

from ..base.report import ConversionError
from ...nn.scalar_snapshot import ScalarMLPSnapshot


def map_scalar_snapshot(session, source, target):
    r"""迁移实际统一径向MLP的十个持久推理快照张量。

    核对并行网络数、隐藏宽度、epsilon和全部实际张量形状，各保存值通过
    constant_buffer映射到ScalarMLPSnapshot。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): 实际fairchem UMA UnifiedRadialMLP。
        target (ScalarMLPSnapshot): 具有匹配网络计划与归一化配置的标量快照。
    """
    if (
        type(source).__name__ != "UnifiedRadialMLP"
        or type(source).__module__ != "fairchem.core.models.uma.nn.unified_radial"
        or not isinstance(target, ScalarMLPSnapshot)
    ):
        raise ConversionError(
            "Expected actual UnifiedRadialMLP and native scalar snapshot",
            session.report,
        )
    if (source.num_layers, source.hidden_features, source.ln_eps) != (
        target.num_networks,
        target.hidden_features,
        target.epsilon,
    ):
        raise ConversionError(
            "Scalar snapshot schedule/normalization differs", session.report
        )
    for original, native in (
        ("W1_cat", "first_weight"),
        ("b1_cat", "first_bias"),
        ("ln1_weight", "norm1_weight"),
        ("ln1_bias", "norm1_bias"),
        ("fc2_weight", "hidden_weight"),
        ("fc2_bias", "hidden_bias"),
        ("ln2_weight", "norm2_weight"),
        ("ln2_bias", "norm2_bias"),
        ("fc3_weight", "output_weight"),
        ("fc3_bias", "output_bias"),
    ):
        if getattr(source, original).shape != getattr(target, native).shape:
            raise ConversionError(
                "Scalar snapshot buffer dimensions differ", session.report
            )
        session.constant_buffer(
            source,
            original,
            target,
            native,
            operation="actual persistent radial inference snapshot",
        )
