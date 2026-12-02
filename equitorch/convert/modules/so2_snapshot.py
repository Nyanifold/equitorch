r"""按实际权重消费策略转换SO(2)参数、分离快照及准备状态。
"""

import torch

from ..base.report import ConversionError
from ..base.session import ConversionSession
from ...nn.models.fairchem.so2_layers import SO2_m_Conv, SO2_m_Conv_Block, SO2_Convolution


def map_so2_snapshot(session, source, target):
    r"""分别映射SO(2)快照块的原始参数、实际缓存及ready状态。

    来源缓存矩阵按

    $$
     W_{cache}=\begin{pmatrix}U&-V\\V&U\end{pmatrix}
    $$

    核对后压缩为(U;V)的扁平复权重。原始fc参数独立映射，cache_state按
    可选缓冲区是否为None记录准备状态，实际缓存以replace=True提交新存储。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): 实际UMA SO2_m_Conv_Block。
        target (SO2_m_Conv_Block): 相同频率/尺寸，采用joint复矩阵和matmul的快照目标。
    """
    if type(source).__module__ != "fairchem.core.models.uma.nn.so2_layers":
        raise ConversionError(
            "Expected an actual UMA SO2 source module", session.report
        )
    if type(source).__name__ != "SO2_m_Conv_Block" or not isinstance(
        target, SO2_m_Conv_Block
    ):
        raise ConversionError(
            "Expected actual cached SO2 source and snapshot target", session.report
        )
    names = (
        "m",
        "sphere_channels",
        "m_output_channels",
        "lmax",
        "mmax",
        "in_size",
        "out_channels_half",
    )
    if any(getattr(source, n) != getattr(target, n) for n in names):
        raise ConversionError("Cached SO2 block declaration differs", session.report)
    if target.fc.complex_execution != "joint" or target.fc.matrix_execution != "matmul":
        raise ConversionError(
            "Cached SO2 requires the joint matmul execution contract", session.report
        )
    session.add(
        session.source_name(source.fc, "weight"),
        session.target_name(target.fc, "weights"),
        operation="unused original SO2 parameters to canonical flat storage",
        transform=lambda v: v.flatten(),
    )
    session.cache_state(source, "_w_block", target, "cache_ready")
    if source._w_block is not None:
        rows, columns = source.out_channels_half, source.in_size

        def compress(value):
            if value.shape != (2 * rows, 2 * columns):
                raise ValueError("Source cached SO2 matrix has an invalid shape")
            u, v = value[:rows, :columns], value[rows:, :columns]
            if not torch.equal(value[:rows, columns:], -v) or not torch.equal(
                value[rows:, columns:], u
            ):
                raise ValueError(
                    "Source cached SO2 matrix violates its complex block structure"
                )
            return torch.cat((u, v), dim=0).flatten()

        session.constant_buffer(
            source,
            "_w_block",
            target,
            "cached_weights",
            operation="actual detached complex block cache to external SO2 weights",
            transform=compress,
            replace=True,
        )


def map_so2_module(session, source, target):
    r"""按来源类型与声明的live/snapshot和径向策略登记SO(2)状态。

    独立正频实时块走so2_blocks，快照块走map_so2_snapshot。完整卷积还核对
    最高阶/频率、通道、内部/外部权重、extra_m0输出和raw/precomputed径向输入。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): 实际UMA实时/快照正频块或普通/快照卷积。
        target (nn.Module): 对应SO2_m_Conv、SO2_m_Conv_Block或SO2_Convolution。
    """
    if isinstance(target, SO2_m_Conv):
        if (
            type(source).__module__ != "fairchem.core.models.uma.nn.so2_layers"
            or type(source).__name__ != "SO2_m_Conv"
            or any(
                getattr(source, name) != getattr(target, name)
                for name in (
                    "m",
                    "sphere_channels",
                    "m_output_channels",
                    "lmax",
                    "mmax",
                )
            )
        ):
            raise ConversionError("Live SO2 block declaration differs", session.report)
        session.so2_blocks((source,), target.fc)
        return
    if isinstance(target, SO2_m_Conv_Block):
        map_so2_snapshot(session, source, target)
        return
    if not isinstance(target, SO2_Convolution):
        raise ConversionError("Unsupported native SO2 module", session.report)
    kind = type(source).__name__
    if type(source).__module__ != "fairchem.core.models.uma.nn.so2_layers":
        raise ConversionError(
            "Expected an actual UMA SO2 source module", session.report
        )
    if kind not in (
        "SO2_Convolution",
        "SO2_Conv1_WithRadialBlock",
        "SO2_Conv2_InternalBlock",
    ):
        raise ConversionError("Unsupported actual SO2 convolution", session.report)
    snapshot = kind != "SO2_Convolution"
    external = kind == "SO2_Conv1_WithRadialBlock" or (
        kind == "SO2_Convolution" and not source.internal_weights
    )
    if (
        (source.sphere_channels, source.m_output_channels, source.lmax, source.mmax)
        != (target.sphere_channels, target.m_output_channels, target.lmax, target.mmax)
        or target.weight_state != ("snapshot" if snapshot else "live")
        or target.internal_weights == external
    ):
        raise ConversionError(
            "SO2 convolution layout/weight-state policy differs", session.report
        )
    expected_radial = "precomputed" if kind == "SO2_Conv1_WithRadialBlock" else "raw"
    if target.radial_input != expected_radial:
        raise ConversionError("SO2 radial input policy differs", session.report)
    extra = getattr(source, "extra_m0_output_channels", None)
    if extra != target.extra_m0_output_channels:
        raise ConversionError("SO2 extra m0 policy differs", session.report)
    session.common(source, target)
    for original, native in zip(source.so2_m_conv, target.so2_m_conv):
        if snapshot:
            map_so2_snapshot(session, original, native)
        else:
            session.so2_blocks([original], native.fc)


def convert_so2_module(source, target):
    r"""规划并提交SO(2)实际参数、可选缓存和准备状态。

    Args:
        source (nn.Module): 实际实时/缓存局部块或普通/快照卷积。
        target (nn.Module): 显式声明weight_state、radial_input及内部/外部权重的目标。

    Returns:
        ConversionReport: 包含原始参数、缓存张量映射和准备状态的完整报告。

    Note:
        快照前向的输入AD保持连接，原始fc参数的None梯度连接遵循来源真实图。
    """
    session = ConversionSession(source, target)
    with session.planning():
        map_so2_module(session, source, target)
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
