r"""核对实际球谐求值规则，并将原始输出块序连接到规范元数据。
"""

import torch

from ...irreps import Irrep, IrrepsOrderPlan
from ...core._indexing import gather_axis
from ...nn.spherical_harmonics import SphericalHarmonicEmbedding
from ..base.report import ConversionError


def check_spherical_embedding(session, source, target):
    r"""检查球谐语义并返回实际来源输出布局计划。

    共享来源比较input_parity、cartesian_order和harmonics求值策略。
    e3nn来源要求目标cartesian_order=(2,0,1)，并核对实际degree调用序列。
    两种来源均核对规范degree/副本、输入单位化、normalization、evaluation及phase。

    Args:
        session (ConversionSession): 接收配置失败的现有会话。
        source (nn.Module): 实际e3nn SphericalHarmonics或共享SphericalHarmonicEmbedding。
        target (SphericalHarmonicEmbedding): 具有明确路由和求值策略的目标。

    Returns:
        IrrepsOrderPlan: 来源原始输出到规范表示的布局元数据。
            SO(3)目标将来源宇称标签写为None，degree和副本仍逐项匹配。
    """
    if isinstance(source, SphericalHarmonicEmbedding):
        if (source.input_parity, source.cartesian_order) != (
            target.input_parity,
            target.cartesian_order,
        ):
            raise ConversionError(
                "SH input parity/Cartesian basis differs", session.report
            )
        original = source.harmonics
        profile = (
            original.normalize_input,
            original.normalization,
            original.evaluation,
            original.phase,
        )
        blocks = list(source.irreps_out)
        storage = "ir_mul"
    else:
        if (
            type(source).__name__ != "SphericalHarmonics"
            or type(source).__module__ != "e3nn.o3._spherical_harmonics"
        ):
            raise ConversionError(
                "Unsupported spherical harmonic source", session.report
            )
        if target.cartesian_order != (2, 0, 1):
            raise ConversionError(
                "e3nn SH requires the declared Cartesian basis transform",
                session.report,
            )
        source_parity = source.irreps_in[0].ir.p
        if target.input_parity is not None and target.input_parity != source_parity:
            raise ConversionError("SH input parity differs", session.report)
        blocks = [
            (count, Irrep(ir.l, None if target.input_parity is None else ir.p))
            for count, ir in source.irreps_out
        ]
        if tuple(source._ls_list) != tuple(
            ir.l for count, ir in blocks for _ in range(count)
        ):
            raise ConversionError(
                "Source SH degree schedule disagrees with its declaration",
                session.report,
            )
        profile = (source.normalize, source.normalization, "polynomial", "real")
        storage = "mul_ir"
    original_order = IrrepsOrderPlan(blocks, storage=storage)
    if original_order.canonical_irreps != target.irreps_out or profile != (
        target.harmonics.normalize_input,
        target.harmonics.normalization,
        target.harmonics.evaluation,
        target.harmonics.phase,
    ):
        raise ConversionError(
            "SH degrees/copies/normalization/evaluation differ", session.report
        )
    return original_order


def map_tensor_embedding_order(session, source, target):
    r"""把实际Allegro球谐副本次序吸收到标量投影权重列。

    检查球谐、固定输出dtype和edge_weighter策略。逐表示加权时，将来源
    (channel,raw_copy)列映射到目标(channel,canonical_copy)，通过replace_identity
    登记env_embed_linear首层的非恒等列排列，此时检查实际矩阵同形且目标无偏置。

    Args:
        session (ConversionSession): 当前模型会话。
        source (nn.Module): 实际Allegro张量嵌入模块。
        target (nn.Module): 使用规范球谐和相同通道加权策略的目标组合。
    """
    order = check_spherical_embedding(session, source.sh, target.sh)
    if source._output_dtype != target._output_dtype:
        raise ConversionError("SH output dtype policy differs", session.report)
    original, native = source._edge_weighter, target._edge_weighter
    if (
        original.multiplicity_out,
        original.weight_individual_irreps,
        original.weight_numel,
    ) != (
        native.multiplicity_out,
        native.weight_individual_irreps,
        native.weight_numel,
    ):
        raise ConversionError(
            "SH tensor-channel weighting policy differs", session.report
        )
    if not native.weight_individual_irreps:
        return
    # The actual source uses (channel,raw_irrep), with one copy per block.
    labels = [
        (ir, copy)
        for (_, ir), (start, stop) in zip(order.blocks, order.copy_ranges)
        for copy in range(start, stop)
    ]
    canonical = [
        (ir, copy) for count, ir in target.irreps_edge_sh for copy in range(count)
    ]
    indices = tuple(
        channel * len(labels) + labels.index(ir)
        for channel in range(native.multiplicity_out)
        for ir in canonical
    )
    if indices == tuple(range(len(indices))):
        return
    left, right = source.env_embed_linear.mlp[0], target.env_embed_linear.mlp[0]
    if left.weight.shape != right.weight.shape or right.bias is not None:
        raise ConversionError(
            "SH tensor projection must be the declared scalar matrix", session.report
        )

    def transform(value):
        return gather_axis(value, torch.tensor(indices, device=value.device), dim=-1)

    session.replace_identity(
        session.source_name(left, "weight"),
        session.target_name(right, "weight"),
        operation="SH source irrep order into scalar projection output columns",
        transform=transform,
    )
