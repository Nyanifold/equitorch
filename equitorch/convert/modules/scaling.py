r"""以实际尺度和平移坐标映射标量仿射状态。
"""

from ..base.session import ConversionSession
from ..base.report import ConversionError
from ...nn.readouts.scaling import AtomwiseAffine, ScalarScaleShift


def map_atomwise_affine(session, source, target):
    r"""核对并映射NequIP/Allegro原子仿射的实际系数。

    检查field/out_field、模型类型顺序、计算dtype及共享/embedding查询方式。
    目标采用affine和fused=True，尺度及平移分别按实际形状登记。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): 实际来源PerTypeScaleShift。
        target (AtomwiseAffine): 采用相同字段、查表与精度策略的原子仿射。
    """
    affine = target.affine
    sm = "shared" if source.scales_shortcut else "embedding"
    tm = "shared" if source.shifts_shortcut else "embedding"
    if not source.has_scales:
        sm = "shared"
    if not source.has_shifts:
        tm = "shared"
    if (
        (
            source.field,
            source.out_field,
            tuple(source.type_names),
            source.out_dtype,
            sm,
            tm,
        )
        != (
            target.field,
            target.out_field,
            target.type_names,
            affine.compute_dtype,
            affine.scale_mode,
            affine.shift_mode,
        )
        or affine.operation != "affine"
        or not affine.fused
    ):
        raise ConversionError(
            "Atomwise scalar affine configuration differs", session.report
        )
    for original, name in (("scales", "scale"), ("shifts", "shift")):
        key = session.source_name(source, original)
        dst = session.target_name(affine, name)
        if session.report.source[key].shape != session.report.target[dst].shape:
            raise ConversionError(
                "Actual scalar coefficient sharing/shape differs", session.report
            )
        session.add(
            key,
            dst,
            operation="actual affine coefficient; no reciprocal or cross-parameter dependence",
        )


def convert_scaling(reference, target):
    r"""转换支持的类型标量仿射并核对完整状态角色。

    Args:
        reference (nn.Module): 实际PerTypeScaleShift、SpeciesWiseRescale或ScaleShiftBlock。
        target (AtomwiseAffine | ScalarScaleShift): 按来源共享、查表与计算策略构造的目标。

    Returns:
        ConversionReport: 保存实际参数/缓冲区身份、共享及训练标志的完整报告。

    Note:
        两系数直接在实际坐标上映射，零affine尺度为合法数值。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        if isinstance(target, AtomwiseAffine):
            map_atomwise_affine(session, reference, target)
        elif isinstance(target, ScalarScaleShift):
            expected = {"SpeciesWiseRescale": False, "ScaleShiftBlock": False}.get(
                type(reference).__name__
            )
            if (
                expected is None
                or target.operation != "affine"
                or target.fused
                or target.compute_dtype is not None
                or target.scale_mode != "indexed"
                or target.shift_mode != "indexed"
            ):
                raise ConversionError("Scalar affine execution differs", session.report)
            for name in ("scale", "shift"):
                session.add(name, name)
        else:
            raise TypeError("Unsupported scalar scaling target")
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
