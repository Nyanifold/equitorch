r"""共享物理对势的实际常量及标量策略状态映射。
"""

from ..base.report import ConversionError


def map_zbl(session, source, target):
    r"""核对ZBL标量策略并登记实际核电荷和库仑系数。

    检查cutoff.p、model_dtype、per_atom_energy_field及核电荷表长度，
    将atomic_numbers和_qqr2exesquare分别登记到目标同名状态。

    Args:
        session (ConversionSession): 当前状态会话。
        source (nn.Module): 实际NequIP ZBL或相应原生组合。
        target (nn.Module): 相同能量字段及类型行域的目标ZBL。
    """
    from ...nn.models.nequip.pair_potential import ZBL

    actual_source = type(source).__name__ == "ZBL" and type(source).__module__.endswith(
        ".pair_potential"
    )
    if not isinstance(source, ZBL) and not actual_source:
        raise ConversionError("Unsupported source ZBL implementation", session.report)
    if (
        source.cutoff.p != target.cutoff.p
        or source.model_dtype != target.model_dtype
        or source.per_atom_energy_field != target.per_atom_energy_field
        or source.atomic_numbers.numel() != len(target.type_names)
    ):
        raise ConversionError(
            "Source/native ZBL scalar policies differ", session.report
        )
    for member in ("atomic_numbers", "_qqr2exesquare"):
        session.add(
            session.source_name(source, member), session.target_name(target, member)
        )
