r"""按SeZM实际基础参数和A/B因子建立共享低秩坐标映射。
"""

from ..base.report import ConversionError
from ...nn.low_rank import parametrize_low_rank, low_rank_adapter


def attach_source_low_rank(reference, target):
    r"""在新目标构造期按实际来源因子声明安装参数化拓扑。

    LoRASO3使用逐角阶批次和共享特征组输入基，LoRASO2逐频率安装同一
    输入基作用于实/虚输出组的低秩参数化。其他来源类型按其普通线性拓扑处理。

    Args:
        reference (nn.Module): 实际LoRASO3/LoRASO2或普通来源线性。
        target (nn.Module): 尚在构造阶段、形状匹配的目标线性组合。
    """
    kind = type(reference).__name__
    if kind == "LoRASO3":
        parametrize_low_rank(
            target,
            "weight",
            input_size=reference.in_channels,
            output_shape=(reference.n_focus, reference.out_channels),
            rank=reference.rank,
            batch_shape=(reference.lmax + 1,),
            scale=reference.scaling,
            contraction="output_first",
        )
    elif kind == "LoRASO2":
        for index, shape in enumerate(target.linear.weight_shapes.values()):
            parametrize_low_rank(
                target.parts,
                str(index),
                input_size=shape[-1],
                output_shape=(reference.n_focus, shape[0]),
                rank=reference.rank,
                scale=reference.scaling,
                contraction="input_first",
            )


def original_parameter_member(module, name):
    r"""解析普通权重或公开参数化中的原始基础坐标。

    Args:
        module (nn.Module): 持有权重或参数化的模块。
        name (str): 实际参数成员名。

    Returns:
        str: 普通成员名，或parametrizations.<name>.original。
    """
    return (
        name
        if low_rank_adapter(module, name) is None
        else f"parametrizations.{name}.original"
    )


def map_source_low_rank(session, reference, target):
    r"""核对低秩共享/秩/尺度/收缩方式并登记实际A/B。

    基础矩阵由外围表示映射登记到original_parameter_member返回路径。
    LoRASO3使用output_first，LoRASO2使用input_first。来源Python scaling
    与目标配置匹配，固定lora_scaling缓冲区按其实际元数据角色分类。

    Args:
        session (ConversionSession): 已在目标拓扑建立后构造的会话。
        reference (nn.Module): 实际来源低秩或普通线性。
        target (nn.Module): 已按对应参数基安装适配器的目标线性。
    """
    kind = type(reference).__name__
    if kind == "LoRASO3":
        entries = [
            (
                target,
                "weight",
                "A_by_l",
                "B_by_l",
                reference.in_channels,
                (reference.n_focus, reference.out_channels),
                (reference.lmax + 1,),
                "output_first",
            )
        ]
    elif kind == "LoRASO2":
        entries = []
        for index, shape in enumerate(target.linear.weight_shapes.values()):
            a, b = (
                ("A_m0", "B_m0")
                if index == 0
                else (f"A_m.{index - 1}", f"B_m.{index - 1}")
            )
            entries.append(
                (
                    target.parts,
                    str(index),
                    a,
                    b,
                    shape[-1],
                    (reference.n_focus, shape[0]),
                    (),
                    "input_first",
                )
            )
    else:
        owners = (
            [(target, "weight")]
            if hasattr(target, "weight")
            else [(target.parts, str(i)) for i in range(len(target.parts))]
        )
        if any(low_rank_adapter(owner, name) is not None for owner, name in owners):
            raise ConversionError(
                "Native adapter has no corresponding source coordinates", session.report
            )
        return
    for owner, name, a, b, inputs, outputs, batch, contraction in entries:
        adapter = low_rank_adapter(owner, name)
        if adapter is None or (
            adapter.input_size,
            adapter.output_shape,
            adapter.batch_shape,
            adapter.rank,
            adapter.scale,
            adapter.contraction,
        ) != (inputs, outputs, batch, reference.rank, reference.scaling, contraction):
            raise ConversionError(
                "Low-rank sharing/rank/scale/contraction differs", session.report
            )
        session.add(
            session.source_name(reference, a), session.target_name(adapter, "A")
        )
        session.add(
            session.source_name(reference, b), session.target_name(adapter, "B")
        )
    if reference.lora_scaling.requires_grad:
        raise ConversionError(
            "Serialized scaling metadata cannot be differentiable", session.report
        )
    session.report.ignore(
        session.source_name(reference, "lora_scaling"),
        "Current source forward/merge uses exact Python scaling, not the rounded checkpoint buffer; matched native configuration",
    )
