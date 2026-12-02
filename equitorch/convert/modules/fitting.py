r"""标量门、FiLM及按类型性质拟合的参数与固定统计量转换。
"""

import sys
import torch
from torch import nn
from ..base.report import ConversionError
from ...nn.readouts.fitting import (
    ScalarGatedLayer,
    ScalarFiLM,
    ScalarFittingNetwork,
    ScalarPropertyFitting,
)


def build_fitting(reference, *, build, activation):
    r"""按来源元数据构造共享标量拟合组合。

    Args:
        reference (torch.nn.Module): GLU、FiLM、拟合网络或原子性质拟合来源。
        build (typing.Callable): 递归构造来源子模块的回调。
        activation (typing.Callable): 解析实际来源标量激活的回调。

    Returns:
        torch.nn.Module: ScalarGatedLayer、ScalarFiLM、ScalarFittingNetwork或
            ScalarPropertyFitting。描述符、辅助条件与输出均为不变标量。
            条件投影使用nn.Linear的(output,input)坐标；此步骤仍需后续状态映射。
    """
    kind = type(reference).__name__
    if kind == "GLULayer":
        return ScalarGatedLayer(
            build(reference.linear), activation(reference.activation)
        )
    if kind == "CaseFiLMConditioner":
        return ScalarFiLM(
            nn.Sequential(build(reference.case_layer1), build(reference.case_layer2)),
            [
                nn.Linear(reference.code_dim, 2 * width, bias=False, dtype=value.dtype)
                for width, value in zip(reference.target_dims, reference.projectors)
            ],
            nn.Parameter(torch.zeros_like(reference.adam_case_film_scale_strength_log)),
            nn.Parameter(torch.zeros_like(reference.adam_case_film_shift_strength_log)),
            condition_dim=reference.dim_case_embd,
            target_dims=reference.target_dims,
        )
    if kind in ("GLUFittingNet", "FN"):
        glu = kind == "GLUFittingNet"
        hidden = reference.hidden_layers if glu else list(reference.layers)[:-1]
        output = reference.output_layer if glu else reference.layers[-1]
        return ScalarFittingNetwork(
            [build(layer) for layer in hidden],
            build(output),
            descriptor_dim=reference.descriptor_dim
            if glu
            else reference.layers[0].num_in,
            conditioner=build(reference.case_film)
            if glu and reference.case_film is not None
            else None,
        )
    return ScalarPropertyFitting(
        [build(network) for network in reference.filter_layers.networks],
        descriptor_dim=reference.dim_descrpt,
        num_types=reference.ntypes,
        shared_types=reference.mixed_types,
        compute_dtype=reference.prec,
        output_dtype=sys.modules["deepmd.pt.utils.env"].GLOBAL_PT_FLOAT_PRECISION,
        bias=torch.zeros_like(reference.bias_atom_e),
        type_keep=reference.emask.type_mask,
        frame_mean=reference.fparam_avg,
        frame_inv_std=reference.fparam_inv_std,
        atomic_mean=reference.aparam_avg,
        atomic_inv_std=reference.aparam_inv_std,
        condition=reference.case_embd,
        default_frame=reference.default_fparam_tensor,
        vacuum_types=reference.remove_vaccum_contribution,
        ignore_atomic=reference.use_aparam_as_mask,
        film_first_network=bool(getattr(reference, "case_film_embd", False)),
    )


def map_fitting(session, reference, target, *, map_module, check_activation):
    r"""在统一会话中登记拟合参数、条件投影及统计量。

    Args:
        session (ConversionSession): 活动完整状态会话。
        reference (torch.nn.Module): 实际来源标量拟合或条件模块。
        target (torch.nn.Module): 对应共享组合。
        map_module (typing.Callable): 使用同一会话的递归子模块映射器。
        check_activation (typing.Callable): 激活数学与配置核对器。

    Returns:
        None: FiLM投影矩阵转置为(output,input)，两个目标对数强度独立映射；
            原子偏置、fparam/aparam均值与逆标准差、case条件及默认图参数作为固定状态登记。
            同时验证类型排除、共享/逐类型、film_first_network、精度和真空扣除策略。
    """
    if isinstance(target, ScalarGatedLayer):
        map_module(session, reference.linear, target.linear)
        check_activation(session, reference.activation, target.activation.activation)
    elif isinstance(target, ScalarFiLM):
        if (reference.dim_case_embd, tuple(reference.target_dims)) != (
            target.condition_dim,
            target.target_dims,
        ):
            raise ConversionError(
                "FiLM condition/target dimensions differ", session.report
            )
        map_module(session, reference.case_layer1, target.encoder[0])
        map_module(session, reference.case_layer2, target.encoder[1])
        for index, projector in enumerate(target.projectors):
            if projector.bias is not None:
                raise ConversionError(
                    "Source FiLM projector has no bias", session.report
                )
            session.add(
                session.source_name(reference, f"projectors.{index}"),
                session.target_name(projector, "weight"),
                operation="condition code input,output -> output,input",
                transform=lambda value: value.T,
            )
        for source, dest in (
            ("adam_case_film_scale_strength_log", "scale_strength"),
            ("adam_case_film_shift_strength_log", "shift_strength"),
        ):
            session.add(
                session.source_name(reference, source),
                session.target_name(target, dest),
            )
    elif isinstance(target, ScalarFittingNetwork):
        glu = type(reference).__name__ == "GLUFittingNet"
        hidden = reference.hidden_layers if glu else list(reference.layers)[:-1]
        output = reference.output_layer if glu else reference.layers[-1]
        condition = reference.case_film if glu else None
        if len(hidden) != len(target.hidden) or (condition is None) != (
            target.conditioner is None
        ):
            raise ConversionError(
                "Scalar fitting network structure differs", session.report
            )
        for source, dest in zip(hidden, target.hidden):
            map_module(session, source, dest)
        map_module(session, output, target.output)
        if condition is not None:
            if reference.descriptor_dim != target.descriptor_dim:
                raise ConversionError(
                    "Input FiLM descriptor slice differs", session.report
                )
            map_fitting(
                session,
                condition,
                target.conditioner,
                map_module=map_module,
                check_activation=check_activation,
            )
    elif isinstance(target, ScalarPropertyFitting):
        current = (
            reference.dim_descrpt,
            reference.ntypes,
            reference.mixed_types,
            reference.prec,
            reference.use_aparam_as_mask,
            bool(getattr(reference, "case_film_embd", False)),
            None
            if reference.remove_vaccum_contribution is None
            else tuple(reference.remove_vaccum_contribution),
        )
        if current != (
            target.descriptor_dim,
            target.num_types,
            target.shared_types,
            target.compute_dtype,
            target.ignore_atomic,
            target.film_first_network,
            target.vacuum_types,
        ):
            raise ConversionError(
                "Scalar property fitting configuration differs", session.report
            )
        if (
            target.output_dtype
            != sys.modules["deepmd.pt.utils.env"].GLOBAL_PT_FLOAT_PRECISION
        ):
            raise ConversionError(
                "Scalar fitting output precision differs", session.report
            )
        if len(reference.filter_layers.networks) != len(target.networks):
            raise ConversionError(
                "Shared/per-type fitting count differs", session.report
            )
        if not torch.equal(reference.emask.type_mask.cpu(), target.type_keep.cpu()):
            raise ConversionError(
                "Actual scalar fitting exclusion table differs", session.report
            )
        session.report.generate(
            session.target_name(target, "type_keep"),
            "Actual unregistered source type-output mask checked",
        )
        for source, dest in zip(reference.filter_layers.networks, target.networks):
            map_module(session, source, dest)
        for source, dest in (
            ("bias_atom_e", "bias"),
            ("fparam_avg", "frame_mean"),
            ("fparam_inv_std", "frame_inv_std"),
            ("aparam_avg", "atomic_mean"),
            ("aparam_inv_std", "atomic_inv_std"),
            ("case_embd", "condition"),
            ("default_fparam_tensor", "default_frame"),
        ):
            original, native = getattr(reference, source), getattr(target, dest)
            if (original is None) != (native is None):
                raise ConversionError(
                    "Scalar fitting auxiliary state differs", session.report
                )
            if original is not None:
                session.constant_buffer(reference, source, target, dest)
    else:
        raise ConversionError(
            "Unsupported native scalar fitting combination", session.report
        )
