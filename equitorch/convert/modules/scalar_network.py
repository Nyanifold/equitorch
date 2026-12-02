r"""标量矩阵/MLP的参数、算术策略与实际固定尺度映射。
"""

import torch
from torch import nn
from ..base.report import ConversionError
from ...core.scalar_functions import shifted_softplus
from ..base.session import ConversionSession
from ...nn.scalar_network import (
    ScaledScalarLinear,
    DeepLinearProduct,
    ShiftedSoftplus,
    ScalarFeedForward,
    ScalarGatedProduct,
)


def _same_activation(source, target):
    if source is target:
        return True
    if isinstance(source, torch.jit.ScriptFunction) and target is shifted_softplus:
        # 将实际脚本化主体与原生标量内核进行核对；
        # class/function names alone are not an equivalence test.
        canonical = torch.jit.script(shifted_softplus)
        return source.code.split("\n", 1)[1] == canonical.code.split("\n", 1)[1]
    if (
        type(source).__module__ == "nequip.nn.nonlinearities"
        and type(source).__name__ == "ShiftedSoftplus"
        and isinstance(target, ShiftedSoftplus)
    ):
        return True
    return (
        isinstance(source, nn.Module)
        and isinstance(target, nn.Module)
        and type(source) is type(target)
        and source.extra_repr() == target.extra_repr()
    )


def check_scalar_mlp(session, source, target):
    r"""核对标量MLP的维数、层数、偏置及非线性结构。

    深线性分支核对权重链，顺序分支比较实际激活模块/函数。

    Args:
        session (ConversionSession): 持有当前报告的会话。
        source (nn.Module): 实际来源标量MLP。
        target (nn.Module): 对应ScalarMLPFunction或匹配组合。
    """
    if (tuple(source.dims), source.num_layers, source.bias, source.is_nonlinear) != (
        tuple(target.dims),
        target.num_layers,
        target.bias,
        target.is_nonlinear,
    ):
        raise ConversionError(
            "Scalar MLP dimensions/nonlinear structure differ", session.report
        )
    if isinstance(target.mlp, DeepLinearProduct):
        if not hasattr(source.mlp, "weights"):
            raise ConversionError(
                "Scalar matrix-chain execution differs", session.report
            )
    else:
        if not isinstance(source.mlp, nn.Sequential) or len(source.mlp) != len(
            target.mlp
        ):
            raise ConversionError("Scalar sequential execution differs", session.report)
        for original, native in zip(source.mlp, target.mlp):
            if not isinstance(native, ScaledScalarLinear) and not _same_activation(
                original, native
            ):
                raise ConversionError("Scalar MLP activation differs", session.report)


def map_scalar_layer(session, source, target):
    r"""核对来源标量层算术并登记固定尺度及参数化辅助状态。

    NequIP分支迁移alpha，方差分支核对归一化/激活/输出尺度，共享层分支核对
    矩阵与缩放执行元数据。矩阵及偏置参数由Session.common等外围过程登记。

    Args:
        session (ConversionSession): 当前转换会话。
        source (nn.Module): 实际alpha层、方差层、深线性链或共享层。
        target (nn.Module): 匹配的ScaledScalarLinear或DeepLinearProduct。
    """
    if isinstance(target, DeepLinearProduct):
        if not hasattr(source, "weights") or len(source.weights) != len(target.weights):
            raise ConversionError("Deep scalar parameter chain differs", session.report)
        if any(a.shape != b.shape for a, b in zip(source.weights, target.weights)):
            raise ConversionError(
                "Deep scalar matrix dimensions differ", session.report
            )
        member = "scale" if isinstance(source, DeepLinearProduct) else "alpha"
        session.constant_buffer(
            source, member, target, "scale", operation="actual matrix-chain scale"
        )
        return
    if hasattr(source, "alpha"):
        if (source.in_features, source.out_features) != (
            target.in_features,
            target.out_features,
        ):
            raise ConversionError("Scaled scalar dimensions differ", session.report)
        if (
            target.scale_operation != "multiply"
            or not target.matrix_input
            or target.activation is not None
            or target.output_scale != 1
            or not isinstance(target.scale, torch.Tensor)
        ):
            raise ConversionError(
                "Source scalar matrix arithmetic differs", session.report
            )
        session.constant_buffer(
            source, "alpha", target, "scale", operation="actual source scalar alpha"
        )
        if (source.bias is None) != (target.bias is None):
            raise ConversionError("Scalar bias configuration differs", session.report)
        # Parametrization auxiliary vectors/bases affect the effective weight.
        if hasattr(source, "parametrizations") != hasattr(target, "parametrizations"):
            raise ConversionError(
                "Scalar weight parametrization differs", session.report
            )
        if hasattr(source, "parametrizations"):
            if list(source.parametrizations) != list(target.parametrizations):
                raise ConversionError(
                    "Scalar parametrized members differ", session.report
                )
            for path, module in source.parametrizations.named_modules():
                destination = target.parametrizations.get_submodule(path)
                if type(module) is not type(destination):
                    raise ConversionError(
                        "Scalar parametrization operators differ", session.report
                    )
                for name, _ in module.named_buffers(recurse=False):
                    session.constant_buffer(
                        module,
                        name,
                        destination,
                        name,
                        operation="actual parametrization auxiliary state",
                    )
    elif hasattr(source, "var_in") and hasattr(source, "var_out"):
        if not hasattr(target, "variance_in") or not hasattr(target, "variance_out"):
            raise ConversionError(
                "Target scalar variance policy is undeclared", session.report
            )
        if (source.h_in, source.h_out, source.var_in, source.var_out) != (
            target.in_features,
            target.out_features,
            target.variance_in,
            target.variance_out,
        ):
            raise ConversionError(
                "Scalar variance or matrix dimensions differ", session.report
            )
        active = source.act is not None
        scale = (
            source.h_in * source.var_in
            if active
            else source.h_in * source.var_in / source.var_out
        ) ** 0.5
        if (
            target.scale_operation != "divide"
            or target.scale != scale
            or target.matrix_input
            or target.output_scale != (source.var_out**0.5 if active else 1.0)
            or (target.activation is not None) != active
        ):
            raise ConversionError("Scalar variance arithmetic differs", session.report)
        if active:
            gain = 1.0 if source.act._is_id else source.act.cst
            if gain != target.activation.scale or not _same_activation(
                source.act.f, target.activation.activation
            ):
                raise ConversionError(
                    "Scalar normalized activation differs", session.report
                )
            if isinstance(source.act.f, nn.Module):
                session.common(source.act.f, target.activation.activation)
    elif isinstance(source, ScaledScalarLinear):
        if (
            source.in_features,
            source.out_features,
            source.scale_operation,
            source.matrix_input,
            source.output_scale,
        ) != (
            target.in_features,
            target.out_features,
            target.scale_operation,
            target.matrix_input,
            target.output_scale,
        ):
            raise ConversionError("Native scalar policies differ", session.report)
        if isinstance(source.scale, torch.Tensor) and isinstance(
            target.scale, torch.Tensor
        ):
            session.constant_buffer(source, "scale", target, "scale")
        elif source.scale != target.scale:
            raise ConversionError("Native scalar constants differ", session.report)
    else:
        raise ConversionError(
            "Source scalar policy metadata is unavailable", session.report
        )


def convert_scalar_network(source, target):
    r"""规划并提交支持的标量矩阵与网络的完整状态。

    Args:
        source (nn.Module): 实际NequIP标量MLP/层、e3nn FullyConnectedNet、
            EV3标量读出/门控组合或相应共享模块。
        target (nn.Module): 按匹配算术、激活和参数化构造的共享标量网络。

    Returns:
        ConversionReport: 包含参数、冻结角色及实际固定尺度的完整转换报告。
    """
    session = ConversionSession(source, target)
    with session.planning():
        if (
            isinstance(source, ScalarGatedProduct)
            or type(source).__name__ == "GatedSwiGLUGridMLP"
        ):
            from .regularization import check_scalar_gated_product

            check_scalar_gated_product(session, source, target, slot="scalar_product")
        if (
            isinstance(source, ScalarFeedForward)
            or type(source).__name__ == "ScalarFeedForwardNetwork"
        ):
            from .regularization import check_scalar_feed_forward

            check_scalar_feed_forward(session, source, target, slot="scalar_readout")
        session.common()
    return session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
