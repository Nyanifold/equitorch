r"""原生标量LayerNorm前向与基于原始输入的连续导数规则。
"""

import torch
from torch.nn import functional as F

from .normalization_kernels import center_components, inverse_rms


def _statistics(value, shape, epsilon):
    # Match native low-precision accumulation; fp32/fp64 retain their dtype.
    working = value.float() if value.dtype in (torch.float16, torch.bfloat16) else value
    axes = tuple(range(working.ndim - len(shape), working.ndim))
    centered = center_components(working, axes)
    inverse = inverse_rms(centered.square().mean(dim=axes, keepdim=True), epsilon)
    return centered * inverse, inverse, axes


def _normalization_tangent(unit, inverse, tangent, axes):
    centered = center_components(tangent, axes)
    return inverse * (centered - unit * (unit * tangent).mean(dim=axes, keepdim=True))


@torch.compiler.allow_in_graph
class _ScalarLayerNorm(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(value, shape, weight, bias, epsilon):
        return F.layer_norm(value, shape, weight, bias, epsilon)

    @staticmethod
    def setup_context(ctx, inputs, output):
        value, shape, weight, bias, epsilon = inputs
        ctx.shape, ctx.epsilon = shape, epsilon
        ctx.output_dtype = output.dtype
        ctx.save_for_backward(value, weight, bias)
        ctx.save_for_forward(value, weight, bias)

    @staticmethod
    def backward(ctx, gradient):
        value, weight, bias = ctx.saved_tensors
        if not torch.is_grad_enabled() and not torch.compiler.is_compiling():
            # Preserve native first-VJP rounding, including mixed CPU BF16
            # affine gradients. Higher/compiled AD uses the live rules below.
            cast = ctx.output_dtype != value.dtype
            inputs = value.to(ctx.output_dtype) if cast else value
            scale = (
                weight.to(ctx.output_dtype) if cast and weight is not None else weight
            )
            offset = bias.to(ctx.output_dtype) if cast and bias is not None else bias
            _, mean, inverse = torch.native_layer_norm(
                inputs, ctx.shape, scale, offset, ctx.epsilon
            )
            result = torch.ops.aten.native_layer_norm_backward.default(
                gradient,
                inputs,
                ctx.shape,
                mean,
                inverse,
                scale,
                offset,
                (
                    ctx.needs_input_grad[0],
                    ctx.needs_input_grad[2],
                    ctx.needs_input_grad[3],
                ),
            )
            gradients = tuple(
                None if grad is None else grad.to(original.dtype)
                for grad, original in zip(result, (value, weight, bias))
            )
            return gradients[0], None, gradients[1], gradients[2], None
        unit, inverse, axes = _statistics(value, ctx.shape, ctx.epsilon)
        grad = gradient.to(unit.dtype)
        scaled = grad if weight is None else grad * weight.to(unit.dtype)
        grad_value = _normalization_tangent(unit, inverse, scaled, axes).to(value.dtype)
        batch_axes = tuple(range(value.ndim - len(ctx.shape)))

        def batch_sum(tensor):
            return tensor.sum(dim=batch_axes) if batch_axes else tensor

        grad_weight = (
            None if weight is None else batch_sum(grad * unit).to(weight.dtype)
        )
        grad_bias = None if bias is None else batch_sum(grad).to(bias.dtype)
        return grad_value, None, grad_weight, grad_bias, None

    @staticmethod
    def jvp(ctx, tangent, _shape, tangent_weight, tangent_bias, _epsilon):
        value, weight, _ = ctx.saved_tensors
        unit, inverse, axes = _statistics(value, ctx.shape, ctx.epsilon)
        result = torch.zeros_like(unit)
        if tangent is not None:
            result = _normalization_tangent(unit, inverse, tangent.to(unit.dtype), axes)
            if weight is not None:
                result = result * weight.to(unit.dtype)
        if tangent_weight is not None:
            result = result + unit * tangent_weight.to(unit.dtype)
        if tangent_bias is not None:
            result = result + tangent_bias.to(unit.dtype)
        return result.to(ctx.output_dtype)


def scalar_layer_norm(value, shape, weight=None, bias=None, epsilon=1e-5):
    r"""沿声明的末尾不变标量轴执行LayerNorm。

    Args:
        value (torch.Tensor): 具有任意前导样本轴的标量特征。
        shape (typing.Sequence[int]): 末尾归一化形状，遵循F.layer_norm。
        weight (torch.Tensor | None): 匹配归一化形状的仿射缩放。
        bias (torch.Tensor | None): 匹配归一化形状的仿射偏置。
        epsilon (float): 方差平方根内的固定稳定常数。

    Returns:
        torch.Tensor: 原生F.layer_norm前向值。普通即时一阶VJP沿原生内核，
            记录导数图、编译反向和JVP从原始输入重建可微统计量，
            保留输入与仿射参数的混合项。半精度可微统计使用FP32。
    """
    return _ScalarLayerNorm.apply(value, tuple(shape), weight, bias, epsilon)
