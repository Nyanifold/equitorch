r"""显式统计轴上的中心化、二阶矩与逆 RMS。

中心化可沿副本、通道与样本轴保留表示分量。对表示系数求二阶矩时，
调用方保证统计范围与权重在群作用下不变。
"""

from __future__ import annotations

import torch


def center_components(x: torch.Tensor, axes: tuple[int, ...]) -> torch.Tensor:
    r"""沿声明轴减去均值并保留被归约轴。

    Args:
        x (torch.Tensor): 输入特征。
        axes (tuple[int, ...]): 副本、通道或样本统计轴。

    Returns:
        torch.Tensor: x-mean(x)，与输入同形状。
    """
    return x - x.mean(dim=axes, keepdim=True)


def second_moment(
    x: torch.Tensor,
    *,
    reduction: str = "mean",
    weights: torch.Tensor | None = None,
    pool_channels: bool = True,
    channels_first: bool = False,
) -> torch.Tensor:
    r"""按声明的运算顺序归约系数二阶矩。

    $$
     v_c=\operatorname{reduce}_j(x_{jc}^2).
    $$

    Args:
        x (torch.Tensor): 末两轴为系数与通道的 (...,D,C) 特征。
        reduction (str): mean、sum 或 weighted，对系数轴分别取平均、求和或加权和。
        weights (torch.Tensor | None): weighted 模式的 (D,1) 系数权重。
        pool_channels (bool): 是否对通道取平均。
        channels_first (bool): 是否先平均通道，再归约系数。

    Returns:
        torch.Tensor: 池化通道时为 (...,1,1)，否则为 (...,1,C)。
    """
    square = x.square()
    if pool_channels and channels_first:
        square = square.mean(dim=-1, keepdim=True)
    if reduction == "weighted":
        if weights is None or weights.shape != (x.shape[-2], 1):
            raise ValueError("Weighted moments require coefficient weights (D,1)")
        square = torch.einsum("...dc,da->...ac", square, weights)
    elif reduction == "sum":
        square = square.sum(dim=-2, keepdim=True)
    elif reduction == "mean":
        square = square.mean(dim=-2, keepdim=True)
    else:
        raise ValueError(f"Unknown coefficient reduction {reduction}")
    if pool_channels and not channels_first:
        square = square.mean(dim=-1, keepdim=True)
    return square


def inverse_rms(
    moment: torch.Tensor, epsilon, *, method: str = "rsqrt"
) -> torch.Tensor:
    r"""在平方根内部加 epsilon 后取倒数。

    $$
     r=(v+\epsilon)^{-\frac{1}{2}}.
    $$

    Args:
        moment (torch.Tensor): 非负二阶矩。
        epsilon (float | torch.Tensor): 加性稳定常数。
        method (str): rsqrt、power 或 reciprocal_sqrt，声明实际浮点运算。

    Returns:
        torch.Tensor: 二阶矩与 epsilon 广播所得形状的逆 RMS。
    """
    value = moment + epsilon
    if method == "rsqrt":
        return torch.rsqrt(value)
    if method == "power":
        return value.pow(-0.5)
    if method == "reciprocal_sqrt":
        return 1.0 / torch.sqrt(value)
    raise ValueError(f"Unknown inverse RMS method {method}")


def fused_second_moment(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    r"""先计算首个标量项，再联合归约高阶系数与通道。

    $$
     v=w_0\sum_c x_{0c}^2+\sum_{j>0,c}w_jx_{jc}^2.
    $$

    Args:
        x (torch.Tensor): (...,D,C) 特征，首个系数为全局标量，要求 D>=1。
        weights (torch.Tensor): (D,1) 权重，已包含通道平均尺度。

    Returns:
        torch.Tensor: (...,1,1) 二阶矩。
    """
    result = x[..., :1, :].square().sum(dim=(-2, -1)) * weights[0, 0]
    if x.shape[-2] > 1:
        result = result + torch.einsum(
            "...dc,d->...", x[..., 1:, :].square(), weights[1:, 0]
        )
    return result.unsqueeze(-1).unsqueeze(-1)


def weighted_second_moment(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    r"""对显式系数与通道权重求加权二阶矩。

    $$
     v=\sum_{j,c}w_{jc}x_{jc}^2.
    $$

    Args:
        x (torch.Tensor): 特征 (...,D,C)。
        weights (torch.Tensor): 固定权重 (D,C)，包含声明的统计归一化。

    Returns:
        torch.Tensor: (...,1,1) 二阶矩，直接使用权重原有尺度。
    """
    if weights.shape != x.shape[-2:]:
        raise ValueError("Moment weights must match declared coefficient/channel axes")
    return (x.square() * weights).sum(dim=(-2, -1), keepdim=True)
