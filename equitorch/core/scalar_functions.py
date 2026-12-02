r"""标量线性、逐元素函数与构造期标准正态矩。
"""

import math
import torch


def scalar_linear(inputs, weight, bias=None, *, execution="linear"):
    r"""按输出优先矩阵与声明的偏置策略计算标量线性。

    Args:
        inputs (torch.Tensor): 标量特征 (...,I)。
        weight (torch.Tensor): 二维输出优先矩阵 (O,I)。
        bias (torch.Tensor | None): 偏移 (O,)。
        execution (str): linear 使用 F.linear，matmul 使用 inputs@weight.T 后加偏置。

    Returns:
        torch.Tensor: (...,O) 标量特征，保留所选算子的输出精度。
    """
    if weight.ndim != 2:
        raise ValueError("Scalar linear weights require output-first shape (O,I)")
    if execution == "linear":
        return torch.nn.functional.linear(inputs, weight, bias)
    if execution != "matmul":
        raise ValueError("Unknown scalar matrix execution")
    output = torch.matmul(inputs, weight.transpose(-1, -2))
    return output if bias is None else output + bias


def sin_cos(phase):
    r"""对声明的角度张量逐元素求正弦与余弦。

    Args:
        phase (torch.Tensor): 任意形状的实角度，单位为弧度。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: 同形状的 sin(phase)、cos(phase)。
    """
    return torch.sin(phase), torch.cos(phase)


def replace_scalar_zero(values, replacement):
    r"""在零输入位置选择固定标量替代值。

    Args:
        values (torch.Tensor): 实标量张量。
        replacement (float | torch.Tensor): 固定零值标记的替代量。

    Returns:
        torch.Tensor: 广播后的选择值，零分支对 values 的输入导数为零。
    """
    return torch.where(values == 0, replacement, values)


def shifted_softplus(x):
    r"""求值平移后的 Softplus 标量函数。

    $$
     f(x)=\operatorname{softplus}(x)-\log2.
    $$

    Args:
        x (torch.Tensor): 实标量特征。

    Returns:
        torch.Tensor: 同形状函数值，f(0)=0。
    """
    return torch.nn.functional.softplus(x) - math.log(2.0)


def standard_normal_moments(activation, *, n_samples=1_000_000, seed=0):
    r"""使用独立 CPU 生成器估计原始一阶矩与二阶矩。

    $$
     m_1=\langle f(z)\rangle,\qquad m_2=\langle f(z)^2\rangle,\quad z\sim N(0,1).
    $$

    Args:
        activation (typing.Callable): 可处理 CPU FP64 输入的纯标量函数。
        n_samples (int): 正整数样本数。
        seed (int): 局部 CPU 生成器种子，全局 RNG 保持不变。

    Returns:
        tuple[torch.Tensor, torch.Tensor]: FP64 标量一阶矩和原始二阶矩。
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or n_samples < 1:
        raise ValueError("Moment sample count must be a positive integer")
    with torch.no_grad():
        generator = torch.Generator(device="cpu").manual_seed(seed)
        sample = torch.randn(n_samples, generator=generator, dtype=torch.float64)
        values = activation(sample)
        return values.mean(), values.square().mean()
