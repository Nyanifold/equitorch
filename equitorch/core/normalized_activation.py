r"""按标准正态矩缩放的标量激活。

NormalizedActivation 通过显式常数或固定种子的 CPU FP64 采样确定缩放。
内置激活类使用预计算标准正态二阶矩或方差常数，前向逐元素计算 f(x)/c。
variance 模式按标准差缩放，均值由激活函数本身确定。
"""

from __future__ import annotations

import math
from typing import Callable

import torch
import torch.nn as nn
from .scalar_functions import shifted_softplus, standard_normal_moments

#: 预定义自归一化激活的理论系数（z~N(0,1)，mpmath 高精度数值积分，
#: 见 debug/act_norm/gen_theory_constants.py）。
#: 每项 (c_second_moment, c_variance) = (√E[f(z)²], √(E[f(z)²]−E[f(z)]²))。
_THEORY_C: dict[str, tuple[float, float]] = {
    "SiLU": (0.596469211122713, 0.559538467841507),
    "ShiftedSoftplus": (0.533163785505019, 0.521070534381439),
    "GeLU": (0.65209008777185, 0.587914969212684),
    "Mish": (0.672563894641901, 0.628130689291778),
    "Sigmoid": (0.54164475060513, 0.208276344931663),
    "Softplus": (0.959815559813082, 0.521070534381439),
    "Tanh": (0.627928730349107, 0.627928730349107),
}


def _theory_c(name: str, mode: str) -> float:
    """查预计算理论系数（second_moment / variance）。"""
    return _THEORY_C[name][0 if mode == 'second_moment' else 1]


class NormalizedActivation(nn.Module):
    r"""归一化激活：$\varphi(x) = f(x)/c$。

    常数 $c$ 于初始化期 CPU 标准正态采样估计（固定样本数 + 固定 seed，
    可复现）：

    $$
    \text{second\_moment}: c = \sqrt{E[f(z)^2]}, \qquad
    \text{variance}: c = \sqrt{\max\{E[f(z)^2] - E[f(z)]^2,10^{-12}\}}
    $$

    Args:
        activation: 任意激活函数（`torch.sigmoid`、`nn.SiLU()` 等）。
        mode: 归一化模式（`'second_moment'` / `'variance'`）。
        n_samples: 常数估计的样本数（固定 seed 可复现）。
        seed: 常数估计的随机种子。
        c: 显式固定归一化常数。None按声明的采样策略估计。
    """

    def __init__(
        self,
        activation: Callable,
        mode: str = 'second_moment',
        n_samples: int = 100000,
        seed: int = 0,
        c: float | None = None,
    ):
        super().__init__()
        if mode not in ('second_moment', 'variance'):
            raise ValueError(
                f"mode must be 'second_moment' or 'variance', got {mode}")
        self.activation = activation
        self.mode = mode
        self.n_samples = int(n_samples)
        if c is not None:
            # 显式理论系数（2026-08-12：预定义类用硬编码值，不采样）
            self.register_buffer('_c', torch.tensor(c, dtype=torch.get_default_dtype()))
        else:
            self.register_buffer('_c', self._estimate_constant(seed))

    def _estimate_constant(self, seed: int) -> torch.Tensor:
        r"""按声明样本数和种子在 CPU FP64 中估计标准正态矩。

        Args:
            seed (int): 局部采样生成器的种子。

        Returns:
            torch.Tensor: 模块构造精度下的零维缩放常数。
        """
        first,second=standard_normal_moments(self.activation,n_samples=self.n_samples,seed=seed)
        e2 = second.item()
        if self.mode == 'variance':
            e1 = first.item()
            c = math.sqrt(max(e2 - e1 * e1, 1e-12))
        else:
            c = math.sqrt(e2)
        return torch.tensor(c, dtype=torch.get_default_dtype())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """逐元素求值激活并除以固定常数。"""
        return self.activation(x) / self._c.to(x.dtype)

    def extra_repr(self) -> str:
        """返回归一化模式和构造常数摘要。"""
        return (f"mode={self.mode}, c={self._c.item():.4f}, "
                f"n_samples={self.n_samples}")


class NormalizedSiLU(NormalizedActivation):
    r"""以预计算标准正态矩缩放 SiLU 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.596469211122713 和 0.559538467841507，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(torch.nn.functional.silu, mode=mode,
                         c=_theory_c("SiLU", mode))


class NormalizedSoftplus(NormalizedActivation):
    r"""以预计算标准正态矩缩放 Softplus 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.959815559813082 和 0.521070534381439，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(torch.nn.functional.softplus, mode=mode,
                         c=_theory_c("Softplus", mode))


class NormalizedShiftedSoftplus(NormalizedActivation):
    r"""以预计算标准正态矩缩放 ShiftedSoftplus 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.533163785505019 和 0.521070534381439，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(shifted_softplus, mode=mode,
                         c=_theory_c("ShiftedSoftplus", mode))


class NormalizedGeLU(NormalizedActivation):
    r"""以预计算标准正态矩缩放 GeLU 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.65209008777185 和 0.587914969212684，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(torch.nn.functional.gelu, mode=mode,
                         c=_theory_c("GeLU", mode))


class NormalizedMish(NormalizedActivation):
    r"""以预计算标准正态矩缩放 Mish 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.672563894641901 和 0.628130689291778，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(torch.nn.functional.mish, mode=mode,
                         c=_theory_c("Mish", mode))


class NormalizedSigmoid(NormalizedActivation):
    r"""以预计算标准正态矩缩放 Sigmoid 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.54164475060513 和 0.208276344931663，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(torch.sigmoid, mode=mode,
                         c=_theory_c("Sigmoid", mode))


class NormalizedTanh(NormalizedActivation):
    r"""以预计算标准正态矩缩放 Tanh 激活。

    $$
     \widehat f(x)=f(x)/c.
    $$

    Args:
        mode (str): second_moment 或 variance。

    Shape:
        输入输出同形状，逐元素求值。

    Note:
        两种模式的固定系数分别为 0.627928730349107 和 0.627928730349107，
        由标准正态积分得到，按模块构造精度保存。
    """

    def __init__(self, mode: str = 'second_moment'):
        super().__init__(torch.tanh, mode=mode,
                         c=_theory_c("Tanh", mode))
