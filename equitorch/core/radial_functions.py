r"""可广播的标量径向函数。

函数直接连接输入与参数的张量运算，距离、核电荷和径向参数均为旋转不变量。
支持域、计数权重与图归约由调用方声明。
"""

from __future__ import annotations

import torch


def screened_coulomb(
    r, zi, zj, *, screening_length, exponent, coefficients, decays, coulomb=14.3996
):
    r"""以显式屏蔽参数计算核电荷成对能量。

    $$
     a=\frac{a_0}{Z_i^\gamma+Z_j^\gamma},\qquad
     V(r)=k\frac{1}{r}\left(Z_iZ_j\right)\sum_s c_s\exp(-\frac{1}{a}d_sr).
    $$

    Args:
        r (torch.Tensor): 正距离，与两端核电荷可广播。
        zi (torch.Tensor): 发送端核电荷。
        zj (torch.Tensor): 接收端核电荷。
        screening_length (float | torch.Tensor): 屏蔽长度系数 a_0。
        exponent (float | torch.Tensor): 核电荷指数 gamma。
        coefficients (typing.Sequence[float | torch.Tensor]): 非空屏蔽振幅序列。
        decays (typing.Sequence[float | torch.Tensor]): 与振幅等长的指数衰减系数。
        coulomb (float | torch.Tensor): 能量乘距离单位的库仑系数。

    Returns:
        torch.Tensor: 输入和参数广播所得形状的成对能量。
    """
    if len(coefficients) == 0 or len(coefficients) != len(decays):
        raise ValueError(
            "Screening amplitudes and decays require equal nonempty lengths"
        )
    scale = screening_length / (zi.pow(exponent) + zj.pow(exponent))
    ratio = r / scale
    terms = [a * torch.exp(-b * ratio) for a, b in zip(coefficients, decays)]
    phi = terms[0]
    for term in terms[1:]:
        phi = phi + term
    return coulomb * zi * zj / r * phi


def gaussian(
    x: torch.Tensor,
    centers: torch.Tensor,
    *,
    widths: torch.Tensor | None = None,
    coefficient: torch.Tensor | float | None = None,
    normalization: float | None = None,
) -> torch.Tensor:
    r"""以标准差或指数系数求值可广播高斯函数。

    $$
     G(x)=\exp[c(x-\mu)^2],\qquad c=-\frac{1}{2\sigma^2}.
    $$

    Args:
        x (torch.Tensor): 标量输入，基展开通常附加单元素末轴。
        centers (torch.Tensor): 可与 x 广播的中心。
        widths (torch.Tensor | None): 正标准差，在 coefficient=None 时使用。
        coefficient (torch.Tensor | float | None): 指数系数，提供时直接用于指数。
        normalization (float | None): 提供时将输出除以 normalization*widths，
            此时必须提供 widths。取 sqrt(2*pi) 得到标准高斯密度的归一化。

    Returns:
        torch.Tensor: 广播形状的高斯值。
    """
    delta = x - centers
    if coefficient is None:
        if widths is None:
            raise ValueError("Gaussian requires widths or coefficient")
        y = torch.exp(-0.5 * (delta / widths).square())
    else:
        y = torch.exp(coefficient * delta.square())
    if normalization is not None:
        if widths is None:
            raise ValueError("Normalized Gaussian requires widths")
        y = y / (normalization * widths)
    return y


def sinc(x: torch.Tensor) -> torch.Tensor:
    r"""求值 sin(x)/x 及其原点 Taylor 延拓。

    $$
     s(x)=1-\frac{x^2}{6}+\frac{x^4}{120}-\frac{x^6}{5040}+\frac{1}{362880}x^8\quad (|x|<0.1).
    $$

    其余位置使用直接比值。原点邻域的输入及混合导数通过多项式求得。

    Args:
        x (torch.Tensor): 任意形状的实输入。

    Returns:
        torch.Tensor: 同形状函数值，原点为一。
    """
    small = x.abs() < 0.1
    square = torch.where(small, x, torch.zeros_like(x)).square()
    series = 1 + square * (
        -1 / 6 + square * (1 / 120 + square * (-1 / 5040 + square / 362880))
    )
    denominator = torch.where(small, torch.ones_like(x), x)
    regular = torch.sin(x) / denominator
    return torch.where(small, series, regular)


def bessel(
    x: torch.Tensor,
    frequencies: torch.Tensor,
    *,
    amplitude: float = 1.0,
    zero_policy: str = "limit",
    pi: torch.Tensor | float = 3.141592653589793,
) -> torch.Tensor:
    r"""以角波数求值 Bessel 径向函数。

    $$
     B(x)=\frac{A}{x}\sin(\omega x).
    $$

    Args:
        x (torch.Tensor): 标量输入，可与波数末轴广播。
        frequencies (torch.Tensor): 输入单位倒数为单位的角波数。
        amplitude (float): 总振幅。
        zero_policy (str): limit 使用 sinc 内核的原点延拓，undefined 直接相除，
            torch_sinc 计算 A*omega*torch.sinc(omega*x/pi)。
        pi (torch.Tensor | float): torch_sinc 分支的固定归一化常数。

    Returns:
        torch.Tensor: 广播形状的径向值，limit 分支的原点值为 A*omega。
    """
    argument = frequencies * x
    if zero_policy == "torch_sinc":
        return amplitude * frequencies * torch.sinc(argument / pi)
    if zero_policy == "limit":
        return amplitude * frequencies * sinc(argument)
    if zero_policy == "undefined":
        return amplitude * torch.sin(argument) / x
    raise ValueError("Unknown Bessel zero policy")


def cosine_spline(
    x: torch.Tensor, lower: torch.Tensor, upper: torch.Tensor, frequency: float
) -> torch.Tensor:
    r"""在显式区间内求值余弦差的平方窗。

    $$
     w(x)=\frac{1}{4}[1-\cos(\omega(\operatorname{clip}(x,a,b)-a))]^2.
    $$

    Args:
        x (torch.Tensor): 与区间端点可广播的输入。
        lower (torch.Tensor): 区间下界 a。
        upper (torch.Tensor): 区间上界 b。
        frequency (float): 角频率，取 2*pi/(b-a) 时两端及区间外为零。

    Returns:
        torch.Tensor: 输入与端点广播后的窗值。
    """
    phase = frequency * (torch.clamp(x, min=lower, max=upper) - lower)
    return 0.25 * (1 - torch.cos(phase)).square()


def polynomial_cutoff(u: torch.Tensor, p: int | float) -> torch.Tensor:
    r"""计算无支持域掩码的 DimeNet 截断多项式。

    $$
     P_p(u)=1-\frac{1}{2}(p+1)(p+2)u^p+p(p+2)u^{p+1}
                  -\frac{1}{2}p(p+1)u^{p+2}.
    $$

    Args:
        u (torch.Tensor): 任意形状的归一化距离。
        p (int | float): 多项式指数。

    Returns:
        torch.Tensor: 与 u 同形状的多项式值。
    """
    return (
        1
        - ((p + 1) * (p + 2) / 2) * u**p
        + p * (p + 2) * u ** (p + 1)
        - (p * (p + 1) / 2) * u ** (p + 2)
    )


def xplor_cutoff(
    r: torch.Tensor, r_on: float, r_cut: float, *, truncate: bool = True
) -> torch.Tensor:
    r"""计算 XPLOR 分段开关及可选外侧截断。

    $$
     X(r)=\frac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3}.
    $$

    Args:
        r (torch.Tensor): 任意形状的距离。
        r_on (float): 内侧半径，r<r_on 时输出一。
        r_cut (float): 外侧半径。
        truncate (bool): True 时 r>=r_cut 输出零，False 时延拓外侧多项式。

    Returns:
        torch.Tensor: 与 r 同形状的开关值。
    """
    square = r.square()
    on2, cut2 = r_on**2, r_cut**2
    y = (cut2 - square).square() * (cut2 + 2 * square - 3 * on2) / (cut2 - on2) ** 3
    y = torch.where(r < r_on, torch.ones_like(y), y)
    return torch.where(r >= r_cut, torch.zeros_like(y), y) if truncate else y
