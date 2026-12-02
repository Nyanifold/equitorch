r"""径向基、标量包络与平滑距离映射。

所有模块将距离视为旋转不变量。RadialBasis 追加基函数轴，截断和开关
保留输入形状。ExponentialBernsteinRadialBasis 将指数 Bernstein 展开与
紧支撑包络组合，其他基函数和包络可由 RadialFeatures 相乘。
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from .radial_functions import bessel, gaussian, polynomial_cutoff, xplor_cutoff


# ---------------------------------------------------------------------------
# C15 RadialBasis
# ---------------------------------------------------------------------------


class RadialBasis(nn.Module):
    r"""将实标量输入展开为参数化径向基。

    设 $u=ar+b$。Bessel、高斯与 Chebyshev 基分别为

    $$
     B_n(u)=A\frac{1}{u}\left(\sin(\omega_nu)\right),\qquad
     G_n(u)=\exp[-\frac{(u-\mu_n)^2}{2\sigma_n^2}],\qquad
     C_n(u)=T_{n+n_0}(u).
    $$

    Bessel 在原点的求值策略由 `zero_policy` 声明。高斯可直接保存
    固定指数系数，Chebyshev 由递推式求值。模块完整保留输入轴。

    Args:
        num_basis (int): 正基函数数量。
        r_cut (float): 正的有限半径，用于初始化中心、频率和默认缩放。
        kind (str): bessel_sin、bessel_sinc、gaussian 或 chebyshev。
        trainable (bool): 是否学习 Bessel 频率、高斯中心或 Chebyshev 缩放。
        input_scale (float | None): 输入仿射缩放，Chebyshev 默认 2/r_cut，其余为 1。
        input_shift (float | None): 输入仿射偏移，Chebyshev 默认 -1，其余为 0。
        gaussian_width (float | torch.Tensor | None): 正的共享标准差或逐基标准差，
            默认 r_cut/num_basis。
        order_start (int): 非负 Chebyshev 起始阶数，输出连续 num_basis 阶。
        amplitude (float | None): Bessel 振幅，bessel_sin 默认 sqrt(2/r_cut)，
            bessel_sinc 默认 r_cut/pi。两者的初始角波数均为 n*pi/r_cut。
        zero_policy (str): limit 采用局部 Taylor 延拓，undefined 直接相除，
            torch_sinc 调用 PyTorch 归一化 sinc。
        bessel_pi (torch.Tensor | None): torch_sinc 专用的固定正标量浮点张量，
            作为持久缓冲区保存。
        trainable_width (bool | None): 高斯宽度的可训练性，None 跟随 trainable。
            学习宽度使用 log_sigma 参数。
        gaussian_coefficient (torch.Tensor | None): 固定的负指数系数，形状 () 或
            (num_basis,)，与 gaussian_width 及可学习宽度互斥。

    Shape:
        输入 (...)，输出 (...,num_basis)。输入 (E,1) 对应输出 (E,1,num_basis)。

    Note:
        本模块直接在仿射输入上求值。距离支持域与外部包络由调用方声明。
        固定频率、高斯中心及逐基固定指数系数为持久缓冲区。固定的共享高斯
        宽度转换为 Python 指数系数，固定 Chebyshev 缩放也保存为 Python 数值。
    """

    def __init__(
        self,
        num_basis: int,
        r_cut: float = 5.0,
        kind: str = "bessel_sin",
        trainable: bool = False,
        *,
        input_scale: float | None = None,
        input_shift: float | None = None,
        gaussian_width: float | torch.Tensor | None = None,
        order_start: int = 0,
        amplitude: float | None = None,
        zero_policy: str = "limit",
        bessel_pi: torch.Tensor | None = None,
        trainable_width: bool | None = None,
        gaussian_coefficient: torch.Tensor | None = None,
    ):
        super().__init__()
        if (
            isinstance(num_basis, bool)
            or not isinstance(num_basis, int)
            or num_basis < 1
        ):
            raise ValueError("num_basis must be a positive integer")
        if not math.isfinite(r_cut) or r_cut <= 0:
            raise ValueError("r_cut must be positive and finite")
        if (
            isinstance(order_start, bool)
            or not isinstance(order_start, int)
            or order_start < 0
        ):
            raise ValueError("order_start must be a nonnegative integer")
        if zero_policy not in ("limit", "undefined", "torch_sinc"):
            raise ValueError("Unknown Bessel zero policy")
        if trainable_width is not None and not isinstance(trainable_width, bool):
            raise ValueError("trainable_width must be bool or None")
        if trainable_width is not None and kind != "gaussian":
            raise ValueError("trainable_width is only defined for Gaussian bases")
        if gaussian_coefficient is not None and kind != "gaussian":
            raise ValueError("gaussian_coefficient requires a Gaussian basis")
        if bessel_pi is not None and (
            kind not in ("bessel_sin", "bessel_sinc") or zero_policy != "torch_sinc"
        ):
            raise ValueError("bessel_pi requires a torch_sinc Bessel basis")
        self.num_basis, self.r_cut, self.kind = num_basis, float(r_cut), kind
        self.trainable, self.order_start, self.zero_policy = (
            trainable,
            order_start,
            zero_policy,
        )
        self.input_scale = float(
            input_scale
            if input_scale is not None
            else (2 / r_cut if kind == "chebyshev" else 1)
        )
        self.input_shift = float(
            input_shift
            if input_shift is not None
            else (-1 if kind == "chebyshev" else 0)
        )
        self.amplitude = float(
            amplitude
            if amplitude is not None
            else (r_cut / math.pi if kind == "bessel_sinc" else math.sqrt(2 / r_cut))
        )
        if kind in ("bessel_sin", "bessel_sinc"):
            if bessel_pi is not None:
                if (
                    not isinstance(bessel_pi, torch.Tensor)
                    or bessel_pi.ndim != 0
                    or not bessel_pi.is_floating_point()
                    or bessel_pi.requires_grad
                    or not torch.isfinite(bessel_pi)
                    or bessel_pi <= 0
                ):
                    raise ValueError("bessel_pi must be a fixed positive finite scalar")
                self.register_buffer("bessel_pi", bessel_pi.detach().clone())
            else:
                self.bessel_pi = math.pi
            value = torch.arange(1, num_basis + 1, dtype=torch.get_default_dtype()) * (
                math.pi / r_cut
            )
            if trainable:
                self.frequencies = nn.Parameter(value)
            else:
                self.register_buffer("frequencies", value)
        elif kind == "gaussian":
            learn_width = trainable if trainable_width is None else trainable_width
            if gaussian_coefficient is not None and (
                learn_width or gaussian_width is not None
            ):
                raise ValueError("Fixed coefficients exclude widths/learned widths")
            centers = torch.linspace(0, r_cut, num_basis)
            width = r_cut / num_basis if gaussian_width is None else gaussian_width
            width_tensor = torch.as_tensor(width, dtype=centers.dtype)
            if (
                width_tensor.numel() not in (1, num_basis)
                or not torch.isfinite(width_tensor).all()
                or (width_tensor <= 0).any()
            ):
                raise ValueError(
                    "gaussian_width must be positive, finite, scalar or per-basis"
                )
            if trainable:
                self.centers = nn.Parameter(centers)
            else:
                self.register_buffer("centers", centers)
            if learn_width:
                self.log_sigma = nn.Parameter(width_tensor.reshape(-1).log())
            else:
                if gaussian_coefficient is not None:
                    value = gaussian_coefficient
                    if (
                        not isinstance(value, torch.Tensor)
                        or value.shape not in (torch.Size([]), torch.Size([num_basis]))
                        or not value.is_floating_point()
                        or value.requires_grad
                        or not torch.isfinite(value).all()
                        or (value >= 0).any()
                    ):
                        raise ValueError(
                            "Gaussian coefficient must be fixed, finite and negative"
                        )
                    self.register_buffer("coefficient", value.detach().clone())
                elif width_tensor.numel() == 1:
                    self.coefficient = -0.5 / float(width) ** 2
                else:
                    self.register_buffer(
                        "coefficient", -0.5 / width_tensor.reshape(-1).square()
                    )
        elif kind == "chebyshev":
            value = torch.tensor(self.input_scale)
            if trainable:
                self.scale = nn.Parameter(value)
            else:
                # A fixed Python scale avoids dtype round trips for constants.
                self.scale = self.input_scale
        else:
            raise ValueError(f"Unknown basis kind: {kind}")

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""展开标量输入并追加基函数轴。"""
        if self.kind == "chebyshev":
            x = r * self.scale + self.input_shift
            previous, current = torch.ones_like(x), x
            orders = [previous]
            stop = self.order_start + self.num_basis
            if stop > 1:
                orders.append(current)
            for _ in range(2, stop):
                previous, current = current, 2 * x * current - previous
                orders.append(current)
            return torch.stack(orders[self.order_start : stop], dim=-1)
        x = (r * self.input_scale + self.input_shift).unsqueeze(-1)
        if self.kind in ("bessel_sin", "bessel_sinc"):
            return bessel(
                x,
                self.frequencies,
                amplitude=self.amplitude,
                zero_policy=self.zero_policy,
                pi=self.bessel_pi,
            )
        if hasattr(self, "log_sigma"):
            return gaussian(x, self.centers, widths=self.log_sigma.exp())
        return gaussian(x, self.centers, coefficient=self.coefficient)


# ---------------------------------------------------------------------------
# C16 Cutoff —— 纯边权重函数（距离 → 权重，标量→标量，任意形状）
# ---------------------------------------------------------------------------


class ExponentialBernsteinRadialBasis(nn.Module):
    r"""带光滑截断的指数 Bernstein 径向基。

    数学定义为

    $$
    \begin{gathered}
    B_n(r)=f_{\mathrm{cut}}(r){K\choose n}e^{-\alpha(K-n)r}(1-e^{-\alpha r})^n,\quad f_{\mathrm{cut}}(r)=\begin{cases}e^{-\frac{r^2}{r_c^2-r^2}},&r<r_c,\\0,&r\ge r_c.\end{cases}
    \end{gathered}
    $$

    K=num_basis-1，alpha 按配置固定为 1 或由 softplus 参数化。

    Args:
        num_basis (int): 基函数个数。
        cutoff (float): 正截断半径。
        initial_alpha (float): softplus 参数的初始正值。
        fixed_alpha (bool): True 使用固定 alpha=1，并保留参数坐标。

    Shape:
        输入 (...)，输出 (...,num_basis)，距离轴完整保留。
    """

    def __init__(self, num_basis, cutoff, initial_alpha=0.5, fixed_alpha=True):
        super().__init__()
        if (
            type(num_basis) is not int
            or num_basis < 1
            or not math.isfinite(cutoff)
            or not math.isfinite(initial_alpha)
            or type(fixed_alpha) is not bool
            or cutoff <= 0
            or initial_alpha <= 0
        ):
            raise ValueError("Bernstein basis requires positive size, radius and alpha")
        self.num_basis, self.fixed_alpha = num_basis, fixed_alpha
        logfactorial = torch.zeros(num_basis, dtype=torch.float64)
        if num_basis > 2:
            logfactorial[2:] = (
                torch.arange(2, num_basis, dtype=torch.float64).log().cumsum(0)
            )
        v = torch.arange(num_basis, dtype=torch.float64)
        n = num_basis - 1 - v
        logc = logfactorial[-1] - logfactorial[v.long()] - logfactorial[n.long()]
        for name, value in (
            ("cutoff", torch.tensor(cutoff)),
            ("logc", logc),
            ("n", n),
            ("v", v),
        ):
            self.register_buffer(name, value.float())
        self._alpha = nn.Parameter(
            torch.tensor(
                initial_alpha + math.log(-math.expm1(-initial_alpha)),
                dtype=torch.float32,
            )
        )

    def forward(self, r):
        """求值基函数及 C∞ 截断。

        Args:
            r (torch.Tensor): 正距离，或保留空域形状的空张量。

        Returns:
            torch.Tensor: 末尾增加基函数轴的编码。
        """
        alpha = 1 if self.fixed_alpha else torch.nn.functional.softplus(self._alpha)
        x = -alpha * r.unsqueeze(-1)
        values = self.logc + self.n * x + self.v * torch.log(-torch.expm1(x))
        active = r < self.cutoff
        safe_r = torch.where(active, r, torch.zeros_like(r))
        envelope = torch.where(
            active,
            torch.exp(
                -safe_r.square() / ((self.cutoff - safe_r) * (self.cutoff + safe_r))
            ),
            torch.zeros_like(r),
        )
        return envelope.unsqueeze(-1) * values.exp()


class _CutoffBase(nn.Module):
    r"""标量距离截断的半径验证与归一化基类。

    Args:
        r_max (float): 正的有限截断半径。

    Note:
        子类声明具体多项式、开关及半径外行为，前向返回与距离同形的标量权重。
    """

    def __init__(self, r_max: float = 5.0):
        super().__init__()
        if not math.isfinite(r_max) or r_max <= 0:
            raise ValueError("r_max must be positive and finite")
        self.r_max = float(r_max)

    def _u(self, r: torch.Tensor) -> torch.Tensor:
        """归一化距离 u = r / r_max（clamp ≤ 1 → r ≥ r_max 处权重 0）。"""
        return (r / self.r_max).clamp(max=1.0)


class PolynomialCutoff(_CutoffBase):
    r"""DimeNet 多项式截断（NequIP/Allegro/MACE/GGNN/EV 共用，默认 p=6）。

    $$
    f(u) = 1 - \frac{1}{2}\left((p+1)(p+2)\right) u^p + p(p+2) u^{p+1}
           - \frac{1}{2}\left(p(p+1)\right) u^{p+2}, \quad u = \frac{r}{r_{\max}}
    $$

    Args:
        r_max: 截断半径（归一化基准，`r_max` 处权重 0）。
        p: 多项式指数，默认为 6。
        truncate (bool): True 时在 r>=r_max 返回零，False 时计算整个多项式。
    """

    def __init__(self, r_max: float = 5.0, p: int = 6, *, truncate: bool = True):
        super().__init__(r_max)
        if isinstance(p, bool) or not isinstance(p, int) or p < 1:
            raise ValueError("p must be a positive integer")
        self.p, self.truncate = p, truncate

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""计算与标量输入形状相同的截断权重。"""
        u = self._u(r) if self.truncate else r / self.r_max
        y = polynomial_cutoff(u, self.p)
        return (
            torch.where(r < self.r_max, y, torch.zeros_like(y)) if self.truncate else y
        )


class C3Cutoff(_CutoffBase):
    r"""在 r_max 处具有三阶连续导数的多项式截断。

    数学定义为

    $$
    \begin{gathered}
     f(r)=\mathbf1_{u<1}[1+a u^p+b u^{p+1}+c u^{p+2}+d u^{p+3}],\\
     u=\operatorname{clip}(\frac{r}{r_c},0,1),\\
     a=-\frac{1}{6}\left((p+1)(p+2)(p+3)\right),\quad b=\frac{1}{2}\left(p(p+2)(p+3)\right),\\
     c=-\frac{1}{2}\left(p(p+1)(p+3)\right),\quad d=\frac{1}{6}\left(p(p+1)(p+2)\right).
    \end{gathered}
    $$

    Args:
        r_max: 正截断半径。
        p: 正指数，默认为 5，SeZM 径向模块默认使用 7。
        dtype (torch.dtype | None): 持久半径与系数张量的可选构造精度。
            None 使用 Python 常量，张量常量在检查点及精度迁移中保留来源构造舍入。

    Shape: 形状
        任意形状标量输入 (...) 返回同形状权重。负距离截为零，r>=r_max 时精确返回零。
    """

    def __init__(self, r_max: float = 5.0, p: int = 5, *, dtype=None):
        super().__init__(r_max)
        if isinstance(p, bool) or not isinstance(p, int) or p < 1:
            raise ValueError("p must be a positive integer")
        self.p = p
        self.coefficients = (
            -(p + 1) * (p + 2) * (p + 3) / 6,
            p * (p + 2) * (p + 3) / 2,
            -p * (p + 1) * (p + 3) / 2,
            p * (p + 1) * (p + 2) / 6,
        )
        if dtype is not None:
            if not dtype.is_floating_point:
                raise ValueError("Cutoff constants require a floating dtype")
            self.register_buffer("radius_value", torch.tensor(r_max, dtype=dtype))
            for name, value in zip(
                ("coeff_a", "coeff_b", "coeff_c", "coeff_d"), self.coefficients
            ):
                self.register_buffer(name, torch.tensor(value, dtype=dtype))

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""在标量距离上计算 C3 包络。"""
        tensor_constants = hasattr(self, "radius_value")
        u = (r / (self.radius_value if tensor_constants else self.r_max)).clamp(0, 1)
        a, b, c, d = (
            (self.coeff_a, self.coeff_b, self.coeff_c, self.coeff_d)
            if tensor_constants
            else self.coefficients
        )
        y = 1 + u**self.p * (a + u * (b + u * (c + u * d)))
        return y * (u < 1).to(r.dtype)


class CosineCutoff(_CutoffBase):
    r"""在上截断半径外恒为零的余弦包络。

    $$
     f(r)=\frac{1}{2}[1+\cos(\pi\min(\frac{r}{r_c},1))].
    $$

    Args:
        r_max (float): 正的有限截断半径。

    Shape:
        输入和输出均为 (...)。

    Note:
        在非负距离域，包络在截断处具有连续一阶导数。负输入直接代入余弦。
    """

    def __init__(self, r_max: float = 5.0):
        super().__init__(r_max)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""计算与标量输入形状相同的截断权重。"""
        u = self._u(r)
        return 0.5 * (1 + torch.cos(math.pi * u))


class XPLORCutoff(nn.Module):
    r"""XPLOR 开关，在 r_on 以下为常数，可选在 r_cut 之外置零。

    数学定义为

    $$
    \begin{gathered}
    f(r)=\begin{cases}1,&r\le r_{\rm on},\\ \dfrac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{\rm on}^2)}{(r_c^2-r_{\rm on}^2)^3},&r_{\rm on}<r<r_c,\\0,&r\ge r_c.\end{cases}
    \end{gathered}
    $$

    该分段式对应 truncate=True。关闭截断时保留中间多项式的延拓。

    Args:
        r_on: 非负起始半径，须小于 r_cut。
        r_cut: 正截断半径。
        truncate: 是否对支撑域外加掩码。False 保留参考多项式在邻居表范围外的原始取值。
    """

    def __init__(self, r_on: float, r_cut: float, *, truncate: bool = True):
        super().__init__()
        if not (math.isfinite(r_on) and math.isfinite(r_cut) and 0 <= r_on < r_cut):
            raise ValueError("Require finite 0 <= r_on < r_cut")
        self.r_on, self.r_cut, self.truncate = r_on, r_cut, truncate

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""返回与输入同形状的标量开关权重。"""
        return xplor_cutoff(r, self.r_on, self.r_cut, truncate=self.truncate)


class InnerClamp(nn.Module):
    r"""C3 连续距离映射，r<=r_inner 时冻结，在 r_outer 处平滑接回恒等映射。

    数学定义为

    $$
    \begin{gathered}
    \widetilde r=\begin{cases}r_{\rm in}+(r_{\rm out}-r_{\rm in})(20t^4-45t^5+36t^6-10t^7),&r<r_{\rm out},\\r,&r\ge r_{\rm out},\end{cases}\\t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right)
    \end{gathered}
    $$

    Args:
        r_inner: 正冻结半径。
        r_outer: 大于 r_inner 的正外部半径。
    """

    def __init__(self, r_inner: float, r_outer: float):
        super().__init__()
        if not (
            math.isfinite(r_inner) and math.isfinite(r_outer) and 0 < r_inner < r_outer
        ):
            raise ValueError("Require finite 0 < r_inner < r_outer")
        self.r_inner, self.r_outer = float(r_inner), float(r_outer)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""应用七次 Hermite 距离映射并保留输入形状。"""
        t = ((r - self.r_inner) / (self.r_outer - self.r_inner)).clamp(0, 1)
        h = t**4 * (20 + t * (-45 + t * (36 - 10 * t)))
        return torch.where(
            r >= self.r_outer, r, self.r_inner + (self.r_outer - self.r_inner) * h
        )


class BridgingSwitch(InnerClamp):
    r"""C3 连续标量置信度，在冻结区为零，超过 r_outer 后为一。

    数学定义为

    $$
    \begin{gathered}
    s(r)=35t^4-84t^5+70t^6-20t^7,\qquad t=\operatorname{clip}\!\left(\frac{r-r_{\rm in}}{r_{\rm out}-r_{\rm in}},0,1\right)
    \end{gathered}
    $$

    Args:
        r_inner: 正冻结半径。
        r_outer: 大于 r_inner 的正外部半径。
    """

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""返回与输入同形状的逐元素标量开关。

        Args:
            r (torch.Tensor): 标量距离，形状任意。

        Returns:
            torch.Tensor: 同形状权重，内冻结区为零，外部为一。
        """
        t = ((r - self.r_inner) / (self.r_outer - self.r_inner)).clamp(0, 1)
        value = t**4 * (35 + t * (-84 + t * (70 - 20 * t)))
        return torch.where(
            r <= self.r_inner,
            torch.zeros_like(value),
            torch.where(r >= self.r_outer, torch.ones_like(value), value),
        )
