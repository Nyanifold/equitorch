"""带显式统计量与精度的共享球面归一化预设。"""

from __future__ import annotations

from dataclasses import dataclass
from contextlib import nullcontext
import math
import torch
from torch import nn

from ..irreps import SphericalLayout
from .scalar_network import ScalarLayerNorm
from ..core._layer_norm import scalar_layer_norm
from ..core._indexing import gather_axis, overwrite_axis
from ..core.normalization_kernels import (
    center_components,
    second_moment,
    fused_second_moment,
    inverse_rms,
)


@dataclass(frozen=True)
class NormalizationPolicy:
    r"""独立于统计分组和参数的数值执行选项。

    数学定义为

    $$
    \begin{gathered}
    y=\operatorname{cast}_{\rm out}\!\left(\gamma\odot\operatorname{Norm}_{\epsilon,\rm compute}(x)+\beta\right)
    \end{gathered}
    $$

    策略显式声明统计计算、仿射及恢复输入精度的顺序。该策略的恢复输入精度步骤位于仿射之后。

    Attributes:
        channels_first: 是否在系数统计矩之前先归约通道。
        fused_channels: 系数权重已包含 1/C，采用联合缩并。
        inverse: power、rsqrt 或 reciprocal_sqrt 逆平方根策略。
        affine_order: fused 计算 x*(inverse*weight)，sequential 计算
            (x*inverse)*weight，按各自参考浮点乘法顺序执行。
        compute_dtype: None 使用输入精度，parameter 使用当前模块精度，也可显式
            指定 torch 精度。
        restore_input_dtype: 仿射变换后是否恢复输入精度。
        disable_cpu_autocast: 是否保留显式关闭 CPU 自动混合精度的预设。
        epsilon_tensor: 以模块精度持久保存球面 RMS 的实际 epsilon，重载保留
            来源构造舍入与转换值。higher 的独立标量 LayerNorm 使用其标量 eps。
    """

    channels_first: bool = False
    fused_channels: bool = False
    inverse: str = "power"
    affine_order: str = "fused"
    compute_dtype: torch.dtype | str | None = None
    restore_input_dtype: bool = False
    disable_cpu_autocast: bool = False
    epsilon_tensor: bool = False


class SphericalNorm(nn.Module):
    r"""组合标量中心化、声明的二阶矩与逐阶仿射变换。

    数学定义为

    $$
    \begin{gathered}
    \widetilde x^{(l)}=x^{(l)}-\mathbf1_{l=0}\mu,\quad v=\sum_{l,m,c}a_{lm}(\widetilde x^{(l)}_{mc})^2,\quad y^{(l)}=\gamma_l\widetilde x^{(l)}(v+\epsilon)^{-\frac{1}{2}}+\mathbf1_{l=0}\beta
    \end{gathered}
    $$

    统计量按所选预设逐阶或整体归约，a 为实际固定统计权重。标量 LayerNorm 分支使用独立声明的统计量。

    Args:
        lmax: 最高角动量 L。
        num_channels: 独立通道数 C。
        mmax (int | None): 保留的最高阶数 M，None 在构造时选择完整 L。
        order (str): l_major、m_block 或 m_negative 系数存储。
        scope (str): degree 对各阶独立归一化，higher 对 l=0 使用 LayerNorm 并对
            l>0 共享 RMS，all 对全部系数共享 RMS。
        normalization (str): component 对分量求均值，norm 对分量求和。
        center_scalar (bool): 是否仅对全局 l=0 沿通道中心化。higher 使用独立标量
            LayerNorm，要求该选项开启。
        balance_degrees (bool): component 模式下是否使各保留阶等权贡献。
        affine (bool): 是否持有独立逐阶、逐通道权重及标量偏置。
        epsilon (float): 平方根内部稳定常数。
        policy (NormalizationPolicy | None): 显式参考运算与精度策略。
        statistics_persistent (bool): 固定系数权重是否进入 state_dict。
        affine_batch_shape (typing.Sequence[int]): 声明参数共享批次轴，例如 (F,) 表示
            各特征组独立权重，空元组表示在全部前导轴共享。
        dtype (torch.dtype | None): 参数与固定浮点缓冲区的构造精度。

    Shape: 形状
        输入输出为 (...,D,C)，系数遵循显式 SphericalLayout。参数为
        (*affine_batch_shape,L+1,C)，higher 为 L 个阶。统计量逐前导批次及特征组独立计算。
    """

    def __init__(
        self,
        lmax: int,
        num_channels: int,
        *,
        mmax=None,
        order="l_major",
        scope="all",
        normalization="component",
        center_scalar=True,
        balance_degrees=True,
        affine=True,
        epsilon=1e-5,
        policy=None,
        statistics_persistent=True,
        affine_batch_shape=(),
        dtype=None,
    ):
        super().__init__()
        self.layout = SphericalLayout(lmax, lmax if mmax is None else mmax, order=order)
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels < 1
        ):
            raise ValueError("num_channels must be a positive integer")
        if scope not in ("degree", "higher", "all") or normalization not in (
            "component",
            "norm",
        ):
            raise ValueError("Invalid normalization scope or coefficient normalization")
        if scope == "higher" and not center_scalar:
            raise ValueError(
                "higher scope includes a separate centered scalar LayerNorm"
            )
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.lmax, self.num_channels = lmax, num_channels
        self.scope, self.normalization, self.center_scalar = (
            scope,
            normalization,
            center_scalar,
        )
        self.balance_degrees, self.epsilon = balance_degrees, float(epsilon)
        self.policy = NormalizationPolicy() if policy is None else policy
        if self.policy.compute_dtype not in (
            None,
            "parameter",
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("Invalid floating computation dtype")
        if self.policy.affine_order not in (
            "fused",
            "sequential",
        ) or self.policy.inverse not in ("power", "rsqrt", "reciprocal_sqrt"):
            raise ValueError("Invalid normalization arithmetic policy")
        if self.policy.fused_channels and (
            scope != "all" or not balance_degrees or normalization != "component"
        ):
            raise ValueError(
                "Fused channel weights require all-scope degree-balanced component moments"
            )
        self.affine_batch_shape = tuple(affine_batch_shape)
        if any(
            isinstance(v, bool) or not isinstance(v, int) or v < 1
            for v in self.affine_batch_shape
        ):
            raise ValueError("affine_batch_shape must contain positive integers")
        if scope == "higher" and self.affine_batch_shape:
            raise ValueError(
                "Separate scalar LayerNorm has shared affine; focus affine requires all scope"
            )
        first = 1 if scope == "higher" else 0
        self.weight_shape = (*self.affine_batch_shape, lmax + 1 - first, num_channels)
        self.register_parameter(
            "weight",
            nn.Parameter(torch.ones(self.weight_shape, dtype=dtype))
            if affine
            else None,
        )
        self.register_parameter(
            "bias",
            nn.Parameter(
                torch.zeros(*self.affine_batch_shape, num_channels, dtype=dtype)
            )
            if affine and center_scalar and scope != "higher"
            else None,
        )
        self.scalar_norm = (
            ScalarLayerNorm(
                num_channels, eps=epsilon, elementwise_affine=affine, dtype=dtype
            )
            if scope == "higher"
            else None
        )
        degrees = [degree for degree, _, _ in self.layout.components]
        self.register_buffer(
            "degree_index",
            torch.tensor(
                [degree - first for degree in degrees[first:]], dtype=torch.long
            ),
            persistent=False,
        )
        weights = torch.zeros(self.layout.dim - first, 1, dtype=dtype)
        degree_count = lmax + 1 - first
        if degree_count:
            for degree in range(first, lmax + 1):
                count = 2 * min(degree, self.layout.mmax) + 1
                if self.policy.fused_channels:
                    value = 1.0 / (degree_count * num_channels) / count
                else:
                    value = 1.0 / count
                for index, label in enumerate(degrees[first:]):
                    if label == degree:
                        weights[index, 0] = value
            if not self.policy.fused_channels:
                weights = weights / degree_count
        self.register_buffer(
            "statistic_weights",
            weights
            if balance_degrees and scope != "degree" and normalization == "component"
            else None,
            persistent=statistics_persistent,
        )
        self.register_buffer(
            "_dtype_anchor", torch.empty(0, dtype=dtype), persistent=False
        )
        self.register_buffer(
            "epsilon_value",
            torch.tensor(epsilon, dtype=dtype) if self.policy.epsilon_tensor else None,
        )
        for degree in range(lmax + 1):
            self.register_buffer(
                f"degree_{degree}_indices",
                torch.tensor(
                    [i for i, label in enumerate(degrees) if label == degree],
                    dtype=torch.long,
                ),
                persistent=False,
            )

    @property
    def compute_dtype(self):
        r"""返回声明的有效浮点计算精度或 None。"""
        return (
            self._dtype_anchor.dtype
            if self.policy.compute_dtype == "parameter"
            else self.policy.compute_dtype
        )

    def _moment(self, feature, *, weights=None):
        mode = (
            "sum"
            if self.normalization == "norm"
            else (
                "weighted"
                if self.balance_degrees and self.scope != "degree"
                else "mean"
            )
        )
        if weights is not None and self.policy.compute_dtype is not None:
            weights = weights.to(dtype=feature.dtype, device=feature.device)
        if self.policy.fused_channels:
            return fused_second_moment(feature, weights)
        return second_moment(
            feature,
            reduction=mode,
            weights=weights,
            pool_channels=True,
            channels_first=self.policy.channels_first,
        )

    def _normalize(self, inputs):
        expected = (self.layout.dim, self.num_channels)
        if inputs.ndim < 2 or tuple(inputs.shape[-2:]) != expected:
            raise ValueError(
                f"Expected coefficient shape (...,{expected[0]},{expected[1]})"
            )
        if (
            self.affine_batch_shape
            and tuple(inputs.shape[-2 - len(self.affine_batch_shape) : -2])
            != self.affine_batch_shape
        ):
            raise ValueError(
                "Input focus/parameter axes differ from affine_batch_shape"
            )
        original_dtype = inputs.dtype
        dtype = self.compute_dtype
        feature = inputs if dtype is None else inputs.to(dtype=dtype)
        scalar = None
        if self.scalar_norm is not None:
            if dtype is None:
                scalar = self.scalar_norm(feature[..., :1, :])
            else:
                scalar = scalar_layer_norm(
                    feature[..., :1, :],
                    (self.num_channels,),
                    None
                    if self.scalar_norm.weight is None
                    else self.scalar_norm.weight.to(dtype=dtype),
                    None
                    if self.scalar_norm.bias is None
                    else self.scalar_norm.bias.to(dtype=dtype),
                    self.epsilon,
                )

        if self.center_scalar and scalar is None:
            feature = torch.cat(
                (center_components(feature[..., :1, :], (-1,)), feature[..., 1:, :]),
                dim=-2,
            )
        epsilon = self.epsilon if self.epsilon_value is None else self.epsilon_value
        if dtype is not None and isinstance(epsilon, torch.Tensor):
            epsilon = epsilon.to(dtype=dtype)
        if self.scope == "degree":
            inverses = []
            for degree in range(self.lmax + 1):
                value = gather_axis(
                    feature, getattr(self, f"degree_{degree}_indices"), dim=-2
                )
                inverses.append(
                    inverse_rms(
                        self._moment(value), epsilon, method=self.policy.inverse
                    )
                )
            inv = gather_axis(torch.cat(inverses, dim=-2), self.degree_index, dim=-2)
            output = feature
        else:
            output = feature[..., 1:, :] if self.scope == "higher" else feature
            if output.shape[-2] == 0:
                return (
                    scalar.to(dtype=original_dtype)
                    if self.policy.restore_input_dtype
                    else scalar
                )
            inv = inverse_rms(
                self._moment(output, weights=self.statistic_weights),
                epsilon,
                method=self.policy.inverse,
            )
        expanded = (
            gather_axis(self.weight, self.degree_index, dim=-2)
            if self.weight is not None
            else None
        )
        if expanded is not None and self.policy.affine_order == "fused":
            output = output * (inv * expanded)
        else:
            output = output * inv
            if expanded is not None:
                output = output * expanded
        if scalar is not None:
            output = torch.cat((scalar, output), dim=-2)
        elif self.bias is not None:
            output = torch.cat(
                (output[..., :1, :] + self.bias.unsqueeze(-2), output[..., 1:, :]),
                dim=-2,
            )
        return (
            output.to(dtype=original_dtype)
            if self.policy.restore_input_dtype
            else output
        )

    @torch.autocast("cuda", enabled=False)
    def forward(self, inputs):
        r"""严格应用声明的统计与运算预设。"""
        context = (
            torch.autocast("cpu", enabled=False)
            if self.policy.disable_cpu_autocast
            else nullcontext()
        )
        with context:
            return self._normalize(inputs)


class ScalarNorm(nn.Module):
    r"""按明确计算与仿射类型转换顺序组合共享标量 RMS。

    数学定义为

    $$
    \begin{gathered}
    y_c=\frac{\gamma_c\,x_c}{\sqrt{\frac{1}{C}\sum_{c^\prime}x_{c^\prime}^2+\epsilon}}
    \end{gathered}
    $$

    Args:
        num_channels (int): 末尾标量特征宽度 C。
        epsilon (float): 平方根内部稳定常数。
        compute_dtype (torch.dtype | str | None): None、parameter 或显式 torch 计算精度。
        cast_before_affine (bool): 与内部权重相乘前是否恢复输入精度。
        restore_input_dtype (bool): 仿射后是否恢复原输入精度。
        epsilon_as_tensor (bool): 是否以参数精度持久保存 epsilon，保留来源构造
            舍入及设备、精度迁移和检查点重载后的值。
        affine_batch_shape (typing.Sequence[int]): 独立参数轴，例如特征组 F。
        dtype (torch.dtype | None): 缩放参数与持久 epsilon 的构造精度。

    Shape:
        输入输出均为 (...,C)，独立参数轴须与输入紧邻通道轴的形状匹配。
    """

    def __init__(
        self,
        num_channels,
        *,
        epsilon=1e-5,
        compute_dtype=None,
        cast_before_affine=False,
        restore_input_dtype=False,
        affine_batch_shape=(),
        dtype=None,
        epsilon_as_tensor=False,
    ):
        super().__init__()
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels < 1
        ):
            raise ValueError("num_channels must be a positive integer")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        if compute_dtype not in (
            None,
            "parameter",
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("Invalid floating computation dtype")
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in affine_batch_shape
        ):
            raise ValueError("affine_batch_shape must contain positive integers")
        self.num_channels = num_channels
        self.epsilon = epsilon
        self.compute_dtype = compute_dtype
        self.affine_batch_shape = tuple(affine_batch_shape)
        self.cast_before_affine, self.restore_input_dtype = (
            cast_before_affine,
            restore_input_dtype,
        )
        self.weight = nn.Parameter(
            torch.ones(*affine_batch_shape, num_channels, dtype=dtype)
        )
        self.register_buffer(
            "epsilon_value",
            torch.tensor(epsilon, dtype=dtype) if epsilon_as_tensor else None,
        )

    @torch.autocast("cuda", enabled=False)
    def forward(self, x):
        r"""归一化标量通道，各前导特征组轴按声明独立处理。"""
        if x.ndim < 1 or x.shape[-1] != self.num_channels:
            raise ValueError("Invalid scalar channel dimension")
        if (
            self.affine_batch_shape
            and tuple(x.shape[-1 - len(self.affine_batch_shape) : -1])
            != self.affine_batch_shape
        ):
            raise ValueError(
                "Input focus/parameter axes differ from affine_batch_shape"
            )
        original = x.dtype
        dtype = (
            self.weight.dtype
            if self.compute_dtype == "parameter"
            else self.compute_dtype
        )
        value = x if dtype is None else x.to(dtype=dtype)
        epsilon = (
            self.epsilon if self.epsilon_value is None else self.epsilon_value.to(value)
        )
        value = value * inverse_rms(value.square().mean(dim=-1, keepdim=True), epsilon)
        if self.cast_before_affine:
            value = value.to(dtype=original)
        value = value * self.weight
        return value.to(dtype=original) if self.restore_input_dtype else value


class IrrepsRMSNorm(nn.Module):
    r"""组合任意表示的加权 RMS、标量中心化与逐副本仿射变换。

    数学定义为

    $$
    \begin{gathered}
    v=\sum_{a,m,c}w_{amc}\widetilde x_{amc}^2,\qquad y_{amc}=\gamma_{ac}\frac{\widetilde x_{amc}}{\sqrt{v+\epsilon}}+\mathbf1_{l_a=0,\ p_a\ne-1}\beta_{ac}
    \end{gathered}
    $$

    Args:
        irreps (equitorch.irreps.Irreps | equitorch.irreps.ChanneledIrreps | str | tuple): 普通扁平或显式带通道规范表示。
        center_scalar (bool): 是否仅对 O(3) 偶标量或 SO(3) 标量沿副本与通道中心化。
        coefficient_weights (torch.Tensor | None): 固定统计权重 (D,C)。None 对各规范
            块赋权 1/((L+1)*dim(ir)*multiplicity*C)，不同宇称块独立保留。
        affine (bool): 是否持有逐副本、逐通道缩放与标量偏置。
        epsilon (float): 二阶矩加性稳定常数。

    Shape: 形状
        普通特征为 (...,D)，带通道特征为 (...,D,C)。学习权重为
        (num_copies,C)，偏置为 (num_scalar_copies,C)，各前导特征组轴独立处理。
        固定统计权重进入 state_dict，以在精度迁移中保留实际检查点舍入。

    Note:
        显式权重已含通道归约尺度，模块直接求加权和。保持旋转不变性要求每份
        副本和通道内的所有 m 分量使用同一权重，此条件由调用方保证。
    """

    def __init__(
        self,
        irreps,
        *,
        center_scalar=True,
        coefficient_weights=None,
        affine=True,
        epsilon=1e-5,
    ):
        super().__init__()
        from ..irreps import IrrepsLayout

        self.layout = IrrepsLayout(irreps)
        if not self.layout.blocks:
            raise ValueError("RMS representations must be nonempty")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.center_scalar, self.epsilon = center_scalar, float(epsilon)
        C = self.layout.channels
        scalar_indices = []
        weights = torch.zeros(self.layout.dim, C)
        L = max(block.irrep.l for block in self.layout.blocks)
        for block in self.layout.blocks:
            if block.irrep.l == 0 and block.irrep.p in (None, 1):
                scalar_indices.extend(range(block.start, block.stop))
            weights[block.start : block.stop] = (
                1.0 / block.irrep.dim / block.multiplicity / C
            )
        weights = weights / (L + 1)
        if coefficient_weights is not None:
            weights = torch.as_tensor(coefficient_weights).detach().clone()
            if weights.shape != (self.layout.dim, C):
                raise ValueError("Explicit coefficient weights have wrong shape")
        if not torch.isfinite(weights).all() or (weights < 0).any():
            raise ValueError("Moment weights must be finite and nonnegative")
        self.register_buffer("coefficient_weights", weights)
        self.register_buffer(
            "copy_indices",
            torch.tensor(self.layout.component_copies, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "scalar_indices",
            torch.tensor(scalar_indices, dtype=torch.long),
            persistent=False,
        )
        self.weight = (
            nn.Parameter(torch.ones(self.layout.num_copies, C)) if affine else None
        )
        self.bias = (
            nn.Parameter(torch.zeros(len(scalar_indices), C))
            if affine and center_scalar
            else None
        )

    def forward(self, x):
        r"""使用声明的固定统计归约范围归一化系数。"""
        from ..core.normalization_kernels import weighted_second_moment

        self.layout.validate(x)
        value = x if self.layout.channeled else x.unsqueeze(-1)
        if self.center_scalar:
            scalars = gather_axis(value, self.scalar_indices, dim=-2)
            # Empty scalar selections have no centering operation or NaN mean.
            if self.scalar_indices.numel():
                scalars = center_components(scalars, (-2, -1))
                value = overwrite_axis(value, self.scalar_indices, scalars, dim=-2)
        inv = inverse_rms(
            weighted_second_moment(value, self.coefficient_weights),
            self.epsilon,
            method="power",
        )
        if self.weight is not None:
            inv = inv * gather_axis(self.weight, self.copy_indices, dim=-2)
        value = value * inv
        if self.bias is not None:
            scalar = gather_axis(value, self.scalar_indices, dim=-2) + self.bias
            value = overwrite_axis(value, self.scalar_indices, scalar, dim=-2)
        return value if self.layout.channeled else value.squeeze(-1)
