"""具有独立特征组、坐标架和通道轴的多项式网格网络。"""

import torch
from torch import nn

from .grid import FocusFrameProjection
from .linears import DegreeChannelLinear
from .scalars import GroupedScalarLinear
from .gating import spherical_tensor_gate
from ..core.activations import SwiGLU


class PolynomialGridNetwork(nn.Module):
    r"""组合二次网格乘积、不变标量路由与门控。

    数学定义为

    $$
    \begin{gathered}
    p=s(x_A)\oplus s(x_B),\\u,v=\operatorname{branches}(x_A,x_B),\\z=L_{\rm out}B[(Au)\odot(Av)],\\y=\mathcal R\!\left(\operatorname{Gate}(z,\sigma(W_gp))+\operatorname{Lift}_0\phi(p)\right)
    \end{gathered}
    $$

    self 模式将输入分成 x_A、x_B 两半，cross 模式采用 query/context。product 直接使用两分支，mlp/self 的两个投影均消费拼接输入。branch 以 softmax 对网格乘积分支求和。R 表示声明的框架收缩与残差缩放。

    Args:
        projection (equitorch.core.GridProjection): 显式布局的球面或 SO(3) 坐标系投影。
        channels (int): 每个坐标系的通道宽度 C。
        num_focus (int): 独立特征组数 F。
        mode (str): self 将一个输入拆分为左右操作数，cross 接收两个输入，
            并可选展开和缩并坐标系。
        operation (str): product、mlp 或 branch 二次组合。
        branches (int): 不变标量路由的乘积分支数。
        expand_frames (bool): cross 模式是否应用逐阶坐标系展开与缩并。
        scalar_bias (bool): 逐特征组标量门生成器是否带偏置。
        residual_scale (float | torch.Tensor | None): 可转换为单个实数的初始缩放，
            生成逐特征组与输出通道的参数，
            在系数分量间共享，坐标系缩并后由纯 Gate 应用，允许任意符号。
        dtype (torch.dtype | None): 学习参数精度，None 跟随投影矩阵。
        trainable (bool): 学习参数是否计算梯度。

    Shape: 形状
        规范系数 (...,D,F,K*C)。self 输入末尾为 2*K*C，cross 为 K*C，
        expand_frames=True 时为 C。输出为 K*C，启用坐标系缩并时为 C。
        外部布局和轴拆分由调用方显式准备。

    Note: 说明
        仅平凡 l=0,k=0 标量输入 SwiGLU、sigmoid 和 softmax。网格场采用通道
        线性映射与二次乘积，有限求积须覆盖乘积带宽，截断 M 场只满足局部 SO(2) 契约。
    """

    def __init__(
        self,
        projection,
        channels,
        num_focus,
        *,
        mode="self",
        operation="product",
        branches=1,
        expand_frames=False,
        scalar_bias=False,
        residual_scale=None,
        dtype=None,
        trainable=True,
    ):
        super().__init__()
        if mode not in ("self", "cross") or operation not in (
            "product",
            "mlp",
            "branch",
        ):
            raise ValueError("Unknown polynomial grid combination")
        if expand_frames and mode != "cross":
            raise ValueError("Frame expansion requires cross mode")
        if isinstance(branches, bool) or not isinstance(branches, int) or branches < 1:
            raise ValueError("Branch count must be positive integer")
        spherical = getattr(projection.layout, "spherical", None)
        # S2 layout.spherical is a SphericalLayout; SO3 layout.spherical is a grid layout.
        if hasattr(spherical, "spherical"):
            spherical = spherical.spherical
        if spherical is None or spherical.components[0] != (0, 0, 0):
            raise ValueError(
                "Polynomial scalar routing requires the leading trivial scalar"
            )
        if tuple((mul, ir.l) for mul, ir in projection.layout.irreps) != tuple(
            (1, degree) for degree in range(spherical.lmax + 1)
        ):
            raise ValueError(
                "Polynomial grid network requires one copy per degree 0..L"
            )
        self.channels, self.num_focus = channels, num_focus
        self.mode, self.operation, self.branches = mode, operation, branches
        self.num_frames = getattr(projection.layout, "num_frames", 1)
        self.expanded_channels = self.num_frames * channels
        self.hidden_channels = (
            2 * channels
            if operation == "mlp"
            else branches * channels
            if operation == "branch"
            else channels
        )
        self.projection = FocusFrameProjection(
            projection, num_focus, channels, channel_widths=(self.hidden_channels,)
        )
        dtype = projection.to_grid_mat.dtype if dtype is None else dtype
        self.scalar_gate = GroupedScalarLinear(
            num_focus,
            2 * channels,
            channels,
            bias=scalar_bias,
            dtype=dtype,
            trainable=trainable,
        )
        self.scalar_activation = SwiGLU()
        self.gate = spherical_tensor_gate(
            spherical.lmax,
            spherical.mmax,
            self.expanded_channels,
            order=spherical.order,
        )
        self.frame_expand = self.frame_contract = None
        if expand_frames:
            self.frame_expand = DegreeChannelLinear(
                spherical,
                channels,
                self.expanded_channels,
                dtype=dtype,
                trainable=trainable,
            )
            self.frame_contract = DegreeChannelLinear(
                spherical,
                self.expanded_channels,
                channels,
                dtype=dtype,
                trainable=trainable,
            )
        if operation != "product":
            input_channels = (
                2 * channels if mode == "self" and operation == "mlp" else channels
            )
            self.left_proj = nn.Linear(
                input_channels, self.hidden_channels, bias=False, dtype=dtype
            )
            self.right_proj = nn.Linear(
                input_channels, self.hidden_channels, bias=False, dtype=dtype
            )
            self.out_proj = nn.Linear(
                self.hidden_channels if operation == "mlp" else channels,
                channels,
                bias=False,
                dtype=dtype,
            )
            if operation == "branch":
                self.router = nn.Linear(2 * channels, branches, bias=False, dtype=dtype)
        self.output_channels = channels if expand_frames else self.expanded_channels
        self.residual_scale = (
            None
            if residual_scale is None
            else nn.Parameter(
                torch.full(
                    (num_focus, self.output_channels),
                    float(residual_scale),
                    dtype=dtype,
                )
            )
        )
        self.residual_gate = (
            None
            if residual_scale is None
            else spherical_tensor_gate(
                spherical.lmax,
                spherical.mmax,
                self.output_channels,
                order=spherical.order,
            )
        )
        # 投影常量属于缓冲区，只有实际学习状态会受此操作影响。
        self.requires_grad_(trainable)

    def _frame_linear(self, layer, x):
        return layer(x.unflatten(-1, (self.num_frames, layer.in_features))).flatten(-2)

    def _scalar(self, x):
        return x[..., 0, :, : self.channels]

    def _check(self, x, width):
        if x.ndim < 3 or x.shape[-3:] != (
            self.projection.coefficient_dim,
            self.num_focus,
            width,
        ):
            raise ValueError("Polynomial grid coefficient/focus/channel shape differs")

    def forward(self, query, context=None):
        r"""在规范轴上计算声明的二次操作数与标量分支。"""
        input_dtype = query.dtype
        if self.mode == "self":
            if context is not None:
                raise ValueError("Self mode has no separate context")
            self._check(query, 2 * self.expanded_channels)
            left, right = query.chunk(2, dim=-1)
            pair = torch.cat((self._scalar(left), self._scalar(right)), -1)
        else:
            if context is None:
                raise ValueError("Cross mode requires context")
            width = (
                self.channels
                if self.frame_expand is not None
                else self.expanded_channels
            )
            self._check(query, width)
            self._check(context, width)
            if query.shape != context.shape:
                raise ValueError("Cross query/context shape differs")
            pair = torch.cat((self._scalar(query), self._scalar(context)), -1)
            left, right = (
                (self.frame_expand(query), self.frame_expand(context))
                if self.frame_expand is not None
                else (query, context)
            )
        compute_dtype = self.scalar_gate.weight.dtype
        left, right, pair = (
            left.to(compute_dtype),
            right.to(compute_dtype),
            pair.to(compute_dtype),
        )
        if self.operation != "product":
            if self.operation == "mlp" and self.mode == "self":
                fused = torch.cat(
                    (
                        left.unflatten(-1, (self.num_frames, self.channels)),
                        right.unflatten(-1, (self.num_frames, self.channels)),
                    ),
                    -1,
                ).flatten(-2)
                left = self._frame_linear(self.left_proj, fused)
                right = self._frame_linear(self.right_proj, fused)
            else:
                left = self._frame_linear(self.left_proj, left)
                right = self._frame_linear(self.right_proj, right)
        grid = self.projection.to_grid(
            left, channels=self.hidden_channels
        ) * self.projection.to_grid(right, channels=self.hidden_channels)
        if self.operation == "branch":
            router = torch.softmax(self.router(pair), dim=-1)
            grid = torch.einsum(
                "...gfhc,...fh->...gfc",
                grid.unflatten(-1, (self.branches, self.channels)),
                router,
            )
        analysis_width = (
            self.channels if self.operation == "branch" else self.hidden_channels
        )
        coeff = self.projection.from_grid(grid, channels=analysis_width)
        if self.operation != "product":
            coeff = self._frame_linear(self.out_proj, coeff)
        gates = (
            torch.sigmoid(self.scalar_gate(pair))
            .unsqueeze(-2)
            .expand(*pair.shape[:-1], self.num_frames, self.channels)
            .flatten(-2)
        )
        gates = gates.unsqueeze(-2).expand(
            *gates.shape[:-1], self.gate.num_gates, gates.shape[-1]
        )
        coeff = self.gate(coeff.movedim(-3, -2), gates).movedim(-3, -2)
        scalar = torch.nn.functional.pad(
            self.scalar_activation(pair), (0, self.expanded_channels - self.channels)
        ).unsqueeze(-3)
        coeff = torch.cat((coeff[..., :1, :, :] + scalar, coeff[..., 1:, :, :]), -3)
        if self.frame_contract is not None:
            coeff = self.frame_contract(coeff)
        if self.residual_scale is not None:
            scales = self.residual_scale.unsqueeze(-2).expand(
                *coeff.shape[:-3],
                self.num_focus,
                self.residual_gate.num_gates,
                self.output_channels,
            )
            coeff = self.residual_gate(coeff.movedim(-3, -2), scales).movedim(-3, -2)
        return coeff.to(input_dtype)
