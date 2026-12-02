r"""具有独立特征组、坐标架和通道轴的固定网格非线性组合。
"""

import torch
from torch import nn
from ..core.grid import GridProjection
from ..core.spherical_grid import ToSphericalGrid
from .execution import checkpoint_call


class SphericalGridActivation(nn.Module):
    r"""合成网格、计算逐点标量操作并分析，按声明组合独立标量输出。

    数学定义为

    $$
    \begin{gathered}
    y=B\,\phi(Ax)
    \end{gathered}
    $$

    Args:
        irreps (Irreps | str): 基础 SO(3) 系数表示。
        activation (torch.nn.Module): 逐采样点的标量通道操作。
        grid_options (dict | None): 合成与分析投影的显式构造参数。
        scalar_activation (torch.nn.Module | None): 独立平凡表示分支的激活。
        scalar_mode (str | None): replace 或 add，None 表示无独立标量分支。
        scalar_first (bool): 标量与网格分支的运算及随机数调用顺序。
        checkpoint (str): none、grid 或 all 重计算策略。

    Shape:
        输入 (...,D,C)，独立标量 (...,mu_0,C_scalar) 保留其系数轴。
        输出通道数由网格操作决定，独立标量分支须匹配分析输出的对应段。
    """

    def __init__(
        self,
        irreps,
        activation,
        *,
        grid_options=None,
        scalar_activation=None,
        scalar_mode=None,
        scalar_first=True,
        checkpoint="none",
    ):
        super().__init__()
        if scalar_mode not in (None, "replace", "add") or checkpoint not in (
            "none",
            "grid",
            "all",
        ):
            raise ValueError("Unknown grid composition policy")
        if (scalar_mode is None) != (scalar_activation is None):
            raise ValueError("Scalar branch declaration differs")
        self.projection = ToSphericalGrid(irreps, **dict(grid_options or {}))
        self.activation, self.scalar_activation = activation, scalar_activation
        self.scalar_mode, self.scalar_first, self.checkpoint = (
            scalar_mode,
            bool(scalar_first),
            checkpoint,
        )
        self.num_scalars = self.projection.irreps.get_mul(0, None)
        if scalar_mode is not None and self.num_scalars < 1:
            raise ValueError("No scalar output block is available")

    def _evaluate(self, inputs):
        return self.projection.from_grid(
            self.activation(self.projection.to_grid(inputs))
        )

    def _scalar(self, scalars):
        if scalars is None:
            raise ValueError("Declared scalar branch is required")
        if scalars.ndim < 2 or scalars.shape[-2] != self.num_scalars:
            raise ValueError("Scalar branch coefficient shape differs")
        return self.scalar_activation(scalars)

    def _combine(self, output, scalar):
        if scalar.shape != (*output.shape[:-2], self.num_scalars, output.shape[-1]):
            raise ValueError("Scalar branch output shape differs")
        if self.scalar_mode == "add":
            scalar = scalar + output[..., : self.num_scalars, :]
        return torch.cat((scalar, output[..., self.num_scalars :, :]), dim=-2)

    def _both(self, inputs, scalars):
        scalar = self._scalar(scalars) if self.scalar_first else None
        output = self._evaluate(inputs)
        if not self.scalar_first:
            scalar = self._scalar(scalars)
        return self._combine(output, scalar)

    def forward(self, inputs, scalars=None):
        r"""应用声明的网格、标量分支与检查点策略。
        """
        if self.scalar_mode is not None and self.checkpoint == "all":
            return checkpoint_call(self._both, inputs, scalars)
        scalar = (
            self._scalar(scalars)
            if self.scalar_mode is not None and self.scalar_first
            else None
        )
        output = (
            checkpoint_call(self._evaluate, inputs)
            if self.checkpoint != "none"
            else self._evaluate(inputs)
        )
        if self.scalar_mode is None:
            if scalars is not None:
                raise ValueError("No scalar branch was declared")
            return output
        if not self.scalar_first:
            scalar = self._scalar(scalars)
        return self._combine(output, scalar)

    def add_dropout(self, probability):
        r"""向声明的激活分支追加随机失活，并保持共享激活关系。
        """
        shared = self.scalar_activation is self.activation
        self.activation = nn.Sequential(self.activation, nn.Dropout(probability))
        if shared:
            self.scalar_activation = self.activation
        elif self.scalar_activation is not None:
            self.scalar_activation = nn.Sequential(
                self.scalar_activation, nn.Dropout(probability)
            )
        return self


class GatedSphericalGridActivation(nn.Module):
    r"""组合标量 SwiGLU、不变门和网格二次乘积。

    数学定义为

    $$
    \begin{gathered}
    u=B[(Ax_A)\odot(Ax_B)],\qquad y=\operatorname{Gate}(u,\sigma(g))+\operatorname{Lift}_0[\operatorname{SiLU}(s_A)\odot s_B]
    \end{gathered}
    $$

    输入值通道分为 x_A、x_B，独立标量分为 s_A、s_B、g。标量增量仅加到 l=0。

    Args:
        lmax (int): 最高角动量 L。
        mmax (int): 最大保留频率 M。
        channels (int): 输出通道 H，值输入包含 2H 个配对通道。
        grid_options (dict | None): 显式网格构造参数。
        checkpoint (bool): 是否对整个组合使用检查点重计算。

    Shape:
        值输入 (...,D,2H)，独立标量 (...,1,3H)，由 SwiGLU 的 2H 与门的 H 组成。
        输出 (...,D,H)，不变门广播至全部表示分量。
    """

    def __init__(self, lmax, mmax, channels, *, grid_options=None, checkpoint=False):
        super().__init__()
        from ..irreps import Irreps
        from ..core.activations import SwiGLU, PairProduct
        from .gating import spherical_tensor_gate

        opts = dict(grid_options or {})
        self.projection = ToSphericalGrid(
            Irreps(lmax),
            mmax=mmax,
            **opts,
        )
        self.channels = channels
        self.scalar_activation = SwiGLU()
        self.gate_activation = nn.Sigmoid()
        self.grid_operation = PairProduct()
        self.grid_dropout = nn.Identity()
        self.gate = spherical_tensor_gate(
            lmax, mmax, channels, order=opts.get("order", "l_major")
        )
        self.checkpoint = bool(checkpoint)

    def _evaluate(self, inputs, scalars):
        if (
            scalars.shape != (*inputs.shape[:-2], 1, 3 * self.channels)
            or inputs.shape[-1] != 2 * self.channels
        ):
            raise ValueError("Gated grid scalar/value channels differ")
        scalar = self.scalar_activation(scalars[..., : 2 * self.channels])
        gates = self.gate_activation(scalars[..., 2 * self.channels :])
        grid = self.grid_dropout(self.grid_operation(self.projection.to_grid(inputs)))
        value = self.projection.from_grid(grid)
        value = self.gate(
            value, gates.expand(*gates.shape[:-2], self.gate.num_gates, self.channels)
        )
        return torch.cat((value[..., :1, :] + scalar, value[..., 1:, :]), dim=-2)

    def forward(self, inputs, scalars):
        r"""对配对值和独立标量计算乘积及门分支。
        """
        if self.checkpoint:
            return checkpoint_call(self._evaluate, inputs, scalars)
        return self._evaluate(inputs, scalars)

    def add_dropout(self, probability):
        r"""向标量输出及网格乘积添加随机失活，门保持确定性。
        """
        self.scalar_activation = nn.Sequential(
            self.scalar_activation, nn.Dropout(probability)
        )
        self.grid_dropout = nn.Dropout(probability)
        return self


class FocusFrameProjection(nn.Module):
    r"""在独立特征组与坐标架轴上应用共享网格矩阵对。

    数学定义为

    $$
    \begin{gathered}
    f_{g f c}=\sum_jA_{gj}x_{jfc},\qquad x_{jfc}^{\prime}=\sum_gB_{jg}f_{gfc}
    \end{gathered}
    $$

    特征组、通道及框架索引按布局声明展开和还原，矩阵 A/B 为共享网格合成/分析。

    Args:
        projection: 具有显式系数与坐标架元数据的投影。
        num_focus (int): 独立特征组数 F。
        channels (int): 每个坐标架的通道数 C。
        channel_widths (typing.Sequence[int]): 多项式分支的其他声明通道宽度，调用时显式选择。

    Shape:
        系数 (...,D,F,K*C)，网格 (...,G,F,C)，K 为计划声明的坐标架数。
        调用时通过 channels 选择构造期声明的通道宽度。
    """

    def __init__(
        self, projection: GridProjection, num_focus, channels, *, channel_widths=()
    ):
        super().__init__()
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (num_focus, channels, *channel_widths)
        ):
            raise ValueError("Focus/channels must be positive integer")
        self.projection = projection
        self.num_focus, self.channels = num_focus, channels
        self.channel_widths = (channels, *channel_widths)
        self.num_frames = getattr(projection.layout, "num_frames", 1)
        self.coefficient_dim = projection.coefficient_dim // self.num_frames

    def to_grid(self, x, *, channels=None):
        r"""将声明的系数及坐标架投影为保留特征组和通道的网格值。
        """
        channels = self.channels if channels is None else channels
        if channels not in self.channel_widths:
            raise ValueError("Channel width was not declared at construction")
        if x.shape[-3:] != (
            self.coefficient_dim,
            self.num_focus,
            self.num_frames * channels,
        ):
            raise ValueError("Focus/frame coefficient shape differs")
        value = x.unflatten(-1, (self.num_frames, channels)).movedim(-3, -2)
        value = value.reshape(
            *x.shape[:-3],
            self.projection.coefficient_dim,
            self.num_focus * channels,
        )
        return self.projection.to_grid(value).unflatten(-1, (self.num_focus, channels))

    def from_grid(self, x, *, channels=None):
        r"""将网格值分析为规则系数及坐标架存储，包含结构零槽。
        """
        channels = self.channels if channels is None else channels
        if channels not in self.channel_widths:
            raise ValueError("Channel width was not declared at construction")
        if x.shape[-3:] != (self.projection.grid_size, self.num_focus, channels):
            raise ValueError("Focus grid shape differs")
        value = self.projection.from_grid(x.flatten(-2)).unflatten(
            -2, (self.coefficient_dim, self.num_frames)
        )
        value = value.unflatten(-1, (self.num_focus, channels)).movedim(-3, -2)
        return value.flatten(-2)
