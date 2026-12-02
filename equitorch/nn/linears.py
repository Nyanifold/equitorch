"""共享逐角阶通道线性及其球面系数布局。"""

import math
import torch
from torch import nn

from ..core._indexing import gather_axis
from ..core.linears import PerIrrepLinear
from ..irreps import ChanneledIrreps, Irreps, IrrepsReshape, SphericalLayout


class SphericalChannelLinear(nn.Module):
    r"""以逐阶共享矩阵映射独立通道，并按声明添加零阶偏置。

    $$
     y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o.
    $$

    Args:
        in_features (int): 输入独立通道C_in。
        out_features (int): 输出独立通道C_out。
        lmax (int): 非负最高阶L，每阶一个基础副本。
        bias (bool): 是否分配不变标量输出偏置。

    Shape:
        (...,(L+1)^2,C_in)映射为(...,(L+1)^2,C_out)，固定reshape计划连接共享逐表示线性。
    """

    def __init__(self, in_features, out_features, lmax, bias=True):
        super().__init__()
        if isinstance(lmax, bool) or not isinstance(lmax, int) or lmax < 0:
            raise ValueError("Require integer lmax >= 0")
        self.in_features = in_features
        self.out_features = out_features
        self.lmax = lmax
        ir = Irreps(lmax)
        inputs = ChanneledIrreps(ir, in_features)
        outputs = ChanneledIrreps(ir, out_features)
        self.input_reshape = IrrepsReshape(inputs)
        self.output_reshape = IrrepsReshape(outputs)
        self.linear = PerIrrepLinear(inputs, outputs, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""按固定角阶块应用通道矩阵及所声明的标量偏置。

        Args:
            x (torch.Tensor): 特征(...,(L+1)^2,C_in)。

        Returns:
            torch.Tensor: 输出(...,(L+1)^2,C_out)。
        """
        y = self.linear(self.input_reshape.to_flat(x))
        return self.output_reshape.to_channels(y)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, lmax={self.lmax}"
        )


class DegreeChannelLinear(nn.Module):
    r"""在声明布局上使用逐阶共享矩阵混合通道和坐标架坐标。

    数学定义为

    $$
    \begin{gathered}
    y^{(l)}_{mfo}=\sum_iW^{(l)}_{foi}x^{(l)}_{mfi}+\mathbf1_{l=0}b_{fo}
    \end{gathered}
    $$

    Args:
        layout (SphericalLayout): 完整或截断频率存储的球面布局。
        channels_in (int): 输入通道与坐标架的合并宽度。
        channels_out (int): 输出通道与坐标架的合并宽度。
        dtype (torch.dtype | None): 参数构造精度。
        trainable (bool): 逐阶矩阵是否可训练。
        num_focus (int | None): 独立参数特征组数，None 表示共享权重。
        bias (bool): 是否含标量偏置，要求恰好一个零阶副本。

    Shape:
        输入 (...,D,F,C_in)，输出 (...,D,F,C_out)，同阶全部副本共享矩阵。
        完整表示遵循 SO(3) 作用，截断系数按局部 SO(2) 契约解释。
    """

    def __init__(
        self,
        layout: SphericalLayout,
        channels_in,
        channels_out,
        *,
        dtype=None,
        trainable=True,
        num_focus=None,
        bias=False,
    ):
        super().__init__()
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (channels_in, channels_out)
        ):
            raise ValueError("Channel widths must be positive integers")
        self.layout, self.channels_in, self.channels_out = (
            layout,
            channels_in,
            channels_out,
        )
        if num_focus is not None and (
            isinstance(num_focus, bool)
            or not isinstance(num_focus, int)
            or num_focus < 1
        ):
            raise ValueError("Focus count must be a positive integer")
        if bias and layout.multiplicities[0] != 1:
            raise ValueError("Scalar bias requires exactly one degree-zero copy")
        self.num_focus = num_focus
        focus_shape = () if num_focus is None else (num_focus,)
        self.linear = PerIrrepLinear(
            f"{channels_in}x0",
            f"{channels_out}x0",
            bias=False,
            internal_weights=False,
            matrix_execution="einsum",
        )
        self.weight = nn.Parameter(
            torch.empty(
                layout.lmax + 1, *focus_shape, channels_out, channels_in, dtype=dtype
            ),
            requires_grad=trainable,
        )
        self.bias = (
            nn.Parameter(
                torch.zeros(*focus_shape, channels_out, dtype=dtype),
                requires_grad=trainable,
            )
            if bias
            else None
        )
        nn.init.uniform_(
            self.weight, -1 / math.sqrt(channels_in), 1 / math.sqrt(channels_in)
        )
        self.register_buffer(
            "degree_index",
            torch.tensor(
                [degree for degree, copy, m in layout.components], dtype=torch.long
            ),
            persistent=False,
        )

    def forward(self, x):
        r"""对同阶全部保留分量及副本应用共享通道映射。
        """
        if (
            x.ndim < 3
            or x.shape[-3] != self.layout.dim
            or x.shape[-1] != self.channels_in
            or (self.num_focus is not None and x.shape[-2] != self.num_focus)
        ):
            raise ValueError("Degree-linear coefficient/channel shape differs")
        matrix = gather_axis(self.weight, self.degree_index, dim=0)
        weight = matrix.unsqueeze(-3) if self.num_focus is None else matrix
        result = self.linear(x, weight=weight.flatten(-2))
        if self.bias is not None:
            if self.layout.dim == 1:
                result = result + self.bias
            else:
                result = torch.cat(
                    (
                        result[..., :1, :, :] + self.bias,
                        result[..., 1:, :, :],
                    ),
                    -3,
                )
        return result
