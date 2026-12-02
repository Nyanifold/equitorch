"""逐特征组 SO(2) 线性与径向条件角动量混合。"""

import math
import torch
from torch import nn
from ..core.o2.linear import SO2Linear


class FocusSO2Linear(nn.Module):
    r"""应用逐特征组独立矩阵，并可选对一个标量副本加偏置。

    数学定义为

    $$
    \begin{gathered}
    \widetilde y^{(m)}_f=W_f^{(m)}\widetilde x^{(m)}_f+\mathbf1_{m=0}b_f
    \end{gathered}
    $$

    Args:
        irreps_in (equitorch.irreps.ChanneledIrreps | tuple): 显式带通道实 SO(2) 输入表示。
        irreps_out (equitorch.irreps.ChanneledIrreps | tuple): 显式带通道实 SO(2) 输出表示。
        num_focus (int): 独立特征组数 F。
        bias_copy (int | None): 添加偏置的一个 m=0 输出副本，或 None。
        dtype (torch.dtype | None): 矩阵参数精度。
        trainable (bool): 矩阵和偏置是否计算梯度。

    Shape: 形状
        (...,D_in,F,C_in) 映射为 (...,D_out,F,C_out)，各非零频率对先存实部块，
        再存虚部块。来源有符号 m 标签与物理规范由模型构造期布局声明。

    Note: 说明
        使用带外部逐特征组权重的 core.SO2Linear，按频率块执行矩阵运算。
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        num_focus,
        *,
        bias_copy=None,
        dtype=None,
        trainable=True,
    ):
        super().__init__()
        if (
            isinstance(num_focus, bool)
            or not isinstance(num_focus, int)
            or num_focus < 1
        ):
            raise ValueError("Focus count must be positive integer")
        self.linear = SO2Linear(
            irreps_in,
            irreps_out,
            bias=False,
            internal_weights=False,
            complex_execution="joint",
            matrix_execution="einsum",
        )
        if (
            not self.linear.input_layout.channeled
            or not self.linear.output_layout.channeled
        ):
            raise TypeError(
                "Focus SO2 input/output require explicit channel declarations"
            )
        self.num_focus, self.bias_copy = num_focus, bias_copy
        self.parts = nn.ParameterList()
        for m, shape in self.linear.weight_shapes.items():
            weight = nn.Parameter(
                torch.empty(num_focus, *shape, dtype=dtype), requires_grad=trainable
            )
            nn.init.normal_(weight, std=1 / math.sqrt(shape[-1] * (2 if m else 1)))
            self.parts.append(weight)
        if bias_copy is not None and (
            isinstance(bias_copy, bool)
            or not isinstance(bias_copy, int)
            or not 0 <= bias_copy < self.linear.irreps_out.get_mul(0)
        ):
            raise ValueError("Bias copy must identify a declared m=0 copy")
        self.bias = (
            nn.Parameter(
                torch.zeros(num_focus, self.linear.C_out, dtype=dtype),
                requires_grad=trainable,
            )
            if bias_copy is not None
            else None
        )

    def forward(self, x):
        r"""打包实际复矩阵，并将各 m 块混合交由核心原语处理。"""
        expected = (self.linear.input_layout.dim, self.num_focus, self.linear.C_in)
        if x.shape[-3:] != expected:
            raise ValueError("Local focus/representation/channel shape differs")
        pieces = [part.flatten(-2) for part in self.parts]
        if len(pieces) == 1:
            weight = pieces[0]
        else:
            weight = torch.cat(pieces, -1) if pieces else x.new_empty(self.num_focus, 0)
        output = self.linear(x.movedim(-3, -2), weight=weight).movedim(-3, -2)
        if self.bias is not None:
            i = self.bias_copy
            output = torch.cat(
                (
                    output[..., :i, :, :],
                    output[..., i : i + 1, :, :] + self.bias,
                    output[..., i + 1 :, :, :],
                ),
                -3,
            )
        return output


class RadialDegreeMixing(nn.Module):
    r"""生成边条件实角动量矩阵并调用核心 SO(2) 线性映射。

    数学定义为

    $$
    \begin{gathered}
    y^{(m,l_o)}_{ec}=\sum_{l_i}K^{(m)}_{e,c,l_o,l_i}x^{(m,l_i)}_{ec},\quad K_e=\operatorname{projection}(r_e)
    \end{gathered}
    $$

    低秩配置中 K 的通道依赖进一步由 channel_basis 合成。实 SO(2) 两个分量共享同一阶混合。

    Args:
        layout (equitorch.irreps.SphericalLayout): 每阶一个副本、按 m 主序配对存储的球面布局。
        channels (int): 独立值通道数 C。
        mode (str): shared 或 channel 矩阵生成策略。
        rank (int): channel 模式的可选低秩通道基宽度，零使用完整 C。
        dtype (torch.dtype | None): 参数精度。
        trainable (bool): 参数是否计算梯度。

    Shape: 形状
        局部值与不变径向特征 (E,D,C) 生成 (E,D,C)。各 |m| 对的两个分量使用
        相同实矩阵。生成阶段可耦合不变径向通道，值通道保持逐通道计算。

    Attributes:
        kernel_blocks: 从共享 SO2Linear 权重计划提取的固定核切片，记录起止、
            输出副本数及输入副本数。
    """

    def __init__(
        self, layout, channels, *, mode="shared", rank=0, dtype=None, trainable=True
    ):
        super().__init__()
        if layout.order not in ("m_block", "m_negative") or layout.multiplicities != (
            1,
        ) * (layout.lmax + 1):
            raise ValueError(
                "Radial degree mixing requires explicit one-copy m-major layout"
            )
        if (
            mode not in ("shared", "channel")
            or isinstance(rank, bool)
            or not isinstance(rank, int)
            or rank < 0
        ):
            raise ValueError("Invalid radial degree mode/rank")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("Channels must be a positive integer")
        self.layout, self.channels, self.mode = layout, channels, mode
        self.rank = rank if mode == "channel" else 0
        self.kernel_size = sum(
            (layout.lmax - m + 1) ** 2 for m in range(layout.mmax + 1)
        )
        width = 1 if mode == "shared" else self.rank or channels
        self.projection = nn.Linear(
            (layout.lmax + 1) * channels,
            self.kernel_size * width,
            bias=False,
            dtype=dtype,
        )
        self.channel_basis = (
            nn.Parameter(torch.empty(self.rank, channels, dtype=dtype))
            if mode == "channel" and self.rank
            else None
        )
        if self.channel_basis is not None:
            nn.init.normal_(self.channel_basis, std=1 / math.sqrt(self.rank))
        # The feature channel is an independent batch axis for this pure real
        # degree map, so no structural off-channel zeros need to be assembled.
        self.linear = SO2Linear(
            layout.so2_irreps,
            layout.so2_irreps,
            bias=False,
            mixing="real",
            internal_weights=False,
            matrix_execution="einsum",
        )
        self.kernel_blocks = tuple(
            (*self.linear.weight_offsets[m], *shape)
            for m, shape in self.linear.weight_shapes.items()
        )
        self.requires_grad_(trainable)

    def forward(self, x, radial):
        r"""投影不变核，形成显式通道权重并混合角动量阶。"""
        if (
            x.ndim != 3
            or x.shape != radial.shape
            or x.shape[-2:] != (self.layout.dim, self.channels)
        ):
            raise ValueError("Radial degree value/kernel feature shape differs")
        E = x.shape[0]
        raw = self.projection(
            radial[:, : self.layout.lmax + 1, :].reshape(
                E, (self.layout.lmax + 1) * self.channels
            )
        )
        if self.mode == "shared":
            compact = raw.reshape(E, self.kernel_size, 1)
        elif self.rank:
            compact = raw.reshape(E, self.kernel_size, self.rank)
        else:
            compact = raw.reshape(E, self.kernel_size, self.channels)
        pieces = []
        for start, stop, output_copies, input_copies in self.kernel_blocks:
            block = compact[:, start:stop].reshape(
                E, input_copies, output_copies, compact.shape[-1]
            )
            pieces.append(block.permute(0, 3, 2, 1).flatten(-2))
        weights = torch.cat(pieces, -1)
        if self.rank:
            # Preserve the source's mixed-precision reduction: contract each
            # rank's degree map before multiplying its full-precision basis.
            values = x.transpose(-1, -2).unsqueeze(1)
            mixed = self.linear(values, weight=weights.unsqueeze(-2))
            return (
                (mixed * self.channel_basis[None, :, :, None])
                .sum(1)
                .transpose(-1, -2)
                .contiguous()
            )
        return (
            self.linear(x.transpose(-1, -2), weight=weights)
            .transpose(-1, -2)
            .contiguous()
        )
