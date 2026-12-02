"""具有显式输入输出表示的实 SO(2) 线性映射。"""

from __future__ import annotations

import math

import torch
from torch import nn

from ...irreps.blocks import IrrepsLayout
from ...irreps.channeled import ChanneledIrreps
from ...irreps.o2 import IrrepsO2


class LinearO2(nn.Module):
    r"""在各实 SO(2) 频率块内应用独立线性映射。

    m>0 时，complex 模式计算 `yc=Wu@xc-Wv@xs; ys=Wv@xc+Wu@xs`。
    real 模式仅持有 Wu，并分别作用于余弦和正弦分量。输入输出可具有不同的
    副本数和通道数，m 块可稀疏，输出标签须存在于输入中。

    数学定义为

    $$
    \begin{gathered}
    \begin{pmatrix}y_{\cos}^{(m)}\\y_{\sin}^{(m)}\end{pmatrix}=\begin{pmatrix}A_m&-B_m\\B_m&A_m\end{pmatrix}\begin{pmatrix}x_{\cos}^{(m)}\\x_{\sin}^{(m)}\end{pmatrix},\quad y^{(0)}=A_0x^{(0)}+b_0
    \end{gathered}
    $$

    real 模式取 B=0。各频率的副本及通道合并为矩阵的输入输出轴。

    权重和合法偏置的每个坐标均承载平凡表示。固定参数 theta 时，
    f(rho_in(g)x;theta)=rho_out(g)f(x;theta)。外部参数若由输入生成，
    需满足 theta(rho_in(g)x)=theta(x)，各样本及特征组可使用不同的不变系数。

    Args:
        irreps_in: 普通 SO2RealIrreps 声明扁平存储，ChanneledIrreps 声明
            (...,D_in,C_in) 显式存储。
        irreps_out: 独立输出表示与存储声明。
        bias: 是否为每个 m=0 输出副本与通道分配独立偏置。
        mixing: complex 或结构受约束的 real。
        weight_init: uniform、normal 或 zero。
        internal_weights: 是否持有内部权重，否则需传入外部权重。
        complex_execution: stacked 使用堆叠实部与虚部权重的一次矩阵乘法，
            split 使用四次实矩阵乘法，joint 构建实 2×2 复数块后联合缩并。
            real模式的stacked使余弦与正弦共享一次投影。
        matrix_execution: 共享批次缩并策略 matmul 或 einsum。

    Attributes:
        input_layout: 构造期输入块计划。
        output_layout: 构造期输出块计划。
        weight_shapes: 逐 m 矩阵形状，复数块沿输出轴堆叠 Wu 和 Wv，m=0 与
            real 块仅包含 Wu。
        weight_offsets: 扁平权重张量中的逐 m 半开区间。
        bias: 独立的扁平 m=0 输出偏置或 None。
        bias_numel: m=0 输出副本数乘以输出通道数。

    Note: 说明
        外部权重与偏置尾部维度分别为 weight_numel 和 bias_numel。前导批次轴
        按 PyTorch 规则共同广播。例如批次轴为 (B,F) 的输入可使用
        (B,1,weight_numel) 权重，在特征组轴上共享，各频率块独立处理。
    """

    def __init__(
        self,
        irreps_in: IrrepsO2 | ChanneledIrreps,
        irreps_out: IrrepsO2 | ChanneledIrreps,
        *,
        bias: bool = True,
        mixing: str | None = None,
        weight_init: str = "uniform",
        internal_weights: bool = True,
        complex_execution: str = "stacked",
        matrix_execution: str = "matmul",
    ):
        super().__init__()
        if complex_execution not in ("stacked", "split", "joint"):
            raise ValueError("Unknown complex linear execution strategy")
        self.complex_execution = complex_execution
        if matrix_execution not in ("matmul", "einsum"):
            raise ValueError("Unknown SO2 matrix execution strategy")
        self.matrix_execution = matrix_execution
        if weight_init not in ("uniform", "normal", "zero"):
            raise ValueError(f"Unknown weight_init: {weight_init}")
        self.input_layout = IrrepsLayout(irreps_in, IrrepsO2)
        self.output_layout = IrrepsLayout(irreps_out, IrrepsO2)
        self.irreps_in = self.input_layout.irreps
        self.irreps_out = self.output_layout.irreps
        if self.irreps_in.has_parity != self.irreps_out.has_parity:
            raise ValueError("Cannot mix SO(2) and O(2) irreps in LinearO2")
        self.has_parity = self.irreps_in.has_parity
        if mixing is None:
            mixing = "real" if self.has_parity else "complex"
        elif mixing not in ("real", "complex"):
            raise ValueError("mixing must be 'real' or 'complex'")
        if self.has_parity and mixing == "complex":
            raise ValueError(
                "O(2) LinearO2 requires mixing='real'; 'complex' breaks reflection equivariance"
            )
        self.C_in = self.input_layout.channels
        self.C_out = self.output_layout.channels
        self.mixing = mixing
        self.internal_weights = internal_weights
        self.weight_shapes = {}
        self.weight_offsets = {}
        inputs = {block.irrep: block for block in self.input_layout.blocks}
        offset = 0
        plans = []
        for output in self.output_layout.blocks:
            ir = output.irrep
            m = ir.m
            if ir not in inputs:
                raise ValueError(f"Output irrep {ir} is absent from input")
            source = inputs[ir]
            d_in = source.multiplicity * self.C_in
            d_out = output.multiplicity * self.C_out
            complex_block = m > 0 and mixing == "complex"
            shape = (d_out * (2 if complex_block else 1), d_in)
            end = offset + math.prod(shape)
            key = str(ir) if self.has_parity else m
            self.weight_shapes[key] = shape
            self.weight_offsets[key] = (offset, end)
            plans.append(
                (
                    ir,
                    key,
                    source.start,
                    source.stop,
                    source.multiplicity,
                    output.multiplicity,
                    d_in,
                    d_out,
                    offset,
                    end,
                    complex_block,
                )
            )
            offset = end
        self._blocks = tuple(plans)
        self.weight_numel = offset
        bias_mul = (
            self.irreps_out.get_mul(0, 1)
            if self.has_parity
            else self.irreps_out.get_mul(0)
        )
        self.bias_numel = bias_mul * self.C_out if bias else 0
        self.register_parameter(
            "bias",
            nn.Parameter(torch.zeros(self.bias_numel)) if self.bias_numel else None,
        )
        if internal_weights and offset == 0:
            self.register_buffer('weights', torch.empty(0))
        else:
            self.register_parameter(
                "weights", nn.Parameter(torch.empty(offset)) if internal_weights else None
            )
        if internal_weights:
            for ir, _, _, _, _, _, d_in, _, start, end, complex_block in self._blocks:
                std = 1 / math.sqrt(d_in * (2 if complex_block else 1))
                if weight_init == "uniform":
                    nn.init.uniform_(
                        self.weights[start:end], -math.sqrt(3) * std, math.sqrt(3) * std
                    )
                elif weight_init == "normal":
                    nn.init.normal_(self.weights[start:end], 0, std)
                else:
                    nn.init.zeros_(self.weights[start:end])

    def forward(
        self,
        x: torch.Tensor,
        weight: torch.Tensor | None = None,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""应用声明的 SO(2) 映射及可选外部参数。

        Args:
            x: 存储轴由 irreps_in 声明的输入。
            weight: 可选共享或带批次的扁平权重。
            bias: 可选共享或带批次的扁平 m=0 偏置。

        Returns:
            存储轴由 irreps_out 声明的输出特征。

        Raises:
            ValueError: 输入与参数维度不匹配，或缺少必要权重。

        Note:
            外部权重与偏置在群作用下保持不变。由输入生成这些系数时，生成器也须满足该条件。
        """
        self.input_layout.validate(x)
        if not self.input_layout.channeled:
            x = x.unsqueeze(-1)
        weights = self.weights if weight is None else weight
        if weights is None:
            raise ValueError("Weights must be provided when internal_weights=False")
        if weights.ndim < 1 or weights.shape[-1] != self.weight_numel:
            raise ValueError(f"Expected weight dimension {self.weight_numel}")
        bias = self.bias if bias is None else bias
        if bias is not None and (bias.ndim < 1 or bias.shape[-1] != self.bias_numel):
            raise ValueError(f"Expected bias dimension {self.bias_numel}")
        batch_shape = torch.broadcast_shapes(
            x.shape[:-2], weights.shape[:-1], () if bias is None else bias.shape[:-1]
        )
        x = x.expand(*batch_shape, self.input_layout.dim, self.C_in)
        outputs = []
        for (
            ir,
            key,
            first,
            last,
            mu_in,
            mu_out,
            d_in,
            d_out,
            start,
            end,
            complex_block,
        ) in self._blocks:
            m = ir.m
            w = weights[..., start:end].unflatten(-1, self.weight_shapes[key])
            if m == 0:
                block = x[..., first:last, :].flatten(-2)
                y = self._mm(block, w)
                if bias is not None and ir.p != -1:
                    y = y + bias
                outputs.append(y.unflatten(-1, (mu_out, self.C_out)))
            else:
                if self.complex_execution == "stacked":
                    pair = x[..., first:last, :].reshape(*batch_shape, 2, d_in)
                    projected = (
                        torch.einsum("...si,...oi->...so", pair, w)
                        if self.matrix_execution == "einsum"
                        else torch.matmul(pair, w.transpose(-1, -2))
                    )
                    if complex_block:
                        yc = projected[..., 0, :d_out] - projected[..., 1, d_out:]
                        ys = projected[..., 1, :d_out] + projected[..., 0, d_out:]
                    else:
                        yc, ys = projected.unbind(-2)
                    outputs.append(
                        torch.cat((yc, ys), dim=-1).unflatten(
                            -1, (2 * mu_out, self.C_out)
                        )
                    )
                    continue
                xc = x[..., first : first + mu_in, :].flatten(-2)
                xs = x[..., first + mu_in : last, :].flatten(-2)
                wu = w[..., :d_out, :]
                if complex_block and self.complex_execution == "joint":
                    wv = w[..., d_out:, :]
                    matrix = torch.cat(
                        (torch.cat((wu, -wv), -1), torch.cat((wv, wu), -1)), -2
                    )
                    yc, ys = self._mm(torch.cat((xc, xs), -1), matrix).split(
                        d_out, dim=-1
                    )
                else:
                    yc, ys = self._mm(xc, wu), self._mm(xs, wu)
                    if complex_block:
                        wv = w[..., d_out:, :]
                        yc = yc - self._mm(xs, wv)
                        ys = ys + self._mm(xc, wv)
                outputs.append(
                    torch.cat(
                        (
                            yc.unflatten(-1, (mu_out, self.C_out)),
                            ys.unflatten(-1, (mu_out, self.C_out)),
                        ),
                        dim=-2,
                    )
                )
        if outputs:
            y = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-2)
        else:
            empty = (
                x[..., :0, :].square().sum(-1, keepdim=True)
                + weights[..., :0].square().unsqueeze(-1)
            )
            y = empty.expand(*empty.shape[:-2], 0, self.C_out)
        return y if self.output_layout.channeled else y.flatten(-2)

    def _mm(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        if self.matrix_execution == "einsum":
            return torch.einsum("...i,...oi->...o", x, weight)
        return torch.matmul(x.unsqueeze(-2), weight.transpose(-1, -2)).squeeze(-2)

    def extra_repr(self) -> str:
        r"""返回表示、通道及结构混合规则摘要。"""
        return (
            f"{self.irreps_in} -> {self.irreps_out}, C_in={self.C_in}, "
            f"C_out={self.C_out}, mixing={self.mixing}"
        )


SO2Linear = LinearO2
