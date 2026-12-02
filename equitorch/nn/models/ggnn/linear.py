r"""GGNN 的规范扁平块线性、输出路由与标量偏置。

PerIrrepLinear 混合匹配标签，IrrepsRoute 嵌入完整输出。
无输入路径的平凡表示由独立偏置提供常数项。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ....irreps.o3 import Irreps
from ....irreps import IrrepsLayout
from ....core.linears import PerIrrepLinear
from ...routing import IrrepsRoute


class Linear(nn.Module):
    r"""混合同标签副本并嵌入完整输出表示。

    数学定义为

    $$
     y=\operatorname{Route}\!\left(\bigoplus_{l,p}s_{lp}W^{lp}x^{lp}\right)
     +\operatorname{Route}_0(b).
    $$

    匹配块使用 channel_normalize=True。无输入路径的线性贡献为零，
    启用 biases 时偶标量/SO(3) 标量具有独立偏置，奇标量保持无偏置。

    Args:
        irreps_in (Irreps | str): 扁平输入表示，独立 C=1。
        irreps_out (Irreps | str): 完整输出表示，可含输入缺少的标签。
        biases (bool): 是否创建平凡表示偏置。

    Shape:
        浮点 (...,D_in) 输入，(...,D_out) 输出。

    Attributes:
        unmatched_bias: 无输入路径平凡表示的偏置参数，缺少时为 None。
    """

    def __init__(self, irreps_in, irreps_out, biases=False):
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.input_layout = IrrepsLayout(self.irreps_in)
        self.biases = biases
        matching = []
        for mul_out, ir_out in self.irreps_out:
            mul_in = self.irreps_in.get_mul(ir_out.l, ir_out.p)
            if mul_in > 0:
                matching.append((mul_out, ir_out))
        self.matching_out = Irreps(matching) if matching else None
        if self.matching_out is not None:
            self.linear = PerIrrepLinear(
                self.irreps_in, self.matching_out, bias=biases, channel_normalize=True
            )
        else:
            self.linear = None

        self.output_route = IrrepsRoute(
            self.matching_out if self.matching_out is not None else Irreps([]),
            self.irreps_out,
        )
        unmatched_scalars = Irreps(
            [
                (mul, ir)
                for mul, ir in self.irreps_out
                if biases
                and ir.l == 0
                and ir.p in (1, None)
                and not self.irreps_in.get_mul(ir.l, ir.p)
            ]
        )
        self.register_parameter(
            "unmatched_bias",
            nn.Parameter(torch.zeros(unmatched_scalars.dim))
            if unmatched_scalars
            else None,
        )
        self.bias_route = (
            IrrepsRoute(unmatched_scalars, self.irreps_out)
            if unmatched_scalars
            else None
        )

    def forward(self, x):
        r"""应用匹配块的可学习矩阵与共享固定输出嵌入。
        """
        self.input_layout.validate(x)
        value = (
            self.linear(x)
            if self.linear is not None
            else x[..., :0].square().sum(-1, keepdim=True).expand(*x.shape[:-1], 0)
        )
        output = self.output_route(value)
        if self.unmatched_bias is not None:
            output = output + self.bias_route(self.unmatched_bias)
        return output


__all__ = ["Linear"]
