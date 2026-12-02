r"""EquiformerV3 每阶单副本的通道线性和不变偏置。

复用共享 SphericalChannelLinear 和 PerIrrepLinear，输入/输出均为显式系数轴与通道。
"""

from __future__ import annotations

from ...linears import SphericalChannelLinear


class SO3_Linear(SphericalChannelLinear):
    r"""逐阶映射独立通道并在零阶添加不变偏置。

    $$
     y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o.
    $$

    Args:
        in_features (int): 独立输入通道C_in。
        out_features (int): 独立输出通道C_out。
        lmax (int): 非负最高阶L，每阶一个基础副本。

    Shape:
        (...,(L+1)^2,C_in)映射为(...,(L+1)^2,C_out)。
    """

    def __init__(self, in_features, out_features, lmax):
        super().__init__(
            in_features=in_features, out_features=out_features, lmax=lmax, bias=True
        )

    def __repr__(self):
        return (
            f"{self.__class__.__name__}(in_features={self.in_features}, "
            f"out_features={self.out_features}, lmax={self.lmax})"
        )


__all__ = ["SO3_Linear"]
