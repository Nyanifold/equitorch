r"""UMA 每阶单副本的通道线性组合。

来源为 fairchem/core/models/uma/nn/so3_layers.py，复用逐表示线性，
仅零阶拥有不变偏置。
"""

from __future__ import annotations

from ...linears import SphericalChannelLinear


class SO3_Linear(SphericalChannelLinear):
    r"""逐阶映射UMA独立通道，并在零阶添加不变偏置。

    $$
     y^{(l)}_{mo}=\sum_iW^{(l)}_{oi}x^{(l)}_{mi}+\mathbf1_{l=0}b_o.
    $$

    Args:
        in_features (int): 输入独立通道数。
        out_features (int): 输出独立通道数。
        lmax (int): 最高角动量L，每阶一个基础副本。

    Shape:
        (...,(L+1)^2,C_in)映射为(...,(L+1)^2,C_out)。
    """

    def __init__(self, in_features: int, out_features: int, lmax: int) -> None:
        super().__init__(in_features=in_features, out_features=out_features,
                         lmax=lmax, bias=True)

    def __repr__(self) -> str:
        return (f"{self.__class__.__name__}(in_features={self.in_features}, "
                f"out_features={self.out_features}, lmax={self.lmax})")


__all__ = ["SO3_Linear"]
