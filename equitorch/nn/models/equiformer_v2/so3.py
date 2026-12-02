"""Equiformer V2 的逐阶通道线性入口。"""

from ...linears import SphericalChannelLinear


class SO3_LinearV2(SphericalChannelLinear):
    """使用共享球面线性，保留 V2 的构造签名和参数注册路径。"""


__all__ = ["SO3_LinearV2"]
