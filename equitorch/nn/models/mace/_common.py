r"""MACE 标量网络与模块构造工具。

参考实现包括 [wrapper_ops.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/wrapper_ops.py)、[blocks.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/blocks.py)
与 [gate.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/gate.py)。标量方差缩放由共享 scalar_network 组合提供，逐表示线性
采用 PerIrrepLinear，输入通道归一化由 channel_normalize 声明。
"""

from __future__ import annotations


from ....irreps.channeled import ChanneledIrreps, channeled_coerce
from ....irreps.o3 import Irreps


def _base_C(irreps) -> tuple[Irreps, int]:
    """归一化为 (base Irreps, C)（ChanneledIrreps / (str, C) / 普通 Irreps）。"""
    if isinstance(irreps, ChanneledIrreps):
        return Irreps(irreps.irreps), irreps.num_channels
    if isinstance(irreps, tuple):
        ch = channeled_coerce(irreps)
        return Irreps(ch.irreps), ch.num_channels
    return Irreps(irreps), 1


def mace_coerce(irreps) -> tuple[Irreps, int]:
    """MACE/e3nn 风格 irreps 字符串 → (base Irreps, C)。

    MACE 的 `"32x0e + 32x1o + 32x2e"` 表示每 l 真 mul 32（通道）；
    equitorch 表示 = base `1x0e+1x1o+1x2e` + C=32。要求各块 mul 均匀
    （参考 SC/EPB 的 uniform-mul 限制，dev-docs/20 号 MACE 节）。

    Args:
        irreps: 字符串 / Irreps / ChanneledIrreps / (base, C) 元组。

    Returns:
        (base Irreps, C)。
    """
    if isinstance(irreps, ChanneledIrreps):
        return Irreps(irreps.irreps), irreps.num_channels
    if isinstance(irreps, tuple):
        ch = channeled_coerce(irreps)
        return Irreps(ch.irreps), ch.num_channels
    ir = Irreps(irreps)
    muls = [mul for mul, _ in ir]
    if not muls:
        return ir, 1
    C = muls[0]
    if any(mul != C for mul in muls):
        raise ValueError(f"MACE hidden_irreps 各块 mul 必须均匀（参考限制），got {ir}")
    return Irreps([(1, i) for _, i in ir]), C
