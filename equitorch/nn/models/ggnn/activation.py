"""GGNN 激活函数表（EquFlash / EquFlashV2 共用）。

参考源码:
- [activation.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash/nn/activation.py)
- [activation.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2/nn/activation.py)
"""

from __future__ import annotations

import torch
from ....core.scalar_functions import shifted_softplus


ACTIVATION = {
    "relu": torch.nn.functional.relu,
    "silu": torch.nn.functional.silu,
    "tanh": torch.tanh,
    "abs": torch.abs,
    "ssp": shifted_softplus,
    "sigmoid": torch.sigmoid,
    "elu": torch.nn.functional.elu,
}
ACTIVATION_FOR_EVEN = {
    "ssp": shifted_softplus,
    "silu": torch.nn.functional.silu,
}
ACTIVATION_FOR_ODD = {"tanh": torch.tanh, "abs": torch.abs}
ACTIVATION_DICT = {"e": ACTIVATION_FOR_EVEN, "o": ACTIVATION_FOR_ODD}


__all__ = [
    "ACTIVATION",
    "ACTIVATION_FOR_EVEN",
    "ACTIVATION_FOR_ODD",
    "ACTIVATION_DICT",
]
