r"""UMA 球面归一化预设与逐阶可学习尺度。
"""

import math
import torch
from torch import nn
from ...feature_normalization import SphericalNorm, NormalizationPolicy


def get_normalization_layer(
    norm_type, lmax, num_channels, eps=1e-5, affine=True, normalization="component"
):
    r"""按来源配置构造共享球面统计预设。

    Args:
        norm_type (str): layer_norm、layer_norm_sh、rms_norm_sh分别选择degree/higher/all。
        lmax (int): 最高角动量L。
        num_channels (int): 独立通道数C。
        eps (float): 根号内稳定常数。
        affine (bool): 是否分配仿射参数。
        normalization (str): component或norm系数统计。

    Returns:
        SphericalNorm: 使用持久统计权重、显式算术与状态策略的共享归一化。

    Raises:
        ValueError: 配置名未知，或rms_norm_sh选择norm统计。
    """
    names = {"layer_norm": "degree", "layer_norm_sh": "higher", "rms_norm_sh": "all"}
    if norm_type not in names:
        raise ValueError(f"Unknown normalization {norm_type}")
    if norm_type == "rms_norm_sh" and normalization == "norm":
        raise ValueError(
            "Reference balanced RMS preset does not support norm normalization"
        )
    return SphericalNorm(
        lmax,
        num_channels,
        scope=names[norm_type],
        normalization=normalization,
        affine=affine,
        epsilon=eps,
        policy=NormalizationPolicy(disable_cpu_autocast=True),
        statistics_persistent=True,
    )


class EquivariantDegreeLayerScale(nn.Module):
    r"""Layer Scale：l=0 权重 1，l>0 权重 1/√(scale_factor*l)。

    数学定义为

    $$
    \begin{gathered}
    y^{(l)}_{mc}=\gamma_{lc}x^{(l)}_{mc},\qquad\gamma_{0c}^{\rm init}=1,\quad\gamma_{lc}^{\rm init}=(sl)^{-1/2}\quad(l>0)
    \end{gathered}
    $$

    实际前向使用保存的 affine_weight，每个阶和通道独立。
    """

    def __init__(self, lmax: int, num_channels: int, scale_factor: float = 2.0) -> None:
        super().__init__()

        self.lmax = lmax
        self.num_channels = num_channels
        self.scale_factor = scale_factor

        self.affine_weight = nn.Parameter(
            torch.ones(1, (self.lmax + 1), self.num_channels)
        )
        for lval in range(1, self.lmax + 1):
            self.affine_weight.data[0, lval, :].mul_(
                1.0 / math.sqrt(self.scale_factor * lval)
            )
        from ...gating import spherical_tensor_gate

        self.gate = spherical_tensor_gate(lmax, lmax, num_channels)

    def __repr__(self) -> str:
        return (
            f"{self.__class__.__name__}(lmax={self.lmax}, "
            f"num_channels={self.num_channels}, "
            f"scale_factor={self.scale_factor})"
        )

    def forward(self, node_input):
        r"""通过纯Gate应用逐阶、逐通道的当前可学习尺度。
        """
        weight = self.affine_weight.squeeze(0).expand(
            *node_input.shape[:-2], self.lmax + 1, self.num_channels
        )
        return self.gate(node_input, weight)
