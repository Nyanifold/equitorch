"""显式 SO(3)/O(3) 归一化计划与共享表示统计量。"""

from __future__ import annotations

import math
import torch
from torch import nn

from ..irreps import Irreps, IrrepsLayout
from .normalization_kernels import center_components, inverse_rms, second_moment


class _RepresentationNorm(nn.Module):
    r"""表示归一化的共享实现，公开子类确定具体表示族。
    """

    def __init__(
        self,
        irreps_in,
        *,
        group,
        kind="layer_rms",
        aggregation="per_irrep",
        affine=True,
        center=False,
        epsilon=1e-5,
        pool_channels=None,
        affine_sharing="block",
        batch_axis=0,
    ):
        super().__init__()
        self.layout = IrrepsLayout(irreps_in, group)
        if not self.layout.blocks:
            raise ValueError("Normalization requires a nonempty representation")
        if kind not in ("layer_rms", "layer", "batch_rms", "batch"):
            raise ValueError("Unknown normalization kind")
        if aggregation not in ("per_irrep", "avg_blocks", "global"):
            raise ValueError("Unknown normalization aggregation")
        if kind.endswith("_rms") and center:
            raise ValueError("RMS normalization does not support center=True")
        if affine_sharing not in ("block", "copy"):
            raise ValueError("affine_sharing must be block or copy")
        if not math.isfinite(epsilon) or epsilon < 0:
            raise ValueError("epsilon must be finite and nonnegative")
        self.irreps_in = self.layout.irreps
        self.num_channels = self.layout.channels
        self.kind, self.aggregation, self.center, self.epsilon = (
            kind,
            aggregation,
            center,
            float(epsilon),
        )
        self.pool_channels = (
            not kind.startswith("batch")
            if pool_channels is None
            else bool(pool_channels)
        )
        self.affine_sharing, self.batch_axis = affine_sharing, batch_axis
        count = (
            len(self.layout.blocks)
            if affine_sharing == "block"
            else self.layout.num_copies
        )
        self.weight_shape = (count, self.num_channels)
        self._bias_blocks = {}
        cursor = 0
        if center:
            for index, block in enumerate(self.layout.blocks):
                trivial = (
                    block.irrep.m == 0 and block.irrep.p in (0, 1)
                    if hasattr(block.irrep, "m")
                    else block.irrep.l == 0 and block.irrep.p in (1, None)
                )
                if trivial:
                    copies = 1 if affine_sharing == "block" else block.multiplicity
                    self._bias_blocks[index] = (cursor, cursor + copies)
                    cursor += copies
        self.bias_shape = (cursor, self.num_channels)
        self.register_parameter(
            "weight", nn.Parameter(torch.ones(self.weight_shape)) if affine else None
        )
        self.register_parameter(
            "bias",
            nn.Parameter(torch.zeros(self.bias_shape))
            if affine and center and cursor
            else None,
        )

    def _affine(self, value, shape, name, batch_shape):
        if value is not None and (value.ndim < 2 or tuple(value.shape[-2:]) != shape):
            raise ValueError(f"{name} must have trailing shape {shape}")
        if value is not None:
            prefix = value.shape[:-2]
            if len(prefix) > len(batch_shape) or any(
                a not in (1, b) for a, b in zip(reversed(prefix), reversed(batch_shape))
            ):
                raise ValueError(
                    f"{name} leading axes cannot expand the declared batch/focus shape"
                )

    @torch.autocast("cuda", enabled=False)
    @torch.autocast("cpu", enabled=False)
    def forward(self, x, scale=None, bias=None):
        r"""对声明的表示存储应用统计归一化与可选外部仿射。

        Args:
            x (torch.Tensor): 符合 layout 声明的普通或显式通道特征。
            scale (torch.Tensor | None): 覆盖内部缩放的可广播张量，尾部为 weight_shape。
            bias (torch.Tensor | None): 覆盖内部平凡表示偏置，尾部为 bias_shape。
                仅在 `center=True` 时允许传入外部偏置。

        Returns:
            torch.Tensor: 与 x 同形状的归一化特征。

        Note:
            外部仿射系数为不变标量。跨样本中心化的等变性要求均值池内共同群作用。
        """
        self.layout.validate(x)
        if not self.layout.channeled:
            x = x.unsqueeze(-1)
        batch_ndim = x.ndim - 2
        if self.kind.startswith("batch") and not 0 <= self.batch_axis < batch_ndim:
            raise ValueError("batch_axis must refer to an explicit leading batch axis")
        if bias is not None and not self.center:
            raise ValueError("External bias requires center=True")
        scale = self.weight if scale is None else scale
        bias = self.bias if bias is None else bias
        self._affine(scale, self.weight_shape, "scale", x.shape[:-2])
        self._affine(bias, self.bias_shape, "bias", x.shape[:-2])
        blocks, moments = [], []
        for block in self.layout.blocks:
            value = x[..., block.start : block.stop, :].unflatten(
                -2, (block.irrep.dim, block.multiplicity)
            )
            if self.center:
                axes = (-2, -1) if self.pool_channels else (-2,)
                if self.kind.startswith("batch"):
                    axes = (self.batch_axis,) + axes
                value = center_components(value, axes)
            value = value.flatten(-3, -2)
            variance = second_moment(value, pool_channels=self.pool_channels)
            if self.kind.startswith("batch"):
                variance = variance.mean(dim=self.batch_axis, keepdim=True)
            blocks.append(value)
            moments.append(variance)
        if self.aggregation == "avg_blocks":
            shared = torch.stack(moments, dim=0).mean(dim=0)
            moments = [shared] * len(blocks)
        elif self.aggregation == "global":
            # A coefficient, not a representation block, is one observation.
            total = self.layout.dim
            shared = sum(
                moment * ((block.stop - block.start) / total)
                for moment, block in zip(moments, self.layout.blocks)
            )
            moments = [shared] * len(blocks)
        outputs = []
        for index, (block, value, moment) in enumerate(
            zip(self.layout.blocks, blocks, moments)
        ):
            value = value * inverse_rms(moment, self.epsilon, method="reciprocal_sqrt")
            value = value.unflatten(-2, (block.irrep.dim, block.multiplicity))
            if scale is not None:
                start, stop = (
                    (index, index + 1)
                    if self.affine_sharing == "block"
                    else (block.copy_start, block.copy_stop)
                )
                value = value * scale[..., start:stop, :].unsqueeze(-3)
            if bias is not None and index in self._bias_blocks:
                start, stop = self._bias_blocks[index]
                value = value + bias[..., start:stop, :].unsqueeze(-3)
            outputs.append(value.flatten(-3, -2))
        result = torch.cat(outputs, dim=-2)
        return result if self.layout.channeled else result.squeeze(-1)


class EquivariantNorm(_RepresentationNorm):
    r"""按明确的存储和归约规则归一化规范 SO(3)/O(3) 表示块。

    数学定义为

    $$
    \begin{gathered}
    \widetilde x=x-\mu,\quad v=\operatorname{reduce}(\widetilde x^2),\quad y_{a m c}=\gamma_{a c}\frac{\widetilde x_{a m c}}{\sqrt{v+\epsilon}}+\mathbf1_{l=0,\ p\ne-1}\beta_{a c}
    \end{gathered}
    $$

    RMS 模式取 mu=0。中心化及统计归约轴由 kind、aggregation、pool_channels 声明。偏置仅作用于平凡表示。

    中心化的均值池内须共同施加同一群元素，才能使均值按原表示变换。
    batch 且 center=True 时，跨样本非平凡表示均值只保证这一共同群作用。
    不同图独立旋转时，可按共同作用域分池，或关闭此类跨样本中心化。
    逐位置 layer 中心化及不中心化的 batch_rms 按各自统计范围保持作用律。
    外部 scale、bias 承载平凡表示，由输入生成时也须满足相应作用下的不变性。

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 普通 Irreps 声明
            (...,D)，ChanneledIrreps 声明 (...,D,C)。
        kind (str): layer_rms、layer、batch_rms 或 batch。批归一化沿 batch_axis
            计算本次调用的统计量。
        aggregation (str): per_irrep、块等权的 avg_blocks 或系数等权的 global。
            块大小不同时这些规则产生不同结果。
        affine (bool): 是否持有缩放参数，以及中心化时允许的标量偏置。
        center (bool): 沿副本、通道及可选批次轴减去各分量均值。RMS 模式要求关闭。
            表示分量独立处理，不等价块之间保持分离。
        epsilon (float): 平方根内部的非负稳定常数。
        pool_channels (bool | None): 统计矩与中心化是否归约 C。层模式默认开启，
            批模式默认关闭，可显式覆盖。
        affine_sharing (str): block 或 copy，每个通道拥有独立缩放和偏置。
        batch_axis (int): 批模式归约的显式前导轴，其余特征组轴保持独立。

    Attributes:
        layout: 构造时确定的精确表示计划。
        weight_shape: 缩放参数尾部形状 (...,K,C)，K 为块数或副本数。
        bias_shape: 平凡表示块或副本上的偏置尾部形状 (...,S,C)。
        weight: 内部仿射缩放参数或 None。
        bias: 内部标量偏置或 None，仅分配有效偏置。
    """

    def __init__(
        self,
        irreps_in,
        *,
        kind="layer_rms",
        aggregation="per_irrep",
        affine=True,
        center=False,
        epsilon=1e-5,
        pool_channels=None,
        affine_sharing="block",
        batch_axis=0,
    ):
        super().__init__(
            irreps_in,
            group=Irreps,
            kind=kind,
            aggregation=aggregation,
            affine=affine,
            center=center,
            epsilon=epsilon,
            pool_channels=pool_channels,
            affine_sharing=affine_sharing,
            batch_axis=batch_axis,
        )
