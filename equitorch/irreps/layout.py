"""缓存系数置换，并按显式声明重塑通道轴。"""

from __future__ import annotations

import torch
from torch import nn

from .blocks import IrrepsLayout
from .order import IrrepsOrderPlan
from .o3 import Irreps


class TransposeIrrepsLayout(nn.Module):
    r"""在 ir_mul 与 mul_ir 存储之间转置规范表示块。

    数学定义为

    $$
    \begin{gathered}
    x_{\rm canonical}[m\mu+a]=x_{\rm source}[ad+m]
    \end{gathered}
    $$

    Args:
        irreps (Irreps | str | typing.Iterable): 包含实际扁平副本数的规范数学表示。
        device (torch.device | str | int | None): 缓存整数索引缓冲区的构造设备。

    Shape: 形状
        双向均接收 (...,dim_irreps)，保留全部前导轴。

    Note: 说明
        转置仅改变块内分量与副本顺序。任意来源块的排序合并由 IrrepsOrderPlan
        负责。使用前应将模块迁移到输入设备。构造时准备不可变块切片及双向整数
        置换，前向通过块视图与拼接执行。

    Attributes:
        block_transposes: 固定 (start,stop,component_dim,multiplicity) 块，保留独立段边界。
        to_source_index: 按声明副本与分量顺序排列的规范索引。
        to_canonical_index: 逆向固定分量与副本置换。
    """

    def __init__(self, irreps, *, device=None):
        super().__init__()
        self._initialize((Irreps(irreps),), device)

    @classmethod
    def from_segments(cls, segments, *, device=None):
        r"""为拼接特征组准备独立块转置。

        Args:
            segments (typing.Iterable[Irreps]): 各独立存储组的规范表示，例如 MACE
                node_feats 中分别存储的交互输出。
            device (torch.device | str | int | None): 缓存整数索引的构造设备。

        Returns:
            TransposeIrrepsLayout: 保留段顺序和边界的缓存转置模块。
        """
        result = cls.__new__(cls)
        nn.Module.__init__(result)
        result._initialize(tuple(Irreps(value) for value in segments), device)
        return result

    def _initialize(self, segments, device):
        self.segments = segments
        self.plans = tuple(IrrepsOrderPlan(ir, storage="mul_ir") for ir in segments)
        source, canonical, blocks, offset = [], [], [], 0
        for plan in self.plans:
            source.extend(offset + index for index in plan.from_canonical)
            canonical.extend(offset + index for index in plan.to_canonical)
            blocks.extend(
                (offset + block.start, offset + block.stop, block.irrep.dim, block.multiplicity)
                for block in plan.layout.blocks
            )
            offset += plan.layout.dim
        self.dim = offset
        self.block_transposes = tuple(blocks)
        self.is_identity = source == list(range(offset))
        self.register_buffer(
            "to_source_index",
            torch.tensor(source, dtype=torch.long, device=device),
            persistent=False,
        )
        self.register_buffer(
            "to_canonical_index",
            torch.tensor(canonical, dtype=torch.long, device=device),
            persistent=False,
        )

    def _validate(self, x):
        if x.ndim < 1 or x.shape[-1] != self.dim:
            raise ValueError(f"Expected trailing representation dimension {self.dim}")

    def ir_mul_to_mul_ir(self, x):
        r"""将规范分量与副本顺序转换为副本与分量顺序。

        Args:
            x (torch.Tensor): 规范张量 (...,dim_irreps)。

        Returns:
            torch.Tensor: 形状相同、采用 mul_ir 存储的结果。
        """
        self._validate(x)
        if self.is_identity:
            return x
        return torch.cat(
            [x[..., start:stop].unflatten(-1, (dim, copies)).transpose(-2, -1).flatten(-2)
             for start, stop, dim, copies in self.block_transposes],
            dim=-1,
        )

    def mul_ir_to_ir_mul(self, x):
        r"""将副本与分量顺序转换为规范分量与副本顺序。

        Args:
            x (torch.Tensor): mul_ir 存储的 (...,dim_irreps) 张量。

        Returns:
            torch.Tensor: 形状相同、采用规范存储的结果。
        """
        self._validate(x)
        if self.is_identity:
            return x
        return torch.cat(
            [x[..., start:stop].unflatten(-1, (copies, dim)).transpose(-2, -1).flatten(-2)
             for start, stop, dim, copies in self.block_transposes],
            dim=-1,
        )

    def forward(self, x):
        r"""将 (...,dim_irreps) 从 ir_mul 转为 mul_ir 存储。"""
        return self.ir_mul_to_mul_ir(x)

    def extra_repr(self):
        r"""返回声明的表示。"""
        return " | ".join(str(ir) for ir in self.segments)


class IrrepsReshape(nn.Module):
    r"""按显式通道声明重塑原生扁平系数。

    数学定义为

    $$
    \begin{gathered}
    x_{\rm flat}[jC+c]=x_{\rm channels}[j,c]
    \end{gathered}
    $$

    Args:
        irreps (equitorch.irreps.ChanneledIrreps | tuple): ChanneledIrreps 或
            (base Irreps,C)，支持非均匀基础副本数，独立 C 轴必须显式声明。

    Shape: 形状
        to_channels 将 (...,D*C) 转为 (...,D,C)，to_flat 执行逆重塑。

    Note: 说明
        两种运算均保留原生 (分量,基础副本,通道) 顺序，使用 reshape。
        布局允许时共享存储，非连续输入可能产生重塑副本。
    """

    def __init__(self, irreps):
        super().__init__()
        self.layout = IrrepsLayout(irreps)
        if not self.layout.channeled:
            raise TypeError("IrrepsReshape requires explicitly declared channels")

    def to_channels(self, x):
        r"""显式展开声明的独立通道轴。

        Args:
            x (torch.Tensor): 原生扁平张量 (...,D*C)。

        Returns:
            torch.Tensor: 形状为 (...,D,C) 的视图或重塑结果。
        """
        if x.ndim < 1 or x.shape[-1] != self.layout.flat_dim:
            raise ValueError(
                f"Expected flat representation dimension {self.layout.flat_dim}"
            )
        return x.reshape(*x.shape[:-1], self.layout.dim, self.layout.channels)

    def to_flat(self, x):
        r"""合并声明的系数轴与通道轴。

        Args:
            x (torch.Tensor): 原生张量 (...,D,C)。

        Returns:
            torch.Tensor: 形状为 (...,D*C) 的结果。
        """
        self.layout.validate(x)
        return x.reshape(*x.shape[:-2], self.layout.flat_dim)

    def forward(self, x):
        r"""将 (...,D*C) 转换为声明的 (...,D,C) 存储。"""
        return self.to_channels(x)
