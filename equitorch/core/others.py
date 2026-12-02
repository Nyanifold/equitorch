r"""规范不可约表示块的拆分与逐组模块组合。

普通布局沿末轴拆分，带通道布局沿倒数第二轴拆分。各组完整保留所含
(l,p) 块的基础副本与表示分量，子模块声明各自的表示变换。
"""

from collections.abc import Iterable

import torch
from torch import nn

from ..irreps.blocks import IrrepsLayout
from ..irreps.channeled import ChanneledIrreps, _has_o2_prefix, _representation_class
from ..irreps.o2 import IrrepsO2
from ..irreps.o3 import Irreps


class SplitIrreps(nn.Module):
    r"""按固定存储声明拆分规范表示块。

    数学定义为

    $$
    \begin{gathered}
    \operatorname{Split}(x)=(x_{I_1},\ldots,x_{I_K}),\qquad I_1\mathbin{\dot\cup}\cdots\mathbin{\dot\cup}I_K=\{1,\ldots,D\}
    \end{gathered}
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 普通 Irreps 声明 (...,D)，
            显式带通道表示声明 (...,D,C)，基础副本数和通道数独立。
        split_num_irreps: 每组规范 (l,p) 块数。非负整数之和须等于 len(irreps)。
            最多允许一个 -1 或 Ellipsis 接收剩余块，零大小组保留显式空输出表示。

    Attributes:
        layout: 共享的构造期输入布局。
        output_layouts: 各输出组的声明布局。
        irreps_out: 各输出的普通或带通道表示声明。
        split_sizes: 各组分量数，与 C 独立。
        dim: 固定分量轴，普通表示为 -1，带通道表示为 -2。

    Example: 示例
        ```python
        split = SplitIrreps(ChanneledIrreps(Irreps("3x0e+2x1o"), 10), [1, -1])
        a, b = split(torch.randn(5, 9, 10))  # (5,3,10)、(5,6,10)
        ```
    """

    def __init__(self, irreps, split_num_irreps: Iterable[int], *, group=None):
        super().__init__()
        if group is not None:
            grp_cls, _ = _representation_class(group)
        else:
            inner = irreps[0] if isinstance(irreps, tuple) and len(irreps) == 2 else irreps
            grp_cls = (
                IrrepsO2
                if isinstance(inner, IrrepsO2) or _has_o2_prefix(inner)
                else Irreps
            )
        self.layout = IrrepsLayout(irreps, group=grp_cls)
        self.irreps = self.layout.irreps
        self.dim = -2 if self.layout.channeled else -1
        splits = tuple(split_num_irreps)
        for size in splits:
            if size is not Ellipsis and (
                isinstance(size, bool) or not isinstance(size, int) or size < -1
            ):
                raise ValueError(
                    "Group sizes must be nonnegative integers, -1 or Ellipsis"
                )
        wildcards = sum(size is Ellipsis or size == -1 for size in splits)
        if wildcards > 1:
            raise ValueError("split_num_irreps may contain at most one -1 or Ellipsis")
        remaining = len(self.layout.blocks) - sum(
            size for size in splits if size is not Ellipsis and size != -1
        )
        if remaining < 0 or (not wildcards and remaining != 0):
            raise ValueError("Group sizes must sum to the canonical block count")
        self.split_num_irreps = tuple(
            remaining if size is Ellipsis or size == -1 else size for size in splits
        )
        sizes, outputs = [], []
        offset = 0
        for count in self.split_num_irreps:
            blocks = self.layout.blocks[offset : offset + count]
            sizes.append(sum(block.stop - block.start for block in blocks))
            if isinstance(self.irreps, IrrepsO2):
                group_ir = IrrepsO2(
                    [(block.multiplicity, block.irrep) for block in blocks],
                    o2=self.irreps.has_parity,
                )
            else:
                group_ir = Irreps([(block.multiplicity, block.irrep) for block in blocks])
            outputs.append(
                ChanneledIrreps(group_ir, self.layout.channels)
                if self.layout.channeled
                else group_ir
            )
            offset += count
        self.split_sizes = tuple(sizes)
        self.irreps_out = tuple(outputs)
        self.output_layouts = tuple(
            IrrepsLayout(out_group, group=type(self.irreps)) for out_group in outputs
        )
        self.input_dim = self.layout.dim

    def forward(self, x):
        r"""返回各组视图并保留全部前导轴和显式通道。

        Args:
            x (torch.Tensor): 严格符合构造期存储声明的特征。

        Returns:
            tuple[torch.Tensor, ...]: 使用各自输出布局的张量。
        """
        self.layout.validate(x)
        return torch.split(x, self.split_sizes, dim=self.dim)

    def extra_repr(self):
        r"""返回规范输入及各组分量数摘要。"""
        return f"irreps={self.irreps}, sizes={self.split_sizes}"


class Separable(nn.Module):
    r"""对声明的规范表示分组分别应用独立模块。

    数学定义为

    $$
    \begin{gathered}
    y=\operatorname{concat}\bigl(f_1(x_{I_1}),\ldots,f_K(x_{I_K})\bigr)
    \end{gathered}
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 普通或显式带通道的输入表示。
        split_num_irreps (typing.Iterable): 各组规范块数，与 SplitIrreps 相同。
        sub_modules (typing.Iterable[torch.nn.Module | None]): 每组一个模块，None 表示透传该组。
        cat_after (bool): 是否沿声明的分量轴拼接结果，否则返回各组结果列表。
            各模块可改变组大小，拼接时其余轴必须匹配，且至少有一个分组。

    Shape: 形状
        输入采用构造时确定的 (...,D) 或 (...,D,C) 存储。每个子模块负责自身
        声明的表示变换，并满足相应等变性要求。
    """

    def __init__(self, irreps, split_num_irreps, sub_modules, cat_after=True, *, group=None):
        super().__init__()
        self.split = SplitIrreps(irreps, split_num_irreps, group=group)
        self.irreps = self.split.irreps
        self.dim = self.split.dim
        self.cat_after = bool(cat_after)
        self.sub_modules = nn.ModuleList(
            module if module is not None else nn.Identity() for module in sub_modules
        )
        if len(self.sub_modules) != len(self.split.split_sizes):
            raise ValueError("sub_modules length must equal the number of split groups")

    def forward(self, x):
        r"""将各拆分组交给同位置模块，并按构造策略组合返回值。

        Args:
            x (torch.Tensor): 符合构造期输入布局的特征张量。

        Returns:
            torch.Tensor | list[torch.Tensor]: 拼接结果或各组结果列表。
        """
        output = [
            module(chunk) for module, chunk in zip(self.sub_modules, self.split(x))
        ]
        return torch.cat(output, dim=self.dim) if self.cat_after else output

    def extra_repr(self):
        r"""返回表示拆分与输出组合摘要。"""
        return f"irreps={self.irreps}, cat_after={self.cat_after}"
