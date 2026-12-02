r"""按显式缩并分段保存可训练性与元素条件权重表。

各段保存独立的元素、路径和通道坐标，提供整数取行、连续系数混合或单行共享。
"""

import torch
from torch import nn
from torch.nn import functional as F


from ..core._parameters import FixedParameter


class ContractionWeights(nn.Module):
    r"""按缩并分段保存独立元素、基底和通道参数。

    数学定义为

    $$
    \begin{gathered}
    w_{\alpha c}(z)=W_{z,\alpha c},\qquad w_{\alpha c}(a)=\sum_z a_z W_{z,\alpha c}
    \end{gathered}
    $$

    Args:
        plan (equitorch.irreps.ContractionPlan): 定义次数及输出副本逻辑存储的缩并计划。
        num_elements (int): 模型全局元素行数，独立于当前图批次。
        trainability (typing.Mapping[str, bool] | None): 以全部段键为键的可选逐段标志，默认跟随基活跃性。
            冻结坐标注册为固定 Parameter。来源配置可声明活跃冻结段或非活跃可训练
            段，以保留实际来源参数化。

    Shape: 形状
        segments[key] 为 (num_elements,P_segment,C)。forward(indices) 返回
        (...,plan.weight_numel) 外部缩并权重。mix(coefficients) 将
        (...,num_elements) 线性混合为 (...,plan.weight_numel)，系数按原值使用。
        shared() 返回 (plan.weight_numel,)，要求恰有一个元素行。
    """

    def __init__(self, plan, num_elements, *, trainability=None):
        super().__init__()
        if (
            not isinstance(num_elements, int)
            or isinstance(num_elements, bool)
            or num_elements < 1
        ):
            raise ValueError("num_elements must be positive integer")
        self.plan, self.num_elements = plan, num_elements
        self.weight_numel = plan.weight_numel
        if trainability is not None and set(trainability) != {
            segment.key for segment in plan.segments
        }:
            raise ValueError("Trainability must declare every contraction segment")
        params = {}
        for segment in plan.segments:
            flag = segment.active if trainability is None else trainability[segment.key]
            value = torch.zeros(num_elements, segment.num_paths, plan.channels)
            if flag and segment.num_paths:
                nn.init.uniform_(value, -0.5, 0.5)
                params[segment.key] = nn.Parameter(value)
            else:
                params[segment.key] = FixedParameter(value)
        self.segments = nn.ParameterDict(params)

    def forward(self, indices):
        r"""读取声明的参数段并保留独立可训练性标志。

        Args:
            indices (torch.Tensor): 任意形状的整数元素行索引，按模型全局表从零编号。

        Returns:
            torch.Tensor: 外部缩并权重 (...,plan.weight_numel)。
        """
        if indices.dtype not in (torch.int32, torch.int64):
            raise ValueError("Element indices must be integer tensors")
        return torch.cat(
            [
                F.embedding(indices, self.segments[segment.key].flatten(-2))
                for segment in self.plan.segments
            ],
            dim=-1,
        )

    def mix(self, coefficients):
        r"""线性混合实际表行并保留标量条件梯度。

        Args:
            coefficients (torch.Tensor): 实浮点系数 (...,num_elements)，允许有符号及
                未归一化系数，按输入值直接线性组合。

        Returns:
            torch.Tensor: 关于 coefficients 线性的外部权重 (...,plan.weight_numel)。
        """
        if (
            coefficients.ndim < 1
            or coefficients.shape[-1] != self.num_elements
            or not coefficients.is_floating_point()
        ):
            raise ValueError(
                "Condition coefficients require floating (...,num_elements)"
            )
        return torch.cat(
            [
                torch.matmul(coefficients, self.segments[segment.key].flatten(-2))
                for segment in self.plan.segments
            ],
            dim=-1,
        )

    def shared(self):
        r"""返回与元素选择无关的共享逻辑参数行。

        Returns:
            torch.Tensor: 保留实际可训练标志的扁平外部权重 (plan.weight_numel,)。

        Raises:
            ValueError: 权重提供者包含多个元素行。
        """
        if self.num_elements != 1:
            raise ValueError("Shared contraction weights require exactly one row")
        return torch.cat(
            [self.segments[segment.key].reshape(-1) for segment in self.plan.segments]
        )


def mace_trainability(plan):
    """按 MACE 次数标记与参数列表顺序生成段训练标志。

    Args:
        plan (ContractionPlan): 缩并次数、输出副本与原始基活跃性计划。

    Returns:
        dict[str, bool]: 每段 key 对应的训练标志。来源按升序次数保存零标记，
            并用标记位置索引降序参数列表，该函数保留对应角色。
    """
    activity = {
        (segment.degree, segment.output_irrep, segment.output_copy): segment.active
        for segment in plan.segments
    }
    result = {}
    for segment in plan.segments:
        maximum = plan.correlation[segment.output_irrep]
        marker = maximum if segment.degree == maximum else maximum - segment.degree
        result[segment.key] = activity[
            (marker, segment.output_irrep, segment.output_copy)
        ]
    return result
