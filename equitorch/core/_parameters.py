r"""多体逻辑坐标中的固定训练属性与Parameter检查点状态。
"""

from torch import nn


class FixedParameter(nn.Parameter):
    r"""训练标志保持冻结的Parameter坐标。

    保存数值进入参数检查点。requires_grad_调用始终保留False，
    数值可由加载或显式赋值更新。内部非活跃逻辑权重使用这一状态角色。

    Args:
        data (torch.Tensor): 固定训练属性的实际数值。
        requires_grad (bool): 须为False，True触发ValueError。
    """

    def __new__(cls, data, requires_grad=False):
        if requires_grad:
            raise ValueError("FixedParameter cannot declare trainable coordinates")
        return super().__new__(cls, data, requires_grad=False)

    def requires_grad_(self, requires_grad=True):
        r"""保留冻结标志并返回参数自身。

        Args:
            requires_grad (bool): 调用请求，结果始终保留False。

        Returns:
            FixedParameter: 同一冻结参数。
        """
        return super().requires_grad_(False)
