r"""数学描述符与设备执行子模块的构造、配置和复制生命周期。
"""

import copy
import os
from torch import nn


def weighted_tp_grouping_enabled():
    r"""在构造时读取带权TP的路径分组开关。

    Returns:
        bool: EQT_WEIGHTED_TP_GROUPING缺省开启，接受1/true/on与0/false/off，
            忽略大小写及两端空白。

    Raises:
        ValueError: 环境变量值不属于支持标识。
    """
    value = os.environ.get("EQT_WEIGHTED_TP_GROUPING", "1").strip().lower()
    if value in ("1", "true", "on"):
        return True
    if value in ("0", "false", "off"):
        return False
    raise ValueError("EQT_WEIGHTED_TP_GROUPING must be 1/0, true/false or on/off")


class RebuildableExecution(nn.Module):
    r"""依据数学计划及设备锚点重建执行子模块。

    子类声明execution_members并实现_build_execution。参数、数学计划和设备/
    精度锚点按模块复制规则处理，执行子模块在复制后的锚点上重新构造。
    各后端的设备/精度迁移通过其_apply实现相应重建。

    Attributes:
        execution_policy (str): auto或autograd。
        execution_members (tuple[str, ...]): 子类声明的可重建子模块成员。
    """

    execution_policy = "auto"

    def execution_method(self, anchor, cuda_method):
        r"""根据锚点和执行策略选择设备后端方法。

        Args:
            anchor (torch.Tensor): 声明当前执行设备与精度的锚点。
            cuda_method (str): CUDA且auto策略下使用的方法名。

        Returns:
            str: 满足CUDA/auto条件时的cuda_method，其余为naive。
        """
        return (
            cuda_method
            if anchor.is_cuda and self.execution_policy == "auto"
            else "naive"
        )

    def set_execution_policy(self, policy):
        r"""设置执行策略并重建当前后端。

        Args:
            policy (str): auto或autograd。

        Raises:
            ValueError: 策略标识无效。
        """
        if policy not in ("auto", "autograd"):
            raise ValueError("Execution policy must be auto or autograd")
        self.execution_policy = policy
        self._build_execution()

    def _finalize_execution(self):
        r"""将依赖后端及设备的派生常量排除在检查点状态之外。
        """
        for name in self.execution_members:
            cache = self._modules.get(name)
            if cache is not None:
                for module in cache.modules():
                    module._non_persistent_buffers_set.update(module._buffers)

    def __deepcopy__(self, memo):
        result = type(self).__new__(type(self))
        memo[id(self)] = result
        for name, value in self.__dict__.items():
            if name == "_modules":
                result.__dict__[name] = {
                    key: copy.deepcopy(module, memo)
                    for key, module in value.items()
                    if key not in self.execution_members
                }
            else:
                result.__dict__[name] = copy.deepcopy(value, memo)
        result._build_execution()
        for name in self.execution_members:
            original = self._modules.get(name)
            rebuilt = result._modules.get(name)
            if original is not None and rebuilt is not None:
                rebuilt.train(original.training)
        return result


def clear_execution_caches(module):
    r"""调用模块树中提供的执行缓存清理钩子。

    Args:
        module (torch.nn.Module): 参数拓扑或执行状态发生变化的模块树。
    """
    for child in module.modules():
        clear = getattr(child, "clear_execution_cache", None)
        if clear is not None:
            clear()


def configure_execution(module, *, policy):
    r"""配置当前多项式执行器并保留模型权重。

    数学定义为

    $$
    \begin{gathered}
    f_{\rm execution}(x;\theta)=f_{\rm declared}(x;\theta)
    \end{gathered}
    $$

    该函数选择执行后端，数学路径与学习参数由构造期计划定义。实际浮点舍入随执行策略变化。

    Args:
        module (torch.nn.Module): 包含可重建多项式运算的原生原语或模型树。
        policy (str): auto 在支持的自动微分域内按设备选择执行方式，对称缩并的
            uniform 内核用于无需自动微分的推理。autograd 在 CPU/CUDA 上采用
            普通 PyTorch 多项式运算，支持部分融合自定义内核缺失的高阶导数。

    Returns:
        int: 已配置的执行器数量。策略在设备、精度迁移及深拷贝后保留，描述符、
            参数身份和检查点数值保持一致。请在编译后的张量计算之外配置。
    """
    if policy not in ("auto", "autograd"):
        raise ValueError("Execution policy must be auto or autograd")
    executors = [
        child for child in module.modules() if isinstance(child, RebuildableExecution)
    ]
    for child in executors:
        child.set_execution_policy(policy)
    clear_execution_caches(module)
    return len(executors)
