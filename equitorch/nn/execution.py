"""重计算策略，与表示数学和权重参数相互独立。"""

import torch
from torch.utils.checkpoint import CheckpointPolicy, checkpoint, create_selective_checkpoint_contexts


def _retain_immutable_random(context, operation, *args, **kwargs):
    if (
        isinstance(operation, torch._ops.OpOverload)
        and torch.Tag.nondeterministic_seeded in operation.tags
        and not operation._schema.is_mutable
    ):
        return CheckpointPolicy.MUST_SAVE
    return CheckpointPolicy.PREFER_RECOMPUTE


def _compiled_checkpoint_context():
    return create_selective_checkpoint_contexts(_retain_immutable_random)


def checkpoint_call(function, *args, **kwargs):
    r"""以稳定随机决策重计算确定性运算。

    数学定义为

    $$
    \begin{gathered}
    \operatorname{Checkpoint}(f,x)=f(x),\qquad D_x\operatorname{Checkpoint}(f,x)=D_xf(x)
    \end{gathered}
    $$

    Args:
        function (typing.Callable): 待重计算的当前数学函数或模块。
        *args (object): 显式张量和元数据输入，包含保持连接的几何。
        **kwargs (object): 传递给 function 的数学关键字参数。

    Returns:
        object: 采用非重入检查点的函数输出。即时执行按 PyTorch checkpoint 的 RNG 保存范围重放随机状态，编译执行
            保留不可变随机输出，并由后端处理原位采样。
    """
    if torch.compiler.is_compiling():
        return checkpoint(
            function, *args, use_reentrant=False, preserve_rng_state=True,
            context_fn=_compiled_checkpoint_context, **kwargs,
        )
    return checkpoint(function, *args, use_reentrant=False, preserve_rng_state=True, **kwargs)
