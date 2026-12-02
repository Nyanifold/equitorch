r"""固定轴选择、唯一位置覆盖及其自动微分。

表示、节点和门路由通过上层计划声明索引。共享核保留其余张量轴，
重复读取的伴随在输入位置求和，低精度策略选择相应实际归约表达式。
"""

import torch


@torch.compiler.allow_in_graph
class _LowPrecisionGather(torch.autograd.Function):
    r"""以显式线性自动微分保留index_select的低精度累加语义。
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(value, index, dim):
        return value.index_select(dim, index)

    @staticmethod
    def setup_context(ctx, inputs, output):
        value, index, ctx.dim = inputs
        ctx.shape = value.shape
        ctx.save_for_backward(index)
        ctx.save_for_forward(index)

    @staticmethod
    def backward(ctx, gradient):
        return (
            _LowPrecisionScatter.apply(
                gradient, ctx.saved_tensors[0], ctx.dim, ctx.shape
            ),
            None,
            None,
        )

    @staticmethod
    def jvp(ctx, tangent, index_tangent, dim_tangent):
        return _LowPrecisionGather.apply(tangent, ctx.saved_tensors[0], ctx.dim)


@torch.compiler.allow_in_graph
class _LowPrecisionScatter(torch.autograd.Function):
    r"""低精度选择的转置算子，提供直接的线性JVP。
    """

    generate_vmap_rule = True

    @staticmethod
    def forward(value, index, dim, shape):
        return value.new_zeros(shape).index_add(dim, index, value)

    @staticmethod
    def setup_context(ctx, inputs, output):
        value, index, ctx.dim, ctx.shape = inputs
        ctx.save_for_backward(index)
        ctx.save_for_forward(index)

    @staticmethod
    def backward(ctx, gradient):
        return (
            _LowPrecisionGather.apply(gradient, ctx.saved_tensors[0], ctx.dim),
            None,
            None,
            None,
        )

    @staticmethod
    def jvp(ctx, tangent, index_tangent, dim_tangent, shape_tangent):
        return _LowPrecisionScatter.apply(
            tangent, ctx.saved_tensors[0], ctx.dim, ctx.shape
        )


def gather_axis(value, index, *, dim, wrap_negative=False, accumulation="wide"):
    r"""沿显式张量轴选择、复制或置换固定索引位置。

    对固定选择矩阵 G，输出 y=Gx，JVP 为 G delta_x，VJP 为 G^T grad_y。
    重复索引的逆向贡献在相同输入位置相加。

    Args:
        value (torch.Tensor): 非零秩输入张量。
        index (torch.Tensor): 同设备的一维INT32或INT64索引，允许重复和空索引。
        dim (int): 显式读取轴，支持合法负轴编号。
        wrap_negative (bool): 对负索引加一次所选轴长度，使用Python负索引域。
        accumulation (str): wide使用gather及其scatter_add反向。input在FP16/BF16
            使用index_select/index_add和显式线性AD。advanced在FP16/BF16使用
            高级索引及其index_put反向。其他dtype使用gather路线。

    Returns:
        torch.Tensor: 所选轴长度为索引数，其余轴保持。各策略具有相同数学坐标，
            低精度重复索引归约的舍入按所选算子决定。

    Note:
        索引本身为离散元数据。表示标签、所用作用群及索引位置的意义
        由上层布局计划声明，该函数直接按索引执行张量操作。
    """
    if (
        value.ndim == 0
        or isinstance(dim, bool)
        or not isinstance(dim, int)
        or not -value.ndim <= dim < value.ndim
    ):
        raise ValueError("Gather requires an explicit valid input axis")
    if (
        index.ndim != 1
        or index.dtype not in (torch.int32, torch.int64)
        or index.device != value.device
    ):
        raise ValueError(
            "Gather indices require one integer vector on the input device"
        )
    if not isinstance(wrap_negative, bool):
        raise ValueError("Negative-index policy must be bool")
    if accumulation not in ("wide", "input", "advanced"):
        raise ValueError("Gather accumulation must be wide, input or advanced")
    dim = dim % value.ndim
    if wrap_negative:
        index = torch.where(index < 0, index + value.shape[dim], index)
    if accumulation == "input" and value.dtype in (torch.float16, torch.bfloat16):
        return _LowPrecisionGather.apply(value, index, dim)
    if accumulation == "advanced" and value.dtype in (torch.float16, torch.bfloat16):
        indices = [slice(None)] * value.ndim
        indices[dim] = index.to(torch.long)
        return value[tuple(indices)]
    shape = list(value.shape)
    shape[dim] = index.numel()
    indices = (
        index.to(torch.long)
        .reshape(*((1,) * dim), -1, *((1,) * (value.ndim - dim - 1)))
        .expand(shape)
    )
    return torch.gather(value, dim, indices)


def overwrite_axis(value, index, updates, *, dim):
    r"""沿显式轴覆盖固定唯一位置，保留其他位置的输入值。

    设 S 将updates嵌入选定位置，Q=S S^T，结果为 z=(I-Q)x+S u。
    输入伴随为 (I-Q)grad_z，updates伴随为 S^T grad_z。

    Args:
        value (torch.Tensor): 原始非零秩张量。
        index (torch.Tensor): 同设备的一维INT32或INT64有效位置，调用方保证唯一。
        updates (torch.Tensor): 与value匹配的dtype、设备及其他轴，
            覆盖轴长度等于索引数。
        dim (int): 显式覆盖轴，支持合法负轴编号。

    Returns:
        torch.Tensor: 与value同形，按唯一索引完成函数式覆盖的结果。

    Note:
        上层固定计划负责索引唯一性。零嵌入以零张量为value，保留同一导数规则。
    """
    if (
        value.ndim == 0
        or isinstance(dim, bool)
        or not isinstance(dim, int)
        or not -value.ndim <= dim < value.ndim
    ):
        raise ValueError("Overwrite requires an explicit valid input axis")
    dim %= value.ndim
    shape = list(value.shape)
    shape[dim] = index.numel()
    if (
        index.ndim != 1
        or index.dtype not in (torch.int32, torch.int64)
        or index.device != value.device
        or updates.shape != tuple(shape)
        or updates.dtype != value.dtype
        or updates.device != value.device
    ):
        raise ValueError("Overwrite updates must match the unique planned axis storage")
    indices = (
        index.to(torch.long)
        .reshape(*((1,) * dim), -1, *((1,) * (value.ndim - dim - 1)))
        .expand(shape)
    )
    return value.scatter(dim, indices, updates)
