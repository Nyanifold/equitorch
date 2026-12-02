"""带显式参数表的共享标量仿射与归一化组合。"""

import torch
from torch import nn
from ...core._indexing import gather_axis


def scale_shift(x, scale=None, shift=None, *, operation="affine", fused=False):
    r"""按声明计算标量乘加或减除。

    数学定义为

    $$
    \begin{gathered}
    y=sx+b\quad\text{(affine)},\qquad y=(x-b)/s\quad\text{(normalize)}
    \end{gathered}
    $$

    Args:
        x (torch.Tensor): 不变标量张量或已选定的表示块。
        scale (float | torch.Tensor | None): 显式广播系数，None 使用恒等缩放。
        shift (float | torch.Tensor | None): 显式广播偏移或 None。应用于表示时，
            调用方须将非零偏移限制为不变标量特征。
        operation (str): affine 计算 scale*x+shift，normalize 计算 (x-shift)/scale。
        fused (bool): 两个仿射系数均存在时是否使用 addcmul，以保留实际融合舍入。
            该融合分支要求 scale 与 shift 均为张量，关闭的系数对应运算省略。

    Returns:
        torch.Tensor: 保留 PyTorch 精度提升与声明运算顺序的结果。
    """
    if operation not in ("affine", "normalize") or (fused and operation != "affine"):
        raise ValueError("Unknown scalar scale/shift arithmetic")
    if operation == "normalize":
        if shift is not None:
            x = x - shift
        return x if scale is None else x / scale
    if fused and scale is not None and shift is not None:
        return torch.addcmul(shift, scale, x)
    if scale is not None:
        x = x * scale
    return x if shift is None else x + shift


class ScalarScaleShift(nn.Module):
    r"""应用标量表并保留独立参数空间。

    数学定义为

    $$
    \begin{gathered}
    y=s\odot x+b\quad\text{或}\quad y=(x-b)\oslash s
    \end{gathered}
    $$

    scale 与 shift 独立按共享或索引参数表读取，运算由 operation 指定。

    Args:
        scale (float | torch.Tensor | None): 实际缩放张量，空值或 None 表示关闭。
        shift (float | torch.Tensor | None): 实际偏移张量，空值或 None 表示关闭。
        scale_mode (str): shared、indexed 或首表轴 embedding 查询。indexed
            接受范围内 Python 负索引，embedding 保留非负编号域及对应梯度运算。
        shift_mode (str): 独立系数查询策略。
        scale_trainable (bool | None): None 注册缓冲区，布尔值注册 Parameter，
            False 对应真实冻结参数。
        shift_trainable (bool | None): 独立缓冲区或参数注册策略。
        compute_dtype (torch.dtype | None): 运算前可选显式输入转换精度。
        operation (str): affine 或 normalize，默认 affine 支持零缩放。
        fused (bool): 是否使用 addcmul 保留实际参考融合舍入。

    Shape: 形状
        输入 (N,...) 与可选索引 (N,) 生成同形状输出。索引标量表保留构造形状，
        尾部单轴向显式标量特征轴广播。
    """

    def __init__(
        self,
        scale=None,
        shift=None,
        *,
        scale_mode="shared",
        shift_mode="shared",
        scale_trainable=None,
        shift_trainable=None,
        compute_dtype=None,
        operation="affine",
        fused=False,
    ):
        super().__init__()
        if scale_mode not in ("shared", "indexed", "embedding") or shift_mode not in (
            "shared",
            "indexed",
            "embedding",
        ):
            raise ValueError("Coefficient lookup must be shared or indexed")
        if operation not in ("affine", "normalize") or (
            fused and operation != "affine"
        ):
            raise ValueError("Unknown scalar scale/shift arithmetic")
        self.scale_mode, self.shift_mode = scale_mode, shift_mode
        self.compute_dtype, self.operation, self.fused = (
            compute_dtype,
            operation,
            bool(fused),
        )
        for name, value, trainable in (
            ("scale", scale, scale_trainable),
            ("shift", shift, shift_trainable),
        ):
            value = None if value is None else torch.as_tensor(value).detach().clone()
            if trainable is not None and value is not None and value.numel():
                self.register_parameter(
                    name, nn.Parameter(value, requires_grad=trainable)
                )
            else:
                self.register_buffer(name, value)

    def _coefficient(self, value, mode, indices, ndim):
        if value is None or value.numel() == 0:
            return None
        if mode in ("indexed", "embedding"):
            if (
                indices is None
                or indices.ndim != 1
                or indices.dtype not in (torch.int32, torch.int64)
            ):
                raise ValueError("Indexed scalar tables require integer indices (N,)")
            if mode == "embedding":
                value = torch.nn.functional.embedding(indices, value)
            else:
                table = value.reshape(1) if value.ndim == 0 else value
                value = gather_axis(table, indices, dim=0, wrap_negative=True)
            value = value.reshape(*value.shape, *(1,) * (ndim - value.ndim))
        return value

    def forward(self, x, indices=None):
        r"""按输入精度策略和独立系数表计算仿射或归一化。

        Args:
            x (torch.Tensor): 待处理特征，索引查询时首轴为样本行。
            indices (torch.Tensor | None): (N,) 整数行索引，查询模式按各系数独立声明。

        Returns:
            torch.Tensor: 与转换后输入同形状的结果，dtype 按实际系数提升。
        """
        if self.compute_dtype is not None:
            x = x.to(self.compute_dtype)
        if indices is not None and (x.ndim < 1 or indices.shape != (x.shape[0],)):
            raise ValueError("Coefficient indices must match the input row axis")
        scale = self._coefficient(self.scale, self.scale_mode, indices, x.ndim)
        shift = self._coefficient(self.shift, self.shift_mode, indices, x.ndim)
        result = scale_shift(
            x, scale, shift, operation=self.operation, fused=self.fused
        )
        if result.shape != x.shape:
            raise ValueError(
                "Scalar coefficient broadcasting must preserve the input shape"
            )
        return result


def type_scalar_table(value, type_names, *, trainable, dtype=torch.float64):
    r"""按模型类型顺序建立标量或类型名字典系数表。

    Args:
        value (float | dict[str, float] | None): 数值、完整类型名字典或 None。
        type_names (typing.Sequence[str]): 全局类型顺序。
        trainable (bool): 数值初值是否展开为逐类型独立坐标。
        dtype (torch.dtype | None): 表构造精度。

    Returns:
        tuple[torch.Tensor, str]: 实际表和 shared/embedding 查询模式，None 对应空表。
    """
    if value is None:
        return torch.empty(0, dtype=dtype), "shared"
    if isinstance(value, (float, int)) and not isinstance(value, bool):
        table = torch.tensor([value], dtype=dtype)
        if trainable:
            table = table.expand(len(type_names)).clone()
    elif isinstance(value, dict) and set(value) == set(type_names):
        table = torch.tensor([value[name] for name in type_names], dtype=dtype)
    else:
        raise ValueError(
            "Type scalar specification must be a number, matching dict, or None"
        )
    table = table.reshape(-1, 1)
    return table, "shared" if table.numel() == 1 else "embedding"


class AtomwiseAffine(nn.Module):
    r"""使用实际逐类型仿射坐标进行字典标量读出。

    数学定义为

    $$
    \begin{gathered}
    y_i=s_{z_i}x_i+b_{z_i}
    \end{gathered}
    $$

    Args:
        field (str): 形状为 (N,1) 的输入标量字段。
        type_names (typing.Sequence[str]): 固定模型全局类型顺序。
        scales (float | dict[str, float] | None): 标量、类型名字典或 None。
        shifts (float | dict[str, float] | None): 独立标量、字典或 None。
        scales_trainable (bool): True 注册为 Parameter，否则为缓冲区。
        shifts_trainable (bool): 独立偏移注册策略。
        out_field (str | None): 输出键，默认覆盖 field。
        type_key (str): 显式类型编号字段，可包含超出 N 的幽灵节点行。
        compute_dtype (torch.dtype | None): 融合仿射前声明的标量输入转换精度。

    Shape: 形状
        更新规范字典中的 out_field (N,1)，幽灵类型行显式截取至局部标量字段行域。
    """

    def __init__(
        self,
        field,
        *,
        type_names,
        scales=None,
        shifts=None,
        scales_trainable=False,
        shifts_trainable=False,
        out_field=None,
        type_key="atom_types",
        compute_dtype=torch.float64,
    ):
        super().__init__()
        if not type_names or len(set(type_names)) != len(type_names):
            raise ValueError("Declare a unique nonempty model type order")
        self.field, self.out_field, self.type_key = (
            field,
            field if out_field is None else out_field,
            type_key,
        )
        self.type_names = tuple(type_names)
        scale, sm = type_scalar_table(
            scales, self.type_names, trainable=scales_trainable, dtype=compute_dtype
        )
        shift, tm = type_scalar_table(
            shifts, self.type_names, trainable=shifts_trainable, dtype=compute_dtype
        )
        self.affine = ScalarScaleShift(
            scale,
            shift,
            scale_mode=sm,
            shift_mode=tm,
            scale_trainable=True if scales_trainable else None,
            shift_trainable=True if shifts_trainable else None,
            compute_dtype=compute_dtype,
            fused=True,
        )

    def forward(self, data):
        r"""读取原子标量与可选类型编号，并原位写入仿射结果。

        Args:
            data (dict[str, torch.Tensor]): 含 field (N,1)，查表时还须含 type_key，
                类型字段展平后截取前 N 行。

        Returns:
            dict[str, torch.Tensor]: 输入字典本身，out_field 被写入计算结果。
        """
        x = data[self.field]
        if x.ndim != 2 or x.shape[1] != 1:
            raise ValueError("Atomwise affine field must have shape (N,1)")
        indices = (
            data[self.type_key].reshape(-1)[: x.shape[0]]
            if self.type_key in data
            else None
        )
        data[self.out_field] = self.affine(x, indices)
        return data
