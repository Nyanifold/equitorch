"""共享标量矩阵、方差尺度与显式归一化组合。"""

import math
from functools import lru_cache
import torch
from torch import nn
from ..core.activations import ScalarActivation
from ..core import scalar_functions
from ..core._layer_norm import scalar_layer_norm


class ScalarLayerNorm(nn.LayerNorm):
    r"""使用原生前向与基于当前输入的自动微分规则归一化不变标量。

    数学定义为

    $$
    \begin{gathered}
    \mu=\langle x\rangle,\quad v=\langle(x-\mu)^2\rangle,\quad y=\gamma\odot\frac{x-\mu}{\sqrt{v+\epsilon}}+\beta
    \end{gathered}
    $$

    Args:
        normalized_shape (int | typing.Sequence[int]): 共同归一化的标量特征轴，
            与 nn.LayerNorm 一致，前导采样及特征组轴独立。
        eps (float): 平方根内部方差稳定常数。
        elementwise_affine (bool): 是否逐归一化坐标注册缩放与偏移。
        bias (bool): 开启逐元素仿射时是否包含偏移。
        device (torch.device | str | int | None): 参数构造设备。
        dtype (torch.dtype | None): 参数构造精度。

    Note: 说明
        继承当前 nn.LayerNorm 参数和状态接口。融合前向按原生执行，原始输入
        提供即时及编译高阶导数所需的可微 VJP/JVP 规则。输入限定为不变标量特征。
    """

    def forward(self, value):
        r"""沿构造时声明的末尾轴应用标量 LayerNorm。"""
        return scalar_layer_norm(
            value, self.normalized_shape, self.weight, self.bias, self.eps
        )


def batched_scalar_mlps(inputs, networks):
    r"""对共享输入的标量网络首层批量求值并保留当前参数连接。

    数学定义为

    $$
    \begin{gathered}
    Y_{b,\ell,:}=\operatorname{MLP}_{\ell}(X_{b,:})
    \end{gathered}
    $$

    Args:
        inputs (torch.Tensor): 浮点标量特征 (...,I)。
        networks (typing.Sequence[torch.nn.Sequential]): 以普通 nn.Linear 起始的
            nn.Sequential 网络序列，网络及首层须无模块钩子。各首层输入宽度
            均为 I，输出宽度和后续层可不同。网络和参数保留原所有权及别名。

    Returns:
        tuple[torch.Tensor, ...]: 各网络标量输出。拼接后的 O×I 首层矩阵通过
            共享线性内核一次应用，再调用各原始后续层。迁移、重载和权重更新立即
            生效，空网络序列返回空元组。
    """
    networks = tuple(networks)
    if not networks:
        return ()
    if inputs.ndim < 1 or not inputs.is_floating_point():
        raise ValueError("Batched scalar networks require floating (...,I) inputs")
    first = []
    for network in networks:
        if (
            type(network) is not nn.Sequential
            or not len(network)
            or type(network[0]) is not nn.Linear
        ):
            raise ValueError("Batched scalar networks must begin with nn.Linear")
        layer = network[0]
        if (
            network._forward_pre_hooks
            or network._forward_hooks
            or layer._forward_pre_hooks
            or layer._forward_hooks
            or network._backward_pre_hooks
            or network._backward_hooks
            or layer._backward_pre_hooks
            or layer._backward_hooks
        ):
            raise ValueError("Batched scalar first layers cannot bypass module hooks")
        if layer.in_features != inputs.shape[-1]:
            raise ValueError("Batched scalar first-layer input widths differ")
        first.append(layer)
    weights = torch.cat([layer.weight for layer in first], dim=0)
    bias = None
    if any(layer.bias is not None for layer in first):
        bias = torch.cat(
            [
                layer.bias
                if layer.bias is not None
                else layer.weight.new_zeros(layer.out_features)
                for layer in first
            ]
        )
    combined = scalar_functions.scalar_linear(inputs, weights, bias)
    values = combined.split(tuple(layer.out_features for layer in first), dim=-1)
    outputs = []
    for value, network in zip(values, networks):
        # Split returns shared-storage views. Ordinary Sequential tails may
        # start with an in-place activation; preserve their fresh-linear-output
        # contract while compilers can eliminate this copy for pure tails.
        value = value.clone()
        for index, layer in enumerate(network):
            if index:
                value = layer(value)
        outputs.append(value)
    return tuple(outputs)


def _compute_second_moment_scale(activation):
    r"""使用固定FP64样本计算来源e3nn的归一化乘数。

    Args:
        activation: 不含可学习参数的纯标量可调用对象。

    Returns:
        Python float: 使用随机种子0生成的一百万个CPU标准正态样本计算的逆RMS。
            该值遵循来源的采样约定，不是理论系数。
    """
    with torch.no_grad():
        _, second = scalar_functions.standard_normal_moments(activation)
        value = second.pow(-0.5).item()
    if not math.isfinite(value) or value <= 0:
        raise ValueError("Scalar activation second moment must be finite and positive")
    return value


_cached_second_moment_scale = lru_cache(maxsize=64)(_compute_second_moment_scale)


def sampled_second_moment_scale(activation):
    r"""以固定标准正态样本计算激活逆 RMS，并按函数种类缓存。

    Args:
        activation (typing.Callable): 采样期间配置固定且支持 CPU FP64 的标量函数。

    Returns:
        float: 一百万样本、seed=0 的逆 RMS，要求有限且为正。已知函数与
            ScriptFunction 使用构造期缓存，其他 callable 每次计算。
    """
    known = (
        torch.sigmoid,
        torch.tanh,
        torch.abs,
        torch.nn.functional.silu,
        torch.nn.functional.gelu,
        torch.nn.functional.mish,
        torch.nn.functional.softplus,
        torch.nn.functional.relu,
        torch.nn.functional.elu,
        scalar_functions.shifted_softplus,
    )
    if any(activation is fn for fn in known) or isinstance(
        activation, torch.jit.ScriptFunction
    ):
        return _cached_second_moment_scale(activation)
    return _compute_second_moment_scale(activation)


class ShiftedSoftplus(nn.Module):
    r"""应用零点为零的共享 Softplus 标量函数。

    数学定义为

    $$
    \begin{gathered}
    y=\log(1+e^x)-\log2
    \end{gathered}
    $$
    """

    def forward(self, x):
        """返回同形状与精度的 softplus(x)-log(2)。"""
        return scalar_functions.shifted_softplus(x)


class ScalarFeedForward(nn.Module):
    r"""组合两个标量仿射映射、隐藏激活与随机失活。

    数学定义为

    $$
    \begin{gathered}
    y=W_2\operatorname{Dropout}\!\left(\phi(W_1x+b_1)\right)+b_2
    \end{gathered}
    $$

    Args:
        in_features (int): 输入标量宽度。
        hidden_features (int): 隐藏标量宽度。
        out_features (int): 输出标量宽度。
        activation (torch.nn.Module | None): 隐藏标量模块，None 使用 SiLU。
        dropout (float): 激活之后的隐藏随机失活率。

    Shape: 形状
        (...,C_in) 映射为 (...,C_out)，全部特征坐标为不变标量，前导采样轴独立保留。
    """

    def __init__(
        self,
        in_features,
        hidden_features,
        out_features,
        *,
        activation=None,
        dropout=0.0,
    ):
        super().__init__()
        if any(
            isinstance(width, bool) or not isinstance(width, int) or width < 1
            for width in (in_features, hidden_features, out_features)
        ):
            raise ValueError("Scalar feed-forward widths must be positive integers")
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not (0 <= dropout <= 1)
        ):
            raise ValueError("Hidden dropout must be a probability in [0,1]")
        if activation is not None and not isinstance(activation, nn.Module):
            raise TypeError("Hidden activation must be an nn.Module or None")
        self.linear_1 = nn.Linear(in_features, hidden_features)
        self.act = nn.SiLU() if activation is None else activation
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.linear_2 = nn.Linear(hidden_features, out_features)

    def forward(self, inputs):
        r"""依次执行隐藏仿射、激活、随机失活与输出仿射。"""
        return self.linear_2(self.dropout(self.act(self.linear_1(inputs))))


class ScalarGatedProduct(nn.Module):
    r"""通过条件门控二次隐藏映射投影标量值。

    隐藏乘积按 `(left*sigmoid(condition))*right` 求值，再随机失活并执行
    最终投影，两个值分支保持所声明的二次乘积结构。

    数学定义为

    $$
    \begin{gathered}
    y=W_2\operatorname{Dropout}\!\left((W_Lx)\odot\sigma(W_gc+b_g)\odot(W_Rx)\right)
    \end{gathered}
    $$

    Args:
        condition_features (int): 不变条件特征宽度 I。
        hidden_features (int): 值输入、乘积及输出宽度 H。
        dropout (float): 门控乘积之后的随机失活率，位于 [0,1]。

    Shape: 形状
        值 (...,G,H)、条件 (...,1,I) 生成 (...,G,H)。G 表示网格点等标量样本，
        单条件轴仅沿 G 广播，全部前导轴须一致，网格投影及检查点策略由调用方负责。
    """

    def __init__(self, condition_features, hidden_features, *, dropout=0.0):
        super().__init__()
        if any(
            isinstance(width, bool) or not isinstance(width, int) or width < 1
            for width in (condition_features, hidden_features)
        ):
            raise ValueError("Gated product widths must be positive integers")
        if (
            isinstance(dropout, bool)
            or not isinstance(dropout, (int, float))
            or not (0 <= dropout <= 1)
        ):
            raise ValueError("Gated product dropout must be a probability in [0,1]")
        self.condition_features = condition_features
        self.hidden_features = hidden_features
        self.gating_linear = nn.Linear(condition_features, hidden_features)
        self.gate_act = nn.Sigmoid()
        self.grid_linear_1 = nn.Linear(hidden_features, 2 * hidden_features, bias=False)
        self.grid_drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.grid_linear_2 = nn.Linear(hidden_features, hidden_features, bias=False)

    def forward(self, values, conditions):
        r"""按显式条件共享规则计算二次标量网络。

        Args:
            values (torch.Tensor): 标量采样 (...,G,H)。
            conditions (torch.Tensor): 共享标量条件 (...,1,I)。

        Returns:
            torch.Tensor: 与 values 同形状的标量采样。
        """
        if (
            values.ndim < 2
            or values.shape[-1] != self.hidden_features
            or conditions.shape != (*values.shape[:-2], 1, self.condition_features)
        ):
            raise ValueError("Gated product value/condition axes differ")
        gates = self.gate_act(self.gating_linear(conditions))
        left, right = self.grid_linear_1(values).chunk(2, dim=-1)
        product = (left * gates) * right
        return self.grid_linear_2(self.grid_drop(product))


class ScalarAffine(nn.Module):
    r"""组合标量仿射映射、激活及可选残差缩放。

    数学定义为

    $$
    \begin{gathered}
    y=\tau\,\phi(Wx+b)+\mathcal R(x)
    \end{gathered}
    $$

    未启用 timestep 时 tau=1。residual 为 none、add、double 时，R 分别为零、x、拼接的 (x,x)。

    Args:
        in_features (int): 输入标量宽度。
        out_features (int): 输出标量宽度。
        bias (bool): 是否包含输出偏置。
        activation (typing.Callable | None): 标量激活，None 采用恒等函数。
        compute_dtype (torch.dtype | None): 显式输入计算精度，None 保留输入精度。
        restore_input_dtype (bool): 全部运算后是否恢复原输入精度。
        residual (str): none、等宽 add 或输出宽度翻倍的 double，残差使用计算精度输入。
        timestep (bool): 是否学习激活后的逐输出通道乘数。
        matrix_execution (str): linear 保留 F.linear 融合偏置，matmul 在矩阵
            应用后添加偏置并保留相应自动混合精度。
        dtype (torch.dtype | None): 参数构造精度。
        device (torch.device | str | int | None): 参数构造设备。

    Shape: 形状
        (...,C_in) 映射为 (...,C_out)，普通 nn.Linear 保存 (C_out,C_in) 权重。
    """

    def __init__(
        self,
        in_features,
        out_features,
        *,
        bias=True,
        activation=None,
        compute_dtype=None,
        restore_input_dtype=False,
        residual="none",
        timestep=False,
        matrix_execution="linear",
        dtype=None,
        device=None,
    ):
        super().__init__()
        if residual not in ("none", "add", "double"):
            raise ValueError("Unknown scalar residual")
        if (residual == "add" and out_features != in_features) or (
            residual == "double" and out_features != 2 * in_features
        ):
            raise ValueError("Scalar residual dimensions differ")
        if compute_dtype is not None and not compute_dtype.is_floating_point:
            raise ValueError("Scalar computation dtype must be floating")
        if matrix_execution not in ("linear", "matmul"):
            raise ValueError("Unknown scalar matrix execution")
        self.matrix_execution = matrix_execution
        self.linear = nn.Linear(
            in_features, out_features, bias=bias, dtype=dtype, device=device
        )
        self.activation = nn.Identity() if activation is None else activation
        self.compute_dtype = compute_dtype
        self.restore_input_dtype = restore_input_dtype
        self.residual = residual
        self.timestep = (
            nn.Parameter(torch.ones(out_features, dtype=dtype, device=device))
            if timestep
            else None
        )

    def forward(self, x):
        r"""沿末尾通道轴执行声明的标量运算。"""
        original = x.dtype
        value = x if self.compute_dtype is None else x.to(dtype=self.compute_dtype)
        output = self.activation(
            scalar_functions.scalar_linear(
                value,
                self.linear.weight,
                self.linear.bias,
                execution=self.matrix_execution,
            )
        )
        if self.timestep is not None:
            output = output * self.timestep
        if self.residual == "add":
            output = output + value
        elif self.residual == "double":
            output = output + torch.cat((value, value), dim=-1)
        return output.to(original) if self.restore_input_dtype else output


class ScaledScalarLinear(nn.Module):
    r"""应用显式缩放的标量矩阵及可选激活。

    数学定义为

    $$
    \begin{gathered}
    y=s_o\,\phi(x\widetilde W+b),\qquad \widetilde W=s_wW\ \text{或}\ W/s_w
    \end{gathered}
    $$

    是否激活及权重缩放的运算方向由构造参数指定。

    Args:
        in_features (int): 输入标量宽度。
        out_features (int): 输出标量宽度。
        scale (float | torch.Tensor): Python 系数或持久标量张量。Python 值在精度
            迁移时保留自身精度，张量保留实际来源构造舍入。
        scale_operation (str): 矩阵乘法前的 multiply 或 divide。
        bias (bool): 是否包含独立输出标量偏置。
        init_mode (str): 单位方差 uniform 或标准差为一的 normal。
        matrix_input (bool): 是否要求二维输入并采用来源 mm/addmm 运算，False
            使用 matmul 并支持任意前导轴。
        activation (typing.Callable | None): 矩阵映射后的可选标量激活。
        output_scale (float): 激活后的显式乘数。

    Shape: 形状
        (...,C_in) 映射为 (...,C_out)，matrix_input=True 时输入为 (N,C_in)。
        公开 weight 参数为 (C_in,C_out)，按来源标量网络的显式矩阵方向保存。
    """

    def __init__(
        self,
        in_features,
        out_features,
        *,
        scale=1.0,
        scale_operation="multiply",
        bias=False,
        init_mode="normal",
        matrix_input=False,
        activation=None,
        output_scale=1.0,
    ):
        super().__init__()
        if any(
            isinstance(n, bool) or not isinstance(n, int) or n < 0
            for n in (in_features, out_features)
        ):
            raise ValueError("Scalar widths must be nonnegative integers")
        if scale_operation not in ("multiply", "divide"):
            raise ValueError("Unknown scalar weight scaling operation")
        if isinstance(scale, torch.Tensor):
            if (
                scale.ndim
                or scale.requires_grad
                or not torch.isfinite(scale).item()
                or (
                    scale.item() == 0
                    and scale_operation == "divide"
                    and in_features * out_features != 0
                )
            ):
                raise ValueError(
                    "Fixed weight scale must be finite; zero divisors require empty matrices"
                )
            self.register_buffer("scale", scale.detach().clone())
        else:
            if (
                math.isnan(scale)
                or (math.isinf(scale) and scale_operation == "multiply")
                or (
                    scale == 0
                    and scale_operation == "divide"
                    and in_features * out_features != 0
                )
            ):
                raise ValueError("Invalid fixed weight coefficient")
            self.scale = float(scale)
        if not math.isfinite(output_scale) or output_scale < 0:
            raise ValueError("Output scale must be finite and nonnegative")
        self.in_features, self.out_features = in_features, out_features
        self.scale_operation, self.matrix_input = scale_operation, bool(matrix_input)
        self.activation, self.output_scale = activation, float(output_scale)
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        if init_mode == "uniform":
            nn.init.uniform_(self.weight, -math.sqrt(3), math.sqrt(3))
        elif init_mode == "normal":
            nn.init.normal_(self.weight)
        else:
            raise ValueError("Unknown scalar weight initialization")
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None

    def forward(self, x):
        r"""执行声明的来源缩放与矩阵运算。"""
        if (
            x.ndim < 1
            or x.shape[-1] != self.in_features
            or (self.matrix_input and x.ndim != 2)
        ):
            raise ValueError("Scalar linear input shape differs")
        weight = (
            self.weight * self.scale
            if self.scale_operation == "multiply"
            else self.weight / self.scale
        )
        if self.matrix_input:
            output = (
                torch.mm(x, weight)
                if self.bias is None
                else torch.addmm(self.bias, x, weight)
            )
        else:
            output = torch.matmul(x, weight)
            if self.bias is not None:
                output = output + self.bias
        if self.activation is not None:
            output = self.activation(output)
        return output * self.output_scale if self.output_scale != 1 else output


class DeepLinearProduct(nn.Module):
    r"""先缩并标量矩阵链，再应用于样本。

    数学定义为

    $$
    \begin{gathered}
    y=s\,x(W_1W_2\cdots W_K)
    \end{gathered}
    $$

    Args:
        layers (typing.Sequence[ScaledScalarLinear]): 构造期缩放矩阵层，要求无偏置及激活。

    Shape: 形状
        (N,C_in) 映射为 (N,C_out)，各原始矩阵仍为独立参数，前向使用 multi_dot
        计算组合矩阵。
    """

    def __init__(self, layers):
        super().__init__()
        if len(layers) < 2 or any(
            layer.bias is not None
            or layer.activation is not None
            or layer.scale_operation != "multiply"
            for layer in layers
        ):
            raise ValueError(
                "Deep linear product requires at least two pure scaled matrices"
            )
        self.in_features, self.out_features = (
            layers[0].in_features,
            layers[-1].out_features,
        )
        self.weights = nn.ParameterList(
            [nn.Parameter(layer.weight.detach().clone()) for layer in layers]
        )
        if any(
            a.out_features != b.in_features for a, b in zip(layers[:-1], layers[1:])
        ):
            raise ValueError("Deep scalar matrix dimensions do not form a chain")
        scale = math.prod(layer.scale * layer.output_scale for layer in layers)
        if isinstance(scale, torch.Tensor):
            self.register_buffer("scale", scale.detach().clone())
        else:
            self.scale = float(scale)

    def forward(self, x):
        r"""保留独立参数和矩阵因子次序，以 multi_dot 合成矩阵链。"""
        if x.ndim != 2 or x.shape[-1] != self.in_features:
            raise ValueError("Deep scalar matrix product expects (N,C_in)")
        weight = torch.linalg.multi_dot(list(self.weights)) * self.scale
        return torch.mm(x, weight)


class VarianceScalarMLP(nn.Sequential):
    r"""按显式输入输出方差预算组合共享标量层。

    数学定义为

    $$
    \begin{gathered}
    h_{k+1}=\begin{cases}\sqrt{v_{k+1}}\,\widehat\phi_k\!\left(\dfrac{h_kW_k}{\sqrt{d_kv_k}}\right),&\text{activated},\\h_kW_k\sqrt{\dfrac{v_{k+1}}{d_kv_k}},&\text{linear}.\end{cases}
    \end{gathered}
    $$

    d_k 是输入宽度，v_k 是声明的输入方差。隐藏层 v=1，末层采用 variance_out。激活按采样二阶矩归一化，空矩阵的线性项为零，激活可产生非零值。

    Args:
        widths (typing.Sequence[int]): 包含输入与输出的标量宽度序列。
        activation (typing.Callable): 按 e3nn 采样规则归一化的纯标量函数。
        variance_in (float): 输入特征方差。
        variance_out (float): 目标输出方差。
        out_activation (bool): 末层是否也应用激活。

    Shape: 形状
        (...,C_in) 映射为 (...,C_out)，参数矩阵为 (C_in,C_out)，具名
        layer0/layer1 段公开实际来源学习坐标。
    """

    def __init__(
        self,
        widths,
        activation=None,
        *,
        variance_in=1.0,
        variance_out=1.0,
        out_activation=False,
    ):
        super().__init__()
        if len(widths) < 2 or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 0 for n in widths
        ):
            raise ValueError(
                "Scalar MLP widths must include nonnegative input/output sizes"
            )
        if (
            not math.isfinite(variance_in)
            or variance_in < 0
            or (variance_in == 0 and widths[0] * widths[1] != 0)
            or not math.isfinite(variance_out)
            or variance_out < 0
            or (variance_out == 0 and (activation is None or not out_activation))
        ):
            raise ValueError(
                "Zero input variance requires an empty first matrix; zero output variance requires an activated output"
            )
        self.widths = tuple(widths)
        normalized = None
        if activation is not None:
            scale = sampled_second_moment_scale(activation)
            normalized = ScalarActivation(
                activation, scale=1.0 if abs(scale - 1) < 1e-4 else scale
            )
        var_in = variance_in
        for index, (h_in, h_out) in enumerate(zip(widths[:-1], widths[1:])):
            last = index == len(widths) - 2
            var_out = variance_out if last else 1.0
            act = normalized if not last or out_activation else None
            denominator = (
                h_in * var_in if act is not None else h_in * var_in / var_out
            ) ** 0.5
            layer = ScaledScalarLinear(
                h_in,
                h_out,
                scale=denominator,
                scale_operation="divide",
                activation=act,
                output_scale=var_out**0.5 if act is not None else 1.0,
            )
            layer.variance_in, layer.variance_out = var_in, var_out
            self.add_module(f"layer{index}", layer)
            var_in = var_out
