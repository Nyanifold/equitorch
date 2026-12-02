"""共享图求和与数值策略明确的稳定标量 softmax。"""

from __future__ import annotations
import math
import torch
from torch import nn
from .segment import (
    destination_indices,
    number_of_groups,
    segment_sum,
    segment_extrema,
    edge_multiplier,
)


class ScatterSum(nn.Module):
    r"""将边或节点特征按组求和，并可选按权重归一化。

    数学定义为

    $$
    \begin{gathered}
    y_i=\frac{1}{d_i^{\alpha}}\left(\sum_{e:t(e)=i}w_e x_e\right),\qquad d_i=\max(d_{\min},\sum_{e:t(e)=i}\eta_e)
    \end{gathered}
    $$

    无归一化时取分母为 1。平均和平方根归一化的指数分别为 1 和 1/2。普通度数取 eta=1，加权度数取 eta=w。零分母组输出零。

    Args:
        normalize (str | None): None、avg_neighbors、sqrt_degree、weighted_avg
            或 weighted_sqrt。
        degree_floor (float): 归一化使用的最小度数或权重和。默认 1 保留计数式
            归一化，0 对正权重采用普通加权均值，零度数组输出零。

    Shape: 形状
        输入 (E,...)，索引 (E,) 或规范 [src,dst] 存储 (2,E)，输出 (N,...)。
        标量、逐边及可广播通道权重使用显式 dim 轴。
    """

    def __init__(self, normalize=None, *, degree_floor=1.0):
        super().__init__()
        if normalize not in (
            None,
            "avg_neighbors",
            "sqrt_degree",
            "weighted_avg",
            "weighted_sqrt",
        ):
            raise ValueError("Unknown scatter normalization")
        if not math.isfinite(degree_floor) or degree_floor < 0:
            raise ValueError("degree_floor must be finite and nonnegative")
        self.normalize, self.degree_floor = normalize, float(degree_floor)

    def forward(self, x, edge_index, num_nodes=None, weights=None, *, dim=0):
        r"""沿声明的轴对分组值求和，并应用可选度数归一化。

        Args:
            x (torch.Tensor): 任意非零秩张量，dim 轴长度为 E。
            edge_index (torch.Tensor): 组编号 (E,) 或规范 [src,dst] 索引 (2,E)。
            num_nodes (int | None): 组数 N，None 从索引推导。
            weights (torch.Tensor | None): 标量、逐边或与输入可广播的权重。
            dim (int): 边或样本所在的归约轴。

        Returns:
            torch.Tensor: 将指定轴替换为 N 的归约结果，空组为零。
        """
        if x.ndim == 0 or not -x.ndim <= dim < x.ndim:
            raise ValueError("Invalid scatter feature/edge axis")
        dim = dim % x.ndim
        index = destination_indices(edge_index)
        N = number_of_groups(index, num_nodes)
        if self.normalize in ("weighted_avg", "weighted_sqrt") and weights is None:
            raise ValueError("Weighted normalization requires weights")
        value = x.movedim(dim, 0)
        if index.numel() != value.shape[0]:
            raise ValueError("Scatter indices do not match the edge axis")
        multiplier = (
            None
            if weights is None
            else edge_multiplier(weights.to(x), x, dim).movedim(dim, 0)
        )
        output = segment_sum(
            value if multiplier is None else value * multiplier, index, N
        )
        if self.normalize is not None:
            if self.normalize in ("avg_neighbors", "sqrt_degree"):
                degree = segment_sum(value.new_ones(value.shape[0]), index, N).reshape(
                    N, *([1] * (value.ndim - 1))
                )
            else:
                degree = segment_sum(multiplier, index, N)
            degree = degree.clamp_min(self.degree_floor)
            positive = degree > 0
            safe = torch.where(positive, degree, torch.ones_like(degree))
            if self.normalize in ("sqrt_degree", "weighted_sqrt"):
                safe = safe.sqrt()
            output = torch.where(positive, output / safe, torch.zeros_like(output))
        return output.movedim(0, dim)


class ScatterSoftmax(nn.Module):
    r"""按明确来源约定对组内标量对数权重进行归一化。

    数学定义为

    $$
    \begin{gathered}
     q_e=D_ew_e\exp(\widetilde z_e-m_{t(e)}),\quad
     h_i=\sum_{f:t(f)=i}q_f+b_i\exp(-m_i),\quad
     a_e=\frac{q_e}{\rho(h_{t(e)})}.
    \end{gathered}
    $$

    m 为组最大值，未启用 softcap 时使用原 logits。D 为训练时指数失活乘数。
    rho 按 epsilon_mode 对最大值平移后的分母加 epsilon、设置下限或保持原值。
    b 是原始指数坐标中的非负偏置。内部额外平移对分母和 epsilon 同比例变换。

    Args:
        softcap (float | None): 可选正双曲正切上限，计算 tanh(x/cap)*cap。
        exp_dropout (float): 分母归约之前对加权指数值应用的随机失活率。
        epsilon (float): 非负分母稳定常数或下限。
        epsilon_mode (str): add、clamp 或 none，在组最大值平移后的分母上定义。
        detach_max (bool): 是否将稳定化组最大值从计算图中分离。
        maximum (str): all 使用全部对数权重，positive 仅使用有效权重大于零的项。
        compute_dtype (torch.dtype | None): 固定浮点计算精度，None 使用输入精度。
        restore_input_dtype (bool): 归一化后是否恢复输入精度。

    Shape: 形状
        对数权重 (...,E,...) 使用显式 dim 轴。组索引为 (E,) 或规范 (2,E)，
        也可用 ptr 声明连续 CSR 段。权重可以是标量、逐边值或可广播特征通道。
        正 denominator_bias 在平移前坐标中向各组及特征广播。

    Note: 说明
        分母偏置 zeta 在最大值 m 平移后贡献 zeta*exp(-m)，内部稳定平移同时
        保留声明的 epsilon 坐标。全部被屏蔽的组返回零。屏蔽项的指数溢出被
        避免，超出表示范围的边界权重导数有限截断，零权重处可表示的导数保留普通公式。
    """

    def __init__(
        self,
        softcap=None,
        exp_dropout=0.0,
        *,
        epsilon=1e-10,
        epsilon_mode="clamp",
        detach_max=True,
        maximum="all",
        compute_dtype=None,
        restore_input_dtype=True,
    ):
        super().__init__()
        if softcap is not None and (not math.isfinite(softcap) or softcap <= 0):
            raise ValueError("softcap must be positive and finite")
        if not 0 <= exp_dropout <= 1:
            raise ValueError("Invalid exponential dropout probability")
        if (
            not math.isfinite(epsilon)
            or epsilon < 0
            or epsilon_mode not in ("add", "clamp", "none")
        ):
            raise ValueError("Invalid denominator epsilon policy")
        if maximum not in ("all", "positive"):
            raise ValueError("Unknown softmax maximum policy")
        if compute_dtype not in (
            None,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("Invalid softmax compute dtype")
        self.softcap, self.exp_dropout = softcap, float(exp_dropout)
        self.epsilon, self.epsilon_mode = float(epsilon), epsilon_mode
        self.detach_max, self.maximum = bool(detach_max), maximum
        self.compute_dtype, self.restore_input_dtype = (
            compute_dtype,
            restore_input_dtype,
        )
        self.dropout = (
            nn.Dropout(self.exp_dropout) if self.exp_dropout else nn.Identity()
        )

    def forward(
        self,
        x,
        edge_index=None,
        num_nodes=None,
        weights=None,
        *,
        dim=0,
        ptr=None,
        denominator_bias=None,
        dropout_mask=None,
    ):
        r"""归一化组内不变标量对数权重。

        Args:
            x (torch.Tensor): 浮点 logits，dim 轴长度为 E。
            edge_index (torch.Tensor | None): 分组索引 (E,) 或 [src,dst] 的 (2,E)。
            num_nodes (int | None): 组数 N，CSR 输入时须等于段数。
            weights (torch.Tensor | None): 可广播的非负指数权重。
            dim (int): 边或样本轴。
            ptr (torch.Tensor | None): 连续 CSR 段指针 (N+1,)，与 edge_index 提供一个。
            denominator_bias (torch.Tensor | float | None): 原始指数坐标中的非负偏置，
                广播到将 dim 移至首位后的组形状 (N,...)。
            dropout_mask (torch.Tensor | None): 训练时重放的保留掩码，广播到 x.shape。

        Returns:
            torch.Tensor: 与 x 同形状的归一化标量，精度由构造策略决定。
        """
        if not x.is_floating_point() or x.ndim == 0 or not -x.ndim <= dim < x.ndim:
            raise ValueError("Softmax requires floating logits and a valid edge axis")
        dim = dim % x.ndim
        E = x.shape[dim]
        if (edge_index is None) == (ptr is None):
            raise ValueError("Declare exactly one of indices or CSR ptr")
        if ptr is not None:
            if (
                ptr.dtype not in (torch.int32, torch.int64)
                or ptr.ndim != 1
                or ptr.numel() < 1
            ):
                raise ValueError("CSR ptr must be a nonempty vector")
            inferred = ptr.numel() - 1
            if num_nodes is not None and num_nodes != inferred:
                raise ValueError("CSR group count differs")
            num_nodes = inferred
            index = torch.repeat_interleave(
                torch.arange(inferred, device=ptr.device), ptr.diff(), output_size=E
            )
        else:
            index = destination_indices(edge_index)
        if index.numel() != E:
            raise ValueError("Softmax indices do not match edge axis")
        N = number_of_groups(index, num_nodes)
        dtype = x.dtype
        value = x if self.compute_dtype is None else x.to(dtype=self.compute_dtype)
        if self.softcap is not None:
            value = torch.tanh(value / self.softcap) * self.softcap
        multiplier = (
            None
            if weights is None
            else edge_multiplier(weights.to(value), value, dim).movedim(dim, 0)
        )
        value = value.movedim(dim, 0)
        selected = (
            value
            if self.maximum == "all" or multiplier is None
            else torch.where(multiplier > 0, value, torch.full_like(value, -math.inf))
        )
        if self.detach_max:
            selected = selected.detach()
        group_max = segment_extrema(selected, index, N, empty_value=-math.inf)
        group_max = torch.where(
            torch.isfinite(group_max), group_max, torch.zeros_like(group_max)
        )
        bias = None
        if denominator_bias is not None:
            bias = torch.as_tensor(
                denominator_bias, device=value.device, dtype=value.dtype
            )
            try:
                bias = torch.broadcast_to(bias, (N, *value.shape[1:]))
            except RuntimeError as error:
                raise ValueError(
                    "Denominator bias has incompatible group/channel shape"
                ) from error
        shift = (
            group_max
            if bias is None
            else torch.where(bias > 0, group_max.clamp_min(0), group_max)
        )
        indices = index.reshape(-1, *([1] * (value.ndim - 1))).expand_as(value)
        delta = value - torch.gather(shift, 0, indices)
        if multiplier is not None:
            limit = math.log(torch.finfo(value.dtype).max) - 4
            # 以 delta 的布局作为判断基准，保持转置标量 logits 分配 dropout
            # 随机量时使用的存储顺序。
            masked_overflow = (delta > limit) & (multiplier == 0)
            delta = torch.where(masked_overflow, limit, delta)
        terms = delta.exp()
        if multiplier is not None:
            terms = terms * multiplier
        if dropout_mask is not None and self.training:
            if self.exp_dropout == 1:
                terms = terms * 0
            else:
                terms = (
                    terms
                    * torch.broadcast_to(dropout_mask.to(terms), x.shape).movedim(
                        dim, 0
                    )
                    / (1 - self.exp_dropout)
                )
        else:
            terms = self.dropout(terms.movedim(0, dim)).movedim(dim, 0)
        denominator = segment_sum(terms, index, N)
        if bias is not None:
            limit = math.log(torch.finfo(value.dtype).max) - 4
            exponent = torch.where(bias > 0, -shift, (-shift).clamp(max=limit))
            denominator = denominator + bias * exponent.exp()
        epsilon = self.epsilon * torch.exp(group_max - shift)
        if self.epsilon_mode == "add":
            denominator = denominator + epsilon
        elif self.epsilon_mode == "clamp":
            denominator = torch.maximum(denominator, epsilon)
        edge_denominator = torch.gather(denominator, 0, indices)
        safe = torch.where(
            edge_denominator != 0,
            edge_denominator,
            torch.full_like(edge_denominator, math.inf),
        )
        # 除以常量无穷大可使空组和全部丢弃的分组（包括其梯度）归零。
        # 若以分母为条件执行最终 where，会改变转置存储顺序及后续 dropout 掩码。
        output = (terms / safe).movedim(0, dim)
        return output.to(dtype=dtype) if self.restore_input_dtype else output

    def extra_repr(self):
        r"""返回该共享运算采用的数值约定。"""
        return (
            f"epsilon={self.epsilon}, epsilon_mode={self.epsilon_mode!r}, "
            f"maximum={self.maximum!r}, detach_max={self.detach_max}, "
            f"softcap={self.softcap}, exp_dropout={self.exp_dropout}"
        )
