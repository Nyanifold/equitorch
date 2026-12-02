"""共享不变注意力权重与具有明确物理范围的冻结门控。"""

from __future__ import annotations
import torch
from torch import nn
from ..core.scatter import ScatterSoftmax, ScatterSum
from ..core.segment import segment_sum
from ..core._indexing import gather_axis
from .feature_normalization import ScalarNorm


class EnvelopeAttentionWeights(nn.Module):
    r"""对包络及来源门控的对数权重归一化，并加入正分母偏置。

    数学定义为

    $$
    \begin{gathered}
    w_e=\max(c_e,0)^2\max(s_e,0),\qquad
    \alpha_{e f h}=\frac{w_e e^{z_{e f h}}}{\operatorname{softplus}(b_{f h})+\epsilon e^{m_{t(e),fh}}+\sum_{e^\prime:t(e^\prime)=t(e)}w_{e^\prime}e^{z_{e^\prime f h}}}
    \end{gathered}
    $$

    m 为有效正权重项的组最大 logits，全无效组取零。

    Args:
        num_focus (int): 独立特征组数 F。
        num_heads (int): 注意力头数 H。
        epsilon (float): 组最大值平移坐标中的分母稳定常数。
        trainable (bool): 原始分母偏置是否可训练。
        dtype (torch.dtype | None): 参数精度。
        device (torch.device | str | int | None): 参数设备。

    Shape: 形状
        对数权重为 (E,F,H)，包络为 (E,) 或 (E,1)，可选来源权重为 (E,) 或 (E,1)。
        输出为 (E,F,H)，偏置坐标为独立标量参数 (F,H)。

    Note: 说明
        有效权重为 clamp(envelope,0)^2*clamp(source_weight,0)，偏置为平移前
        指数坐标中的 softplus(bias_raw)，参与归一化分母。
    """

    def __init__(
        self,
        num_focus,
        num_heads,
        *,
        epsilon=1e-7,
        trainable=True,
        dtype=None,
        device=None,
    ):
        super().__init__()
        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (num_focus, num_heads)
        ):
            raise ValueError("Focus/head counts must be positive integers")
        self.num_focus, self.num_heads = num_focus, num_heads
        self.bias_raw = nn.Parameter(
            torch.full((num_focus, num_heads), 0.5413, dtype=dtype, device=device),
            requires_grad=trainable,
        )
        self.softmax = ScatterSoftmax(
            epsilon=epsilon, epsilon_mode="add", detach_max=False, maximum="positive"
        )

    @torch.autocast("cuda", enabled=False)
    def forward(self, logits, envelope, index, num_nodes, *, source_weight=None):
        r"""构建物理边权重并调用共享稳定标量内核。"""
        if logits.ndim != 3 or logits.shape[1:] != (self.num_focus, self.num_heads):
            raise ValueError("Attention logits do not match focus/head declaration")
        E = logits.shape[0]
        if envelope.shape not in ((E,), (E, 1)):
            raise ValueError("Envelope must have one value per edge")
        weights = envelope.reshape(E).to(logits).clamp_min(0).square()
        if source_weight is not None:
            if source_weight.shape not in ((E,), (E, 1)):
                raise ValueError("Source weights must have one value per edge")
            weights = weights * source_weight.reshape(E).to(logits).clamp_min(0)
        bias = torch.nn.functional.softplus(self.bias_raw).to(logits)
        return self.softmax(logits, index, num_nodes, weights, denominator_bias=bias)


class SourceFreezeGate(nn.Module):
    r"""按来源节点归约桥接置信度并广播其物理乘积。

    数学定义为

    $$
    \begin{gathered}
    g_e=\prod_{f:s(f)=s(e)}[k_f b(r_f)+(1-k_f)]
    \end{gathered}
    $$

    Args:
        bridging_switch (torch.nn.Module): 输出位于 [0,1] 且零平台导数为零的距离
            开关，例如共享 BridgingSwitch。零点需满足此契约。

    Shape: 形状
        距离为 (E,1)，来源索引为 (E,)，可选保留权重为 (E,1)。输出 (E,1)
        为各边来源节点全部出边置信度的乘积。

    Note: 说明
        实现采用对数求和与零值检测，距离导数遵循物理平平台乘积契约。
        输入域限定为具有上述零平台导数的距离置信度。
    """

    def __init__(self, bridging_switch):
        super().__init__()
        self.bridging_switch = bridging_switch

    def forward(self, distances, source, num_nodes, *, keep=None):
        r"""屏蔽冻结来源，掩码边按乘法单位元一参与归约。"""
        if (
            distances.ndim != 2
            or distances.shape[1] != 1
            or source.shape != (distances.shape[0],)
        ):
            raise ValueError("Source freeze inputs must be (E,1)/(E,)")
        weights = self.bridging_switch(distances)
        if keep is not None:
            if keep.shape != distances.shape:
                raise ValueError("Keep mask must match edge distances")
            weights = weights * keep + (1 - keep)
        weights = weights.squeeze(-1)
        zero = weights <= 0
        safe = torch.where(zero, torch.ones_like(weights), weights)
        log_sum = segment_sum(safe.log(), source, num_nodes)
        zero_count = segment_sum(zero.to(torch.int64), source, num_nodes)
        product = torch.where(zero_count > 0, torch.zeros_like(log_sum), log_sum.exp())
        return gather_axis(product, source, dim=0).unsqueeze(-1)


class DepthAttentionResidual(nn.Module):
    r"""使用不变标量键对相同表示的历史状态加权。

    数学定义为

    $$
    \begin{gathered}
    \alpha_{ik}=\operatorname{softmax}_k(q_i^{\mathsf T}\operatorname{Norm}(s(x_i^{(k)}))),\qquad y_i=\sum_k\alpha_{ik}x_i^{(k)}
    \end{gathered}
    $$

    Args:
        channels (int): 不变标量查询与键宽度 C。
        input_dependent (bool): 是否投影当前标量状态，否则学习固定查询。
        epsilon (float): 标量键 RMS 稳定常数。
        bias (bool): 输入相关查询是否带偏置。
        dtype (torch.dtype | None): 参数与计算精度，值恢复为其输入精度。
        trainable (bool): 参数可训练性。
        device (torch.device | str | int | None): 参数设备。

    Shape: 形状
        各来源具有相同的 (N,...) 形状，scalar_extractor 返回 (N,C) 不变特征。
        输出采用第一来源的形状与精度，仅一个来源时直接返回。
    """

    def __init__(
        self,
        channels,
        *,
        input_dependent=True,
        epsilon=1e-7,
        bias=True,
        dtype=None,
        trainable=True,
        device=None,
    ):
        super().__init__()
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be positive integer")
        self.channels, self.input_dependent = channels, bool(input_dependent)
        self.key_norm = ScalarNorm(
            channels,
            epsilon=epsilon,
            compute_dtype="parameter",
            cast_before_affine=False,
            restore_input_dtype=True,
            dtype=dtype,
            epsilon_as_tensor=True,
        )
        if input_dependent:
            self.query = nn.Linear(
                channels, channels, bias=bias, dtype=dtype, device=device
            )
            nn.init.zeros_(self.query.weight)
            if self.query.bias is not None:
                nn.init.zeros_(self.query.bias)
            self.register_parameter("pseudo_query", None)
        else:
            self.query = None
            self.pseudo_query = nn.Parameter(
                torch.zeros(channels, dtype=dtype, device=device)
            )
        self.register_buffer(
            "_compute_anchor",
            torch.empty(0, dtype=dtype, device=device),
            persistent=False,
        )
        self.key_norm.to(self._compute_anchor)
        self.requires_grad_(trainable)

    def forward(self, sources, *, scalar_extractor, current=None):
        r"""生成不变标量竞争权重并广播至完整值张量。"""
        if not sources:
            raise ValueError("Depth attention needs at least one source")
        first = sources[0]
        if len(sources) == 1:
            return first
        if any(value.shape != first.shape for value in sources):
            raise ValueError("Depth attention source shapes differ")
        dtype = self._compute_anchor.dtype
        if self.input_dependent:
            if current is None:
                raise ValueError("Input-dependent query needs current state")
            query = self.query(scalar_extractor(current).to(dtype=dtype))
        else:
            query = self.pseudo_query.unsqueeze(0).expand(first.shape[0], -1)
        keys = self.key_norm(
            torch.stack(
                [scalar_extractor(value).to(dtype=dtype) for value in sources], dim=1
            )
        )
        logits = torch.einsum("nc,nsc->ns", query, keys)
        alpha = torch.softmax(logits, dim=1)
        values = torch.stack([value.to(dtype=dtype) for value in sources], dim=1)
        shape = (first.shape[0], len(sources), *([1] * (values.ndim - 2)))
        return (values * alpha.reshape(shape)).sum(dim=1).to(dtype=first.dtype)


class AttentionValueAggregation(nn.Module):
    r"""广播不变注意力头权重、聚合消息并应用输出门。

    数学定义为

    $$
    \begin{gathered}
    y_{i m h c}=g_{i h}\sum_{e:t(e)=i}\alpha_{e h}v_{e m h c}
    \end{gathered}
    $$

    Args:
        irreps (equitorch.irreps.Irreps | str): 系数表示，与特征组及注意力头通道独立。
        num_focus (int): 特征组数 F。
        num_heads (int): 注意力头数 H。
        channels_per_head (int): 每头独立值通道数。

    Shape: 形状
        值为 (E,D,F,H,C_head)，注意力为 (E,F,H)，目标索引为 (E,)。
        可选输出门为 (N,F,H)，输出为 (N,D,F,H,C_head)。

    Note: 说明
        注意力和头门均为偶标量或 SO(3) 标量。纯门控将相同因子广播到各头
        的全部系数与通道，标量伴随量采用一次联合广播归约。特征组与头轴显式独立声明。
    """

    def __init__(self, irreps, num_focus, num_heads, channels_per_head):
        super().__init__()
        from ..irreps import Irreps, ChanneledIrreps
        from ..core.activations import Gate
        from ..core.scatter import ScatterSum

        if any(
            isinstance(value, bool) or not isinstance(value, int) or value < 1
            for value in (num_focus, num_heads, channels_per_head)
        ):
            raise ValueError("Focus/head/channel counts must be positive integers")
        self.irreps = Irreps(irreps)
        self.num_focus, self.num_heads, self.channels_per_head = (
            num_focus,
            num_heads,
            channels_per_head,
        )
        self.channels = num_focus * num_heads * channels_per_head
        self.gate = Gate(
            None, ChanneledIrreps(self.irreps, channels_per_head),
            gate_groups=(0,) * sum(mul for mul, _ in self.irreps),
            channel_shared=True,
        )
        self.scatter = ScatterSum()

    def _weighted(self, values, weights):
        N = values.shape[0]
        if values.shape[1:] != (
            self.irreps.dim,
            self.num_focus,
            self.num_heads,
            self.channels_per_head,
        ) or weights.shape != (N, self.num_focus, self.num_heads):
            raise ValueError("Attention value/head shapes differ from declaration")
        ordered = values.movedim(1, -2)
        gates = weights.unsqueeze(-1).unsqueeze(-1).expand(
            N, self.num_focus, self.num_heads, self.gate.num_gates, 1
        )
        return self.gate(ordered, gates).movedim(-2, 1)

    def forward(self, values, attention, index, num_nodes, *, head_gate=None):
        r"""执行边竞争、节点聚合及可选输出门控。"""
        output = self.scatter(self._weighted(values, attention), index, num_nodes)
        return output if head_gate is None else self._weighted(output, head_gate)


class MultiHeadAttentionAggregation(nn.Module):
    r"""无特征组轴的多头注意力 softmax 归一化与值聚合。

    对每个注意力头独立执行接收端分组 softmax，并将归一化权重广播到
    表示分量与头通道后按目标节点聚合：

    $$
    \alpha_{eh} = \operatorname{softmax}_{e': t(e') = t(e)}(z_{e'h})_e, \qquad
    y_{ijhc} = \sum_{e: t(e) = i} \alpha_{eh} \, v_{ejhc}.
    $$

    Args:
        num_heads (int): 注意力头数 $H$。
        channels_per_head (int | None): 可选的每头值通道数 $C_{\text{head}}$。
            若指定则在前向时校验输入末轴宽度。
        epsilon (float): 传递给 `equitorch.ScatterSoftmax` 的分母稳定常数。
        detach_max (bool): 传递给 `equitorch.ScatterSoftmax` 的最大值梯度开关。
        maximum (str): 传递给 `equitorch.ScatterSoftmax` 的组最大值模式。

    Shape:
        - `logits`: $(E, H)$
        - `values`: $(E, D, H, C_{\text{head}})$
        - `dst`: $(E,)$
        - `head_gate` (可选): $(N, H)$
        - Output: $(N, D, H, C_{\text{head}})$
    """

    def __init__(
        self,
        num_heads: int,
        channels_per_head: int | None = None,
        *,
        epsilon: float = 0.0,
        detach_max: bool = True,
        maximum: str = "all",
    ):
        super().__init__()
        if isinstance(num_heads, bool) or not isinstance(num_heads, int) or num_heads < 1:
            raise ValueError("num_heads must be a positive integer")
        if channels_per_head is not None and (
            isinstance(channels_per_head, bool)
            or not isinstance(channels_per_head, int)
            or channels_per_head < 1
        ):
            raise ValueError("channels_per_head must be a positive integer or None")
        self.num_heads = num_heads
        self.channels_per_head = channels_per_head
        self.softmax = ScatterSoftmax(
            epsilon=epsilon, detach_max=detach_max, maximum=maximum
        )
        self.scatter = ScatterSum()

    def forward(
        self,
        logits: torch.Tensor,
        values: torch.Tensor,
        dst: torch.Tensor,
        num_nodes: int,
        *,
        weights: torch.Tensor | None = None,
        head_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""执行多头分组 softmax、广播加权与节点求和聚合。"""
        if logits.ndim != 2 or logits.shape[1] != self.num_heads:
            raise ValueError(
                f"Expected logits of shape (E, {self.num_heads}), got {tuple(logits.shape)}"
            )
        E = logits.shape[0]
        if (
            values.ndim != 4
            or values.shape[0] != E
            or values.shape[2] != self.num_heads
            or (
                self.channels_per_head is not None
                and values.shape[3] != self.channels_per_head
            )
        ):
            raise ValueError(
                f"Expected values of shape ({E}, D, {self.num_heads}, C_head), "
                f"got {tuple(values.shape)}"
            )
        if dst.shape != (E,):
            raise ValueError(f"Expected dst of shape ({E},), got {tuple(dst.shape)}")

        alpha = self.softmax(logits, dst, num_nodes, weights=weights)
        weighted = values * alpha[:, None, :, None].to(dtype=values.dtype)
        output = self.scatter(weighted, dst, num_nodes)
        if head_gate is not None:
            if head_gate.shape != (num_nodes, self.num_heads):
                raise ValueError(
                    f"Expected head_gate of shape ({num_nodes}, {self.num_heads}), "
                    f"got {tuple(head_gate.shape)}"
                )
            output = output * head_gate[:, None, :, None].to(dtype=output.dtype)
        return output


class FocusEdgeAttention(nn.Module):
    r"""生成查询、键和径向打分，归约完整球面边值。

    数学定义为

    $$
    \begin{gathered}
    z_{e f h}=\frac{q_{t(e),f,h}^{\mathsf T}k_{s(e),f,h}}{\sqrt{d_h}}+\operatorname{radial\_logits}(r_e)_{fh},\qquad y_i=L_{\rm out}\!\left(g_i\odot\sum_{e:t(e)=i}\alpha_e L_v(v_e)\right)
    \end{gathered}
    $$

    Args:
        layout (SphericalLayout): 完整 l_major 布局，首个系数用于不变标量查询和门。
        num_focus (int): 特征组数 F。
        channels (int): 每组通道数 C。
        num_heads (int): 头数，须整除实际注意力通道宽度。
        merge_focus (bool): 是否先以合并 F*C 的矩阵混合边值。
        value_projection (bool): 是否加入逐阶值投影。
        output_projection (bool): 是否加入逐阶输出投影。
        epsilon (float): 标量 RMS 与权重归一化的稳定常数。
        dtype (torch.dtype | None): 计算和参数精度。
        trainable (bool): 参数可训练性。

    Shape:
        节点 (N,D,F,C)、全局边值 (E,D,F,C)、径向标量 (E,F,C) 生成 (N,D,F,C)。
        完整边索引 (2,E) 为 source/target 顺序，输出按接收端归约。
    """

    def __init__(
        self,
        layout,
        num_focus,
        channels,
        num_heads,
        *,
        merge_focus=False,
        value_projection=False,
        output_projection=False,
        epsilon=1e-7,
        dtype=None,
        trainable=True,
    ):
        super().__init__()
        from .linears import DegreeChannelLinear
        from .scalars import GroupedScalarLinear

        if not layout.is_full_so3 or layout.order != "l_major":
            raise ValueError("Attention values require complete l-major coefficients")
        self.layout, self.num_focus, self.channels, self.num_heads = (
            layout,
            num_focus,
            channels,
            num_heads,
        )
        self.merge_focus = bool(merge_focus)
        self.attention_focus = 1 if merge_focus else num_focus
        self.attention_channels = num_focus * channels if merge_focus else channels
        if num_heads < 1 or self.attention_channels % num_heads:
            raise ValueError("Attention heads must divide the declared width")
        self.head_channels = self.attention_channels // num_heads
        F, C = self.attention_focus, self.attention_channels

        def norm():
            return ScalarNorm(
                C,
                epsilon=epsilon,
                compute_dtype="parameter",
                affine_batch_shape=(F,),
                dtype=dtype,
                epsilon_as_tensor=True,
                restore_input_dtype=True,
            )

        self.query_norm, self.output_gate_norm = norm(), norm()
        self.query = GroupedScalarLinear(F, C, C, bias=False, dtype=dtype)
        self.key = GroupedScalarLinear(F, C, C, bias=False, dtype=dtype)
        self.radial_logits = GroupedScalarLinear(
            F, C, num_heads, bias=False, dtype=dtype
        )
        self.output_gate = GroupedScalarLinear(F, C, num_heads, bias=False, dtype=dtype)
        self.weights = EnvelopeAttentionWeights(
            F, num_heads, epsilon=epsilon, dtype=dtype
        )
        self.value_mix = (
            DegreeChannelLinear(
                layout,
                num_focus * channels,
                num_focus * channels,
                num_focus=1,
                dtype=dtype,
            )
            if merge_focus
            else None
        )
        self.value_projection = (
            DegreeChannelLinear(layout, C, C, num_focus=F, dtype=dtype)
            if value_projection
            else None
        )
        self.output_projection = (
            DegreeChannelLinear(layout, C, C, num_focus=F, dtype=dtype)
            if output_projection
            else None
        )
        self.aggregate = AttentionValueAggregation(
            layout.so3_irreps, F, num_heads, self.head_channels
        )
        self.requires_grad_(trainable)

    def forward(
        self, nodes, values, radial, edge_index, envelope, *, source_weight=None
    ):
        r"""执行不变权重生成、物理竞争及共享值门控。
        """
        if (
            nodes.shape[-3:] != (self.layout.dim, self.num_focus, self.channels)
            or values.shape[-3:] != nodes.shape[-3:]
        ):
            raise ValueError("Attention coefficient/focus/channel shapes differ")
        E = values.shape[0]
        if radial.shape != (E, self.num_focus, self.channels) or edge_index.shape != (
            2,
            E,
        ):
            raise ValueError("Attention edge/radial dimensions differ")
        if self.merge_focus:
            nodes = nodes.flatten(-2).unsqueeze(-2)
            values = self.value_mix(values.flatten(-2).unsqueeze(-2))
            radial = radial.flatten(-2).unsqueeze(-2)
        dtype = self.query_norm.weight.dtype
        scalar = nodes[:, 0, :, :]
        normalized = self.query_norm(scalar.to(dtype))
        q = gather_axis(self.query(normalized), edge_index[1], dim=0, accumulation="input").unflatten(
            -1, (self.num_heads, self.head_channels)
        )
        k = gather_axis(self.key(normalized), edge_index[0], dim=0, accumulation="input").unflatten(
            -1, (self.num_heads, self.head_channels)
        )
        logits = (q * k).sum(-1) * (self.head_channels**-0.5) + self.radial_logits(
            radial.to(dtype)
        )
        alpha = self.weights(
            logits, envelope, edge_index[1], nodes.shape[0], source_weight=source_weight
        )
        value = values.to(dtype)
        if self.value_projection is not None:
            value = self.value_projection(value)
        heads = value.unflatten(-1, (self.num_heads, self.head_channels))
        gates = torch.sigmoid(self.output_gate(self.output_gate_norm(scalar.to(dtype))))
        result = self.aggregate(
            heads, alpha, edge_index[1], nodes.shape[0], head_gate=gates
        ).flatten(-2)
        if self.output_projection is not None:
            result = self.output_projection(result)
        return result.flatten(-2).unflatten(-1, (self.num_focus, self.channels))


class FocusCompetition(nn.Module):
    r"""从不变标量生成特征组竞争并广播纯门。

    数学定义为

    $$
    \begin{gathered}
    \alpha_f=(1-\eta)\operatorname{softmax}_f\!\left(\operatorname{logits}(\operatorname{Norm}(s_f))/T\right)+\eta/F,\qquad y_f=\alpha_f x_f
    \end{gathered}
    $$

    Args:
        layout (SphericalLayout): 每阶一份副本的球面布局，支持局部截断。
        num_focus (int): 特征组数 F。
        channels (int): 每组通道宽度 C。
        bias (bool): 是否在各组标量打分中添加偏置。
        temperature (float): 正 softmax 温度。
        smoothing (float): [0,1] 的均匀权重平滑系数。
        epsilon (float): 标量 RMS 稳定常数。
        dtype (torch.dtype | None): 竞争计算参数精度。

    Shape:
        值 (...,D,F,C) 和同前导轴标量 (...,F,C) 生成与值同形输出。
    """

    def __init__(
        self,
        layout,
        num_focus,
        channels,
        *,
        bias=False,
        temperature=1.0,
        smoothing=0.02,
        epsilon=1e-7,
        dtype=None,
    ):
        super().__init__()
        from .gating import spherical_tensor_gate
        from .scalars import GroupedScalarLinear

        if temperature <= 0 or not 0 <= smoothing <= 1:
            raise ValueError("Invalid focus competition temperature/smoothing")
        self.layout, self.num_focus, self.channels = layout, num_focus, channels
        self.temperature, self.smoothing = temperature, smoothing
        self.norm = ScalarNorm(
            channels,
            epsilon=epsilon,
            compute_dtype="parameter",
            restore_input_dtype=True,
            affine_batch_shape=(num_focus,),
            dtype=dtype,
            epsilon_as_tensor=True,
        )
        self.logits = GroupedScalarLinear(
            num_focus, channels, 1, bias=bias, dtype=dtype
        )
        self.gate = spherical_tensor_gate(
            layout.lmax, layout.mmax, num_focus * channels, order=layout.order
        )

    def forward(self, values, scalars):
        r"""使用混合前捕获的标量源计算最终特征组竞争。
        """
        if values.shape[-3:] != (
            self.layout.dim,
            self.num_focus,
            self.channels,
        ) or scalars.shape != (*values.shape[:-3], self.num_focus, self.channels):
            raise ValueError("Focus competition value/scalar dimensions differ")
        scalar = scalars.to(self.norm.weight.dtype)
        alpha = torch.softmax(
            self.logits(self.norm(scalar)).squeeze(-1) / self.temperature, -1
        ).to(values.dtype)
        alpha = alpha * (1 - self.smoothing) + self.smoothing / self.num_focus
        mask = (
            alpha.unsqueeze(-1)
            .expand(*alpha.shape, self.channels)
            .flatten(-2)
            .unsqueeze(-2)
        )
        mask = mask.expand(*mask.shape[:-2], self.gate.num_gates, mask.shape[-1])
        return self.gate(values.flatten(-2), mask).unflatten(
            -1, (self.num_focus, self.channels)
        )
