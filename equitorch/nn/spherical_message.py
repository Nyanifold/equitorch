"""由共享网络组件组合而成的边对齐球面消息传递。"""

import torch
from torch import nn
from ..core.scatter import ScatterSum
from ..core._indexing import gather_axis
from .gating import spherical_tensor_gate
from .regularization import _validate_residual_stack
from ..irreps import ChanneledIrreps
from ..core.o2_o3 import SO3ToSO2Aligned, SO2AlignedToSO3


class SphericalMessagePassing(nn.Module):
    r"""组合局部 SO(2) 混合、不变调制与全局聚合。

    数学定义为

    $$
    \begin{gathered}
    u=L_{\rm in}x,\qquad m_e=B_e\mathcal F(A_eu_{s(e)},A_eu_{t(e)};r_e),\\
    a=\operatorname{Aggregate}(m,u,r),\qquad y_i=L_{\rm out}\bigl(a_i+\mathcal P_{\rm msg}(a_i,u_i)\bigr)
    \end{gathered}
    $$

    $A_e,B_e$ 分别是边对齐和回升，$u$ 是投影后的节点状态，$r_e$ 是径向特征。
    局部堆栈 $\mathcal F$ 仅在启用 node_product 时读取接收端作为局部上下文。
    注意力聚合可消费 $u,r$，$\mathcal P_{\rm msg}$ 是可选聚合后的节点条件增量。

    局部隐藏宽度为 F*C_focus，径向通道投影后的末轴也须为该宽度，
    以便逐副本调制及重塑 radial_scalar 为 (E,F,C_focus)。
    省略 radial_projection 要求 C_in=F*C_focus。radial_mixer 消费局部值和
    已投影径向系数并返回同形局部值，后续径向标量仍遵循这一宽度契约。

    Args:
        layout (equitorch.irreps.SphericalLayout): m 主序存储的显式局部球面计划。
        input_linear (equitorch.nn.DegreeChannelLinear): 全局逐阶节点到特征组投影。
        output_linear (equitorch.nn.DegreeChannelLinear): 全局逐阶特征组到节点投影。
        linears (typing.Sequence[equitorch.nn.FocusSO2Linear]): 特征组 SO(2) 线性层堆栈。
        norms (typing.Sequence[torch.nn.Module]): 匹配的 SphericalNorm 或 Identity 前置归一化。
        activations (typing.Sequence[torch.nn.Module]): 匹配的局部标量或网格非线性组合。
        radial_projection (torch.nn.Module | None): 不变径向特征的可选通道线性映射。
        radial_mixer (torch.nn.Module | None): 可选共享实角动量混合器。
        attention (torch.nn.Module | None): 可选特征组边注意力，None 使用加权聚合求和。
        competition (torch.nn.Module | None): 可选不变跨特征组竞争。
        depth_residuals (typing.Sequence[torch.nn.Module] | None): 各局部单元的可选共享深度注意力。
        layer_scales (typing.Sequence[torch.nn.Parameter] | None): 各局部单元的可选
            浮点参数，形状严格为 (F,C_focus)，符号及可训练性逐单元独立。
        node_product (torch.nn.Module | None): 可选局部节点对多项式网格组合。
        message_product (torch.nn.Module | None): 可选全局消息与节点网格组合。
        inverse_scale (torch.Tensor | None): 显式完整阶逆旋转振幅。
        compute_dtype (torch.dtype | None): 基础聚合的累加精度。

    Shape: 形状
        节点 (N,D,C_in)、径向 (E,L+1,C_in)、边索引 (2,E)、旋转矩阵 (E,D,D)、
        包络 (E,1) 和 inverse_degree (N,1,1) 生成 (N,D,C_out)，两个通道宽度由
        节点投影声明，旋转与规范选择作为显式数学输入提供。
        普通聚合的 source_weight 为 (E,1)，注意力分支按其权重接口解析。

    Attributes:
        node_dim: 由局部最高角动量固定的完整全局系数数。
        node_channels: 声明的输入通道数，独立于特征组宽度。
    """

    def __init__(
        self,
        layout,
        input_linear,
        output_linear,
        linears,
        norms,
        activations,
        *,
        radial_projection=None,
        radial_mixer=None,
        attention=None,
        competition=None,
        depth_residuals=None,
        layer_scales=None,
        node_product=None,
        message_product=None,
        inverse_scale=None,
        compute_dtype=None,
    ):
        super().__init__()
        if layout.order not in ("m_block", "m_negative") or not linears:
            raise ValueError("Local message passing requires an explicit m-major stack")
        if len(linears) != len(norms) or len(linears) != len(activations):
            raise ValueError("Local stack components have different lengths")
        self.layout = layout
        self.input_linear, self.output_linear = input_linear, output_linear
        self.linears, self.norms, self.activations = (
            nn.ModuleList(linears),
            nn.ModuleList(norms),
            nn.ModuleList(activations),
        )
        self.num_focus = linears[0].num_focus
        self.focus_channels = linears[0].linear.C_in
        self.hidden_channels = self.num_focus * self.focus_channels
        self.node_channels = input_linear.channels_in
        self.node_dim = (layout.lmax + 1) ** 2
        if (
            layout.multiplicities != (1,) * (layout.lmax + 1)
            or input_linear.layout.dim != self.node_dim
            or output_linear.layout.dim != self.node_dim
            or input_linear.num_focus not in (None, 1)
            or output_linear.num_focus not in (None, 1)
            or input_linear.channels_out != self.hidden_channels
            or output_linear.channels_in != self.hidden_channels
            or any(
                projection.layout.order != "l_major"
                or not projection.layout.is_full_so3
                or projection.layout.source_irreps != layout.source_irreps
                for projection in (input_linear, output_linear)
            )
        ):
            raise ValueError("Message node/focus projection layouts differ")
        _validate_residual_stack(
            len(linears),
            scales=layer_scales,
            scale_shape=(self.num_focus, self.focus_channels),
            depth=depth_residuals,
        )
        self.radial_projection, self.radial_mixer = radial_projection, radial_mixer
        self.attention, self.competition = attention, competition
        self.depth_residuals = (
            None if depth_residuals is None else nn.ModuleList(depth_residuals)
        )
        self.layer_scales = (
            None if layer_scales is None else nn.ParameterList(layer_scales)
        )
        self.node_product, self.message_product = node_product, message_product
        self.scatter = ScatterSum()
        self.compute_dtype = compute_dtype
        self.layer_gate = spherical_tensor_gate(
            layout.lmax, layout.mmax, self.hidden_channels, order=layout.order
        )
        full = self.node_dim
        scale = (
            torch.ones(full, dtype=input_linear.weight.dtype)
            if inverse_scale is None
            else inverse_scale.detach().clone()
        )
        if scale.shape != (full,):
            raise ValueError("Inverse rotation scale shape differs")
        self.register_buffer("inverse_scale", scale)
        feature_spec = ChanneledIrreps(layout.source_irreps, self.hidden_channels)
        self.align = SO3ToSO2Aligned(
            feature_spec, layout.mmax, order=layout.order, matrix_format="full"
        )
        self.align_inv = SO2AlignedToSO3(
            feature_spec, layout.mmax, order=layout.order, matrix_format="full"
        )
        self.register_buffer(
            "local_degrees",
            torch.tensor(
                [degree for degree, _, _ in layout.components], dtype=torch.long
            ),
            persistent=False,
        )
        self.register_buffer(
            "copy_degrees",
            torch.tensor(layout.copy_degrees, dtype=torch.long),
            persistent=False,
        )

    def forward(
        self,
        x,
        radial,
        edge_index,
        rotation,
        *,
        envelope,
        inverse_degree,
        source_weight=None,
        rotation_inverse=None,
    ):
        r"""使用共享标量注意力与网络运算执行声明的局部消息堆栈。"""
        if x.ndim != 3 or x.shape[1:] != (self.node_dim, self.node_channels):
            raise ValueError("Message node coefficient/channel shape differs")
        N = x.shape[0]
        D, C = self.node_dim, self.node_channels
        E = edge_index.shape[-1]
        if (
            D != (self.layout.lmax + 1) ** 2
            or edge_index.shape != (2, E)
            or rotation.shape != (E, D, D)
            or (rotation_inverse is not None and rotation_inverse.shape != (E, D, D))
        ):
            raise ValueError("Spherical message geometry/layout differs")
        if (
            radial.shape != (E, self.layout.lmax + 1, C)
            or envelope.shape != (E, 1)
            or inverse_degree.shape != (N, 1, 1)
        ):
            raise ValueError("Spherical message radial/normalization shape differs")
        src, dst = edge_index[0], edge_index[1]
        nodes = self.input_linear(x.unsqueeze(-2)).squeeze(-2)
        local = self.align(gather_axis(nodes, src, dim=0, accumulation="input"), rotation)
        radial = gather_axis(radial, self.local_degrees, dim=1)
        if self.radial_projection is not None:
            radial = self.radial_projection(radial)
        local = (
            self.layer_gate(
                local,
                gather_axis(
                    radial[:, : self.layout.lmax + 1, :], self.copy_degrees, dim=1
                ),
            )
            if self.radial_mixer is None
            else self.radial_mixer(local, radial)
        )
        if self.node_product is not None:
            context = self.align(gather_axis(nodes, dst, dim=0, accumulation="input"), rotation)
            local = local + self.node_product(
                local.unflatten(-1, (self.num_focus, self.focus_channels)),
                context.unflatten(-1, (self.num_focus, self.focus_channels)),
            ).flatten(-2)
        local = local.unflatten(-1, (self.num_focus, self.focus_channels))
        scalar_source = local[:, 0, :, :] if self.competition is not None else None
        radial_scalar = radial[:, 0, :].unflatten(
            -1, (self.num_focus, self.focus_channels)
        )
        history = [local]
        for index, (linear, norm, activation) in enumerate(
            zip(self.linears, self.norms, self.activations)
        ):
            if self.depth_residuals is not None:
                local = self.depth_residuals[index](
                    history,
                    scalar_extractor=lambda value: value[:, 0, :, :].flatten(-2),
                    current=local,
                )
            residual = local
            local = norm(local.movedim(-3, -2)).movedim(-3, -2)
            local = linear(local)
            if index == 0 and linear.bias is not None:
                repeats = linear.linear.C_out // self.focus_channels
                factor = (
                    radial_scalar.repeat(1, 1, repeats) * envelope.unsqueeze(-1) - 1
                )
                correction = linear.bias * factor
                local = torch.cat(
                    (
                        local[:, :1, :, :] + correction.unsqueeze(1),
                        local[:, 1:, :, :],
                    ),
                    1,
                )
            local = activation(local)
            if self.layer_scales is not None:
                gate = (
                    self.layer_scales[index]
                    .reshape(1, 1, self.hidden_channels)
                    .expand(E, self.layer_gate.num_gates, self.hidden_channels)
                )
                local = self.layer_gate(local.flatten(-2), gate).unflatten(
                    -1, (self.num_focus, self.focus_channels)
                )
            local = residual + local
            if self.depth_residuals is not None:
                history.append(local - residual)
        if self.competition is not None:
            local = self.competition(local, scalar_source)
        inverse = (
            rotation.transpose(-1, -2) if rotation_inverse is None else rotation_inverse
        )
        messages = self.align_inv(
            local.flatten(-2), inverse
        ) * self.inverse_scale.reshape(1, D, 1)
        node_focus = nodes.unflatten(-1, (self.num_focus, self.focus_channels))
        value_focus = messages.unflatten(-1, (self.num_focus, self.focus_channels))
        if self.attention is not None:
            output = self.attention(
                node_focus,
                value_focus,
                radial_scalar,
                edge_index,
                envelope,
                source_weight=source_weight,
            ).flatten(-2)
        else:
            weight = (
                envelope
                if source_weight is None
                else envelope * source_weight.to(envelope)
            )
            values = (messages * weight.unsqueeze(-1)).to(self.compute_dtype)
            output = (self.scatter(values, dst, N) * inverse_degree.to(values)).to(
                x.dtype
            )
        if self.message_product is not None:
            output = output + self.message_product(
                output.unflatten(-1, (self.num_focus, self.focus_channels)), node_focus
            ).flatten(-2)
        return self.output_linear(output.to(x.dtype).unsqueeze(-2)).squeeze(-2)
