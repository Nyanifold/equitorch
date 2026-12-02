"""带显式残差与历史状态执行策略的球面交互堆栈。"""

import torch
from torch import nn
from ..irreps import ChanneledIrreps, Irreps
from ..core.activations import Gate
from .execution import checkpoint_call
from .regularization import _validate_residual_stack


class SphericalInteraction(nn.Module):
    r"""按实际来源历史状态规则组合球面消息传递与前馈网络。

    数学定义为

    $$
    \begin{gathered}
    h_0=x+\operatorname{message}(x),\qquad h_{k+1}=h_k+\operatorname{ffn}_k(h_k)
    \end{gathered}
    $$

    此式为无 depth-attention 配置。启用深度注意力时，每个单元先用 DepthAttentionResidual 汇总声明的历史集合，再执行对应 message/ffn，历史状态按 unit 或 block 策略更新。

    Args:
        message (equitorch.nn.SphericalMessagePassing): 共享球面消息传递模块。
        ffns (typing.Sequence[torch.nn.Module]): 使用相同节点布局的共享球面前馈单元。
        pre_message_norm (torch.nn.Module): 消息角动量子集上的 SphericalNorm 或 Identity。
        post_message_norm (torch.nn.Module): 消息聚合后归一化。
        pre_ffn_norms (typing.Sequence[torch.nn.Module]): 各前馈输入归一化。
        post_ffn_norms (typing.Sequence[torch.nn.Module]): 各前馈输出归一化。
        ffn_scales (typing.Sequence[torch.nn.Parameter] | None): 各前馈分支的可选
            (C,) 浮点参数，允许负值、零值和独立冻结单元。
        attention (str | None): None、unit 或 block 历史聚合策略。
        depth_message (torch.nn.Module | None): 消息单元前的深度注意力。
        depth_ffns (typing.Sequence[torch.nn.Module] | None): 各前馈单元前的深度注意力。
        node_lmax (int | None): 存储的节点角动量，可高于消息角动量。
        checkpoint (str): 各数学单元的重计算策略。

    Shape: 形状
        规范节点为 (N,D_node,1,C)，返回输出、可选块摘要、消息单元和前馈
        单元列表。图几何使用 SphericalMessagePassing 的显式张量接口。
    """

    def __init__(
        self,
        message,
        ffns,
        pre_message_norm,
        post_message_norm,
        pre_ffn_norms,
        post_ffn_norms,
        *,
        ffn_scales=None,
        attention=None,
        depth_message=None,
        depth_ffns=None,
        node_lmax=None,
        checkpoint="none",
    ):
        super().__init__()
        if attention not in (None, "unit", "block"):
            raise ValueError("Unknown interaction history strategy")
        if len(ffns) != len(pre_ffn_norms) or len(ffns) != len(post_ffn_norms):
            raise ValueError("FFN/norm stack lengths differ")
        channels = message.input_linear.channels_in
        _validate_residual_stack(
            len(ffns), scales=ffn_scales, scale_shape=(channels,), depth=depth_ffns
        )
        if attention is None and (depth_message is not None or depth_ffns is not None):
            raise ValueError("Residual history modules require an attention strategy")
        if attention is not None and (depth_message is None or depth_ffns is None):
            raise ValueError("Attention interaction requires message and FFN history modules")
        self.message, self.ffns = message, nn.ModuleList(ffns)
        self.pre_message_norm, self.post_message_norm = (
            pre_message_norm,
            post_message_norm,
        )
        self.pre_ffn_norms, self.post_ffn_norms = (
            nn.ModuleList(pre_ffn_norms),
            nn.ModuleList(post_ffn_norms),
        )
        self.ffn_scales = None if ffn_scales is None else nn.ParameterList(ffn_scales)
        self.attention, self.depth_message = attention, depth_message
        self.depth_ffns = None if depth_ffns is None else nn.ModuleList(depth_ffns)
        self.node_lmax = message.layout.lmax if node_lmax is None else node_lmax
        if (
            isinstance(self.node_lmax, bool)
            or not isinstance(self.node_lmax, int)
            or self.node_lmax < message.layout.lmax
        ):
            raise ValueError("Node degree must be an integer at least the message degree")
        if checkpoint not in ("none", "units", "eval_units"):
            raise ValueError("Unknown interaction checkpoint execution policy")
        self.checkpoint = checkpoint
        self.channels = channels
        spec = Irreps(self.node_lmax)
        self.scale_gate = Gate(None, ChanneledIrreps(spec, self.channels))

    @staticmethod
    def _norm(module, x):
        return module(x.movedim(-3, -2)).movedim(-3, -2)

    def _message_unit(
        self,
        x,
        radial,
        index,
        rotation,
        envelope,
        inverse_degree,
        source_weight,
        rotation_inverse,
    ):
        D = (self.message.layout.lmax + 1) ** 2
        branch = self._norm(self.pre_message_norm, x[:, :D, :, :])
        inverse = None if rotation_inverse is None else rotation_inverse[:, :D, :D]
        branch = self.message(
            branch.squeeze(-2),
            radial,
            index,
            rotation[:, :D, :D],
            envelope=envelope,
            inverse_degree=inverse_degree,
            source_weight=source_weight,
            rotation_inverse=inverse,
        ).unsqueeze(-2)
        branch = self._norm(self.post_message_norm, branch)
        if x.shape[1] > D:
            branch = torch.cat((branch, torch.zeros_like(x[:, D:, :, :])), 1)
        return branch

    def _ffn_unit(self, x, index):
        branch = self._norm(self.pre_ffn_norms[index], x)
        branch = self._norm(self.post_ffn_norms[index], self.ffns[index](branch))
        if self.ffn_scales is not None:
            mask = (
                self.ffn_scales[index]
                .reshape(1, 1, self.channels)
                .expand(x.shape[0], self.scale_gate.num_gates, self.channels)
            )
            branch = self.scale_gate(branch.squeeze(-2), mask).unsqueeze(-2)
        return branch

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
        history=None,
    ):
        r"""根据显式输入计算残差、单元及块历史状态。"""
        if x.shape[1:] != ((self.node_lmax + 1) ** 2, 1, self.channels):
            raise ValueError("Interaction node representation shape differs")

        def extract(value):
            return value[:, 0, :, :].flatten(-2)

        def message(
            value,
            radial_input,
            rotations,
            envelope_input,
            degree_input,
            weights,
            inverse_rotations,
        ):
            return self._message_unit(
                value,
                radial_input,
                edge_index,
                rotations,
                envelope_input,
                degree_input,
                weights,
                inverse_rotations,
            )

        def run_message(value):
            use = self.checkpoint == "units" or (
                self.checkpoint == "eval_units"
                and not self.training
                and torch.is_grad_enabled()
                and (value.requires_grad or radial.requires_grad)
            )
            args = (
                value,
                radial,
                rotation,
                envelope,
                inverse_degree,
                source_weight,
                rotation_inverse,
            )
            return checkpoint_call(message, *args) if use else message(*args)

        def run_ffn(value, index):
            def call(v):
                return self._ffn_unit(v, index)

            use = self.checkpoint == "units" or (
                self.checkpoint == "eval_units"
                and not self.training
                and torch.is_grad_enabled()
                and value.requires_grad
            )
            return checkpoint_call(call, value) if use else call(value)

        if self.attention is None:
            output = x + run_message(x)
            for index in range(len(self.ffns)):
                output = output + run_ffn(output, index)
            return output, None, None, None
        if not history:
            raise ValueError("Attention interaction requires nonempty history")
        current = self.depth_message(history, scalar_extractor=extract, current=x)
        message_output = run_message(current)
        current = message_output
        completed = [*history, message_output]
        partial = message_output
        ffn_outputs = []
        for index in range(len(self.ffns)):
            sources = completed if self.attention == "unit" else [*history, partial]
            value = self.depth_ffns[index](
                sources, scalar_extractor=extract, current=current
            )
            current = run_ffn(value, index)
            ffn_outputs.append(current)
            if self.attention == "unit":
                completed.append(current)
            else:
                partial = partial + current
        return (
            (current, None, message_output, ffn_outputs)
            if self.attention == "unit"
            else (current, partial, None, None)
        )
