r"""NequIP 的卷积、等变非线性与残差组合。

参考 [convnetlayer.py](https://github.com/mir-group/nequip/blob/0cb886607c20c22c17a4ab7703d8eba7a13b4ad2/nequip/nn/convnetlayer.py)。标量激活和偶标量门由
共享 ScalarActivation/Gate 组合，范数分支按每个表示副本求欧氏范数。
"""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
import torch.nn as nn

from ....data.keys import EDGE_ATTRS_KEY, NODE_FEATURES_KEY
from ....irreps.o3 import Irrep, Irreps
from ....irreps import ChanneledIrreps, channeled_coerce, IrrepsLayout, IrrepsOrderPlan
from ....core.activations import Gate, ScalarActivation
from ...mlp import _resolve_keys
from ...scalar_network import sampled_second_moment_scale
from ....core.scalar_functions import shifted_softplus
from .interaction_block import InteractionBlock, tp_path_exists

acts = {
    "abs": torch.abs,
    "tanh": torch.tanh,
    "ssp": shifted_softplus,
    "silu": torch.nn.functional.silu,
}


class _EquivariantGate(nn.Module):
    """e3nn `Gate` 的 equitorch 等价组合（scalars + gates + gated）。

    输入特征为 (scalars + gates + gated) 的**排序合并**布局；构造期按
    (l, p) 稳定排序确定各段在摊平特征中的范围。输出 = [激活 scalars,
    门控 gated]（gates 消费）。
    """

    def __init__(
        self,
        irreps_scalars,
        act_scalars,
        irreps_gates,
        act_gates,
        irreps_gated,
    ):
        super().__init__()
        self.irreps_scalars = Irreps(irreps_scalars)
        self.irreps_gates = Irreps(irreps_gates)
        self.irreps_gated = Irreps(irreps_gated)
        if any(ir.l != 0 for _, ir in self.irreps_scalars):
            raise ValueError("Scalar activation inputs must have l=0")
        if any(ir.l != 0 or ir.p not in (1, None) for _, ir in self.irreps_gates):
            raise ValueError(
                "Gates must be even O(3) scalars or SO(3) scalars; odd scalar gates are unsupported"
            )
        if self.irreps_gates.dim != sum(mul for mul, _ in self.irreps_gated):
            raise ValueError("Gate count must equal the gated representation copy count")
        self.irreps_out = self.irreps_scalars + self.irreps_gated

        # 逐块激活（标量段与门段各按其 parity 激活 + normalize2mom 常数）
        self.scalar_acts = nn.ModuleList([ScalarActivation(act) for act in act_scalars])
        self.gate_acts = nn.ModuleList([ScalarActivation(act) for act in act_gates])
        # e3nn Activation 的 normalize2mom 常数（按激活函数）；
        # **buffer**（2026-08-12：注册进 state_dict，允许状态迁移；
        # 值 = e3nn 采样值，与参考一致）
        self.register_buffer(
            "_scalar_csts",
            torch.tensor([sampled_second_moment_scale(act) for act in act_scalars]),
        )
        self.register_buffer(
            "_gate_csts",
            torch.tensor([sampled_second_moment_scale(act) for act in act_gates]),
        )

        groups = (self.irreps_scalars, self.irreps_gates, self.irreps_gated)
        self.input_order_plan = IrrepsOrderPlan([
            block for group in groups for block in group
        ])
        canonical = {
            block.irrep: block for block in self.input_order_plan.layout.blocks
        }
        self._seg_ranges: dict[int, list[tuple[int, int, int, int]]] = {
            0: [],
            1: [],
            2: [],
        }  # seg_id -> [(start, end, mul, ir.dim)]
        copy_ranges = iter(self.input_order_plan.copy_ranges)
        for group_id, group in enumerate(groups):
            for mul, ir in group:
                first_copy, _ = next(copy_ranges)
                start = canonical[ir].start + first_copy
                self._seg_ranges[group_id].append((start, start + mul * ir.dim, mul, ir.dim))
        self.total_dim = self.input_order_plan.layout.dim

        # 输出摊平 = scalars 段（sorted 序）+ gated 段：l=0 的 scalars
        # 恒排在 l>0 的 gated 之前，故 ``out_parts + [gated_out]`` 即有序。
        self.out_dim = sum(
            end - start for start, end, mul, dim in self._seg_ranges[0]
        ) + sum(end - start for start, end, mul, dim in self._seg_ranges[2])

        # gated 段的门控（equitorch Gate：act_gates=None，使用预激活门）
        self.gate = Gate(act_gates=None, irreps_gated=self.irreps_gated)

        # **gate 子段重排（2026-08-14 定位）**：conv 输出 0e 块内的 gate
        # 子段序 = **参考序**（linear_2 权重按参考 simplify 序迁移，o<e；
        # 同 (l,p) 块内 sub 相对序由参考 conv_irreps_out 拼接决定）。
        # 而 Gate 原语按 ``irreps_gated``（equitorch e<o 序）分配门值——两者在
        # 多块 gated 时相反（[gate_1o, gate_1e] vs gated [1e, 1o]），
        # 门控错位（resnet 层测试暴露）。forward 将 gate 段按参考序切
        # 子段、按 equitorch gated 序重排后喂 Gate。
        if len(self.irreps_gated) > 1:
            gated_eqt = list(self.irreps_gated)
            # 参考序（o<e，p 升序）：linear_2 权重按参考 simplify 序迁移，
            # conv 输出 0e 块内 gate 子段序 = 参考 gated 序（2026-08-14；
            # 使用参考的p升序，native canonical块采用e<o序）。
            gated_ref = sorted(
                gated_eqt,
                key=lambda b: (b[1].l, b[1].p if b[1].p is not None else 2),
            )
            # 实际 gate 子段序 = gated_ref 序；perm：equitorch 块 i 的 gate 在
            # 实际序的位置
            self._gate_perm = [gated_ref.index(b) for b in gated_eqt]
            self._gate_sub_muls = [mul for mul, _ in gated_ref]
        else:
            self._gate_perm = None
            self._gate_sub_muls = []

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用门控非线性（输入为 sorted (scalars+gates+gated) 特征）。"""
        self.input_order_plan.layout.validate(x)
        # 1) scalars 逐块激活（× normalize2mom 常数，镜像 e3nn）
        out_parts = []
        for idx, (start, end, mul, dim) in enumerate(self._seg_ranges[0]):
            out_parts.append(
                self._scalar_csts[idx].to(x.dtype)
                * self.scalar_acts[idx](x[..., start:end])
            )
        # 2) gates 逐块激活 → 拼接为 (..., Σμ)
        gate_vals = []
        for idx, (start, end, mul, dim) in enumerate(self._seg_ranges[1]):
            gate_vals.append(
                self._gate_csts[idx].to(x.dtype)
                * self.gate_acts[idx](x[..., start:end])
            )
        gate_vals = (
            torch.cat(gate_vals, dim=-1)
            if gate_vals
            else torch.empty(*x.shape[:-1], 0, dtype=x.dtype, device=x.device)
        )
        # 子段重排（参考序 → equitorch gated 序，见 __init__ 注释）
        if self._gate_perm is not None and gate_vals.shape[-1] > 0:
            subs = torch.split(gate_vals, self._gate_sub_muls, dim=-1)
            gate_vals = torch.cat([subs[i] for i in self._gate_perm], dim=-1)
        # 3) gated 门控（equitorch Gate；gated 为空时跳过——纯标量层）
        gated = []
        for start, end, mul, dim in self._seg_ranges[2]:
            gated.append(x[..., start:end])
        if gated:
            gated_out = self.gate(torch.cat(gated, dim=-1), gate_vals)
        else:
            gated_out = []
        # 输出 = [激活 scalars, 门控 gated]（与 e3nn Gate 输出一致）
        return torch.cat(out_parts + ([gated_out] if gated else []), dim=-1)


class _NormActivation(nn.Module):
    r"""按每个表示副本的夹紧范数生成缩放。

    数学定义为

    $$
     n_c=\sqrt{\max(\sum_m x_{m,c}^2,\epsilon^2)},\qquad
     y_{m,c}=x_{m,c}\phi(n_c)/n_c.
    $$

    上式给出 normalize=True、bias=False、epsilon>0 的 NequIP 层配置。
    """

    def __init__(
        self, irreps_in, scalar_nonlinearity, normalize=True, epsilon=1e-8, bias=False
    ):
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = self.irreps_in
        self.scalar_nonlinearity = scalar_nonlinearity
        self.normalize = normalize
        self.epsilon = epsilon
        self.bias = bias
        if bias:
            self.biases = nn.Parameter(torch.zeros(self.irreps_in.num_irreps))
        else:
            self.register_parameter("biases", None)
        self.input_layout = IrrepsLayout(self.irreps_in)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """应用范数激活（输出布局与输入相同）。"""
        self.input_layout.validate(x)
        outs = []
        for block in self.input_layout.blocks:
            start, end = block.start, block.stop
            mul, dim = block.multiplicity, block.irrep.dim
            # equitorch ir_mul 块 (dim, mul) 扁平 → reshape (dim, mul)；范数按
            # dim 轴（m 分量）逐 mul 求和（2026-08-10 修复：旧实现按
            # (mul, dim) reshape + sum(dim=-1)，对 l=1 块把 m 与 mul 混算）。
            blk = x[..., start:end].reshape(*x.shape[:-1], dim, mul)
            norm_sq = blk.square().sum(dim=-2)  # (..., mul)
            if self.epsilon is not None and self.epsilon > 0:
                eps_sq = self.epsilon * self.epsilon
                norm_sq = torch.clamp(norm_sq, min=eps_sq)
            norm = norm_sq.sqrt()
            arg = norm
            if self.bias:
                arg = arg + self.biases[block.copy_start : block.copy_stop]
            scaling = self.scalar_nonlinearity(arg)
            if self.normalize:
                scaling = scaling / norm
            outs.append((blk * scaling.unsqueeze(-2)).flatten(-2))
        return torch.cat(outs, dim=-1) if outs else x.clone()


class ConvNetLayer(nn.Module):
    r"""按可达表示构造卷积、等变非线性与可选残差。

    目标隐藏块先由输入节点表示和边属性的 CG 可达性筛选。gate 分支为各高阶
    副本增加独立偶标量门，norm 分支按副本范数缩放，实际输出见 irreps_out。

    数学定义为

    $$
     y=\mathcal A(\operatorname{conv}(x))+\delta_{resnet}x.
    $$

    残差仅在请求启用且实际输入/输出表示完全相同时生效。输入与输出节点
    字段分别按声明的基础 multiplicity 和通道数展平。

    字典接口

    - 读取 node_features (N,D_in*C_in) 及卷积所需字段。
    - 默认 InteractionBlock 消费 edge_index、edge_attrs、edge_embedding 以及条件字段。
    - 写回 node_features (N,D_out*C_out)，其他缓存由卷积子模块声明。
    - 更新并返回子卷积的结果字典。

    Args:
        irreps_in (dict): 输入字段表示字典，node_features 使用 ChanneledIrreps。
        feature_irreps_hidden (ChanneledIrreps): 本层请求的目标 ChanneledIrreps。
        convolution (type[nn.Module]): 卷积模块类型，缺省为 InteractionBlock。
        convolution_kwargs: 子卷积的配置字典，irreps_in/out 由本层指定。
        resnet: 是否请求实际等表示时的残差。
        nonlinearity_type: gate 或 norm。
        nonlinearity_scalars: e/o 标量激活名映射。
        nonlinearity_gates: e/o 门激活名映射，O(3) 门使用 e 分支。
        key_mapping: 本层直接访问字段的重映射，子卷积单独配置。

    Note:
        外层 key_mapping 仅作用于本层直接访问的字段。
        子卷积需要的映射通过 convolution_kwargs 传递。
    """

    def __init__(
        self,
        irreps_in,
        feature_irreps_hidden,
        convolution=InteractionBlock,
        convolution_kwargs: Optional[dict[str, Any]] = None,
        resnet: bool = False,
        nonlinearity_type: str = "gate",
        nonlinearity_scalars: dict[int, Callable] = {"e": "silu", "o": "tanh"},
        nonlinearity_gates: dict[int, Callable] = {"e": "silu", "o": "tanh"},
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        convolution_kwargs = (
            {} if convolution_kwargs is None else dict(convolution_kwargs)
        )
        reserved = {"irreps_in", "irreps_out"}.intersection(convolution_kwargs)
        if reserved:
            raise ValueError(
                "Convolution representations are declared by ConvNetLayer. "
                f"remove reserved keys {sorted(reserved)}"
            )
        assert nonlinearity_type in ("gate", "norm")
        assert isinstance(irreps_in, dict)
        # parity ints（e3nn 风格 ±1）→ 字符串键
        nonlinearity_scalars = {
            1: nonlinearity_scalars["e"],
            -1: nonlinearity_scalars["o"],
        }
        nonlinearity_gates = {
            1: nonlinearity_gates["e"],
            -1: nonlinearity_gates["o"],
        }
        self._keys = _resolve_keys(
            key_mapping,
            {
                "node_features": NODE_FEATURES_KEY,
                "edge_attrs": EDGE_ATTRS_KEY,
            },
        )
        hidden_spec = channeled_coerce(feature_irreps_hidden, group=Irreps)
        self.feature_irreps_hidden = hidden_spec.irreps * hidden_spec.num_channels
        self.resnet = resnet

        edge_attr_irreps = Irreps(irreps_in[EDGE_ATTRS_KEY])
        input_spec = channeled_coerce(irreps_in[NODE_FEATURES_KEY], group=Irreps)
        self.input_layout = IrrepsLayout(input_spec)
        irreps_layer_out_prev = input_spec.irreps * input_spec.num_channels

        irreps_scalars = Irreps(
            [
                (mul, ir)
                for mul, ir in self.feature_irreps_hidden
                if ir.l == 0
                and tp_path_exists(irreps_layer_out_prev, edge_attr_irreps, ir)
            ]
        )
        irreps_gated = Irreps(
            [
                (mul, ir)
                for mul, ir in self.feature_irreps_hidden
                if ir.l > 0
                and tp_path_exists(irreps_layer_out_prev, edge_attr_irreps, ir)
            ]
        )
        irreps_layer_out = irreps_scalars + irreps_gated

        if nonlinearity_type == "gate":
            gate_irrep = Irrep(0, 1 if irreps_layer_out_prev.has_parity else None)
            if len(irreps_gated) and not tp_path_exists(
                irreps_layer_out_prev, edge_attr_irreps, gate_irrep
            ):
                raise ValueError(
                    "Gated features require an even O(3) scalar or SO(3) scalar TP path"
                )
            irreps_gates = Irreps([(mul, gate_irrep) for mul, _ in irreps_gated])

            equivariant_nonlin = _EquivariantGate(
                irreps_scalars=irreps_scalars,
                act_scalars=[
                    acts[nonlinearity_scalars[ir.p if ir.p is not None else 1]]
                    for _, ir in irreps_scalars
                ],
                irreps_gates=irreps_gates,
                act_gates=[
                    acts[nonlinearity_gates[ir.p if ir.p is not None else 1]]
                    for _, ir in irreps_gates
                ],
                irreps_gated=irreps_gated,
            )
            conv_irreps_out = irreps_scalars + irreps_gates + irreps_gated
        else:
            conv_irreps_out = irreps_layer_out
            equivariant_nonlin = _NormActivation(
                irreps_in=conv_irreps_out,
                scalar_nonlinearity=acts[nonlinearity_scalars[1]],
                normalize=True,
                epsilon=1e-8,
                bias=False,
            )

        self.equivariant_nonlin = equivariant_nonlin

        # resnet：仅当输出 irreps 与输入一致
        if irreps_layer_out == irreps_layer_out_prev and resnet:
            self.resnet = True
        else:
            self.resnet = False

        self.conv = convolution(
            irreps_in=irreps_in,
            irreps_out=ChanneledIrreps.from_actual(
                conv_irreps_out, hidden_spec.num_channels
            ),
            **convolution_kwargs,
        )
        self.irreps_out_feature = (
            self.equivariant_nonlin.irreps_out
            if hasattr(self.equivariant_nonlin, "irreps_out")
            else irreps_layer_out
        )
        # 供模型组装使用：本层输出的 node_features irreps
        self.feature_irreps_out = self.irreps_out_feature
        output_spec = ChanneledIrreps.from_actual(
            self.feature_irreps_out, hidden_spec.num_channels
        )
        self.output_layout = IrrepsLayout(output_spec)
        self.irreps_out = {NODE_FEATURES_KEY: output_spec}

    def forward(self, data: dict) -> dict:
        r"""在子卷积返回的字典上更新非线性特征与残差。

        Args:
            data: 满足本层和卷积字段声明的输入字典。

        Returns:
            写入非线性节点特征后的子卷积结果字典。
        """
        old_x = data[self._keys["node_features"]]
        data = self.conv(data)
        data[self._keys["node_features"]] = self.equivariant_nonlin(
            data[self._keys["node_features"]]
        )
        if self.resnet:
            data[self._keys["node_features"]] = (
                old_x + data[self._keys["node_features"]]
            )
        return data
