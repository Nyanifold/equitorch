r"""EquFlash 的线性消息、自连接与节点非线性组合。

来源为 [interaction_blocks.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash/nn/interaction_blocks.py)。
块线性、带权消息和多体/门组合使用共享表示运算。
"""

from __future__ import annotations

from typing import Callable, Optional

import torch

from ....irreps.o3 import Irrep, Irreps
from ....irreps import ChanneledIrreps
from .linear import Linear
from ....irreps.tensor_product import cg_couplings
from ...mlp import _resolve_keys
from .convolution import IntegratedConv
from .equivariant_gate import EquivariantGate
from .feed_foward import FeedForward
from ...polynomial import SymmetricPolynomial


def _full_tp_out(irreps_x, irreps_filter, target):
    """e3nn `FullTensorProduct(...).irreps_out.simplify()` 的 target 过滤版。

    对每个合法 CG 路径且 ir_out ∈ target，累加 mul_x。GGNN 隐藏 irreps
    每 l 单一 parity，输出块序与 e3nn simplify 一致。
    """
    mul_map: dict[tuple[int, int | None], int] = {}
    for mul_x, ir_x in Irreps(irreps_x):
        for _, ir_f in Irreps(irreps_filter):
            for ir_out in cg_couplings(ir_x, ir_f):
                if any(ir_out == t for _, t in Irreps(target)):
                    key = (ir_out.l, ir_out.p)
                    mul_map[key] = mul_map.get(key, 0) + mul_x
    blocks = []
    for (ell, p), mul in sorted(
        mul_map.items(),
        key=lambda kv: (kv[0][0], -kv[0][1] if kv[0][1] is not None else 2),
    ):
        blocks.append((mul, Irrep(ell, p)))
    return Irreps(blocks)


class InteractionBlock(torch.nn.Module):
    r"""组合方向消息、线性自连接和可选前馈残差。

    数学定义为

    $$
     u=\mathcal A\!\left[L_2\operatorname{Conv}(L_1x)+L_{sc}x\right],
     \qquad y=\operatorname{FeedForward}(u).
    $$

    gate 分支包括独立门槽，symmetric_contraction 分支使用 recursive
    SymmetricPolynomial。前馈关闭时输出 u。

    字典接口

    - 读取 x (N,D_in)、edge_index (2,E)、edge_embedding (E,K)、edge_attr (E,D_edge)。
    - 可选读取固定 lmp_data 并传递卷积。
    - 写 x (N,D_out)，更新并返回输入字典，其余直接访问键经过 key_mapping 解析。

    Args:
        irreps_x: 扁平输入的实际表示。
        irreps_filter: 单通道边表示。
        irreps_out: 扁平输出的实际表示。
        weight_nn_layers: 径向输入和隐藏宽度列表。
        conv_denominator: 消息归约后除数。
        act_radial: 径向激活。
        train_conv_denominator: 分母是否可训练。
        act_scalar: e/o 标量激活映射。
        act_gate: e/o 门激活映射，实际门使用 e 分支。
        bias_in_linear: 线性标量偏置开关。
        self_connection: 支持 linear 自连接。
        conv_type (str): e3nn、cueq 或 flashtp 来源卷积标识。
        feed_forward: 是否追加保持表示的前馈残差。
        symmetric_contraction: 是否使用 recursive 多体非线性。
        use_lammps_mliap: 传递外部通信开关。
        key_mapping: 本组合直接访问字段的映射。
        contraction_channels: 多体分支必需的显式 C，须整除各输出实际 multiplicity。
        convolution_channels: 消息的独立 C，须整除各输入实际 multiplicity。
    """

    def __init__(
        self,
        irreps_x: Irreps,
        irreps_filter: Irreps,
        irreps_out: Irreps,
        weight_nn_layers: list,
        conv_denominator: float,
        act_radial: Callable,
        train_conv_denominator: bool,
        act_scalar: Callable,
        act_gate: Callable,
        bias_in_linear: bool,
        self_connection: str = "linear",
        conv_type="e3nn",
        feed_forward: bool = False,
        symmetric_contraction: bool = False,
        use_lammps_mliap: bool = False,
        key_mapping: Optional[dict[str, str]] = None,
        contraction_channels: int | None = None,
        convolution_channels: int = 1,
    ):
        super().__init__()
        irreps_x = Irreps(irreps_x)
        irreps_filter = Irreps(irreps_filter)
        irreps_out = Irreps(irreps_out)

        if self_connection != "linear":
            raise NotImplementedError(
                f"self_connection={self_connection!r} not supported; "
                "only 'linear' is implemented"
            )

        if symmetric_contraction:
            if (
                isinstance(contraction_channels, bool)
                or not isinstance(contraction_channels, int)
                or contraction_channels < 1
                or any(mul % contraction_channels for mul, _ in irreps_out)
            ):
                raise ValueError(
                    "Declare contraction_channels dividing every actual output multiplicity"
                )
            act = SymmetricPolynomial(
                ChanneledIrreps(
                    Irreps(
                        [(mul // contraction_channels, ir) for mul, ir in irreps_out]
                    ),
                    contraction_channels,
                ),
                basis_mode="recursive",
                storage="flat",
            )
        else:
            act = EquivariantGate(irreps_out, act_scalar, act_gate)
        irreps_act = irreps_out if symmetric_contraction else act.get_gate_irreps_in()

        self.sc = Linear(irreps_x, irreps_act, biases=False)

        irreps_conv_out = _full_tp_out(irreps_x, irreps_filter, irreps_out)

        self.self_interaction_1 = Linear(irreps_x, irreps_x, biases=bias_in_linear)
        self.conv = IntegratedConv(
            irreps_x=irreps_x,
            irreps_filter=irreps_filter,
            irreps_out=irreps_conv_out,
            weight_layer_input_to_hidden=weight_nn_layers,
            weight_layer_act=act_radial,
            denominator=conv_denominator,
            train_denominator=train_conv_denominator,
            conv_type=conv_type,
            use_lammps_mliap=use_lammps_mliap,
            channels=convolution_channels,
        )
        self.self_interaction_2 = Linear(
            irreps_conv_out,
            irreps_act,
            biases=bias_in_linear,
        )
        self.act = act
        self.irreps_in = irreps_x
        self.irreps_out = irreps_out
        self.irreps_conv_out = irreps_conv_out
        self.irreps_act = irreps_act

        if feed_forward:
            self.feed_forward = FeedForward(irreps_out, act_scalar, act_gate)
        else:
            self.feed_forward = None

        self._keys = _resolve_keys(
            key_mapping,
            {
                "x": "x",
                "edge_index": "edge_index",
                "edge_embedding": "edge_embedding",
                "edge_attr": "edge_attr",
            },
        )

    def forward(self, data):
        x = data[self._keys["x"]]
        edge_index = data[self._keys["edge_index"]]
        edge_embedding = data[self._keys["edge_embedding"]]
        edge_attr = data[self._keys["edge_attr"]]
        lmp_data = data.get("lmp_data", None)

        sc = self.sc(x)
        x = self.self_interaction_1(x)
        out = self.conv(x, edge_index, edge_embedding, edge_attr, lmp_data)
        x = self.self_interaction_2(out)
        x = x + sc
        x = self.act(x)

        if self.feed_forward:
            x = self.feed_forward(x)
        data[self._keys["x"]] = x
        return data


__all__ = ["InteractionBlock"]
