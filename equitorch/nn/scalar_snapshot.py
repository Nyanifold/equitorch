"""由显式缓冲区持有、用于来源推理配置的标量 MLP 快照。"""

import torch
from torch import nn

from ..core.scalar_functions import scalar_linear
from ..core._layer_norm import scalar_layer_norm
from .scalar_network import ScalarLayerNorm


class ScalarMLPSnapshot(nn.Module):
    r"""为一组 Linear、LayerNorm 和 SiLU 标量网络建立快照。

    数学定义为

    $$
    \begin{gathered}
    h_1=\operatorname{SiLU}(\operatorname{LN}_1(W_1x+b_1)),\quad h_2=\operatorname{SiLU}(\operatorname{LN}_2(W_2h_1+b_2)),\quad y=W_3h_2+b_3
    \end{gathered}
    $$

    Args:
        networks (typing.Sequence[torch.nn.Sequential]): 非空普通顺序网络，结构为
            Linear、LayerNorm、SiLU、Linear、LayerNorm、SiLU、Linear。各网络
            维度须匹配，两个隐藏宽度须一致。首网络第一 LayerNorm 的 epsilon
            定义保存快照的归一化策略。

    Shape: 形状
        标量特征 (E,I) 生成逐网络 (E,O) 输出元组。副本、网络及通道均为
        不变轴，十个保存张量均为持久缓冲区。原模块持有自身参数，参数更新后
        需显式重建快照才能反映更新。
    """

    def __init__(self, networks):
        super().__init__()
        networks = tuple(networks)
        types = (
            nn.Linear,
            nn.LayerNorm,
            nn.SiLU,
            nn.Linear,
            nn.LayerNorm,
            nn.SiLU,
            nn.Linear,
        )
        if not networks:
            raise ValueError("Scalar snapshot requires at least one network")
        for network in networks:
            if (
                type(network) is not nn.Sequential
                or len(network) != len(types)
                or any(
                    type(m)
                    not in (
                        (nn.LayerNorm, ScalarLayerNorm) if t is nn.LayerNorm else (t,)
                    )
                    for m, t in zip(network, types)
                )
            ):
                raise ValueError(
                    "Scalar snapshot requires the declared Linear/LayerNorm/SiLU sequence"
                )
            if any(network[i].bias is None for i in (0, 3, 6)):
                raise ValueError("Scalar snapshot requires each linear bias")
            if any(
                (network[i].in_features, network[i].out_features)
                != (networks[0][i].in_features, networks[0][i].out_features)
                for i in (0, 3, 6)
            ):
                raise ValueError("Scalar snapshot network dimensions differ")
            width = network[0].out_features
            if (
                network[3].in_features != width
                or network[3].out_features != width
                or network[6].in_features != width
            ):
                raise ValueError("Scalar snapshot hidden dimensions differ")
            if any(
                m.normalized_shape != (width,)
                or not m.elementwise_affine
                or m.bias is None
                for m in (network[1], network[4])
            ):
                raise ValueError("Scalar snapshot requires affine last-axis LayerNorm")
        self.num_networks = len(networks)
        self.in_features = networks[0][0].in_features
        self.hidden_features = networks[0][0].out_features
        self.out_features = networks[0][6].out_features
        self.epsilon = networks[0][1].eps
        self.register_buffer(
            "first_weight",
            torch.cat([m[0].weight.detach() for m in networks], dim=0).clone(),
        )
        self.register_buffer(
            "first_bias",
            torch.cat([m[0].bias.detach() for m in networks], dim=0).clone(),
        )
        for prefix, index in (("norm1", 1), ("hidden", 3), ("norm2", 4), ("output", 6)):
            for member in ("weight", "bias"):
                self.register_buffer(
                    prefix + "_" + member,
                    torch.stack(
                        [getattr(m[index], member).detach() for m in networks]
                    ).clone(),
                )

    def forward(self, inputs):
        r"""应用不可变快照缓冲区并保留标量输入自动微分。

        Args:
            inputs (torch.Tensor): 浮点不变标量特征 (E,I)。

        Returns:
            tuple[torch.Tensor, ...]: 每个已存储网络对应一个 (E,O) 张量。
        """
        if (
            inputs.ndim != 2
            or inputs.shape[-1] != self.in_features
            or not inputs.is_floating_point()
        ):
            raise ValueError("Scalar snapshot inputs require floating (E,I) storage")
        first = scalar_linear(inputs, self.first_weight, self.first_bias)
        chunks = first.split(self.hidden_features, dim=-1)
        result = []
        for index in range(self.num_networks):
            value = scalar_layer_norm(
                chunks[index],
                (self.hidden_features,),
                self.norm1_weight[index],
                self.norm1_bias[index],
                self.epsilon,
            )
            value = torch.nn.functional.silu(value)
            value = scalar_linear(
                value, self.hidden_weight[index], self.hidden_bias[index]
            )
            value = scalar_layer_norm(
                value,
                (self.hidden_features,),
                self.norm2_weight[index],
                self.norm2_bias[index],
                self.epsilon,
            )
            value = torch.nn.functional.silu(value)
            result.append(
                scalar_linear(value, self.output_weight[index], self.output_bias[index])
            )
        return tuple(result)
