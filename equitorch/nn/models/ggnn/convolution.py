r"""EquFlash 的独立路径带权 u1u 消息卷积。

来源为 [convolution.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash/nn/convolution.py)。
TensorProductMessage 处理端点读取、路径权重和归约，VarianceScalarMLP
生成径向系数，独立标量分母在归约后应用。
"""

from __future__ import annotations


import torch
import torch.nn as nn

from ....irreps.o3 import Irreps
from ...scalar_network import VarianceScalarMLP
from ...message_passing import TensorProductMessage
from ....irreps import ChanneledIrreps
from ....core.scalar_functions import shifted_softplus


class IntegratedConv(nn.Module):
    r"""以显式通道因子执行独立 CG 路径消息并归约。

    数学定义为

    $$
     y_i=d^{-1}\sum_{e:edge[0,e]=i}\operatorname{TP}_{u1u}
     (x_{edge[1,e]},Y_e;\operatorname{MLP}(R_e)).
    $$

    irreps_out 的标签筛选输出，实际独立路径决定输出 multiplicity。

    Args:
        irreps_x: 包含实际 multiplicity 的输入表示。
        irreps_filter: 单通道边方向表示。
        irreps_out: 保留的输出标签集合。
        weight_layer_input_to_hidden: 径向输入宽度及隐藏宽度列表。
        weight_layer_act (Callable): 径向隐藏激活。
        denominator: 聚合后除数，以 Parameter 保存。
        train_denominator: 分母是否可训练。
        conv_type: e3nn、cueq 或 flashtp 来源配置标识。
        use_lammps_mliap: 外部通信开关，True 前向抛出 NotImplementedError。
        channels: 独立 C，必须整除每个实际输入 multiplicity。

    Shape:
        输入 x (N,D)、edge_index (2,E)、edge_embedding (E,K)、edge_attr (E,D_edge)。
        输出 (N,self.irreps_out.dim)，第零端点接收、第一端点发送。
    """

    def __init__(
        self,
        irreps_x: Irreps,
        irreps_filter: Irreps,
        irreps_out: Irreps,
        weight_layer_input_to_hidden: list,
        weight_layer_act=shifted_softplus,
        denominator: float = 1.0,
        train_denominator: bool = False,
        conv_type: str = "cueq",
        use_lammps_mliap: bool = False,
        channels: int = 1,
    ):
        super().__init__()
        if conv_type.lower() not in ["flashtp", "cueq", "e3nn"]:
            raise ValueError("conv_type must be one of flashtp, cueq, e3nn")
        self.conv_type = conv_type.lower()
        self.use_lammps_mliap = use_lammps_mliap

        self.denominator = nn.Parameter(
            torch.FloatTensor([denominator]), requires_grad=train_denominator
        )

        # 静态枚举独立输出，带权原语直接应用对应径向路径参数。
        irreps_x = Irreps(irreps_x)
        irreps_filter = Irreps(irreps_filter)
        irreps_out = Irreps(irreps_out)
        target_irreps = Irreps([(1, ir) for _, ir in irreps_out])
        if (
            isinstance(channels, bool)
            or not isinstance(channels, int)
            or channels < 1
            or any(mul % channels for mul, _ in irreps_x)
        ):
            raise ValueError("channels must divide every actual input multiplicity")
        specification = ChanneledIrreps(
            Irreps([(mul // channels, ir) for mul, ir in irreps_x]), channels
        )
        self.tp_scatter = TensorProductMessage(
            specification, irreps_filter, output_filter={ir for _, ir in target_irreps}
        )
        self.C = self.tp_scatter.C
        weight_numel = self.tp_scatter.weight_numel

        self.weight_nn = VarianceScalarMLP(
            [weight_layer_input_to_hidden[0]]
            + list(weight_layer_input_to_hidden[1:])
            + [weight_numel],
            activation=weight_layer_act,
        )
        self.weight_numel = weight_numel
        self.irreps_in = irreps_x
        self.irreps_filter = irreps_filter
        # 输出 irreps = 合并后的 mid（base mul = 每 (l,p) 的 path 数，
        # 真 mul = base mul·C），供 self_interaction_2 消费。
        self.irreps_out = self.tp_scatter.output_irreps
        self._comm_size = irreps_x.dim

    def forward(self, x, edge_index, edge_embedding, edge_attr, lmp_data=None):
        weight = self.weight_nn(edge_embedding)

        if self.use_lammps_mliap:
            raise NotImplementedError("lammps_mliap is not supported in equitorch GGNN")

        # note that 1 -> src 0 -> dst（GGNN 约定）
        edge_src = edge_index[1]
        edge_dst = edge_index[0]
        nlocal = x.shape[0]

        out = self.tp_scatter(
            x,
            edge_attr,
            weight,
            edge_dst=edge_dst,
            edge_src=edge_src,
            num_nodes=nlocal,
        )[:nlocal]
        out = out.div(self.denominator)
        return out


__all__ = ["IntegratedConv"]
