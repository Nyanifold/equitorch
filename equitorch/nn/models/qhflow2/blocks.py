"""QHFlow2 的矩阵条件与边读出，复用 eSEN 和 QHNet 组合。"""

import math

import torch
from torch import nn

from ....core import IrrepsProduct
from ....core.scalar_functions import sin_cos
from ....irreps import Irreps
from ....irreps.layout import TransposeIrrepsLayout
from ...routing import IrrepsRoute
from ..esen.blocks import Edgewise, normalization
from ..fairchem.escn_md_block import SpectralAtomwise
from ...scalar_network import ScalarFeedForward


class MatrixCondition(nn.Module):
    r"""将固定轨道双轴矩阵的14条标量耦合路径映射为条件。

    轨道表示为 3x0+2x1+1x2。先将壳层优先的两个轴转为规范存储，用
    IrrepsProduct 耦合后选择全部零阶路径，其数量为 3²+2²+1²。

    数学定义为

    $$
     z_c=\sum_{a=1}^{14}W_{ca}q_a(H)+\sum_{l=0}^{2}b_{cl}.
    $$

    W 是实际线性权重，b 保持三个独立偏置路径的参数坐标。
    二者均以 [0,1/14] 的尺度初始化，前向直接消费这些参数。

    Args:
        channels (int): 不变标量输出宽度 C。

    Shape:
        壳层副本优先的轨道矩阵 (N,14,14) 输入，(N,C) 不变量输出。
    """

    def __init__(self, channels):
        super().__init__()
        orbital = Irreps("3x0+2x1+1x2")
        self.order = TransposeIrrepsLayout(orbital)
        self.product = IrrepsProduct(orbital, orbital)
        self.scalars = IrrepsRoute(self.product.irreps_out, Irreps("14x0"))
        self.linear = nn.Linear(14, channels, bias=False)
        # 每条来源偏置路径保留独立参数及梯度坐标。
        self.bias_paths = nn.Parameter(torch.rand(channels, 3) / 14)
        nn.init.uniform_(self.linear.weight, 0.0, 1.0 / 14)

    def forward(self, matrix):
        """消费轨道双轴矩阵并返回旋转不变的节点条件。

        Args:
            matrix (torch.Tensor): 壳层优先的轨道矩阵，形状为 (N,14,14)。

        Returns:
            torch.Tensor: 标量条件，形状为 (N,C)。
        """
        value = self.order.mul_ir_to_ir_mul(matrix)
        value = self.order.mul_ir_to_ir_mul(value.transpose(-1, -2)).transpose(-1, -2)
        scalar = self.scalars(self.product(value.flatten(-2)))
        return self.linear(scalar) + self.bias_paths.sum(-1)


def time_embedding(time, channels):
    r"""用 FP32 时间与几何间隔频率生成正弦、余弦编码。

    令 K=channels//2，实际定义为

    $$
     \omega_k=\exp[-k\log(2000)/\max(1,K-1)],\qquad
     e(t)=[\sin(2000t\omega),\cos(2000t\omega)].
    $$

    Args:
        time (torch.Tensor): 标量时间的一维张量 (T,)，内部转为 FP32。
        channels (int): 指定编码宽度，QHFlow2 使用至少二的偶数。

    Returns:
        torch.Tensor: FP32 编码 (T,2*K)，正弦在前、余弦在后。
    """
    half = channels // 2
    intervals = max(1, half - 1)
    frequency = torch.exp(
        -math.log(2000.0)
        * torch.arange(half, device=time.device, dtype=torch.float32)
        / intervals
    )
    return torch.cat(sin_cos(time.float()[:, None] * 2000.0 * frequency), dim=-1)


class PairReadout(nn.Module):
    r"""由两端全局节点与径向输入生成逐边谱域特征。

    节点先归一化，再在同一边架中拼接。第一局部卷积的径向输入乘以
    两端零阶特征乘积经 fc1 产生的标量，随后应用门、第二局部卷积和包络。
    逆旋转后的结果经第二归一化和 SpectralAtomwise 返回。

    数学定义为

    $$
     \begin{aligned}
     u_e&=D_e[\bar x_{edge[0]}\oplus\bar x_{edge[1]}],\\
     r'_e&=r_e\odot fc_1(\bar x_{edge[0]}^0\bar x_{edge[1]}^0),\\
     p_e&=\operatorname{SpectralFFN}\operatorname{Norm}_2
     [f_{env}(d_e)D_e^{-1}L_2\mathcal A(L_1u_e;r'_e)].
     \end{aligned}
    $$

    fc2 保存来源协议的另一组标量网络参数坐标。输出行与消息边列序相同。

    Args:
        channels (int): 节点及输出通道 C，内部固定 L=M=4。
        widths (list[int]): 第一项为径向/类型输入宽度，其余为径向隐藏宽度。
        cutoff (float): 多项式包络半径。

    Shape:
        节点 (N,25,C) 及边域输入生成全局边 (E,25,C)。
    """

    def __init__(self, channels, widths, cutoff):
        super().__init__()
        self.norm_1 = normalization("rms_norm_sh", 4, channels)
        self.norm_2 = normalization("rms_norm_sh", 4, channels)
        self.edge_wise = Edgewise(
            channels, channels, 4, 4, widths, cutoff, "gate", True, None
        )
        self.edge_wise.fc1 = ScalarFeedForward(channels, channels, widths[0])
        self.edge_wise.fc2 = ScalarFeedForward(channels, channels, widths[0])
        self.atom_wise = SpectralAtomwise(channels, channels, 4, 4)

    def forward(self, x, edge, distance, index, wigner, inverse):
        """复用旋转、SO(2) 卷积、门控和谱域 FFN，保留逐边输出。

        Args:
            x (torch.Tensor): 节点特征，形状为 (N,25,C)。
            edge (torch.Tensor): 径向与元素标量，形状为 (E,C_edge)。
            distance (torch.Tensor): 边长，形状为 (E,)。
            index (torch.Tensor): 消息端点，形状为 (2,E)。
            wigner (torch.Tensor): 正向表示矩阵，形状为 (E,25,25)。
            inverse (torch.Tensor): 反向表示矩阵，形状为 (E,25,25)。

        Returns:
            torch.Tensor: 全局边特征，形状为 (E,25,C)。
        """
        x = self.norm_1(x)
        operation = self.edge_wise
        pair = torch.cat((x[index[0]], x[index[1]]), dim=-1)
        scalar = x[index[0], 0] * x[index[1], 0]
        message = operation.align(pair, wigner)
        message, gates = operation.so2_conv_1(message, edge * operation.fc1(scalar))
        message = operation.act(message, gates.unflatten(-1, (4, x.shape[-1])))
        message = operation.so2_conv_2(message)
        message = operation.envelope(distance)[:, None, None] * message
        message = operation.align_inv(message, inverse)
        return self.atom_wise(self.norm_2(message))
