"""QHNet 节点、对角和非对角特征组合。"""

import torch
from torch import nn

from ....irreps import (
    Irreps,
    ChanneledIrreps,
    IrrepsLayout,
    TensorProductPlan,
    cg_couplings,
)
from ....core import PerIrrepLinear, TensorProduct
from ....core._indexing import gather_axis
from ....core.scalar_functions import shifted_softplus
from ...routing import IrrepsRoute
from ...scalar_network import VarianceScalarMLP, ScalarFeedForward
from ...gating import IrrepsNormGate
from ...message_passing import TensorProductMessage


def features(degrees, channels):
    r"""为每个给定角动量 term 声明一个 SO(3) 基础副本及显式通道。

    Args:
        degrees (Sequence[int]): 角动量序列，重复标签按 Irreps 规则合并副本。
        channels (int): 独立通道 C。

    Returns:
        ChanneledIrreps: 规范表示与通道声明。
    """
    return ChanneledIrreps([(1, (degree, None)) for degree in degrees], channels)


def _product_paths(first, second, output, *, natural=False):
    """选择实际可达的输出块和对应的基础表示路径。"""
    left, right, target = [IrrepsLayout(value) for value in (first, second, output)]
    paths = [
        (i, j, k)
        for i, (_, a) in enumerate(left.irreps)
        for j, (_, b) in enumerate(right.irreps)
        for k, (_, c) in enumerate(target.irreps)
        if c in cg_couplings(a, b) and (not natural or (a.l + b.l + c.l) % 2 == 0)
    ]
    active = {k for _, _, k in paths}
    selected = Irreps(
        [(mu, ir) for k, (mu, ir) in enumerate(target.irreps) if k in active]
    )
    indices = {old: new for new, old in enumerate(sorted(active))}
    return ChanneledIrreps(selected, target.channels), [
        (i, j, indices[k]) for i, j, k in paths
    ]


def channel_product(first, second, output, mode, *, internal=False):
    r"""筛选可达输出并构造带权通道张量积。

    合法路径由两输入和目标表示的 CG 规则确定。各输出保留请求的基础副本，
    角路径连接由构造时的 paths 显式声明。

    Args:
        first (ChanneledIrreps): 第一输入表示与通道。
        second (ChanneledIrreps): 第二输入表示与通道。
        output (ChanneledIrreps): 请求的输出表示与通道。
        mode (str): 传给 TensorProduct 的通道模式，self/pair 使用 uuu。
        internal (bool): 是否创建内部参数，False 由前向提供外部权重。

    Returns:
        TensorProduct: 输出包含实际可达标签的带权张量积。

    Note:
        内部权重初始乘以 $(d_{out}/P)^{1/4}$，P 为权重路径数。
        外部径向头采用相应初始化尺度，实际换参由转换计划定义。
    """
    selected, paths = _product_paths(first, second, output)
    result = TensorProduct(
        first,
        second,
        selected,
        mode=mode,
        paths=paths,
        internal_weights=internal,
    )
    if internal:
        with torch.no_grad():
            scale = result.weights.new_tensor(
                [
                    (path.irreps[2].dim / len(result.weight_paths)) ** 0.25
                    for path in result.plan.copy_paths
                ]
            )
            result.weights.mul_(scale)
    return result


class FeatureLinear(nn.Module):
    r"""显式通道逐表示线性及缺块零嵌入的组合。

    数学定义为

    $$
    \begin{gathered}
    y=\operatorname{Route}(\operatorname{PerIrrepLinear}(x))
    \end{gathered}
    $$

    Args:
        irreps_in (ChanneledIrreps): 输入基础表示与通道。
        irreps_out (ChanneledIrreps): 输出基础表示与通道。
        bias (bool): 是否使用零阶偏置。

    Shape:
        (...,D_in*C_in) 映射为 (...,D_out*C_out)。
    """

    def __init__(self, irreps_in, irreps_out, bias=True):
        super().__init__()
        self.input_layout, self.output_layout = (
            IrrepsLayout(irreps_in),
            IrrepsLayout(irreps_out),
        )
        matching = Irreps(
            [
                (mu, ir)
                for mu, ir in self.output_layout.irreps
                if ir in self.input_layout.irreps
            ]
        )
        self.linear = PerIrrepLinear(
            irreps_in,
            ChanneledIrreps(matching, self.output_layout.channels),
            bias=bias,
            weight_init="normal",
        )
        self.route = IrrepsRoute(
            matching * self.output_layout.channels,
            self.output_layout.irreps * self.output_layout.channels,
        )

    def forward(self, x):
        """求值匹配块及固定零嵌入。

        Args:
            x (torch.Tensor): 规范扁平特征。
        Returns:
            torch.Tensor: 输出规范扁平特征。
        """
        return self.route(self.linear(x))


class BlockInnerProduct(nn.Module):
    r"""对同一表示的对应副本与通道求归一化内积。

    数学定义为

    $$
     s_{ac}=\frac1{2l_a+1}\sum_mx_{amc}y_{amc}.
    $$

    两输入共享同一表示声明和通道 C，前导采样轴按实际张量乘法广播。
    结果按规范表示块、基础副本、通道顺序拼接。

    Args:
        irreps (ChanneledIrreps): 两输入的表示与独立通道。

    Shape:
        两个 (...,D*C) 输入生成 (...,num_copies*C) 不变标量。
    """

    def __init__(self, irreps):
        super().__init__()
        self.layout = IrrepsLayout(irreps)

    def forward(self, x, y):
        r"""逐副本收缩相应表示分量，并除以该表示维数。

        Args:
            x (torch.Tensor): 第一规范扁平输入。
            y (torch.Tensor): 同表示第二输入，样本轴需可广播。

        Returns:
            torch.Tensor: 逐副本、逐通道不变内积。
        """
        C = self.layout.channels
        return torch.cat(
            [
                (x[..., b.start * C : b.stop * C] * y[..., b.start * C : b.stop * C])
                .unflatten(-1, (b.irrep.dim, b.multiplicity * C))
                .sum(-2)
                / b.irrep.dim
                for b in self.layout.blocks
            ],
            -1,
        )


class ConvNetLayer(nn.Module):
    r"""以端点不变量和径向权重控制方向消息及双残差。

    数学定义为

    $$
     \begin{aligned}
     w_e&=\operatorname{fc}_{radial}(R_e)\odot\operatorname{fc}_{scalar}(s_e),\\
     m_i&=\sum_{e:target(e)=i}\operatorname{TP}_{u1u}(x'_{source(e)},Y_e;w_e),\\
     y&=L_{out}(m+\delta x')+\delta x.
     \end{aligned}
    $$

    范数门分支启用时 $x'=L_{node}\operatorname{NormGate}(x)$，端点零阶值和
    高阶归一化内积由独立前置线性产生。关闭时直接消费 x。delta 在输入和隐藏
    声明完全一致时为1。消息路径还要求 l_in+l_SH+l_out 为偶数。

    Args:
        input_spec (ChanneledIrreps): 输入声明，网络使用从零阶开始的逐阶单基础副本。
        hidden_spec (ChanneledIrreps): 隐藏输出声明，与输入共享 C。
        sh_irreps (Irreps): 单通道方向球谐表示。
        radial_width (int): 不变径向输入宽度 K。
        use_norm_gate (bool): 是否执行前置范数门与节点线性。

    Shape:
        x (N,D_in*C)、edge_index (2,E)、radial (E,K)、harmonics (E,D_SH) 输入，
        节点输出 (N,D_hidden*C)。索引第零行为 source、第一行为 target。
    """

    def __init__(self, input_spec, hidden_spec, sh_irreps, radial_width, use_norm_gate):
        super().__init__()
        self.C = input_spec.num_channels
        self.use_norm_gate = use_norm_gate
        self.resnet = input_spec == hidden_spec
        message_spec, paths = _product_paths(
            input_spec, sh_irreps, hidden_spec, natural=True
        )
        plan = TensorProductPlan(
            input_spec.irreps,
            sh_irreps,
            message_spec.irreps,
            mode="u1u",
            channels=self.C,
            paths=paths,
        )
        self.messages = TensorProductMessage(
            input_spec, sh_irreps, message_spec, copy_paths=plan.weight_paths
        )
        width = self.messages.weight_numel
        scalar_width = (len(input_spec.irreps) + 1) * self.C
        self.fc_node = VarianceScalarMLP(
            [radial_width, 32, width], activation=shifted_softplus
        )
        self.layer_l0 = VarianceScalarMLP(
            [scalar_width, 32, width], activation=shifted_softplus
        )
        with torch.no_grad():
            scale = self.fc_node.layer1.weight.new_tensor(
                [
                    (path.irreps[2].dim / len(plan.weight_paths)) ** 0.25
                    for path in plan.copy_paths
                ]
            ).repeat_interleave(self.C)
            self.fc_node.layer1.weight.mul_(scale)
        self.linear_out = FeatureLinear(message_spec, hidden_spec)
        self.linear_node = FeatureLinear(input_spec, input_spec)
        self.linear_node_pre = FeatureLinear(input_spec, input_spec)
        self.norm_gate = IrrepsNormGate(input_spec)
        self.inner_product = BlockInnerProduct(input_spec)

    def forward(self, x, edge_index, radial, harmonics):
        r"""收集端点条件并归约带权方向消息。

        Args:
            x (torch.Tensor): 规范扁平节点特征 (N,D_in*C)。
            edge_index (torch.Tensor): source/target 消息索引 (2,E)。
            radial (torch.Tensor): 距离编码 (E,K)。
            harmonics (torch.Tensor): 单通道角编码 (E,D_SH)。

        Returns:
            torch.Tensor: 更新后的隐藏节点特征 (N,D_hidden*C)。
        """
        old = x
        src, dst = edge_index
        pre = self.linear_node_pre(x) if self.use_norm_gate else x
        a, b = gather_axis(pre, dst, dim=0), gather_axis(pre, src, dim=0)
        invariants = torch.cat(
            (a[:, : self.C], b[:, : self.C], self.inner_product(a, b)[:, self.C :]), -1
        )
        x = self.linear_node(self.norm_gate(x)) if self.use_norm_gate else x
        weights = self.fc_node(radial) * self.layer_l0(invariants)
        value = self.messages(
            x,
            harmonics,
            weights,
            edge_src=src,
            edge_dst=dst,
            num_nodes=x.shape[0],
        )
        if self.resnet:
            value = value + x
        value = self.linear_out(value)
        return value + old if self.resnet else value


class SelfNetLayer(nn.Module):
    r"""将同一节点的两组特征耦合为对角矩阵隐藏状态。

    数学定义为

    $$
     \begin{aligned}
     u&=L_1\operatorname{NormGate}_1(x),\quad
     v=L_2\operatorname{NormGate}_2(x),\\
     y&=f_{previous}+L_3\operatorname{NormGate}
     [\operatorname{TP}_{uuu}(u,v)+x].
     \end{aligned}
    $$

    首次调用省略 previous 加项。uuu 使用内部权重，各端通道编号完全对齐，
    角动量路径使用全部旋转允许耦合。

    Args:
        spec (ChanneledIrreps): SO(3) 节点与对角隐藏表示，共享独立 C。

    Shape:
        x 与 previous 均为 (N,D*C)，输出同形状。
    """

    def __init__(self, spec):
        super().__init__()
        self.C, self.D = spec.num_channels, spec.irreps.dim
        self.norm_gate_1, self.norm_gate_2, self.norm_gate = [
            IrrepsNormGate(spec) for _ in range(3)
        ]
        self.linear_node_1, self.linear_node_2, self.linear_node_3 = [
            FeatureLinear(spec, spec) for _ in range(3)
        ]
        self.tp = channel_product(spec, spec, spec, "uuu", internal=True)

    def forward(self, x, previous=None):
        r"""生成对角节点特征并加上可选的上一层状态。

        Args:
            x (torch.Tensor): 规范扁平节点输入。
            previous (torch.Tensor | None): 同节点、同表示、同形状的对角状态。

        Returns:
            torch.Tensor: 新的对角节点特征。
        """
        left = self.linear_node_1(self.norm_gate_1(x)).unflatten(-1, (self.D, self.C))
        right = self.linear_node_2(self.norm_gate_2(x)).unflatten(-1, (self.D, self.C))
        value = self.linear_node_3(self.norm_gate(self.tp(left, right).flatten(-2) + x))
        return value if previous is None else previous + value


class PairNetLayer(nn.Module):
    r"""用端点不变量控制有向原子对的带权 uuu 特征。

    数学定义为

    $$
     \begin{aligned}
     w_e&=\operatorname{fc}_{radial}(R_e)\odot\operatorname{fc}_{scalar}(s_e),\\
     y_e&=f_{e,previous}+L\operatorname{NormGate}
     [\operatorname{TP}_{uuu}(x'_{source(e)},x'_{target(e)};w_e)].
     \end{aligned}
    $$

    端点条件由独立前置线性产生，x_prime 使用另一范数门和线性。
    uuu 权重按路径、通道生成后重排到该张量积要求的通道/路径存储。
    首次调用省略 previous 加项。

    Args:
        spec (ChanneledIrreps): 节点和 pair 声明，网络使用逐阶单基础副本及共享 C。
        radial_width (int): pair 距离编码宽度 K。

    Shape:
        输入节点 (N,D*C)、pair_index (2,P)、radial (P,K) 和可选 previous (P,D*C)。
        输出 (P,D*C)，其行与有向 pair 列序相同。
    """

    def __init__(self, spec, radial_width):
        super().__init__()
        self.C, self.D = spec.num_channels, spec.irreps.dim
        self.tp_node_pair = channel_product(spec, spec, spec, "uuu")
        self.tp_node_pair_2 = channel_product(spec, spec, spec, "uuu", internal=True)
        (
            self.linear_node_pair,
            self.linear_node_pair_n,
            self.linear_node_pair_inner,
            self.linear_node_pair_2,
        ) = [FeatureLinear(spec, spec) for _ in range(4)]
        self.norm_gate_pre, self.norm_gate = [IrrepsNormGate(spec) for _ in range(2)]
        self.inner_product = BlockInnerProduct(spec)
        width = self.tp_node_pair.weight_numel
        self.fc_node_pair = VarianceScalarMLP(
            [radial_width, self.C, width], activation=shifted_softplus
        )
        self.fc = ScalarFeedForward((len(spec.irreps) + 1) * self.C, self.C, width)
        with torch.no_grad():
            scale = self.fc_node_pair.layer1.weight.new_tensor(
                [
                    (path.irreps[2].dim / len(self.tp_node_pair.weight_paths)) ** 0.25
                    for path in self.tp_node_pair.plan.copy_paths
                ]
            ).repeat_interleave(self.C)
            self.fc_node_pair.layer1.weight.mul_(scale)

    def forward(self, x, edge_index, radial, previous=None):
        r"""在完整有向 pair 域更新原子对状态。

        Args:
            x (torch.Tensor): 规范扁平节点特征 (N,D*C)。
            edge_index (torch.Tensor): source/target 原子对索引 (2,P)。
            radial (torch.Tensor): pair 距离编码 (P,K)。
            previous (torch.Tensor | None): 同 pair 列序和同表示的既有状态。

        Returns:
            torch.Tensor: 新的有向 pair 特征 (P,D*C)。
        """
        src, dst = edge_index
        pre = self.linear_node_pair_inner(x)
        a, b = gather_axis(pre, dst, dim=0), gather_axis(pre, src, dim=0)
        scalars = torch.cat(
            (a[:, : self.C], b[:, : self.C], self.inner_product(a, b)[:, self.C :]), -1
        )
        x = self.linear_node_pair_n(self.norm_gate_pre(x))
        weights = (
            (self.fc_node_pair(radial) * self.fc(scalars))
            .unflatten(-1, (len(self.tp_node_pair.weight_paths), self.C))
            .transpose(-1, -2)
        )
        value = self.tp_node_pair(
            gather_axis(x, src, dim=0).unflatten(-1, (self.D, self.C)),
            gather_axis(x, dst, dim=0).unflatten(-1, (self.D, self.C)),
            weights,
        ).flatten(-2)
        value = self.linear_node_pair(self.norm_gate(value))
        return value if previous is None else previous + value
