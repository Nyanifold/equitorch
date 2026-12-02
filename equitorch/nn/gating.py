"""共享球面标量激活、门控路由与纯门控组合。"""

import torch
from torch import nn

from ..irreps import ChanneledIrreps, Irreps, IrrepsLayout, SO2RealIrreps
from ..irreps.spherical import SphericalLayout
from ..core.activations import Gate
from ..core.linears import PerIrrepLinear
from ..core.o2.gate import SO2RealGate
from ..core._indexing import gather_axis
from ..core.tensor_dot import TensorDot
from .scalar_network import ScalarFeedForward


def spherical_tensor_gate(
    lmax: int,
    mmax: int,
    num_channels: int,
    *,
    order="l_major",
    include_scalar=True,
    gate_groups=None,
    accumulation="wide",
):
    r"""为显式存储的球面系数构造纯不变标量门。

    Args:
        lmax (int): 最高角动量 L。
        mmax (int): 最大保留绝对频率 M。
        num_channels (int): 独立通道数 C。
        order (str): l_major、m_block 或 m_negative。
        include_scalar (bool): 是否将全局零阶纳入受门控特征。
        gate_groups (typing.Sequence[int] | None): 每个表示副本的可选共享组。
        accumulation (str): 重复门归约策略 wide 或 input。

    Returns:
        Gate | SO2RealGate: 完整 l_major 使用 SO(3) 门，其余使用实 SO(2) 门。
    """
    plan = SphericalLayout(
        lmax,
        mmax,
        order=order,
        multiplicities=((1 if include_scalar else 0),) + (1,) * lmax,
    )
    if plan.is_full_so3 and order == "l_major":
        return Gate(
            None,
            ChanneledIrreps(plan.so3_irreps, num_channels),
            gate_groups=gate_groups,
            accumulation=accumulation,
        )
    return SO2RealGate(
        None,
        ChanneledIrreps(plan.so2_irreps, num_channels),
        component_order=plan.component_order,
        gate_groups=gate_groups,
        accumulation=accumulation,
    )


class SphericalGate(nn.Module):
    r"""激活全局 l=0 标量并门控更高阶系数。

    数学定义为

    $$
    \begin{gathered}
    y^{(0)}=\phi_0(x^{(0)}),\qquad y^{(l)}_{mc}=x^{(l)}_{mc}\phi_g(g_{lc})\quad(l>0)
    \end{gathered}
    $$

    Args:
        lmax: 最高球面角动量 L。
        mmax: 保留的最高绝对阶数 M。
        num_channels: 显式独立通道数 C。
        order: 声明的 l_major 或 m_block 系数顺序。
        scalar_activation (torch.nn.Module | None): 标量激活模块，默认 SiLU。
        gate_activation (torch.nn.Module | None): 门值激活模块，默认 Sigmoid。

    Shape: 形状
        输入为 (...,D,C)，每阶一个副本，显式声明 L、M 和顺序。门标量为
        (...,L,C)，全局使用 O(3) 偶标量或 SO(3) 标量，局部使用 SO(2) 不变量。
        输出与输入形状相同。

    Note: 说明
        完整 l_major 系数使用 Gate，局部或截断系数使用 real 模式 SO2RealGate，
        每个余弦与正弦对共享门。来源阶数路由仅计算一次，特征按原存储处理。
    """

    def __init__(
        self,
        lmax: int,
        mmax: int,
        num_channels: int,
        *,
        order: str = "l_major",
        scalar_activation=None,
        gate_activation=None,
    ):
        super().__init__()
        if (
            isinstance(num_channels, bool)
            or not isinstance(num_channels, int)
            or num_channels < 1
        ):
            raise ValueError("num_channels must be a positive integer")
        self.plan = SphericalLayout(lmax, mmax, order=order)
        self.vector_plan = SphericalLayout(
            lmax, mmax, order=order, multiplicities=(0,) + (1,) * lmax
        )
        self.lmax, self.mmax, self.num_channels = lmax, mmax, num_channels
        self.scalar_act = nn.SiLU() if scalar_activation is None else scalar_activation
        self.gate_act = nn.Sigmoid() if gate_activation is None else gate_activation
        self.tensor_gate = spherical_tensor_gate(
            lmax, mmax, num_channels, order=order, include_scalar=False
        )
        degrees = (
            list(range(lmax))
            if isinstance(self.tensor_gate, Gate)
            else [degree - 1 for degree in self.vector_plan.copy_degrees]
        )
        self.register_buffer(
            "gate_degrees", torch.tensor(degrees, dtype=torch.long), persistent=False
        )

    def forward(self, inputs: torch.Tensor, scalars: torch.Tensor) -> torch.Tensor:
        r"""按显式布局应用标量分支和门分支。"""
        if inputs.ndim < 2 or inputs.shape[-2:] != (self.plan.dim, self.num_channels):
            raise ValueError(
                f"Expected coefficient shape (..., {self.plan.dim}, {self.num_channels})"
            )
        expected = inputs.shape[:-2] + (self.lmax, self.num_channels)
        if scalars.shape != expected:
            raise ValueError(
                f"Expected scalar gate shape {expected}, got {scalars.shape}"
            )
        gates = gather_axis(self.gate_act(scalars), self.gate_degrees, dim=-2)
        vectors = self.tensor_gate(inputs[..., 1:, :], gates)
        return torch.cat((self.scalar_act(inputs[..., :1, :]), vectors), dim=-2)


class IrrepsGatedActivation(nn.Module):
    r"""为任意输出表示组合标量激活与不变标量门。

    $$
     y=\bigoplus_{a:l_a=0}\phi_a(x_a)\ \oplus
       \bigoplus_{a:l_a>0}\phi_g(g_a)x_a.
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 普通或显式通道的输出表示。
        scalar_activations (typing.Mapping[int | None, torch.nn.Module]): 按宇称指定的
            标量激活，调用方保证激活与声明输出宇称一致。
        gate_activation (torch.nn.Module): 偶标量或 SO(3) 标量门的激活。

    Shape:
        输入在规范平凡标量块中追加每个高阶基础副本所需的一个门。
        实际标量特征位于追加门之前，输出恢复声明表示。
        普通存储为 (...,D)，显式通道为 (...,D,C)，前导轴和通道保持独立。
    """

    def __init__(self, irreps, *, scalar_activations, gate_activation):
        super().__init__()
        from ..irreps import Irreps, IrrepsLayout

        self.output_layout = IrrepsLayout(irreps)
        self.irreps_out = self.output_layout.irreps
        C = self.output_layout.channels
        self.scalar_activations = nn.ModuleList(
            [
                scalar_activations[block.irrep.p]
                for block in self.output_layout.blocks
                if block.irrep.l == 0
            ]
        )
        self.gate_activation = gate_activation
        higher = Irreps([(mul, ir) for mul, ir in self.irreps_out if ir.l > 0])
        count = sum(mul for mul, _ in higher)
        parity = 1 if self.irreps_out.has_parity else None
        self.num_gates = count
        self.irreps_in = Irreps(
            [*self.irreps_out, *([(count, (0, parity))] if count else [])]
        )
        declaration = (
            ChanneledIrreps(self.irreps_in, C)
            if self.output_layout.channeled
            else self.irreps_in
        )
        self.input_layout = IrrepsLayout(declaration)
        self.gate = Gate(None, ChanneledIrreps(higher, C)) if count else None
        self.scalar_slices = []
        self.gate_start = 0
        for block in self.input_layout.blocks:
            if block.irrep.l == 0:
                actual = self.irreps_out.get_mul(block.irrep.l, block.irrep.p)
                if actual:
                    self.scalar_slices.append((block.start, block.start + actual))
                if block.irrep.p == parity:
                    self.gate_start = block.start + actual
        self.higher_start = self.irreps_in.dim - higher.dim

    def forward(self, x):
        r"""对标量段激活，并用独立门调制高阶表示。

        Args:
            x (torch.Tensor): 符合 input_layout 的规范特征。

        Returns:
            torch.Tensor: 符合 output_layout 的门控结果。
        """
        self.input_layout.validate(x)
        value = x if self.input_layout.channeled else x.unsqueeze(-1)
        output = [
            act(value[..., start:stop, :])
            for (start, stop), act in zip(self.scalar_slices, self.scalar_activations)
        ]
        if self.gate is not None:
            gates = self.gate_activation(
                value[..., self.gate_start : self.gate_start + self.num_gates, :]
            )
            output.append(self.gate(value[..., self.higher_start :, :], gates))
        result = torch.cat(output, dim=-2) if output else value[..., :0, :]
        return result if self.output_layout.channeled else result.squeeze(-1)


class GlobalGatedLinear(nn.Module):
    r"""在线性投影后激活 SO(3) 标量并门控高阶特征。

    $$
     (s,g,v)=\operatorname{Linear}(x),\qquad
     y=\operatorname{SiLU}(s)\oplus[\sigma(g)\odot v].
    $$

    Args:
        irreps (Irreps | str): 包含零阶的普通 SO(3) 表示。

    Shape:
        输入和输出均为 (...,D)。
    """

    def __init__(self, irreps):
        super().__init__()
        self.act = IrrepsGatedActivation(
            irreps, scalar_activations={None: nn.SiLU()}, gate_activation=nn.Sigmoid()
        )
        self.linear = PerIrrepLinear(irreps, self.act.irreps_in)

    def forward(self, features):
        """在全局坐标中更新特征并门控高阶分量。

        Args:
            features (torch.Tensor): 普通 SO(3) 系数 (...,D)。

        Returns:
            torch.Tensor: 同形的等变特征。
        """
        return self.act(self.linear(features))


class SO2GatedMLP(nn.Module):
    r"""用全部零频特征更新零频并生成非零频率的实标量门。

    数学定义为

    $$
    \begin{gathered}
    y^{(0)}=\operatorname{MLP}_0(x^{(0)}),\qquad y^{(m)}=\sigma(\operatorname{MLP}_{g,m}(x^{(0)}))\,x^{(m)}
    \end{gathered}
    $$

    Args:
        irreps (SO2RealIrreps | ChanneledIrreps | str | tuple): SO2RealIrreps 或 ChanneledIrreps，频率宽度允许不同。
        hidden (int | None): 标量 MLP 隐藏宽度，None 使用零频宽度。

    Shape:
        (...,D) 或 (...,D,C) 保持形状，各 cos/sin 副本共享门值。
    """

    def __init__(self, irreps, hidden=None):
        super().__init__()
        self.layout = IrrepsLayout(irreps, SO2RealIrreps)
        self.scalar_width = self.layout.irreps.get_mul(0)
        if not self.scalar_width:
            raise ValueError("SO2GatedMLP requires zero-frequency inputs")
        self.higher_irreps = SO2RealIrreps(
            [(mul, ir) for mul, ir in self.layout.irreps if ir.m > 0]
        )
        count = sum(mul for mul, _ in self.higher_irreps)
        scalar_width = self.scalar_width * self.layout.channels
        self.scalar = ScalarFeedForward(
            scalar_width, hidden or scalar_width, scalar_width
        )
        self.gates = (
            ScalarFeedForward(
                scalar_width, hidden or scalar_width, count * self.layout.channels
            )
            if count
            else None
        )
        higher = (
            ChanneledIrreps(self.higher_irreps, self.layout.channels)
            if self.layout.channeled
            else self.higher_irreps
        )
        self.gate = SO2RealGate(torch.sigmoid, higher)

    def forward(self, features):
        """更新不变零频并对高频特征施加不变门值。

        Args:
            features (torch.Tensor): 构造时声明的普通或带通道局部特征。

        Returns:
            torch.Tensor: 同形的 SO(2) 等变输出。
        """
        self.layout.validate(features)
        value = features if self.layout.channeled else features.unsqueeze(-1)
        scalars = value[..., : self.scalar_width, :].flatten(-2)
        output = self.scalar(scalars).unflatten(
            -1, (self.scalar_width, self.layout.channels)
        )
        if self.gates is None:
            return output if self.layout.channeled else output.squeeze(-1)
        higher = value[..., self.scalar_width :, :]
        gates = self.gates(scalars).unflatten(
            -1, (self.gate.num_gates, self.layout.channels)
        )
        if self.layout.channeled:
            return torch.cat((output, self.gate(higher, gates)), -2)
        return torch.cat(
            (output.squeeze(-1), self.gate(higher.squeeze(-1), gates.squeeze(-1))), -1
        )


class IrrepsNormGate(nn.Module):
    r"""组合原始标量、逐副本模长、标量 MLP 与不变门。

    数学定义为

    $$
    \begin{aligned}
    n_{ac}&=\sqrt{\sum_m x_{amc}^2},\\
    g&=\operatorname{fc}(x^{(0)}\oplus n^{(l>0)}),\\
    y&=g^{(0)}\oplus(g^{(l>0)}\odot x^{(l>0)}).
    \end{aligned}
    $$

    Args:
        irreps (ChanneledIrreps): 以平凡标量块开始的显式输入声明。

    Shape:
        输入输出为规范扁平 (...,D*C)，每个副本的模长沿表示分量轴计算。

    Note:
        零模长采用来源 e3nn Norm 的 ReLU 一阶分支约定，该点二阶 AD 可产生 NaN。
    """

    def __init__(self, irreps):
        super().__init__()
        self.layout = IrrepsLayout(irreps)
        self.C = self.layout.channels
        if (
            not self.layout.channeled
            or not self.layout.blocks
            or self.layout.blocks[0].irrep.l != 0
            or any(ir.l == 0 and ir.p == -1 for _, ir in self.layout.irreps)
        ):
            raise ValueError(
                "Norm gate requires explicit channels and a leading scalar"
            )
        self.scalar_width = self.layout.blocks[0].multiplicity * self.C
        self.norm = TensorDot(irreps)
        width = self.layout.num_copies * self.C
        self.fc = ScalarFeedForward(width, width, width)
        higher = Irreps([(mu, ir) for mu, ir in self.layout.irreps if ir.l > 0])
        self.gate = Gate(None, ChanneledIrreps(higher, self.C))

    def forward(self, x):
        """求值标量更新和高阶门。

        Args:
            x (torch.Tensor): 扁平表示特征。

        Returns:
            torch.Tensor: 相同存储的更新特征。
        """
        channels = x.unflatten(-1, (self.layout.dim, self.C))
        norms = self.norm(channels, channels).relu().sqrt().flatten(-2)
        gates = self.fc(
            torch.cat(
                (x[..., : self.scalar_width], norms[..., self.scalar_width :]), -1
            )
        )
        higher = x[..., self.scalar_width :].unflatten(
            -1, (self.gate.layout.dim, self.C)
        )
        gated = self.gate(
            higher,
            gates[..., self.scalar_width :].unflatten(
                -1, (self.gate.num_gates, self.C)
            ),
        )
        return torch.cat((gates[..., : self.scalar_width], gated.flatten(-2)), -1)
