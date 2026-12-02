"""eSEN 双残差块，由共享旋转、SO(2)线性、门控、网格和归一化组合。"""

import torch
from torch import nn
from ....irreps import ChanneledIrreps, Irreps, SphericalLayout
from ....core.o2_o3 import SO3ToSO2Aligned, SO2AlignedToSO3
from ....core.scatter import ScatterSum
from ....core.radials import PolynomialCutoff
from ...feature_normalization import SphericalNorm, NormalizationPolicy
from ...gating import SphericalGate
from ...grid import SphericalGridActivation
from ..fairchem.escn_md_block import SpectralAtomwise
from .so2 import ESENSO2Convolution


def normalization(name, lmax, channels):
    r"""按来源统计名称构造持久统计权重的共享SphericalNorm。

    Args:
        name (str): layer_norm对应degree，layer_norm_sh对应higher，rms_norm_sh对应all。
        lmax (int): 全局最高阶。
        channels (int): 独立通道C。

    Returns:
        SphericalNorm: 相应统计scope的球面归一化。
    """
    scope = {"layer_norm": "degree", "layer_norm_sh": "higher", "rms_norm_sh": "all"}[
        name
    ]
    return SphericalNorm(
        lmax,
        channels,
        scope=scope,
        statistics_persistent=True,
        policy=NormalizationPolicy(),
    )


class GridOperation(nn.Module):
    r"""在明确系数次序和固定基中组合球面投影与标量网络。

    $$
     y=A\,\operatorname{network}(Sx,s).
    $$

    投影使用integral归一化和e3nn矩阵尺度。可选独立SiLU标量替换零阶，
    固定系数基在构造时吸收入合成/分析矩阵。

    Args:
        lmax (int): 最高全局阶。
        mmax (int): 保留局部频率。
        resolution (int | None): 等角采样分辨率。
        activation (nn.Module): 网格逐点网络。
        separable (bool): 是否用独立SiLU标量替换零阶输出。
        m_block (bool): 外部系数是否为m_block次序。
        coefficient_basis (torch.Tensor | None): 规范到来源的固定系数基矩阵。

    Shape:
        系数(E,D_M,C)输入和同形输出，可选独立标量按其通道重塑。
    """

    def __init__(
        self,
        lmax,
        mmax,
        resolution,
        activation,
        *,
        separable=False,
        m_block=False,
        coefficient_basis=None,
    ):
        super().__init__()
        self.network = SphericalGridActivation(
            Irreps(lmax),
            activation,
            grid_options=dict(
                grid="equiangular",
                normalization="integral",
                mmax=mmax,
                grid_precision=resolution,
                projection_scale="e3nn",
                order="l_major",
            ),
            scalar_activation=nn.SiLU() if separable else None,
            scalar_mode="replace" if separable else None,
        )
        src = SphericalLayout(lmax, mmax, order="m_block")
        dst = SphericalLayout(lmax, mmax, order="l_major")
        self.register_buffer(
            "to_l",
            torch.tensor([src.components.index(x) for x in dst.components]),
            persistent=False,
        )
        self.register_buffer(
            "to_m",
            torch.tensor([dst.components.index(x) for x in src.components]),
            persistent=False,
        )
        self.m_block = m_block
        self.register_buffer("coefficient_basis", coefficient_basis, persistent=False)
        if coefficient_basis is not None:
            projection = self.network.projection
            basis = coefficient_basis.to(projection.to_grid_mat)
            projection.to_grid_mat = projection.to_grid_mat @ basis
            projection.from_grid_mat = basis.T @ projection.from_grid_mat

    def forward(self, x, scalar=None):
        """投影前后只进行声明的系数置换。"""
        if self.m_block:
            x = x.index_select(1, self.to_l)
        if scalar is not None:
            scalar = scalar.reshape(scalar.shape[0], 1, -1)
        out = self.network(x, scalar)
        return out.index_select(1, self.to_m) if self.m_block else out


class Edgewise(nn.Module):
    r"""组合两端读取、双SO(2)卷积、非线性与目标节点归约。

    $$
     \begin{aligned}
     u_e&=P_MD_e[x_{source(e)}\oplus x_{target(e)}],\\
     m_e&=f_{env}(d_e)D_e^{-1}L_2^{SO(2)}\mathcal A(L_1^{SO(2)}u_e;a_e),\\
     y_i&=\sum_{e:target(e)=i}m_e.
     \end{aligned}
    $$

    第一局部层用径向输入产生调制，第二层采用共享内部权重。

    Args:
        channels (int): 节点及输出通道C。
        hidden (int): 局部隐藏通道H。
        lmax (int): 最高阶L。
        mmax (int): 保留频率M。
        edge_channels (list[int]): 径向输入和隐藏宽度。
        cutoff (float): 包络半径。
        act_type (str): gate或s2。
        use_envelope (bool): 是否在局部输出乘包络。
        resolution (int | None): 网格采样分辨率。

    Shape:
        节点(N,(L+1)^2,C)、边标量(E,I)、距离(E,)、索引(2,E)输入，输出同形节点增量。
    """

    def __init__(
        self,
        channels,
        hidden,
        lmax,
        mmax,
        edge_channels,
        cutoff,
        act_type,
        use_envelope,
        resolution,
    ):
        super().__init__()
        self.act_type, self.use_envelope = act_type, use_envelope
        self.align = SO3ToSO2Aligned(
            ChanneledIrreps(lmax, 2 * channels), mmax
        )
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(lmax, channels), mmax
        )
        self.register_buffer(
            "out_mask",
            torch.tensor(SphericalLayout(lmax, mmax).full_indices),
            persistent=False,
        )
        if act_type == "gate":
            self.act = SphericalGate(lmax, mmax, hidden, order="m_block")
            extra = lmax * hidden
        elif act_type == "s2":
            self.act = GridOperation(
                lmax, mmax, resolution, nn.SiLU(), separable=True, m_block=True
            )
            extra = hidden
        else:
            raise ValueError("Unknown eSEN activation")
        self.so2_conv_1 = ESENSO2Convolution(
            2 * channels, hidden, lmax, mmax, False, edge_channels, extra
        )
        self.so2_conv_2 = ESENSO2Convolution(hidden, channels, lmax, mmax)
        self.envelope = PolynomialCutoff(cutoff, p=5)
        self.scatter = ScatterSum()

    def forward(self, x, edge, distance, index, wigner, inverse, node_offset=0):
        """使用来源全局系数基矩阵，保留完整节点与截断边域。"""
        pair = torch.cat([x[index[0]], x[index[1]]], dim=-1)
        message = self.align(pair, wigner.index_select(1, self.out_mask))
        message, scalar = self.so2_conv_1(message, edge)
        if self.act_type == "gate":
            message = self.act(
                message,
                scalar.reshape(scalar.shape[0], self.act.lmax, self.act.num_channels),
            )
        else:
            message = self.act(message, scalar)
        message = self.so2_conv_2(message)
        if self.use_envelope:
            message = message * self.envelope(distance)[:, None, None]
        message = self.align_inv(message, inverse.index_select(2, self.out_mask))
        return self.scatter(message, index[1] - node_offset, num_nodes=x.shape[0])


class ESENBlock(nn.Module):
    r"""按两个独立预归一化残差更新球面节点。

    $$
     u=x+\operatorname{Edgewise}(\operatorname{Norm}_1x),\qquad
     y=u+\operatorname{Atomwise}(\operatorname{Norm}_2u).
    $$

    Args:
        channels (int): 节点通道C。
        hidden (int): 局部/节点非线性隐藏宽度。
        lmax (int): 全局最高阶L。
        mmax (int): 保留局部频率M。
        edge_channels (list[int]): 边标量网络宽度。
        cutoff (float): 距离包络半径。
        norm_type (str): 来源球面统计名称。
        act_type (str): 局部gate或s2。
        mlp_type (str): 节点spectral或grid。
        use_envelope (bool): 消息输出包络开关。
        resolution (int | None): 网格分辨率。
        coefficient_basis (torch.Tensor | None): 全局网格使用的规范到来源固定系数基。

    Shape:
        输入/输出节点均为(N,(L+1)^2,C)，边与几何矩阵按显式索引共享。
    """

    def __init__(
        self,
        channels,
        hidden,
        lmax,
        mmax,
        edge_channels,
        cutoff,
        norm_type="rms_norm_sh",
        act_type="s2",
        mlp_type="grid",
        use_envelope=False,
        resolution=None,
        coefficient_basis=None,
    ):
        super().__init__()
        self.norm_1 = normalization(norm_type, lmax, channels)
        self.norm_2 = normalization(norm_type, lmax, channels)
        self.edge_wise = Edgewise(
            channels,
            hidden,
            lmax,
            mmax,
            edge_channels,
            cutoff,
            act_type,
            use_envelope,
            resolution,
        )
        if mlp_type == "spectral":
            self.atom_wise = SpectralAtomwise(channels, hidden, lmax, mmax)
        elif mlp_type == "grid":
            mlp = nn.Sequential(
                nn.Linear(channels, hidden, bias=False),
                nn.SiLU(),
                nn.Linear(hidden, hidden, bias=False),
                nn.SiLU(),
                nn.Linear(hidden, channels, bias=False),
            )
            self.atom_wise = GridOperation(
                lmax, lmax, resolution, mlp, coefficient_basis=coefficient_basis
            )
        else:
            raise ValueError("Unknown eSEN feedforward type")

    def forward(self, x, edge, distance, index, wigner, inverse, node_offset=0):
        """执行两个独立残差分支。"""
        x = x + self.edge_wise(
            self.norm_1(x), edge, distance, index, wigner, inverse, node_offset
        )
        return x + self.atom_wise(self.norm_2(x))
