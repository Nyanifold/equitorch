"""由共享原语组合的 eSEN 主干，节点输出采用规范实球谐系数基。"""

import torch
from torch import nn
from ....irreps import ChanneledIrreps, Irreps, SphericalLayout
from ....core.rotation import RepresentationMatrix
from ....core.o2_o3 import SO2AlignedToSO3
from ....core.scatter import ScatterSum
from ....core.radials import PolynomialCutoff
from ....processing import apply_graph_strain, edge_periodic_shifts
from ...geometry import EdgeFrame
from ...initial_embedding import lift_zonal
from ..fairchem.common import global_basis_matrix
from ..fairchem.radial import RadialMLP
from .radial import EnvelopedBesselBasis, GaussianSmearing
from .blocks import ESENBlock, normalization


class EdgeDegreeEmbedding(nn.Module):
    r"""将径向m=0系数逆旋转并归约到接收节点。

    $$
     x_i'=x_i+\frac15\sum_{e:target(e)=i}D_e^{-1}
     \operatorname{Lift}_{m=0}[\operatorname{radial}(a_e)].
    $$

    Args:
        channels (int): 输出独立通道C。
        lmax (int): 最高角动量L。
        mmax (int): 保留局部频率M。
        widths (list[int]): 径向输入/隐藏宽度。
        cutoff (float): 输出包络半径。
        use_envelope (bool): 是否在轴对称增量上乘包络。

    Shape:
        节点(N,(L+1)^2,C)、边标量(E,I)、距离(E,)及正/逆旋转产生同形节点输出。
    """

    def __init__(self, channels, lmax, mmax, widths, cutoff, use_envelope):
        super().__init__()
        self.rad_func = RadialMLP(list(widths) + [(lmax + 1) * channels])
        self.align_inv = SO2AlignedToSO3(
            ChanneledIrreps(lmax, channels), mmax
        )
        self.envelope = PolynomialCutoff(cutoff, p=5)
        self.use_envelope, self.channels, self.lmax = use_envelope, channels, lmax
        self.rescale_factor = 5.0
        self.scatter = ScatterSum()
        self.register_buffer(
            "out_mask",
            torch.tensor(SphericalLayout(lmax, mmax).full_indices),
            persistent=False,
        )

    def forward(self, x, edge, distance, index, inverse):
        """通过共享轴对称提升保留径向与逆矩阵的自动微分。"""
        radial = self.rad_func(edge).reshape(-1, self.lmax + 1, self.channels)
        value = lift_zonal(
            radial, inverse.index_select(2, self.out_mask), self.align_inv
        )
        if self.use_envelope:
            value = value * self.envelope(distance)[:, None, None]
        return x + self.scatter(
            value / self.rescale_factor, index[1], num_nodes=x.shape[0]
        )


class ESENBackbone(nn.Module):
    r"""用显式图、局部SO(2)消息和双残差更新全局球面节点。

    来源为fairchem1提交977a803的eSEN_Backbone。每阶一个基础副本，通道C独立。
    类型嵌入初始化零阶，轴对称边嵌入产生几何增量，再执行逐层预归一化残差。

    $$
     h_0=\operatorname{DegreeEmbed}[\operatorname{Embed}(Z)],\quad
     h_{k+1}=\operatorname{Block}_k(h_k),\quad x=\operatorname{Norm}(h_K).
    $$

    字典接口

    - 读取pos(N,3)、atomic_numbers(N,)、edge_index(2,E)、batch(N,)、natoms(B,)。
    - 有cell时读取cell(B,3,3)、unit_shifts(E,3)，边向量为source-target减晶格平移。
    - 写当前pos/cell、node_embedding、displacement、orig_cell、edge_distance、edge_distance_vec。
    - 在输入浅副本上生成工作字典，位置requires_grad启用沿原张量引用生效。
    - 字段名固定，无消息边时跳过残差块。

    Args:
        max_num_elements (int): 原子序数嵌入表行数。
        sphere_channels (int): 节点独立通道C。
        lmax (int): 全局最高阶L。
        mmax (int): 局部最高频率M。
        grid_resolution (int | None): 网格非线性的采样分辨率。
        cutoff (float): 主干径向及包络半径，与位置同单位。
        edge_channels (int): 两端类型边嵌入宽度与径向隐藏宽度。
        distance_function (str): gaussian或bessel。
        num_distance_basis (int): 距离基数。
        direct_forces (bool): 两种配置都采样来源基础架。True 分离基础架导数，False 使用带极轴掩码的导数策略。
        regress_forces (bool): 是否为几何力准备位置图及梯度环境。
        regress_stress (bool): 导数策略下是否准备对称应变和晶胞图。
        num_layers (int): 消息残差块数。
        hidden_channels (int): 局部激活与前馈隐藏宽度。
        norm_type (str): layer_norm、layer_norm_sh或rms_norm_sh。
        act_type (str): 局部门gate或s2网格。
        mlp_type (str): 节点spectral或grid前馈。
        use_envelope (bool): 轴对称初始化与消息输出的包络开关。
        activation_checkpointing (bool): 是否对块使用非重入重计算。

    Shape:
        node_embedding为(N,(L+1)^2,C)，边距离为(E,)，边向量为(E,3)。
        导数应力需要有效cell，displacement为(B,3,3)，其他配置下为None。
    """

    def __init__(
        self,
        max_num_elements=100,
        sphere_channels=128,
        lmax=2,
        mmax=2,
        grid_resolution=None,
        cutoff=5.0,
        edge_channels=128,
        distance_function="gaussian",
        num_distance_basis=512,
        direct_forces=True,
        regress_forces=True,
        regress_stress=False,
        num_layers=2,
        hidden_channels=128,
        norm_type="rms_norm_sh",
        act_type="s2",
        mlp_type="grid",
        use_envelope=False,
        activation_checkpointing=False,
    ):
        super().__init__()
        self.max_num_elements, self.sphere_channels = max_num_elements, sphere_channels
        self.lmax, self.mmax, self.grid_resolution = lmax, mmax, grid_resolution
        self.cutoff, self.edge_channels = cutoff, edge_channels
        self.distance_function, self.num_distance_basis = (
            distance_function,
            num_distance_basis,
        )
        self.direct_forces, self.regress_forces, self.regress_stress = (
            direct_forces,
            regress_forces,
            regress_stress,
        )
        self.num_layers, self.hidden_channels = num_layers, hidden_channels
        self.norm_type, self.act_type, self.mlp_type = norm_type, act_type, mlp_type
        self.use_envelope, self.activation_checkpointing = (
            use_envelope,
            activation_checkpointing,
        )
        self.sphere_embedding = nn.Embedding(max_num_elements, sphere_channels)
        self.source_embedding = nn.Embedding(max_num_elements, edge_channels)
        self.target_embedding = nn.Embedding(max_num_elements, edge_channels)
        if distance_function == "gaussian":
            self.distance_expansion = GaussianSmearing(
                0.0, cutoff, num_distance_basis, 2.0
            )
        elif distance_function == "bessel":
            self.distance_expansion = EnvelopedBesselBasis(num_distance_basis, cutoff)
        else:
            raise ValueError("Unknown eSEN radial basis")
        ir = Irreps(lmax)
        self.rotation = RepresentationMatrix(ir, mmax=lmax)
        self.edge_frame = EdgeFrame(
            ir,
            lmax,
            reference="sampled_cartesian",
            gradient_mode="detached" if direct_forces else "masked",
            global_basis="canonical",
            inverse_rescale=False,
        )
        self.register_buffer(
            "coefficient_basis", global_basis_matrix(lmax), persistent=False
        )
        widths = [num_distance_basis + 2 * edge_channels, edge_channels, edge_channels]
        self.edge_degree_embedding = EdgeDegreeEmbedding(
            sphere_channels, lmax, mmax, widths, cutoff, use_envelope
        )
        self.blocks = nn.ModuleList(
            [
                ESENBlock(
                    sphere_channels,
                    hidden_channels,
                    lmax,
                    mmax,
                    widths,
                    cutoff,
                    norm_type,
                    act_type,
                    mlp_type,
                    use_envelope,
                    grid_resolution,
                    coefficient_basis=self.coefficient_basis,
                )
                for _ in range(num_layers)
            ]
        )
        self.norm = normalization(norm_type, lmax, sphere_channels)

    def forward(self, data):
        r"""在工作字典中计算几何、初始嵌入和节点残差。

        Args:
            data (dict): 满足主干固定字段与周期几何声明的显式图。

        Returns:
            dict: 输入浅副本，含当前几何、规范节点及可选应变图。
        """
        if self.regress_forces and not self.direct_forces:
            with torch.enable_grad():
                return self._forward(dict(data))
        return self._forward(dict(data))

    @property
    def config(self):
        r"""返回可重建该主干的实际构造配置。

        Returns:
            dict: 表大小、通道、角阶、距离、几何导数、非线性及重计算配置。
        """
        return {
            name: getattr(self, name)
            for name in (
                "max_num_elements",
                "sphere_channels",
                "lmax",
                "mmax",
                "grid_resolution",
                "cutoff",
                "edge_channels",
                "distance_function",
                "num_distance_basis",
                "direct_forces",
                "regress_forces",
                "regress_stress",
                "num_layers",
                "hidden_channels",
                "norm_type",
                "act_type",
                "mlp_type",
                "use_envelope",
                "activation_checkpointing",
            )
        }

    def _forward(self, data):
        pos, cell = data["pos"], data.get("cell")
        displacement = None
        original_cell = cell
        if not self.direct_forces and (self.regress_forces or self.regress_stress):
            pos = pos.requires_grad_(True)
        if not self.direct_forces and self.regress_stress:
            displacement = pos.new_zeros(data["natoms"].shape[0], 3, 3) * (
                pos.sum() * 0.0
            )
            pos, cell = apply_graph_strain(pos, displacement, data["batch"], cell=cell)
        data["pos"] = pos
        if cell is not None:
            data["cell"] = cell
        index = data["edge_index"]
        vectors = pos[index[0]] - pos[index[1]]
        if cell is not None:
            vectors = vectors - edge_periodic_shifts(
                index, data["unit_shifts"].to(cell.dtype), cell, batch=data["batch"],
            )
        distance = torch.linalg.vector_norm(vectors, dim=-1)
        wigner, inverse = self.edge_frame(vectors, self.rotation.calculator)
        atomic = data["atomic_numbers"].long()
        scalar = self.sphere_embedding(atomic)
        x = self._initial_embedding(data, scalar)
        edge = torch.cat(
            [
                self.distance_expansion(distance),
                self.source_embedding(atomic[index[0]]),
                self.target_embedding(atomic[index[1]]),
            ],
            dim=-1,
        )
        x = self.edge_degree_embedding(x, edge, distance, index, inverse)
        if index.shape[1] != 0:
            for block in self.blocks:
                if self.activation_checkpointing:
                    from torch.utils.checkpoint import checkpoint

                    x = checkpoint(
                        block,
                        x,
                        edge,
                        distance,
                        index,
                        wigner,
                        inverse,
                        use_reentrant=False,
                    )
                else:
                    x = block(x, edge, distance, index, wigner, inverse)
        data.update(
            node_embedding=self.norm(x),
            displacement=displacement,
            orig_cell=original_cell,
            edge_distance=distance,
            edge_distance_vec=vectors,
        )
        return data

    def _initial_embedding(self, data, scalar):
        return torch.cat(
            [
                scalar[:, None],
                scalar.new_zeros(
                    scalar.shape[0], (self.lmax + 1) ** 2 - 1, self.sphere_channels
                ),
            ],
            dim=1,
        )
