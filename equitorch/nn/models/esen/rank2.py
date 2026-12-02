"""eSEN 可选rank-2读出，重建复用IrrepsFactorize组合。"""

import torch
from torch import nn
from ....core.spherical_harmonics import SphericalHarmonics
from ....core.scatter import ScatterSum
from ...scalar_network import ScalarLayerNorm
from ...readouts.tensor_readout import SymmetricTensorReadout
from ..fairchem.common import global_basis_matrix
from .blocks import normalization


def _mlp(width, layers):
    modules = []
    for index in range(layers):
        modules.append(nn.Linear(width, width if index < layers - 1 else 1))
        if index < layers - 1:
            modules.append(nn.SiLU())
    return nn.Sequential(*modules)


class ESENRank2Head(nn.Module):
    r"""按来源分量MLP和归约定义生成可选二阶张量数值。

    分解模式为

    $$
     \begin{aligned}
     u_e&=\operatorname{LN}\sum_{l,m}x_{target(e),mc}^{l}\bar Y_m^l(v_e),\\
     s&=\operatorname{Aggregate}[\operatorname{MLP}_0(u)],\\
     q_m&=\operatorname{Aggregate}[\operatorname{MLP}_2(uY_m^2)],\\
     T&=\operatorname{Reconstruct}(s,q).
     \end{aligned}
    $$

    上式bar Y为边球谐经sphharm_norm后的系数。旋转混合l=2的m分量，
    逐分量MLP的作用一般满足$g(D^2(R)q)\ne D^2(R)g(q)$，产生前向旋转缺陷。
    非分解模式对u*(v outer v)的九个分量执行来源MLP，也受同一交换关系约束。

    角向detach在同一球谐值处分离几何导数连接，这一AD作用与上述前向性质分别解释。
    共享Factorize为线性重建，其等变性要求上游系数满足相应表示作用律。

    字典接口

    - data读取batch(N,)、natoms(B,)。
    - embedding读取node_embedding、edge_index、edge_distance_vec。
    - 返回新字典，写output_name及分解时的_isotropic/_anisotropic后缀字段。

    Args:
        backbone (ESENBackbone): 配置通道、角阶及球面统计的主干。
        output_name (str): 输出物理字段前缀。
        decompose (bool): 是否生成标量、四极矩及重建张量。
        edge_level_mlp (bool): 是否在节点聚合之前执行MLP。
        num_mlp_layers (int): 标量MLP层数。
        use_source_target_embedding (bool): 是否拼接两端节点通道。
        extensive (bool): 图级sum或mean。
        avg_num_nodes (float): 分解且extensive时的额外除数。

    Shape:
        非分解输出(3B,3)，分解输出(B,1)标量、(B,5)四极矩、(B,9)重建张量。
    """

    def __init__(
        self,
        backbone,
        output_name="stress",
        decompose=False,
        edge_level_mlp=False,
        num_mlp_layers=2,
        use_source_target_embedding=False,
        extensive=False,
        avg_num_nodes=1.0,
    ):
        super().__init__()
        if num_mlp_layers < 1:
            raise ValueError("Rank2 MLP needs at least one layer")
        self.output_name, self.decompose = output_name, decompose
        self.edge_level_mlp, self.num_mlp_layers = edge_level_mlp, num_mlp_layers
        self.use_source_target_embedding, self.extensive = (
            use_source_target_embedding,
            extensive,
        )
        self.avg_num_nodes, self.lmax = avg_num_nodes, backbone.lmax
        width = backbone.sphere_channels * (2 if use_source_target_embedding else 1)
        self.sphharm_norm = normalization(backbone.norm_type, backbone.lmax, 1)
        self.xedge_layer_norm = ScalarLayerNorm(width)
        self.harmonics = SphericalHarmonics(
            backbone.lmax, normalization="integral", normalize_input=False
        )
        self.quadrupole = (
            SphericalHarmonics(2, normalization="integral", normalize_input=True)
            if decompose
            else None
        )
        self.register_buffer(
            "quadrupole_basis",
            global_basis_matrix(2)[4:9, 4:9] if decompose else None,
            persistent=False,
        )
        if decompose:
            self.scalar_MLP = _mlp(width, num_mlp_layers)
            self.irrep2_MLP = _mlp(width, num_mlp_layers)
            self.reconstruction = SymmetricTensorReadout(
                coefficient_basis="cyclic", execution="factorized"
            )
        else:
            self.r2tensor_MLP = _mlp(width, num_mlp_layers)
        self.node_mean = ScatterSum(normalize="avg_neighbors")
        self.graph = ScatterSum(normalize=None if extensive else "avg_neighbors")

    def forward(self, data, embedding):
        """从规范节点系数构造来源定义的张量读出。

        Args:
            data (dict): 含batch (N,)和natoms (B,)的原子图。
            embedding (dict): 含规范节点系数、边索引及笛卡尔边向量的主干结果。

        Returns:
            dict: 来源字段及形状。非分解输出为(3B,3)，分解输出包含
                (B,1)标量、(B,5)四极矩和(B,9)重建张量。
        """
        index, vector = embedding["edge_index"], embedding["edge_distance_vec"]
        angular = self.sphharm_norm(self.harmonics(vector).detach()[:, :, None])[
            :, :, 0
        ]
        features = embedding["node_embedding"]
        edge = features[index[1]]
        if self.use_source_target_embedding:
            edge = torch.cat([features[index[0]], edge], dim=-1)
        invariant = self.xedge_layer_norm(torch.einsum("edc,ed->ec", edge, angular))
        nodes = features.shape[0]
        graphs = data["natoms"].shape[0]
        if self.decompose:
            angular2 = (
                self.quadrupole(vector).detach()[:, 4:9]
                @ self.quadrupole_basis.to(vector).T
            )
            tensor = angular2[:, :, None] * invariant[:, None, :]
            scalar = invariant
            if self.edge_level_mlp:
                scalar, tensor = self.scalar_MLP(scalar), self.irrep2_MLP(tensor)
            scalar = self.node_mean(scalar, index[1], num_nodes=nodes)
            tensor = self.node_mean(tensor, index[1], num_nodes=nodes)
            if not self.edge_level_mlp:
                scalar, tensor = self.scalar_MLP(scalar), self.irrep2_MLP(tensor)
            scalar = self.graph(scalar.reshape(-1), data["batch"], num_nodes=graphs)
            tensor = self.graph(tensor.reshape(-1, 5), data["batch"], num_nodes=graphs)
            if self.extensive:
                scalar, tensor = (
                    scalar / self.avg_num_nodes,
                    tensor / self.avg_num_nodes,
                )
            prediction = self.reconstruction.parts(scalar[:, None], tensor)
            return {
                self.output_name + "_isotropic": scalar[:, None],
                self.output_name + "_anisotropic": tensor,
                self.output_name: prediction,
            }
        outer = vector[:, :, None] * vector[:, None, :]
        tensor = invariant[:, None, :] * outer.reshape(-1, 9, 1)
        if self.edge_level_mlp:
            tensor = self.r2tensor_MLP(tensor)
        tensor = self.node_mean(tensor, index[1], num_nodes=nodes)
        if not self.edge_level_mlp:
            tensor = self.r2tensor_MLP(tensor)
        prediction = self.graph(tensor.reshape(-1, 9), data["batch"], num_nodes=graphs)
        return {self.output_name: prediction.reshape(-1, 3)}
