"""使用共享等变原语和轨道展开组合的 QHNet。"""

import math
import torch
from torch import nn

from ....irreps import ChanneledIrreps, Irreps
from ....core.radials import ExponentialBernsteinRadialBasis
from ....core._indexing import gather_axis
from ....processing import pair_matrix_indices, prepare_edge_domain
from ...spherical_harmonics import SphericalHarmonicEmbedding
from ...scalar_network import ScalarFeedForward
from ...readouts.operator_readout import OperatorBlockReadout
from .blocks import FeatureLinear, ConvNetLayer, SelfNetLayer, PairNetLayer


class QHNet(nn.Module):
    r"""以 SO(3) 节点及原子对特征预测实数无自旋 Hamiltonian。

    节点使用方向消息更新，第4个消息层起分别累加 self/pair 特征。
    轨道头将这些特征映射到轨道对耦合表示，经固定逆 CG 展开和对称化生成矩阵。

    数学定义为

    $$
     \begin{aligned}
     x^{k+1}&=\operatorname{Conv}_k(x^k),\\
     f_{ii}^{new}&=\operatorname{Self}(x,f_{ii}^{previous}),\\
     f_{t,s}^{new}&=\operatorname{Pair}(x_s,x_t,f_{t,s}^{previous}),\\
     H_{t,s}&=B_{t,s}+B_{s,t}^{\mathsf T}.
     \end{aligned}
    $$

    边与 pair 均为 [source,target]，方向为 pos[target]-pos[source]。
    矩阵块的行轴属于 target、列轴属于 source，按两端轨道表示变换。

    字典接口

    - 读取 pos (N,3)、atomic_numbers (N,) 及准备图域的 edge_index (2,E)、pair_index (2,P)、pair_reverse (P,)、matrix_index、matrix_shape。
    - 缺少图字段时调用 prepare_molecular_inputs，原始输入需 pos 和 atomic_numbers/atoms，可给 batch/ptr。
    - 完整矩阵输出缺少组装计划时调用 qhnet_matrix_indices。块输出无需组装字段。
    - keep_blocks=True 返回 hamiltonian_diagonal_blocks (N,14,14) 及 hamiltonian_non_diagonal_blocks (P,14,14)。
    - keep_blocks=False 返回 hamiltonian (B,O,O)，要求批内实际轨道数 O 相同。
    - 返回仅含上述物理输出的新字典，模型前向的特征存于局部张量，键名固定。

    Args:
        in_node_features (int): 类型标量输入数，要求为 1。
        sh_lmax (int): 单通道方向球谐的最高阶。
        hidden_size (int): 显式隐藏通道 C_h。
        bottle_hidden_size (int): 轨道展开输入通道 C_b。
        num_gnn_layers (int): 节点消息层数，至少4层。
        max_radius (float): 消息截止半径及径向尺度，与位置同单位。
        num_nodes (int): 原子序数嵌入表行数，原子序数须在有效行范围内。
        radius_embed_dim (int): Bernstein 径向基宽度。

    Shape:
        隐藏表示为每阶 l=0..4 一个基础副本，节点 (N,25*C_h)、pair (P,25*C_h)。
        展开前通道变为 C_b，两端完整轨道模板为 3x0+2x1+1x2，维数14。
        完整矩阵对 Z<=2 选择5个轨道槽，对其余类型选择14槽。

    Note:
        空间对称性为 SO(3)/SE(3)。消息使用自然宇称对应的角路径，self/pair
        使用全部旋转允许路径。图入口针对非周期分子，几何由当前位置差求值。
    """

    def __init__(
        self,
        in_node_features=1,
        sh_lmax=4,
        hidden_size=128,
        bottle_hidden_size=32,
        num_gnn_layers=5,
        max_radius=15.0,
        num_nodes=10,
        radius_embed_dim=16,
    ):
        super().__init__()
        if in_node_features != 1 or num_gnn_layers < 4:
            raise ValueError(
                "QHNet requires scalar atom types and at least four layers"
            )
        self.config = dict(
            in_node_features=in_node_features,
            sh_lmax=sh_lmax,
            hidden_size=hidden_size,
            bottle_hidden_size=bottle_hidden_size,
            num_gnn_layers=num_gnn_layers,
            max_radius=max_radius,
            num_nodes=num_nodes,
            radius_embed_dim=radius_embed_dim,
        )
        self.max_radius, self.start_layer = float(max_radius), 2
        self.node_embedding = nn.Embedding(num_nodes, hidden_size)
        hidden, bottle, initial = (
            ChanneledIrreps(4, hidden_size),
            ChanneledIrreps(4, bottle_hidden_size),
            ChanneledIrreps(0, hidden_size),
        )
        self.hidden_spec = hidden
        sh = Irreps(sh_lmax)
        self.distance_expansion = ExponentialBernsteinRadialBasis(
            radius_embed_dim, max_radius
        )
        self.sh = SphericalHarmonicEmbedding(
            sh, input_parity=None, cartesian_order=(0, 1, 2)
        )
        self.e3_gnn_layer = nn.ModuleList(
            ConvNetLayer(
                initial if index == 0 else hidden,
                hidden,
                sh,
                radius_embed_dim,
                index > 0,
            )
            for index in range(num_gnn_layers)
        )
        self.e3_gnn_node_layer = nn.ModuleList(
            SelfNetLayer(hidden) for _ in range(num_gnn_layers - 3)
        )
        self.e3_gnn_node_pair_layer = nn.ModuleList(
            PairNetLayer(hidden, radius_embed_dim) for _ in range(num_gnn_layers - 3)
        )
        orbitals = Irreps("3x0+2x1+1x2")
        self.readout = OperatorBlockReadout(
            bottle,
            bottle,
            orbitals,
            spinful=False,
            internal_weights=False,
            symmetrize="sum",
            onsite_key="hamiltonian_diagonal_blocks",
            offsite_key="hamiltonian_non_diagonal_blocks",
        )
        weights, biases = (
            self.readout.onsite.num_path_weight,
            self.readout.onsite.num_bias,
        )
        self.fc_ii = nn.ModuleDict(
            {"hamiltonian": ScalarFeedForward(hidden_size, hidden_size, weights)}
        )
        self.fc_ij = nn.ModuleDict(
            {"hamiltonian": ScalarFeedForward(2 * hidden_size, hidden_size, weights)}
        )
        self.fc_ii_bias = nn.ModuleDict(
            {"hamiltonian": ScalarFeedForward(hidden_size, hidden_size, biases)}
        )
        self.fc_ij_bias = nn.ModuleDict(
            {"hamiltonian": ScalarFeedForward(2 * hidden_size, hidden_size, biases)}
        )
        self.output_ii, self.output_ij = [
            FeatureLinear(hidden, bottle, bias=False) for _ in range(2)
        ]
        # 原始 Wigner-3j/C 因子吸收到规范 CG 基的头参数初始化中。
        with torch.no_grad():
            for suffix, expansion in (
                ("ii", self.readout.onsite),
                ("ij", self.readout.offsite),
            ):
                scale = expansion.weights.new_empty(expansion.num_path_weight)
                for key, (first, last) in expansion.linear.weight_offsets.items():
                    width = expansion.linear.weight_shapes[key][1]
                    scale[first:last] = 1 / (width * math.sqrt(2 * int(key) + 1))
                scalar_scale = 1 / bottle_hidden_size
                expansion.weights[: expansion.num_path_weight].mul_(scale)
                expansion.weights[expansion.num_path_weight :].mul_(scalar_scale)
                head = getattr(self, "fc_" + suffix)["hamiltonian"].linear_2
                head.weight.mul_(scale[:, None])
                head.bias.mul_(scale)
                bias_head = getattr(self, "fc_" + suffix + "_bias")[
                    "hamiltonian"
                ].linear_2
                bias_head.weight.mul_(scalar_scale)
                bias_head.bias.mul_(scalar_scale)

    def forward(self, data, keep_blocks=False):
        r"""根据准备图域计算对称轨道块或批 Hamiltonian。

        Args:
            data (dict): 位置、原子序数以及可选的完整准备字段。
            keep_blocks (bool): True 返回固定轨道块，支持不同轨道数的分子批次。

        Returns:
            dict: 只含 hamiltonian 或两类 hamiltonian_*_blocks 的新字典。
        """
        if not {"atomic_numbers", "edge_index", "pair_index", "pair_reverse"}.issubset(data):
            data = prepare_edge_domain(
                data, self.max_radius, max_num_neighbors=32, flow="target_to_source",
                shifts_key=None, contiguous=True,
            )
            data = prepare_edge_domain(
                data, edge_index_key="pair_index", shifts_key=None,
                reverse_key="pair_reverse", complete=True, require_complete=True,
                contiguous=True,
            )
        if not keep_blocks:
            if "matrix_index" in data and "matrix_shape" in data:
                matrix_index, matrix_shape = data["matrix_index"], data["matrix_shape"]
            else:
                if "ptr" not in data:
                    data = prepare_edge_domain(
                        data, self.max_radius, max_num_neighbors=32, flow="target_to_source",
                        shifts_key=None, contiguous=True,
                    )
                slots = [
                    (0, 1, 3, 4, 5) if z <= 2 else tuple(range(14))
                    for z in data["atomic_numbers"].detach().cpu().tolist()
                ]
                try:
                    plan = pair_matrix_indices(
                        data["pair_index"], data["ptr"], block_width=14, node_slots=slots, layout="stack"
                    )
                    matrix_index, matrix_shape = plan["gather_index"], plan["matrix_shape"]
                except ValueError:
                    matrix_index, matrix_shape = data["pair_index"].new_empty(0), None
            if matrix_shape is None:
                raise ValueError(
                    "Full matrix batches require equal orbital counts; select keep_blocks=True"
                )
        pos = data["pos"]
        embedding = self.node_embedding(data["atomic_numbers"])
        edge = data["edge_index"]
        vector = gather_axis(pos, edge[1], dim=0) - gather_axis(pos, edge[0], dim=0)
        radial, harmonics = (
            self.distance_expansion(vector.norm(dim=-1)),
            self.sh(vector),
        )
        pair = data["pair_index"]
        pair_vector = gather_axis(pos, pair[1], dim=0) - gather_axis(
            pos, pair[0], dim=0
        )
        pair_radial = self.distance_expansion(pair_vector.norm(dim=-1))
        x, diagonal, offdiagonal = embedding, None, None
        for index, layer in enumerate(self.e3_gnn_layer):
            x = layer(x, edge, radial, harmonics)
            if index > self.start_layer:
                head = index - self.start_layer - 1
                diagonal = self.e3_gnn_node_layer[head](x, diagonal)
                offdiagonal = self.e3_gnn_node_pair_layer[head](
                    x, pair, pair_radial, offdiagonal
                )
        diagonal, offdiagonal = self.output_ii(diagonal), self.output_ij(offdiagonal)
        pair_embedding = torch.cat(
            (
                gather_axis(embedding, pair[1], dim=0),
                gather_axis(embedding, pair[0], dim=0),
            ),
            -1,
        )
        blocks = self.readout(
            diagonal,
            offdiagonal,
            data,
            onsite_weights=self.fc_ii["hamiltonian"](embedding),
            offsite_weights=self.fc_ij["hamiltonian"](pair_embedding),
            onsite_bias=self.fc_ii_bias["hamiltonian"](embedding),
            offsite_bias=self.fc_ij_bias["hamiltonian"](pair_embedding),
        )
        a = blocks["hamiltonian_diagonal_blocks"]
        b = blocks["hamiltonian_non_diagonal_blocks"]
        if keep_blocks:
            return {
                "hamiltonian_diagonal_blocks": a,
                "hamiltonian_non_diagonal_blocks": b,
            }
        raw = torch.cat((a, b), 0).flatten()
        matrix = gather_axis(raw, matrix_index, dim=0).reshape(matrix_shape)
        return {"hamiltonian": matrix}
