r"""QHFlow2 的矩阵条件、谱域 eSEN 主干与 QHNet 轨道头组合。

来源为 [QHFlow2 原始实现](https://github.com/seongsukim-ml/QHFlow2/blob/67af4bfe499459039cd2a9b4b3cd7ff3dbc04bd5/src/models/QHFlow2_equivariant.py)
的 QHFlow2_order_fixed 和 QHFlow2_O3，固定轨道模板为 def2-svp 的14槽。
"""

import math

import torch
from torch import nn

from ....irreps import ChanneledIrreps, Irreps
from ....irreps.layout import TransposeIrrepsLayout
from ....processing import match_edge_rows, prepare_edge_domain
from ....core import ExponentialBernsteinRadialBasis, TensorProduct
from ..esen import ESENBackbone
from ..esen.blocks import normalization
from ...feature_normalization import SphericalNorm, NormalizationPolicy
from ..fairchem.embedding import ChgSpinEmbedding
from ..qhnet.blocks import (
    SelfNetLayer,
    PairNetLayer,
    FeatureLinear,
    _product_paths,
)
from ...readouts.operator_readout import OperatorBlockReadout
from ...scalar_network import ScalarFeedForward
from .blocks import MatrixCondition, PairReadout, time_embedding
from ...geometry import EdgeFrame


class QHFlowBackbone(ESENBackbone):
    r"""以时间、矩阵和元素不变量驱动谱域 eSEN。

    初始零阶节点融合元素、时间、当前 H 与启用的 H_init/S 条件。
    每图固定零 charge/spin 经编码及混合生成 system 项，按 batch 展开。
    随后轴对称边嵌入和双残差消息更新全局节点。

    数学定义为

    $$
     \begin{aligned}
     \widetilde x_k&=\operatorname{Norm}_1(x_k)+E_{system}^{(l=0)},\\
     u_k&=x_k+\operatorname{Edgewise}(\widetilde x_k),\\
     x_{k+1}&=u_k+\operatorname{SpectralFFN}(\operatorname{Norm}_2(u_k)).
     \end{aligned}
    $$

    多个独立 PairReadout 在最终节点上求值，逐边结果相加后归一化。
    EdgeFrame 使用 euler 策略，每次前向训练/求值均采样逐边 roll。

    字典接口

    - 读取 pos (N,3)、atomic_numbers (N,)、batch (N,)、ptr (B+1,)、edge_index (2,E)、t (N,) 或 (B,)。
    - 几何为 pos[edge[0]]-pos[edge[1]]，消息按第二端点归约。
    - H、H_init、S 的已编码条件通过独立 conditions 参数消费。
    - 返回全局节点 (N,25,C) 和全局消息边 (E,25,C) 元组，输入字段保持引用。

    Args:
        channels (int): 至少二的偶数节点通道 C。
        layers (int): 正节点残差块数。
        pair_layers (int): 正独立边读出数量，结果求和。
        cutoff (float): eSEN 距离包络半径，与位置单位一致。
        use_block_H (bool): 是否消费初始 H 条件。
        use_block_S (bool): 是否消费重叠矩阵条件。
    """

    def __init__(self, channels, layers, pair_layers, cutoff, use_block_H, use_block_S):
        super().__init__(
            sphere_channels=channels,
            hidden_channels=channels,
            lmax=4,
            mmax=4,
            num_layers=layers,
            cutoff=cutoff,
            act_type="gate",
            mlp_type="spectral",
            use_envelope=True,
            regress_forces=False,
        )
        self.wigner_calc = self.rotation.calculator
        del self.rotation
        del self.coefficient_basis
        self.edge_frame = EdgeFrame(
            Irreps(4),
            4,
            reference="euler",
            roll_mode="uniform",
            roll_interval=(0.0, -2 * math.pi),
            inverse_rescale=False,
        )
        nn.init.uniform_(self.source_embedding.weight, -0.001, 0.001)
        nn.init.uniform_(self.target_embedding.weight, -0.001, 0.001)
        self.use_block_H, self.use_block_S = use_block_H, use_block_S
        self.charge_embedding = ChgSpinEmbedding("pos_emb", "charge", channels, False)
        self.spin_embedding = ChgSpinEmbedding("pos_emb", "spin", channels, False)
        self.mix_csd = nn.Linear(2 * channels, channels)
        self.node_feats_H_embedding = nn.Linear(channels, channels)
        if use_block_H:
            self.node_feats_H_init_embedding = nn.Linear(channels, channels)
        if use_block_S:
            self.node_feats_S_embedding = nn.Linear(channels, channels)
        self.mix_matrix = nn.Linear(
            (3 + use_block_H + use_block_S) * channels, channels
        )
        widths = [
            self.num_distance_basis + 2 * self.edge_channels,
            self.edge_channels,
            self.edge_channels,
        ]
        self.xy_blocks = nn.ModuleList(
            PairReadout(channels, widths, cutoff) for _ in range(pair_layers)
        )
        self.xy_norm = normalization("rms_norm_sh", 4, channels)
        for module in self.modules():
            if isinstance(module, SphericalNorm):
                module.policy = NormalizationPolicy(disable_cpu_autocast=True)

    @property
    def config(self):
        r"""返回该条件主干的构造参数字典。

        Returns:
            dict: channels、layers、pair_layers、cutoff、use_block_H/S 的实际值。
        """
        return dict(
            channels=self.sphere_channels,
            layers=self.num_layers,
            pair_layers=len(self.xy_blocks),
            cutoff=self.cutoff,
            use_block_H=self.use_block_H,
            use_block_S=self.use_block_S,
        )

    def forward(self, data, conditions):
        r"""按当前位置构造边架并更新条件节点及逐边读出。

        Args:
            data (dict): 满足本类固定字段和连续非空图段声明的已准备输入。
            conditions (list[torch.Tensor | None]): 顺序为当前 H、初始 H、S 的
                (N,C) 不变量，启用对应条件时该项须提供张量。

        Returns:
            tuple[torch.Tensor,torch.Tensor]: 归一化全局节点 (N,25,C) 与消息边 (E,25,C)。
        """
        index, pos = data["edge_index"], data["pos"]
        vector = pos[index[0]] - pos[index[1]]
        distance = vector.norm(dim=-1)
        wigner, inverse = self.edge_frame(vector, self.wigner_calc)
        atomic = data["atomic_numbers"]
        scalar = self.sphere_embedding(atomic)
        time = data["t"]
        if time.ndim != 1 or time.shape[0] not in (
            pos.shape[0],
            data["ptr"].numel() - 1,
        ):
            raise ValueError("QHFlow2 time must have one scalar per atom or per graph")
        time = time_embedding(time, self.sphere_channels)
        if time.shape[0] != pos.shape[0]:
            time = time[data["batch"]]
        h = self.node_feats_H_embedding(conditions[0])
        pieces = [scalar, h]
        x_scalar = scalar + time + h
        if self.use_block_H:
            initial = self.node_feats_H_init_embedding(conditions[1])
            pieces.append(initial)
            x_scalar = x_scalar + initial
        if self.use_block_S:
            overlap = self.node_feats_S_embedding(conditions[2])
            pieces.append(overlap)
            x_scalar = x_scalar + overlap
        pieces.append(time)
        zero = torch.zeros(data["ptr"].numel() - 1, dtype=torch.long, device=pos.device)
        system = torch.nn.functional.silu(
            self.mix_csd(
                torch.cat(
                    (self.charge_embedding(zero), self.spin_embedding(zero)), dim=-1
                )
            )
        )[data["batch"]]
        x_scalar = x_scalar + self.mix_matrix(torch.cat(pieces, dim=-1)) + system
        x = torch.cat(
            (
                x_scalar[:, None],
                x_scalar.new_zeros(pos.shape[0], 24, self.sphere_channels),
            ),
            dim=1,
        )
        edge = torch.cat(
            (
                self.distance_expansion(distance),
                self.source_embedding(atomic[index[0]]),
                self.target_embedding(atomic[index[1]]),
            ),
            dim=-1,
        )
        x = self.edge_degree_embedding(x, edge, distance, index, inverse)
        for block in self.blocks:
            normalized = block.norm_1(x)
            normalized = torch.cat(
                (normalized[:, :1] + system[:, None], normalized[:, 1:]), dim=1
            )
            x = x + block.edge_wise(normalized, edge, distance, index, wigner, inverse)
            x = x + block.atom_wise(block.norm_2(x))
        pairs = sum(
            block(x, edge, distance, index, wigner, inverse) for block in self.xy_blocks
        )
        return self.norm(x), self.xy_norm(pairs)


class QHFlow2(nn.Module):
    r"""用矩阵条件谱域主干与轨道展开预测 Hamiltonian 块。

    模型固定 L=M=4 和 def2-svp 的 3x0+2x1+1x2 轨道模板。
    SelfNetLayer/PairNetLayer 生成特征，边读出再参与非对角 uuu 耦合，
    外部参数 OrbitalExpansion 恢复轨道矩阵并取转置平均。

    数学定义为

    $$
     \widehat H_\theta(r,H_t,t)=\operatorname{Hermitize}\operatorname{Expansion}
     [\operatorname{QHNetHead}(\operatorname{ConditionalESEN}(r,H_t,t))].
    $$

    字典接口

    - 原始输入读取 pos (N,3)、atomic_numbers (N,)、t (N,) 或 (B,)。
    - use_block_H/S 分别读取 diagonal_init_ham/diagonal_overlap (N,14,14)。
    - 已准备图域含 batch、ptr、edge_index、pair_index、pair_reverse、pair_message_index。
    - 当前 H 通过独立参数提供，形状 (N,14,14)。
    - 返回两个 hamiltonian_*_blocks、pair_index、pair_vectors，SO(3) 配置还返回 node_attr、node_attr_init、fii、fij。
    - 输出为新字典，特征使用局部张量传递，输入连续变量保留 AD 连接。

    Args:
        hidden_size (int): 独立通道 C，至少二的偶数。
        bottle_hidden_size (int): 正轨道展开输入通道 C_b。
        num_gnn_layers (int): 正主干残差块数。
        num_ham_gnn_layers (int): 正 QHNet 头层数及独立边读出数。
        max_radius (float): 消息构图半径与头部径向尺度。
        radius_embed_dim (int): 头部 Bernstein 径向宽度。
        use_block_S (bool): 是否消费 S 条件。
        use_block_H (bool): 是否消费初始 H 条件。
        esen_max_radius (float): 主干及边读出包络半径。
        max_num_neighbors (int): 自动消息邻居上限，须覆盖矩阵 pair 域。
        o3 (bool): 是否以共享参数执行身份/反演群平均。

    Shape:
        对角块 (N,14,14)，非对角块 (P,14,14)，pair_index (2,P)，pair_vectors (P,3)。
        pair 为 [source,target]，矩阵行属于 target、列属于 source。
        SO(3) 额外返回 node_attr (N,25*C)、node_attr_init (N,C)、
        fii (N,25*C_b)、fij (P,25*C_b)，特征为规范分量优先布局。

    Note:
        头部的每层 self/pair 已含 previous，外层继续相加，第二层起实际为
        2*previous+delta。O(3) 配置返回群平均矩阵和 pair 几何。
        来源训练/采样的初始矩阵残差、目标尺度和流积分由对应外层流程声明。
    """

    def __init__(
        self,
        hidden_size=64,
        bottle_hidden_size=32,
        num_gnn_layers=3,
        num_ham_gnn_layers=2,
        max_radius=12.0,
        radius_embed_dim=32,
        use_block_S=False,
        use_block_H=False,
        esen_max_radius=5.0,
        max_num_neighbors=32,
        o3=False,
    ):
        super().__init__()
        if hidden_size < 2 or hidden_size % 2:
            raise ValueError("QHFlow2 channels must be positive and even")
        if (
            min(
                bottle_hidden_size,
                num_gnn_layers,
                num_ham_gnn_layers,
                max_num_neighbors,
            )
            < 1
        ):
            raise ValueError("QHFlow2 widths and layer counts must be positive")
        self.config = dict(
            hidden_size=hidden_size,
            bottle_hidden_size=bottle_hidden_size,
            num_gnn_layers=num_gnn_layers,
            num_ham_gnn_layers=num_ham_gnn_layers,
            max_radius=max_radius,
            radius_embed_dim=radius_embed_dim,
            use_block_S=use_block_S,
            use_block_H=use_block_H,
            esen_max_radius=esen_max_radius,
            max_num_neighbors=max_num_neighbors,
            o3=o3,
        )
        self.contraction_layer_H = MatrixCondition(hidden_size)
        if use_block_H:
            self.contraction_layer_H_init = MatrixCondition(hidden_size)
        if use_block_S:
            self.contraction_layer_S = MatrixCondition(hidden_size)
        self.node_attr_backbone = QHFlowBackbone(
            hidden_size,
            num_gnn_layers,
            num_ham_gnn_layers,
            esen_max_radius,
            use_block_H,
            use_block_S,
        )
        hidden, bottle = (
            ChanneledIrreps(4, hidden_size),
            ChanneledIrreps(4, bottle_hidden_size),
        )
        self.hidden_spec = hidden
        self.hidden_order = TransposeIrrepsLayout(
            hidden.irreps * hidden.num_channels
        )
        self.bottle_order = TransposeIrrepsLayout(
            bottle.irreps * bottle.num_channels
        )
        self.e3_gnn_node_layer = nn.ModuleList(
            SelfNetLayer(hidden) for _ in range(num_ham_gnn_layers)
        )
        self.e3_gnn_node_pair_layer = nn.ModuleList(
            PairNetLayer(hidden, radius_embed_dim) for _ in range(num_ham_gnn_layers)
        )
        self.output_ii, self.output_ij = [
            FeatureLinear(hidden, bottle, bias=False) for _ in range(2)
        ]
        selected, paths = _product_paths(hidden, hidden, hidden, natural=True)
        self.pre_output_ij = TensorProduct(
            hidden, hidden, selected, mode="uuu", paths=paths, internal_weights=True
        )
        with torch.no_grad():
            scale = self.pre_output_ij.weights.new_tensor(
                [
                    (path.irreps[2].dim / len(self.pre_output_ij.weight_paths)) ** 0.25
                    for path in self.pre_output_ij.plan.copy_paths
                ]
            )
            self.pre_output_ij.weights.mul_(scale)
        self.distance_expansion = ExponentialBernsteinRadialBasis(
            radius_embed_dim, max_radius
        )
        orbital = Irreps("3x0+2x1+1x2")
        self.readout = OperatorBlockReadout(
            bottle,
            bottle,
            orbital,
            spinful=False,
            internal_weights=False,
            symmetrize="mean",
            onsite_key="hamiltonian_diagonal_blocks",
            offsite_key="hamiltonian_non_diagonal_blocks",
        )
        for suffix, width, expansion in (
            ("ii", hidden_size, self.readout.onsite),
            ("ij", 2 * hidden_size, self.readout.offsite),
        ):
            setattr(
                self,
                "fc_" + suffix,
                nn.ModuleDict(
                    {
                        "hamiltonian": ScalarFeedForward(
                            width, hidden_size, expansion.num_path_weight
                        )
                    }
                ),
            )
            setattr(
                self,
                "fc_" + suffix + "_bias",
                nn.ModuleDict(
                    {
                        "hamiltonian": ScalarFeedForward(
                            width, hidden_size, expansion.num_bias
                        )
                    }
                ),
            )
        with torch.no_grad():
            for suffix, expansion in (
                ("ii", self.readout.onsite),
                ("ij", self.readout.offsite),
            ):
                scale = expansion.weights.new_empty(expansion.num_path_weight)
                for key, (first, last) in expansion.linear.weight_offsets.items():
                    width = expansion.linear.weight_shapes[key][1]
                    scale[first:last] = 1 / (width * math.sqrt(2 * int(key) + 1))
                expansion.weights[: expansion.num_path_weight].mul_(scale)
                expansion.weights[expansion.num_path_weight :].div_(bottle_hidden_size)
                head = getattr(self, "fc_" + suffix)["hamiltonian"].linear_2
                head.weight.mul_(scale[:, None])
                head.bias.mul_(scale)
                bias_head = getattr(self, "fc_" + suffix + "_bias")[
                    "hamiltonian"
                ].linear_2
                bias_head.weight.div_(bottle_hidden_size)
                bias_head.bias.div_(bottle_hidden_size)
        self.register_buffer(
            "ao_parity",
            torch.tensor([1.0] * 3 + [-1.0] * 6 + [1.0] * 5),
            persistent=False,
        )
        # 来源注册但未消费的归一化参数保留独立坐标。
        self.norm = nn.ParameterDict(
            {
                "affine_weight": nn.Parameter(torch.ones(5 * hidden_size)),
                "affine_bias": nn.Parameter(torch.zeros(hidden_size)),
            }
        )
        # 发布权重的固定 CG 也是实际数值状态，重载时保留其序列化精度。
        for module in self.modules():
            for name in module._buffers:
                if name.startswith("_w3j_"):
                    module._non_persistent_buffers_set.discard(name)

    def prepare(self, data):
        r"""准备完整矩阵 pair 及其逐边读出路由。

        Args:
            data (dict): 分子位置、原子序数、时间、可选条件矩阵与预先指定的图域。

        Returns:
            dict: 浅副本，补充连续非空图段、完整 pair、反向及 pair_message_index。
                每个 pair [s,t] 收集消息边 [t,s] 的读出，消息图须覆盖全部 pair。
        """
        result = prepare_edge_domain(
            data, self.config["max_radius"],
            shifts_key=None,
            max_num_neighbors=self.config["max_num_neighbors"],
            flow="source_to_target",
            contiguous=True,
        )
        result = prepare_edge_domain(
            result, edge_index_key="pair_index", shifts_key=None,
            reverse_key="pair_reverse", complete=True, require_complete=True,
            contiguous=True,
        )
        if result["edge_index"].shape[1] == 0:
            raise ValueError("QHFlow2 requires at least one nonzero message edge")
        try:
            result["pair_message_index"] = match_edge_rows(
                result["edge_index"], result["pair_index"], reverse=True
            )
        except ValueError as error:
            raise ValueError(
                "QHFlow2 pair readout requires unique message edges covering all molecular pairs"
            ) from error
        return result

    def forward(self, data, H):
        r"""预测条件块并按配置执行共享参数反演平均。

        Args:
            data (dict): 原始或已准备的条件分子输入。
            H (torch.Tensor): 当前对角轨道矩阵状态 (N,14,14)。

        Returns:
            dict: 转置对称矩阵块、规范 pair 几何及 SO(3) 配置的公开中间特征。
        """
        if "pair_message_index" not in data:
            data = self.prepare(data)
        direct = self._forward(data, H)
        if not self.config["o3"]:
            return direct
        reflected = dict(data, pos=-data["pos"])
        for key in ("diagonal_init_ham", "diagonal_overlap"):
            if key in data:
                reflected[key] = self._invert(data[key])
        inverse = self._forward(reflected, self._invert(H))
        return {
            key: (direct[key] + self._invert(inverse[key])) * 0.5
            for key in (
                "hamiltonian_diagonal_blocks",
                "hamiltonian_non_diagonal_blocks",
            )
        } | {
            "pair_index": direct["pair_index"],
            "pair_vectors": direct["pair_vectors"],
        }

    def _invert(self, matrix):
        return matrix * self.ao_parity[:, None] * self.ao_parity[None, :]

    def _forward(self, data, H):
        conditions = [self.contraction_layer_H(H), None, None]
        if self.config["use_block_H"]:
            conditions[1] = self.contraction_layer_H_init(data["diagonal_init_ham"])
        if self.config["use_block_S"]:
            conditions[2] = self.contraction_layer_S(data["diagonal_overlap"])
        x, pair_features = self.node_attr_backbone(data, conditions)
        scalar = x[:, 0]
        x = x.flatten(-2)
        pair = data["pair_index"]
        pair_vector = data["pos"][pair[1]] - data["pos"][pair[0]]
        radial = self.distance_expansion(pair_vector.norm(dim=-1))
        diagonal, offdiagonal = None, None
        for node_layer, pair_layer in zip(
            self.e3_gnn_node_layer, self.e3_gnn_node_pair_layer
        ):
            node_update = node_layer(x, diagonal)
            pair_update = pair_layer(x, pair, radial, offdiagonal)
            diagonal = node_update if diagonal is None else diagonal + node_update
            offdiagonal = (
                pair_update if offdiagonal is None else offdiagonal + pair_update
            )
        diagonal = self.output_ii(diagonal)
        offdiagonal = self.output_ij(
            self.pre_output_ij(
                offdiagonal.unflatten(-1, (25, self.config["hidden_size"])),
                pair_features[data["pair_message_index"]],
            ).flatten(-2)
        )
        pair_scalar = torch.cat((scalar[pair[1]], scalar[pair[0]]), dim=-1)
        blocks = self.readout(
            diagonal,
            offdiagonal,
            data,
            onsite_weights=self.fc_ii["hamiltonian"](scalar),
            offsite_weights=self.fc_ij["hamiltonian"](pair_scalar),
            onsite_bias=self.fc_ii_bias["hamiltonian"](scalar),
            offsite_bias=self.fc_ij_bias["hamiltonian"](pair_scalar),
        )
        return {
            "hamiltonian_diagonal_blocks": blocks["hamiltonian_diagonal_blocks"],
            "hamiltonian_non_diagonal_blocks": blocks[
                "hamiltonian_non_diagonal_blocks"
            ],
            "pair_index": pair,
            "pair_vectors": pair_vector,
            "node_attr": x,
            "node_attr_init": scalar,
            "fii": diagonal,
            "fij": offdiagonal,
        }
