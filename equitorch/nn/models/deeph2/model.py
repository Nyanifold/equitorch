"""以整数阶等变特征和局部注意力构造实数或轨道—自旋 Hamiltonian。"""

import torch
from torch import nn

from ....irreps import Irreps
from ....core import ExponentialBernsteinRadialBasis, ScatterSum
from ....processing import edge_displacements, prepare_edge_domain
from ...feature_normalization import IrrepsRMSNorm
from ...local_frames import LocalFrameMap
from ...readouts.operator_readout import OperatorBlockReadout
from ...scalar_network import ScalarFeedForward
from .blocks import ELCTBlock


class DeepH2(nn.Module):
    r"""以全局节点/边状态和局部标量注意力预测 Hamiltonian。

    结构依据 DeepH-2 正文和图2的 ELCT 连接，局部混合采用 SO2Linear 与零频
    生成的实标量门，全局统计采用 IrrepsRMSNorm，节点及边分别使用预归一化残差。

    数学定义为

    $$
     \begin{aligned}
     (x^{k+1},h^{k+1})&=\operatorname{ELCT}_k(x^k,h^k,\mathcal G),\\
     H&=\operatorname{Readout}(x^K,h^K),\qquad H_{s,t}=H_{t,s}^{\dagger}.
     \end{aligned}
    $$

    隐藏状态使用同一无宇称 SO(3) 表示，全部频率限制到边局部架后执行混合，
    更新量旋回全局再加入残差。边架由 exact EdgeFrame 构造并跨层复用。

    字典接口

    - 准备输入读取 pos (N,3)、atomic_numbers (N,)、edge_index (2,E)、unit_shifts (E,3)、pair_index、pair_shifts、pair_reverse。
    - pair 索引和平移与消息边逐项相同，均为 [source,target]。
    - 提供 cell 时还读取 cell 和 batch，方向为 target-source 加晶格平移。
    - 缺少 pair_reverse 时调用 prepare，原始输入需位置和原子序数，可给周期和预计算图元数据。
    - 返回新字典 onsite_blocks、offsite_blocks、orbital_mask、pair_index、pair_shifts，隐藏状态使用局部张量传递。

    Args:
        hidden_irreps (Irreps | str | None): 节点和边的普通 SO(3) 表示，须含平凡标量。
            None 从 4x0+2x1+1x2 开始补齐输出所需高阶。
        orbitals (Mapping[int,Irreps | str] | None): 原子序数到轨道表示，None 使用 H/O 示例。
        layers (int): 正 ELCT 块数。
        heads (int): 正注意力头数，各头持有完整局部值表示。
        cutoff (float): 消息邻居半径与径向尺度，单位与位置一致。
        radial_width (int): Bernstein 距离编码宽度。
        spinful (bool): 是否耦合自旋算子表示 0⊕1，产生复数自旋矩阵。

    Shape:
        节点 (N,D)、边 (E,D) 使用同一规范扁平表示。
        无自旋返回 onsite (N,O,O)、offsite (E,O,O)、mask (N,O)。
        自旋模式为 (N,2O,2O)、(E,2O,2O)、(N,2O)，每轨道依次 ↑、↓。
        周期镜像作为独立 offsite 块，行归属 target，列归属 source。

    Note:
        本实现的隐藏宽度、零频门、RMS 统计及标量多头 logits 定义见网络页。
        自旋系数使用 FP32/FP64，输出为对应 complex64/complex128。
    """

    def __init__(
        self,
        hidden_irreps=None,
        orbitals=None,
        layers=3,
        heads=4,
        cutoff=8.0,
        radial_width=16,
        spinful=False,
    ):
        super().__init__()
        orbitals = {1: "1x0", 8: "2x0+1x1"} if orbitals is None else orbitals
        if hidden_irreps is None:
            orbital_lmax = max(
                (Irreps(value).lmax for value in orbitals.values()), default=0
            )
            required = 2 * orbital_lmax + int(spinful)
            hidden_irreps = "4x0+2x1+1x2" + "".join(
                f"+1x{degree}" for degree in range(3, required + 1)
            )
        self.hidden_irreps = Irreps(hidden_irreps)
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
            raise ValueError("Layers must be a positive integer")
        scalar_width = self.hidden_irreps.get_mul(0, None)
        if not scalar_width or self.hidden_irreps.has_parity:
            raise ValueError("DeepH2 requires SO(3) scalars in node features")
        self.cutoff = float(cutoff)
        self.frame = LocalFrameMap(self.hidden_irreps)
        self.readout = OperatorBlockReadout(
            self.hidden_irreps,
            self.hidden_irreps,
            orbitals,
            spinful=spinful,
        )
        self.config = dict(
            hidden_irreps=str(self.hidden_irreps),
            orbitals={z: str(ir) for z, ir in self.readout.orbitals.items()},
            layers=layers,
            heads=heads,
            cutoff=cutoff,
            radial_width=radial_width,
            spinful=spinful,
        )
        self.types = nn.Embedding(self.readout.type_orbital_mask.shape[0], scalar_width)
        self.radial = ExponentialBernsteinRadialBasis(radial_width, cutoff)
        width = self.frame.restrict.so2_irreps.get_mul(0)
        self.edge_embedding = ScalarFeedForward(
            2 * scalar_width + radial_width, width, width
        )
        self.node_embedding = ScalarFeedForward(
            2 * scalar_width + radial_width, width, width
        )
        self.zero_width = width
        self.scatter = ScatterSum()
        self.blocks = nn.ModuleList(
            ELCTBlock(self.hidden_irreps, self.frame.local_irreps, heads)
            for _ in range(layers)
        )
        self.node_final, self.edge_final = (
            IrrepsRMSNorm(self.hidden_irreps),
            IrrepsRMSNorm(self.hidden_irreps),
        )

    def prepare(self, data):
        r"""准备并校验同一周期消息/轨道 pair 域。

        Args:
            data (dict): 位置、原子序数及可选 batch/cell/pbc、预计算图索引和移位。

        Returns:
            dict: 浅副本，补充边、反向 pair 和批次元数据，并校验元素轨道表。
                位置及晶胞张量保持原 AD 连接。
        """
        data = prepare_edge_domain(
            data, self.cutoff, nedges_key="nedges" if "edge_index" not in data else None,
            allow_atoms_alias=False,
        )
        if "pair_index" not in data:
            data["pair_index"] = data["edge_index"]
            data["pair_shifts"] = data["unit_shifts"]
        data = prepare_edge_domain(
            data, self.cutoff, edge_index_key="pair_index", shifts_key="pair_shifts",
            reverse_key="pair_reverse", allow_atoms_alias=False,
        )
        if not torch.equal(data["pair_index"], data["edge_index"]) or not torch.equal(
            data["pair_shifts"], data["unit_shifts"]
        ):
            raise ValueError(
                "DeepH2 offsite pairs must match the persistent edge domain"
            )
        known = self.readout.type_orbital_mask.any(-1)
        z = data["atomic_numbers"]
        if ((z < 1) | (z >= known.numel())).any() or not known[z].all():
            raise ValueError("Atomic numbers must be covered by the orbital table")
        return data

    def _initial(self, scalar, inverse):
        local = torch.cat(
            (
                scalar,
                scalar.new_zeros(
                    scalar.shape[0], self.hidden_irreps.dim - self.zero_width
                ),
            ),
            -1,
        )
        return self.frame.to_global(local, inverse)

    def forward(self, data, *, edge_roll=None):
        r"""按当前几何初始化全局特征并执行 ELCT 和轨道读出。

        Args:
            data (dict): 原始结构或 prepare 返回的完整显式图域。
            edge_roll (torch.Tensor | None): 每条边局部绕 +Z 轴的角度 (E,)。

        Returns:
            dict: 实数或复数轨道块、有效槽位掩码和周期 pair 元信息。
        """
        if "pair_reverse" not in data:
            data = self.prepare(data)
        pos, edge = data["pos"], data["edge_index"]
        if "cell" in data:
            vectors = edge_displacements(
                pos,
                edge,
                unit_shifts=data["unit_shifts"],
                cell=data["cell"],
                batch=data["batch"],
            )
        else:
            vectors = edge_displacements(pos, edge)
        matrices = self.frame.matrices(vectors, edge_roll)
        embedding = self.types(data["atomic_numbers"])
        attributes = torch.cat(
            (embedding[edge[1]], embedding[edge[0]], self.radial(vectors.norm(dim=-1))),
            -1,
        )
        edges = self._initial(self.edge_embedding(attributes), matrices[1])
        node_edges = self._initial(self.node_embedding(attributes), matrices[1])
        nodes = torch.cat(
            (
                embedding,
                embedding.new_zeros(
                    embedding.shape[0], self.hidden_irreps.dim - embedding.shape[-1]
                ),
            ),
            -1,
        )
        nodes = nodes + self.scatter(node_edges, edge[1], nodes.shape[0])
        for block in self.blocks:
            nodes, edges = block(nodes, edges, edge, matrices, self.frame)
        return self.readout(self.node_final(nodes), self.edge_final(edges), data)
