"""论文 QHNetV2 的 SO(2) 局部节点和持久 pair 架构。"""

import math
import torch
from torch import nn

from ....irreps import Irreps, SO2RealIrreps
from ....core import ExponentialBernsteinRadialBasis
from ....processing import edge_displacements, prepare_edge_domain
from ...local_frames import LocalFrameMap
from ...scalar_network import ScalarFeedForward
from ...readouts.operator_readout import OperatorBlockReadout
from .blocks import QHNetV2Block


class QHNetV2(nn.Module):
    r"""用全局节点与持久局部 pair 特征预测实数 Hamiltonian。

    结构依据 QHNetV2 论文的图1、图2及局部操作定义。节点使用普通 SO(3)
    表示，pair 使用普通 SO(2) 表示，C=1，全部宽度为 multiplicity。

    数学定义为

    $$
     \begin{aligned}
     (x^{k+1},p^{k+1})&=\operatorname{Block}_k(x^k,p^k,\mathcal G),\\
     p^{global}&=D(R_{pair})^{-1}P^{\mathsf T}p^K,\\
     H&=\operatorname{Readout}(x^K,p^{global}).
     \end{aligned}
    $$

    持久 pair 频率宽度 q_m 正且非增，其完整回升的 SO(3) multiplicity 为
    q_l-q_(l+1)。节点及 pair 回升表示须覆盖轨道直积所需标签。
    局部连续 TP 使用所有输入副本配对，完整中间频率在最终线性前保留。

    字典接口

    - 准备输入读取 pos (N,3)、atomic_numbers (N,)、edge_index (2,E)、unit_shifts (E,3)、pair_index (2,P)、pair_shifts (P,3)、pair_reverse (P,)。
    - 提供 cell 时读取 cell 和 batch 计算晶格位移，索引为 [source,target]。
    - 缺少 pair_reverse 时调用 prepare，原始输入需位置和原子序数，可提供图/周期元数据。
    - 返回 onsite_blocks (N,O,O)、offsite_blocks (P,O,O)、orbital_mask (N,O)、pair_index、pair_shifts。
    - 返回仅含上述输出的新字典，模型特征在局部张量间传递，键名固定。

    Args:
        hidden_irreps (Irreps | str): 无宇称节点表示，须含平凡标量，默认 `"64x0+32x1+16x2"`。
        pair_irreps (SO2RealIrreps | str): 非增正频率宽度，最高频率不超过节点最高阶，默认 `"128x0+64x1+32x2"`。
        orbitals (Mapping[int,Irreps | str] | None): 元素 SO(3) 轨道表，None 使用 H/O 的 s/p 示例。
        layers (int): 正三支路残差块数。
        cutoff (float): 消息距离尺度，与位置同单位。
        radial_width (int): Bernstein 径向宽度。
        correlation (int): 同一输入的因子数，即正多项式阶数。
        nearest_rtol (float): 有限非负最近邻相对容差，绝对容差为零。

    Note:
        默认配置在 `l<=2` 上保持最高阶节点宽度 16、pair 宽度 32。pair 两端线性的输出、门控特征和输出线性共享 pair_irreps
        频率宽度，门控标量 MLP 隐藏宽度取 pair 零频宽度。
        副本配对按网络页定义，局部几何复用 exact EdgeFrame。
    """

    def __init__(
        self,
        hidden_irreps="64x0+32x1+16x2",
        pair_irreps="128x0+64x1+32x2",
        orbitals=None,
        layers=3,
        cutoff=15.0,
        radial_width=16,
        correlation=2,
        nearest_rtol=1e-6,
    ):
        super().__init__()
        self.hidden_irreps = Irreps(hidden_irreps)
        self.pair_irreps = SO2RealIrreps(pair_irreps)
        if not math.isfinite(nearest_rtol) or nearest_rtol < 0:
            raise ValueError(
                "Nearest-neighbor tolerance must be finite and nonnegative"
            )
        if isinstance(layers, bool) or not isinstance(layers, int) or layers < 1:
            raise ValueError("Layers must be a positive integer")
        if self.hidden_irreps.has_parity or not self.hidden_irreps.get_mul(0, None):
            raise ValueError("QHNetV2 requires SO(3) node scalars")
        widths = [self.pair_irreps.get_mul(m) for m in range(self.pair_irreps.mmax + 1)]
        if (
            not widths
            or widths[-1] < 1
            or any(a < b for a, b in zip(widths, widths[1:]))
        ):
            raise ValueError("Pair frequency widths must be positive and nonincreasing")
        if self.pair_irreps.mmax > self.hidden_irreps.lmax:
            raise ValueError("Pair frequencies must be present in node features")
        lift = Irreps(
            [
                (
                    width - (widths[degree + 1] if degree + 1 < len(widths) else 0),
                    (degree, None),
                )
                for degree, width in enumerate(widths)
            ]
        )
        self.node_frame, self.pair_frame = (
            LocalFrameMap(self.hidden_irreps),
            LocalFrameMap(lift),
        )
        self.share_pair_rotations = tuple(ir for _, ir in self.hidden_irreps) == tuple(
            ir for _, ir in lift
        )
        self.cutoff = float(cutoff)
        self.readout = OperatorBlockReadout(
            self.hidden_irreps,
            lift,
            {1: "1x0", 8: "2x0+1x1"} if orbitals is None else orbitals,
        )
        self.config = dict(
            hidden_irreps=str(self.hidden_irreps),
            pair_irreps=str(self.pair_irreps),
            orbitals={z: str(ir) for z, ir in self.readout.orbitals.items()},
            layers=layers,
            cutoff=cutoff,
            radial_width=radial_width,
            correlation=correlation,
            nearest_rtol=nearest_rtol,
        )
        scalar = self.hidden_irreps.get_mul(0, None)
        self.types = nn.Embedding(self.readout.type_orbital_mask.shape[0], scalar)
        self.radial = ExponentialBernsteinRadialBasis(radial_width, cutoff)
        self.pair_types = nn.Linear(2 * scalar, widths[0])
        self.pair_radial = nn.Linear(radial_width, widths[0])
        self.pair_embedding = ScalarFeedForward(widths[0], widths[0], widths[0])
        self.blocks = nn.ModuleList(
            QHNetV2Block(
                self.hidden_irreps,
                self.node_frame.local_irreps,
                self.pair_irreps,
                radial_width,
                correlation,
                nearest_rtol,
            )
            for _ in range(layers)
        )

    def prepare(self, data):
        r"""准备图域、反向 pair，并验证原子元素表。

        Args:
            data (dict): pos、atomic_numbers 和可选 batch、cell、pbc、图索引及移位。

        Returns:
            dict: 浅副本，补充消息图、pair、反向索引。默认建立非周期完整分子 pair，
                显式 pair 域按给定索引使用。位置及晶胞张量保持 AD 连接。
        """
        data = prepare_edge_domain(
            data, self.cutoff, nedges_key="nedges" if "edge_index" not in data else None,
            allow_atoms_alias=False,
        )
        data = prepare_edge_domain(
            data, self.cutoff, edge_index_key="pair_index", shifts_key="pair_shifts",
            reverse_key="pair_reverse", complete="pair_index" not in data,
            allow_atoms_alias=False,
        )
        known = self.readout.type_orbital_mask.any(-1)
        z = data["atomic_numbers"]
        if ((z < 1) | (z >= known.numel())).any() or not known[z].all():
            raise ValueError("Atomic numbers must be covered by the orbital table")
        return data

    def forward(self, data, *, edge_roll=None, pair_roll=None):
        r"""沿固定局部坐标架更新状态并预测轨道块。

        Args:
            data (dict): 原始结构或 prepare 返回的完整图域。
            edge_roll (torch.Tensor | None): 各消息边的局部绕轴角 (E,)。
            pair_roll (torch.Tensor | None): 各持久 pair 的局部绕轴角 (P,)。

        Returns:
            dict: 轨道块、元素掩码及 pair 元信息，矩阵行对应 target、列对应 source。
        """
        if "pair_reverse" not in data:
            data = self.prepare(data)
        edge, pair, pos = data["edge_index"], data["pair_index"], data["pos"]
        options = (
            dict(cell=data.get("cell"), batch=data["batch"]) if "cell" in data else {}
        )
        vector = (
            edge_displacements(pos, edge, unit_shifts=data["unit_shifts"], **options)
            if options
            else edge_displacements(pos, edge)
        )
        pair_vector = (
            edge_displacements(pos, pair, unit_shifts=data["pair_shifts"], **options)
            if options
            else edge_displacements(pos, pair)
        )
        edge_matrices = self.node_frame.matrices(vector, edge_roll)
        pair_node_matrices = self.node_frame.matrices(pair_vector, pair_roll)
        pair_output_matrices = (
            pair_node_matrices
            if self.share_pair_rotations
            else self.pair_frame.matrices(pair_vector, pair_roll)
        )
        embedding = self.types(data["atomic_numbers"])
        nodes = torch.cat(
            (
                embedding,
                embedding.new_zeros(
                    embedding.shape[0], self.hidden_irreps.dim - embedding.shape[-1]
                ),
            ),
            -1,
        )
        scalars = self.pair_embedding(
            self.pair_types(torch.cat((embedding[pair[1]], embedding[pair[0]]), -1))
            * self.pair_radial(self.radial(pair_vector.norm(dim=-1)))
        )
        pairs = torch.cat(
            (
                scalars,
                scalars.new_zeros(
                    scalars.shape[0], self.pair_irreps.dim - scalars.shape[-1]
                ),
            ),
            -1,
        )
        lengths = vector.norm(dim=-1)
        radial = self.radial(lengths)
        for block in self.blocks:
            nodes, pairs = block(
                nodes,
                pairs,
                edge,
                pair,
                radial,
                lengths,
                edge_matrices,
                pair_node_matrices,
                self.node_frame,
            )
        global_pairs = self.pair_frame.to_global(pairs, pair_output_matrices[1])
        return self.readout(nodes, global_pairs, data)
