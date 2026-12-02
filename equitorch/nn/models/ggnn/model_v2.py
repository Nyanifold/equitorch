r"""EquFlashV2 的方向消息、前置归一化与非线性残差架构。

来源为 [equflash_v2.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2/equflash_v2.py)。
各交互和前馈由共享线性、带权消息、固定路由、归一化及多体模块组合。
"""

from copy import deepcopy
from torch import nn
from ....irreps import IrrepsOrderPlan
from .model import generate_irreps
from ._base import EdgeEnergyModel
from .node_embedding import OneHotNodeEmbedding
from .edge_embedding import EdgeEmbedding
from ._irreps import so3_blocks
from .atomic_reduce import AtomicReduce
from .force_output import ForceStressOutputFromEdge
from .v2 import InteractionBlockV2, FeedForwardBlockV2


class EquFlashV2(EdgeEnergyModel):
    r"""根据原始表示声明构造 EquFlashV2。

    数学定义为

    $$
     x_0=\operatorname{Embed}(z),\quad x_{k+1}=\operatorname{FFN}_k
     [\operatorname{Interaction}_k(x_k)],\qquad
     E_b=\sum_{i:b(i)=b}\operatorname{Readout}(x_i).
    $$

    交互可选 equflash 前置归一化/后置残差或 nequip 非线性前自连接。
    前馈可选 feedforward 或 identity。实际节点存储为规范扁平布局。

    字典接口

    - 读取 atom_types (N,)、edge_vec (E,3)、edge_index (2,E)。
    - 纯能量的 batch/natoms 按 AtomicReduce 规则消费。
    - 任一物理导数请求还需 batch (N,)、natoms (B,) 和 cell (B,3,3)。
    - forward_energy 原位写 x、edge_length、edge_embedding、edge_attr、atomic_energy、total_energy。
    - forward 返回新输出字典，含 energy、atomic_energy 和配置的 forces/stress。
    - 形状分别为批能量 (B,)、原子能量 (N,1)、力 (N,3)、应力 (B,9)。
    - 导数入口对原输入 edge_vec 启用梯度，字段名固定。

    Args:
        config (dict): 必需 type_map、cutoff_function、radial_basis。
            channel/lmax/num_convolution_layer/is_parity 生成表示，或 irreps_manual
            给出原始块序。cutoff、normalize_sph 控制边嵌入，scale/shift 需为
            已解析数值。interaction_type/kwargs、conv_kwargs 和 feedforward_type/kwargs
            声明组合，顶层 conv_kwargs 覆盖交互中的对应项。
            径向卷积配置需含 weight_nn_layers，radial_basis_num 由模型填写。
            regress_forces/stress 控制物理输出。

    Attributes:
        declaration_orders: 各原始层声明的 IrrepsOrderPlan 元组，保留块序与重复项。
        irreps_manual: 合并后的数学表示链，实际数据/参数重排由对应布局计划执行。
    """

    def __init__(self, config):
        super().__init__()
        self.config = deepcopy(config)
        self.regress_forces = config.get("regress_forces", True)
        self.regress_stress = config.get("regress_stress", True)
        self.lammps_mliap = False
        if not config.get("type_map"):
            raise ValueError("EquFlashV2 requires an explicit model type_map")
        scale, shift = config.get("scale", 1.0), config.get("shift", 0.0)
        if isinstance(scale, str) or isinstance(shift, str):
            raise ValueError(
                "Resolve training statistics before constructing EquFlashV2"
            )
        channel, lmax, layers = (
            config.get("channel", 32),
            config.get("lmax", 3),
            config.get("num_convolution_layer", 5),
        )
        parity = config.get("is_parity", True)
        declarations = config.get("irreps_manual")
        specifications = (
            declarations
            if declarations is not None
            else generate_irreps(channel, lmax, layers, parity)
        )
        self.declaration_orders = tuple(
            IrrepsOrderPlan.from_spec(value, storage="ir_mul")
            for value in specifications
        )
        if not parity:
            self.declaration_orders = tuple(
                IrrepsOrderPlan(so3_blocks(plan.blocks), storage=plan.storage)
                for plan in self.declaration_orders
            )
        self.irreps_manual = [plan.canonical_irreps for plan in self.declaration_orders]
        raw_declarations = tuple(plan.blocks for plan in self.declaration_orders)
        self.node_embedding = OneHotNodeEmbedding(
            len(config["type_map"]), self.irreps_manual[0], False, config["type_map"]
        )
        self.edge_embedding = EdgeEmbedding(
            config.get("cutoff", 6.0),
            config["cutoff_function"],
            config["radial_basis"],
            lmax,
            parity,
            config.get("normalize_sph", True),
        )
        interactions = deepcopy(config.get("interaction_kwargs", {"conv_kwargs": {}}))
        conv = interactions.setdefault("conv_kwargs", {})
        conv.update(deepcopy(config.get("conv_kwargs", {})))
        conv.setdefault("channels", channel if declarations is None else 1)
        conv["radial_basis_num"] = self.edge_embedding.basis_function.num_basis
        architecture = config.get("interaction_type", "equflash")
        self.interaction_blocks = nn.ModuleList()
        self.ff_blocks = nn.ModuleList()
        ff = config.get("feedforward_type", "feedforward")
        if ff not in ("feedforward", "identity"):
            raise ValueError("Unknown feedforward_type")
        for index, (first, last) in enumerate(
            zip(self.irreps_manual, self.irreps_manual[1:])
        ):
            block = InteractionBlockV2(
                first,
                self.edge_embedding.spherical.irreps_out,
                raw_declarations[index + 1],
                architecture=architecture,
                **interactions,
            )
            if architecture == "nequip" and block.nonlinear.irreps_out != last:
                raise ValueError(
                    "Original NequIP V2 network declares output irreps different from its nonlinear output"
                )
            self.interaction_blocks.append(block)
            self.ff_blocks.append(
                FeedForwardBlockV2(
                    last,
                    raw_declarations[index + 1],
                    **deepcopy(config.get("feedforward_kwargs", {})),
                )
                if ff == "feedforward"
                else nn.Identity()
            )
        self.atomic_reduce = AtomicReduce(
            self.irreps_manual[-1], shift, scale, config["type_map"], False
        )
        self.force_output = ForceStressOutputFromEdge(symmetrize=True)

    def forward_energy(self, batch):
        r"""执行全部 V2 交互、前馈和能量读出。

        Args:
            batch (dict): 满足模型字段约定的准备图。

        Returns:
            dict: 写入特征和能量后的同一工作字典。
        """
        batch = self.node_embedding(batch)
        batch = self.edge_embedding(batch)
        for interaction, ff in zip(self.interaction_blocks, self.ff_blocks):
            batch = ff(interaction(batch))
        return self.atomic_reduce(batch)
