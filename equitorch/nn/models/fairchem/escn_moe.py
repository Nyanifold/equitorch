r"""由图条件与可选组成驱动的 UMA 逐系统专家主干。
"""

import torch
from ....data.species import validate_atomic_numbers
from ...experts import merge_expert_layers
from .expert_merge import ExpertMergeGuard
from .escn_md import eSCNMDBackbone
from .mole_utils import convert_model_to_MOLE_model
from ....core.scatter import ScatterSum


class eSCNMDMoeBackbone(eSCNMDBackbone):
    r"""将原生 UMA 主干与逐系统路由的边投影组合。

    数学定义为

    $$
    \begin{gathered}
    a_b=\operatorname{router}(Z_b,q_b,s_b,d_b),\quad W_b^{(k)}=\sum_pa_{bp}W_p^{(k)},\quad h_{k+1}=\operatorname{block}_k(h_k;W_b^{(k)})
    \end{gathered}
    $$

    字典接口

    - 必需读取 `pos`、`atomic_numbers`、`batch`、`natoms`、`charge`、`spin`。
    - 条件读取 `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。专家路由按分支读取 `graph_partition`，已合并模型还由 ExpertMergeGuard 读取冻结条件对应字段。
    - 写入与输出 固定键 `node_embedding`、`batch`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 继承 eSCNMDBackbone 的映射及固定键规则。

    Args:
        num_experts (int): 专家数量 P。
        moe_dropout (float): 系数归一化之前的随机失活率。
        use_composition_embedding (bool): 是否向图条件加入可学习原子组成嵌入。
        composition_dropout (float): 组成池化之前的训练原子随机失活率。
        moe_expert_coefficient_norm (str): 实际 softmax 或 pnorm 路由公式。
        act (typing.Callable): 保存的来源激活工厂，当前路由网络采用 SiLU。
        layers_moe (typing.Sequence[int] | None): 显式块索引，None 选择全部块。
        moe_single (bool): 是否共享与来源一致的无偏置专家参数坐标。
        moe_type (str): 投影选择 so2、so2m0、notso2 或 all。
        composition_include_self (bool): 组成均值分母是否包含初始零样本。
        node_partition (str): nodes 使用节点计数进行节点投影，edges 显式复现
            当前来源在节点行上使用边前缀划分的行为，精确来源转换需声明此策略。
        kwargs (object): 当前原生 eSCNMDBackbone 构造参数。

    Shape: 形状
        规范预构图数据生成 node_embedding (N,D,C)，图条件及可选组成决定专家
        系数。边行和节点行分别须按图连续，运行上下文分别管理，可共享系数和
        专家参数。edges 节点划分策略保留来源实际批次置换缺陷，其域受来源行为限制。
    """

    def __init__(
        self,
        *,
        num_experts=8,
        moe_dropout=0.0,
        use_composition_embedding=False,
        composition_dropout=0.0,
        moe_expert_coefficient_norm="softmax",
        act=torch.nn.SiLU,
        layers_moe=None,
        moe_single=False,
        moe_type="so2",
        composition_include_self=False,
        node_partition="nodes",
        **kwargs,
    ):
        super().__init__(**kwargs)
        if num_experts > 0 and (
            self.so2_weight_state == "snapshot" or self.radial_execution == "snapshot"
        ):
            raise ValueError(
                "Active experts require live weights; prepare snapshots after explicit merge"
            )
        if node_partition not in ("nodes", "edges"):
            raise ValueError(
                "Node expert partition must explicitly select nodes or edges"
            )
        self.node_partition = node_partition
        convert_model_to_MOLE_model(
            self,
            num_experts=num_experts,
            mole_dropout=moe_dropout,
            mole_expert_coefficient_norm=moe_expert_coefficient_norm,
            act=act,
            layers_mole=layers_moe,
            use_composition_embedding=use_composition_embedding,
            composition_dropout=composition_dropout,
            mole_single=moe_single,
            mole_type=moe_type,
        )
        self.configure_radial_execution(self.radial_execution)
        self.composition_include_self = bool(composition_include_self)
        self.expert_routing = num_experts > 0
        self.composition_sum = ScatterSum()
        self.merged_expert_guard = None

    def expert_coefficients(self, atomic_numbers, batch, conditions):
        r"""计算图系数并保留当前运行路由状态。"""
        if not self.expert_routing:
            raise ValueError("This backbone has no active expert router")
        B = conditions.shape[0]
        with torch.autocast(device_type=atomic_numbers.device.type, enabled=False):
            embeddings = []
            if self.use_composition_embedding:
                keep = torch.ones_like(atomic_numbers, dtype=torch.bool)
                if self.training and self.composition_dropout > 0:
                    keep = (
                        torch.rand_like(atomic_numbers, dtype=torch.float)
                        > self.composition_dropout
                    )
                values = self.composition_embedding(atomic_numbers)
                mask = keep.to(values)[:, None]
                count = self.composition_sum(mask, batch, B)
                count = count + int(self.composition_include_self)
                composition = self.composition_sum(
                    values * mask, batch, B
                ) / count.clamp_min(1)
                embeddings.append(composition.unsqueeze(0))
            embeddings.append(conditions[None])
            features = torch.vstack(embeddings).transpose(0, 1).reshape(B, -1)
            coefficients = self.mole_expert_coefficient_norm(
                self.mole_dropout(self.routing_mlp(features))
            )
            return coefficients

    def set_expert_routing(self, atomic_numbers, batch, edges, conditions, partition):
        r"""使用准备后的当前图划分计算保持导数连接的系数。

        Args:
            atomic_numbers (torch.Tensor): 全局原子编号 (N,)。
            batch (torch.Tensor): 节点图索引 (N,)。
            edges (torch.Tensor): 规范边索引 (2,E)。
            conditions (torch.Tensor): 保持计算图连接的标量图条件 (B,C)。
            partition (equitorch.data.GraphPartition): 与当前节点及边行匹配的图划分。
        """
        partition.validate(batch, edges)
        if len(partition.node_sizes) != conditions.shape[0]:
            raise ValueError("Expert graph partition and condition rows differ")
        coefficients = self.expert_coefficients(atomic_numbers, batch, conditions)
        self.global_mole_tensors.expert_mixing_coefficients = coefficients
        self.global_mole_tensors.mole_sizes = partition.edge_sizes
        self.global_mole_tensors.ac_start_idx = 0
        if self.node_mole_tensors is not None:
            self.node_mole_tensors.expert_mixing_coefficients = coefficients
            self.node_mole_tensors.mole_sizes = (
                partition.node_sizes
                if self.node_partition == "nodes"
                else self.global_mole_tensors.mole_sizes
            )
            self.node_mole_tensors.ac_start_idx = 0

    def merge_experts(self, data, *, system):
        r"""将指定图的专家矩阵导出为具有适用域检查的独立副本。

        Args:
            data (dict[str, object]): 用于路由的规范图条件与组成。
            system (int): 显式选择的图，后续各图须满足其有效路由条件，pnorm 同时固定系统数。

        Returns:
            torch.nn.Module: 使用普通 Linear/SO2Linear 的求值模型，保留主干参数共享
                及合并参数坐标下的可训练性。
        """
        if self.training:
            raise ValueError("Expert merge requires evaluation mode")
        if not self.expert_routing:
            raise ValueError("This backbone has no active expert router to merge")
        guard = ExpertMergeGuard(self, data, system=system)
        with torch.no_grad():
            conditions = self.csd_embedding(data)
            coefficients = self.expert_coefficients(
                validate_atomic_numbers(
                    data[self._keys["atomic_numbers"]],
                    num_embeddings=self.max_num_elements,
                ),
                data[self._keys["batch"]],
                conditions,
            )
            result = merge_expert_layers(self, coefficients, system=system)
        result.expert_routing = False
        result.num_experts = 0
        result.routing_mlp = None
        result.composition_embedding = None
        result.mole_expert_coefficient_norm = None
        result.mole_dropout = None
        result.act = None
        result.global_mole_tensors = None
        result.node_mole_tensors = None
        result.merged_expert_guard = guard
        return result

    def forward(self, data):
        r"""验证冻结路由的适用条件后执行普通主干。"""
        if self.merged_expert_guard is not None:
            self.merged_expert_guard(data)
        return super().forward(data)
