r"""UMA 普通或专家主干与数据集物理输出头的整网组合。
"""

import copy
from torch import nn
from .physical_model import run_physical_model


class DatasetExpertModel(nn.Module):
    r"""按物理自动微分策略执行原生主干与数据集读出头。

    数学定义为

    $$
    \begin{gathered}
    h=\operatorname{backbone}(\mathcal G),\qquad y=\operatorname{head}(\mathcal G,h)
    \end{gathered}
    $$

    数据集标签属于G的输入字段。导数头按其回归配置使用未归一化能量E_part，
    直接头按声明的隐藏表示读出向量或张量，输出行域及掩码由所注册头决定。

    字典接口

    - 必需读取 backbone 和 dataset head 的输入并集，包括 `pos`、`batch`、`natoms`、`dataset`，其余按主干及回归配置读取。
    - 条件读取 `otf_graph=False` 还需 `edge_index`、`unit_shifts`、`cell`，True 时消费可选 `cell`、`pbc`。类别编码时须有固定键 `conditions`，内部包含准备后的 `charge`、`spin`，物理 `charge`、`spin` 仍用于通道平衡。数据集嵌入启用时须有 `dataset_embedding_route`。 可选 `batch_full` 须与 batch 一致，工作图写入该键。专家头还需自己的准备分区。
    - 写入与输出 直接返回 head 的数据集命名输出，如 `dataset1_energy`、`dataset1_forces`、`dataset1_stress`，实际集合由 output_domains 声明。
    - 返回与副作用 物理助手建立工作图浅副本，最终返回读出结果新字典。
    - 字段命名 主干映射与读出固定键分别遵循各自契约。

    Args:
        backbone (torch.nn.Module): 当前原生 UMA 主干或具有适用域检查的专家导出模型。
        head (torch.nn.Module): 显式声明输出域的 DatasetExpertHead 或 DatasetSharedHead。

    Shape: 形状
        规范图映射为带数据集前缀的张量或嵌套输出字典。保守力与应力头在主干
        几何求值前启用坐标和晶胞梯度，包括 torch.no_grad() 下的调用。
    """

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head

    def forward(self, data):
        r"""启用几何张量的自动微分后执行共享主干和读出。"""
        config = getattr(self.head.head, "regress_config", None)
        return run_physical_model(self.backbone, self.head, data, config)

    def merge_experts(self, data, *, system, dataset):
        r"""在独立副本中共同导出主干与读出头。

        Args:
            data (dict[str, object]): 提供主干路由条件的规范图。
            system (int): 显式主干系数行。
            dataset (str): 显式读出头数据集命名空间，须与选定行一致。

        Returns:
            DatasetExpertModel: 同时保留两项适用域检查的独立求值模型。
        """
        if self.training:
            raise ValueError("Expert model merge requires evaluation mode")
        if data["dataset"][system] != dataset:
            raise ValueError("Head dataset differs from the selected backbone graph")
        result = copy.deepcopy(self)
        result.backbone = (
            self.backbone.merge_experts(data, system=system)
            if self.backbone.expert_routing
            else copy.deepcopy(self.backbone)
        )
        result.head = self.head.merge_dataset(dataset=dataset)
        if hasattr(result.head.head, "regress_config"):
            result.head.head.regress_config = result.backbone.regress_config
        return result
