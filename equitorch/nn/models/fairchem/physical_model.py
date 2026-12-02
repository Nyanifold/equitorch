r"""在UMA主干求值前准备单节点域及几何导数图。
"""

from contextlib import nullcontext

import torch


def run_physical_model(backbone, head, data, config):
    r"""在主干几何求值前准备AD端点，再执行独立物理头。

    $$
     o=\operatorname{head}(\mathcal G,\operatorname{backbone}(\mathcal G)).
    $$

    字典接口

    - 读取backbone/head输入并集、batch，几何导数读取pos及所需cell。
    - 校验已有batch_full与batch同形且逐项相同，工作浅副本写batch_full。
    - 梯度分支对位置及所需晶胞启用requires_grad，沿原张量引用生效。
    - 返回物理头的新结果字典，属性由该头声明。

    Args:
        backbone (nn.Module): 消费单一规范节点域的主干。
        head (nn.Module): 调用形式为head(graph,embedding)的独立头。
        data (dict): 带显式batch/natoms的规范图。
        config (GradRegressConfig | None): 物理输出配置，直接头可为None。

    Returns:
        dict: 头声明的能量、力、应力、Hessian及嵌入等结果。

    Raises:
        ValueError: 已给batch_full的形状与batch不同。
        RuntimeError: 两节点域图编号不同。
    """
    gradients = (
        config is not None
        and not config.direct_forces
        and (config.forces or config.stress)
    )
    with torch.enable_grad() if gradients else nullcontext():
        graph = dict(data)
        if "batch_full" in graph:
            if graph["batch_full"].shape != graph["batch"].shape:
                raise ValueError("UMA physical model requires one declared node domain")
            torch._assert_async(
                torch.all(graph["batch_full"] == graph["batch"]),
                "UMA physical model requires one declared node domain",
            )
        graph["batch_full"] = graph["batch"]
        if gradients:
            graph["pos"] = graph["pos"].requires_grad_(True)
            if config.stress:
                graph["cell"] = graph["cell"].requires_grad_(True)
        return head(graph, backbone(graph))
