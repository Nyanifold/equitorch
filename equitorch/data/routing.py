"""连续图域的准备计划，与可微路由相互独立。"""

from dataclasses import dataclass
import torch
from torch.utils import _pytree


@dataclass(frozen=True)
class GraphPartition:
    r"""声明按图连续的节点与边行域。

    $$
    n_b=\sum_i\mathbf1_{b(i)=b},\qquad E_b=\sum_e\mathbf1_{b(s(e))=b}.
    $$

    Args:
        node_sizes (tuple[int, ...]): B 个非负节点数，B 至少为 1。
        edge_sizes (tuple[int, ...]): 相同图顺序下的 B 个非负边数。
        node_graph (torch.Tensor): 节点图归属 (N,)，dtype 为 int64。
        edge_graph (torch.Tensor): 逐边图归属 (E,)，与 node_graph 同设备。

    Note:
        计数是不可变元数据。validate 检查计数和归属，具体端点连接由边索引提供。
        几何与浮点路由系数通过对应张量参与自动微分。
    """

    node_sizes: tuple[int, ...]
    edge_sizes: tuple[int, ...]
    node_graph: torch.Tensor
    edge_graph: torch.Tensor

    def __post_init__(self):
        if (
            not isinstance(self.node_sizes, tuple)
            or not isinstance(self.edge_sizes, tuple)
            or not self.node_sizes
            or len(self.node_sizes) != len(self.edge_sizes)
            or any(
                not isinstance(size, int) or isinstance(size, bool) or size < 0
                for size in self.node_sizes + self.edge_sizes
            )
            or self.node_graph.shape != (sum(self.node_sizes),)
            or self.edge_graph.shape != (sum(self.edge_sizes),)
            or self.node_graph.dtype != torch.long
            or self.edge_graph.dtype != torch.long
            or self.node_graph.device != self.edge_graph.device
        ):
            raise ValueError("Invalid graph partition counts/ownership metadata")

    def validate_nodes(self, batch):
        r"""验证节点行域的形状、设备、类型和图归属。

        Args:
            batch (torch.Tensor): 当前节点图归属 (N,)，dtype 为 int64。

        Raises:
            ValueError: 节点形状、dtype 或设备与计划不符。
            RuntimeError: 图归属或逐图计数与缓存不符。
        """
        if (
            batch.shape != self.node_graph.shape
            or batch.dtype != self.node_graph.dtype
            or batch.device != self.node_graph.device
        ):
            raise ValueError(
                "Graph partition shape/device/dtype differs from graph inputs"
            )
        torch._assert_async(
            torch.all(batch == self.node_graph), "Node graph partition changed"
        )
        torch._assert_async(
            torch.all(self.node_graph == _ownership(self.node_sizes, batch.device)),
            "Node counts differ from graph ownership",
        )

    def validate(self, batch, edge_index):
        r"""验证节点域及逐边计数和图归属。

        Args:
            batch (torch.Tensor): 当前节点图归属 (N,)。
            edge_index (torch.Tensor): 当前有向边 (2,E)，与 batch 同设备且为 int64。

        Note:
            同图内重连且各图边数相同的边集合可以共享该行域计划。
        """
        self.validate_nodes(batch)
        if (
            edge_index.shape != (2, self.edge_graph.shape[0])
            or edge_index.dtype != self.edge_graph.dtype
            or edge_index.device != self.edge_graph.device
        ):
            raise ValueError(
                "Graph partition shape/device/dtype differs from graph inputs"
            )
        torch._assert_async(
            torch.all(self.edge_graph == _ownership(self.edge_sizes, edge_index.device)),
            "Edge counts differ from graph ownership",
        )
        torch._assert_async(
            torch.all(batch[edge_index[0]] == self.edge_graph),
            "Source graph partition changed",
        )
        torch._assert_async(
            torch.all(batch[edge_index[1]] == self.edge_graph),
            "Destination graph partition changed",
        )

    def to(self, device):
        r"""将归属张量移动到指定设备。

        Args:
            device (torch.device | str | int | None): 目标设备。

        Returns:
            GraphPartition: 相同计数及目标设备上的 int64 归属张量。
        """
        return type(self)(
            self.node_sizes,
            self.edge_sizes,
            self.node_graph.to(device),
            self.edge_graph.to(device),
        )


def _ownership(sizes, device):
    r"""根据静态计数构造准确的归属张量，避免在Python中读取张量值。
    """
    return torch.repeat_interleave(
        torch.arange(len(sizes), dtype=torch.long, device=device),
        torch.tensor(sizes, dtype=torch.long, device=device),
        output_size=sum(sizes),
    )


def _flatten_partition(plan):
    return [plan.node_graph, plan.edge_graph], (plan.node_sizes, plan.edge_sizes)


def _unflatten_partition(values, context):
    return GraphPartition(tuple(context[0]), tuple(context[1]), values[0], values[1])


def _flatten_partition_keys(plan):
    values, context = _flatten_partition(plan)
    return [
        (_pytree.GetAttrKey(name), value)
        for name, value in zip(("node_graph", "edge_graph"), values)
    ], context


_pytree.register_pytree_node(
    GraphPartition,
    _flatten_partition,
    _unflatten_partition,
    serialized_type_name="equitorch.data.GraphPartition",
    to_dumpable_context=lambda context: context,
    from_dumpable_context=lambda context: (tuple(context[0]), tuple(context[1])),
    flatten_with_keys_fn=_flatten_partition_keys,
)


def prepare_graph_partition(batch, edge_index, num_graphs):
    r"""在准备阶段构造按图连续的行域计划。

    Args:
        batch (torch.Tensor): 按图排序的节点归属 (N,)，dtype 为 int64。
        edge_index (torch.Tensor): 按图归属排序的边 (2,E)，与 batch 同设备。
            每条边两端属于同一图。
        num_graphs (int): 显式正整数 B，包含节点和边计数为零的图。

    Returns:
        GraphPartition: 保留空图及空节点、空边域的计数和归属快照。
    """
    if type(num_graphs) is not int or num_graphs < 1:
        raise ValueError("Graph partition requires a positive integer graph count")
    if batch.ndim != 1 or batch.dtype != torch.long or edge_index.dtype != torch.long:
        raise ValueError("Graph ownership and edges must use int64 indices")
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or batch.device != edge_index.device
    ):
        raise ValueError("Graph partition input shapes/devices differ")
    ids = batch.detach().cpu().tolist()
    if ids != sorted(ids) or any(i < 0 or i >= num_graphs for i in ids):
        raise ValueError("Node rows must be contiguous in declared graph order")
    if edge_index.numel() and bool(
        ((edge_index < 0) | (edge_index >= batch.shape[0])).any()
    ):
        raise ValueError("Edge index is outside the node domain")
    owners = batch[edge_index[1]]
    edge_ids = owners.detach().cpu().tolist()
    if edge_ids != sorted(edge_ids) or not torch.equal(batch[edge_index[0]], owners):
        raise ValueError(
            "Edge rows must be contiguous by graph with no cross-graph edges"
        )
    nodes = tuple(torch.bincount(batch, minlength=num_graphs).cpu().tolist())
    edges = tuple(torch.bincount(owners, minlength=num_graphs).cpu().tolist())
    return GraphPartition(nodes, edges, batch.detach().clone(), owners.detach().clone())


def prepare_node_partition(batch, num_graphs):
    r"""为独立节点读出准备连续行域。

    Args:
        batch (torch.Tensor): 按图排序的节点归属 (N,)，dtype 为 int64。
        num_graphs (int): 显式正整数 B，包含空图。

    Returns:
        GraphPartition: 指定节点域及空边域。节点读出调用 validate_nodes。
    """
    return prepare_graph_partition(batch, batch.new_empty(2, 0), num_graphs)
