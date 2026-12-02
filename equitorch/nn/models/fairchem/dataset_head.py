r"""UMA 数据集共享/专家读出、显式行域掩码和命名空间。
"""

import copy
from contextlib import nullcontext
import torch
from torch import nn
from .mole import MOLE, MOLEGlobals
from ...experts import merge_expert_layers


class _DatasetReadout(nn.Module):
    r"""组合物理头的字段域校验、数据集掩码与输出命名。

    字典接口

    - 必需读取 `data["dataset"]`、`data["natoms"]`，以及内部物理头声明的必需字段。
    - 条件读取 output_domains 含 node 时必须提供 `data["batch"]`，可选 `batch_full` 指定输出节点归属。图级输出按内部头声明读取 batch。`wrap_property=True` 时外层值为 `{property_name: selected_tensor}`。 已 merge_dataset 的实例仍生成全部数据集命名键，未选定数据集填 NaN。
    - 写入与输出 逐数据集和输出属性写 `dataset_name + "_" + property_name`，如 `dataset1_energy`。实际属性集合严格等于 `output_domains` 的键。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 数据集标签和各输出属性使用固定名，输出名由 dataset_names/output_domains 生成。

    内部 head 须返回平坦的属性到张量映射，实际属性键集合与 `output_domains` 一致。
    """

    def __init__(self, head, *, dataset_names, output_domains, wrap_property):
        super().__init__()
        if (
            not dataset_names
            or len(set(dataset_names)) != len(dataset_names)
            or any(not isinstance(n, str) for n in dataset_names)
        ):
            raise ValueError("Declare nonempty unique string dataset names")
        if not output_domains or any(
            d not in ("graph", "node") for d in output_domains.values()
        ):
            raise ValueError("Declare every output domain as graph or node")
        if getattr(head, "wrap_property", False):
            raise ValueError(
                "Dataset readouts require tensor outputs from the internal head"
            )
        self.head = head
        self.dataset_names = sorted(dataset_names)
        self.output_domains = dict(output_domains)
        self.wrap_property = bool(wrap_property)
        self.merged_dataset = None

    def _prepare_routing(self, data, emb, num_graphs):
        # A shared head has no conditional parameter generation.
        return None

    def merge_dataset(self, *, dataset):
        r"""在独立的求值副本中选择已知输出命名空间，保持原对象不变。
        """
        if self.training:
            raise ValueError("Dataset head merge requires evaluation mode")
        if self.merged_dataset is not None or dataset not in self.dataset_names:
            raise ValueError("Select a known dataset on an unmerged head")
        result = copy.deepcopy(self)
        result.merged_dataset = dataset
        return result

    def forward(self, data, emb):
        r"""准备专家系数路由，执行既有读出头，并对输出施加掩码。
        """
        labels = data["dataset"]
        B = len(data["natoms"])
        if len(labels) != B or any(label not in self.dataset_names for label in labels):
            raise ValueError("Dataset labels must match known graph conditions")
        if self.merged_dataset is not None and any(
            label != self.merged_dataset for label in labels
        ):
            raise ValueError("Input dataset differs from the merged head")
        self._prepare_routing(data, emb, B)
        config = getattr(self.head, "regress_config", None)
        gradients = config is not None and config.forces and not config.direct_forces
        with torch.enable_grad() if gradients else nullcontext():
            outputs = self.head(data, emb)
        if set(outputs) != set(self.output_domains):
            raise ValueError("Actual head outputs differ from declared output domains")
        result = {}
        for name, value in outputs.items():
            domain = self.output_domains[name]
            expected = (
                B
                if domain == "graph"
                else data.get("batch_full", data["batch"]).shape[0]
            )
            if not isinstance(value, torch.Tensor) or value.shape[0] != expected:
                raise ValueError(
                    "Head output row axis differs from its declared domain"
                )
            for label in self.dataset_names:
                if self.merged_dataset is not None:
                    selected = (
                        value
                        if label == self.merged_dataset
                        else torch.full_like(value, float("nan"))
                    )
                else:
                    mask = torch.tensor(
                        [item == label for item in labels], device=value.device
                    )
                    if domain == "node":
                        mask = mask[data.get("batch_full", data["batch"])]
                    selected = torch.where(
                        mask.reshape(mask.shape[0], *(1,) * (value.ndim - 1)),
                        value,
                        0.0,
                    )
                result[label + "_" + name] = (
                    {name: selected} if self.wrap_property else selected
                )
        return result


class DatasetSharedHead(_DatasetReadout):
    r"""按数据集屏蔽共享物理读出头，保留原参数坐标。

    数学定义为

    $$
    \begin{gathered}
    y_{b,d}=\mathbf1_{\operatorname{dataset}(b)=d}\operatorname{head}_{W}(h)_b
    \end{gathered}
    $$

    共享头使用同一组、不随数据集标签切换的参数 W，保留其可训练性。专家头按数据集选择 one-hot 系数。节点输出按节点所属图广播掩码，导出实例的非选定数据集输出按来源约定填 NaN。

    字典接口

    - 必需读取 `data["dataset"]`、`data["natoms"]`，以及内部物理头声明的必需字段。
    - 条件读取 output_domains 含 node 时必须提供 `data["batch"]`，可选 `batch_full` 指定输出节点归属。图级输出按内部头声明读取 batch。`wrap_property=True` 时外层值为 `{property_name: selected_tensor}`。 已 merge_dataset 的实例仍生成全部数据集命名键，未选定数据集填 NaN。
    - 写入与输出 逐数据集和输出属性写 `dataset_name + "_" + property_name`，如 `dataset1_energy`。实际属性集合严格等于 `output_domains` 的键。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 数据集标签和各输出属性使用固定名，输出名由 dataset_names/output_domains 生成。

    内部 head 须返回平坦的属性到张量映射，实际属性键集合与 `output_domains` 一致。

    Args:
        head (torch.nn.Module): 张量输出头，包括当前能量、力、应力或直接读出头。
        dataset_names (typing.Sequence[str]): 共享同一读出头的显式唯一输出标签。
        output_domains (typing.Mapping[str, str]): 输出键到 graph 或 node 行域的精确映射。
        wrap_property (bool): 是否将各前缀输出封装在其物理属性名下。

    Shape: 形状
        规范数据与嵌入映射为带数据集前缀的图或节点张量，所有标签结构性共享
        同一原始读出头。导出选择一个命名空间并保留既有参数。
    """

    def __init__(self, head, *, dataset_names, output_domains, wrap_property=True):
        super().__init__(
            head,
            dataset_names=dataset_names,
            output_domains=output_domains,
            wrap_property=wrap_property,
        )
        self.weight_mode = "shared"


class DatasetExpertHead(_DatasetReadout):
    r"""使用共享专家线性组合按数据集路由物理读出头。

    数学定义为

    $$
    \begin{gathered}
    y_{b,d}=\mathbf1_{\operatorname{dataset}(b)=d}\operatorname{head}_{W_b}(h)_b,\qquad W_b=\sum_pa_{bp}W_p
    \end{gathered}
    $$

    共享头使用同一组、不随数据集标签切换的参数 W，保留其可训练性。专家头按数据集选择 one-hot 系数。节点输出按节点所属图广播掩码，导出实例的非选定数据集输出按来源约定填 NaN。

    字典接口

    - 必需读取 `data["dataset"]`、`data["natoms"]`，以及内部物理头声明的必需字段。
    - 条件读取 output_domains 含 node 时必须提供 `data["batch"]`，可选 `batch_full` 指定输出节点归属。图级输出按内部头声明读取 batch。`wrap_property=True` 时外层值为 `{property_name: selected_tensor}`。 未合并实例的专家系数准备消费 `data["graph_partition"]`、`emb["batch"]`、`emb["node_embedding"]`，按系数分支读取 `data["pos"]` 作为设备/精度锚点。 已 merge_dataset 的实例仍生成全部数据集命名键，未选定数据集填 NaN。
    - 写入与输出 逐数据集和输出属性写 `dataset_name + "_" + property_name`，如 `dataset1_energy`。实际属性集合严格等于 `output_domains` 的键。
    - 返回与副作用 返回仅含所列输出的新字典。
    - 字段命名 数据集名经 dataset_mapping 选择专家列，外围输出键沿用 DatasetSharedHead 规则。

    内部 head 须返回平坦的属性到张量映射，实际属性键集合与 `output_domains` 一致。

    Args:
        head (torch.nn.Module): 原生张量输出头，适用时配置 wrap_property=False。
        dataset_mapping (typing.Mapping[str, str]): 数据集到专家标签的映射，值须为
            键集合成员。P=len(keys) 个槽保留实际未使用的来源专家坐标。
        output_domains (typing.Mapping[str, str]): 输出键到 graph 或 node 行域的精确映射。
        wrap_property (bool): 是否将前缀输出封装在原始物理属性名下。

    Shape: 形状
        规范数据与嵌入映射为带数据集前缀的张量，未选中行置零。合并前需为
        嵌入节点行准备 data["graph_partition"]，不可变节点计数决定专家段。
        合并副本验证数据集命名空间，将不可用输出标为 NaN，输出域由声明确定。
    """

    def __init__(self, head, *, dataset_mapping, output_domains, wrap_property=True):
        if not dataset_mapping or not set(dataset_mapping.values()) <= set(
            dataset_mapping
        ):
            raise ValueError("Dataset mapping values must occur among its keys")
        super().__init__(
            head,
            dataset_names=list(dataset_mapping),
            output_domains=output_domains,
            wrap_property=wrap_property,
        )
        self.weight_mode = "experts"
        self.dataset_mapping = dict(dataset_mapping)
        targets = sorted(set(dataset_mapping.values()))
        self.dataset_name_to_exp = {
            name: targets.index(dataset_mapping[name]) for name in self.dataset_names
        }
        self.global_mole_tensors = MOLEGlobals(None, None)
        replaced = {}
        for path, module in list(head.named_modules(remove_duplicate=False)):
            if isinstance(module, nn.Linear):
                if id(module) not in replaced:
                    replacement = MOLE(
                        len(self.dataset_names),
                        module.in_features,
                        module.out_features,
                        self.global_mole_tensors,
                        module.bias is not None,
                    ).to(module.weight)
                    replacement.weights.requires_grad_(module.weight.requires_grad)
                    if module.bias is not None:
                        replacement.bias.requires_grad_(module.bias.requires_grad)
                    replacement.train(module.training)
                    replaced[id(module)] = replacement
                if not path:
                    self.head = replaced[id(module)]
                else:
                    self.head.set_submodule(path, replaced[id(module)])

    def _prepare_routing(self, data, emb, B):
        if self.merged_dataset is None:
            labels = data["dataset"]
            if "graph_partition" not in data:
                raise ValueError(
                    "Dataset expert head requires a prepared graph_partition"
                )
            partition = data["graph_partition"]
            partition.validate_nodes(emb["batch"])
            if (
                len(partition.node_sizes) != B
                or sum(partition.node_sizes) != emb["node_embedding"].shape[0]
            ):
                raise ValueError("Dataset expert partition and embedding rows differ")
            self.global_mole_tensors.mole_sizes = partition.node_sizes
            coefficients = data["pos"].new_zeros(B, len(self.dataset_names))
            columns = torch.tensor(
                [self.dataset_name_to_exp[label] for label in labels],
                device=coefficients.device,
            )
            coefficients.scatter_(1, columns[:, None], 1.0)
            self.global_mole_tensors.expert_mixing_coefficients = coefficients
            self.global_mole_tensors.ac_start_idx = 0

    def merge_dataset(self, *, dataset):
        r"""将选定专家系数导出为具有适用域检查的独立副本。"""
        result = super().merge_dataset(dataset=dataset)
        parameter = next(self.head.parameters())
        coefficients = parameter.new_zeros(1, len(self.dataset_names))
        coefficients[0, self.dataset_name_to_exp[dataset]] = 1
        result.head = merge_expert_layers(self.head, coefficients, system=0)
        result.global_mole_tensors = None
        return result
