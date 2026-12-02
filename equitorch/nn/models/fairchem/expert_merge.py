r"""固定系统专家导出后的物理条件、类别及组成适用域校验。
"""

import torch
from ....data.species import validate_atomic_numbers
from torch import nn


class ExpertMergeGuard(nn.Module):
    r"""校验选定系统专家导出所固定的路由条件。

    $$
     c(\mathcal G)=c_{\rm exported},\qquad
     W_{\rm merged}=\sum_pa_p(c_{\rm exported})W_p.
    $$

    字典接口

    - 读取映射后的charge/spin，按配置读取conditions、dataset、atomic_numbers及batch。
    - 校验成功返回None，失败抛出ValueError，字典字段保持原值。
    - 物理字段按backbone._keys，conditions及其类别名按准备接口声明。

    Args:
        backbone (eSCNMDMoeBackbone): 提供实际路由策略的未合并专家主干。
        data (dict): 导出时的规范条件/元素/图归属数据。
        system (int): 显式选定图的编号。

    Note:
        检查物理条件、规范类别和组成比例/计数。pnorm固定图数，include-self
        组成固定计数，其他组成按比例核对。几何及行顺序按主干和分段契约准备。
    """

    def __init__(self, backbone, data, *, system):
        super().__init__()
        self.keys = dict(backbone._keys)
        charge = data[self.keys["charge"]]
        spin = data[self.keys["spin"]]
        B = charge.shape[0]
        if (
            isinstance(system, bool)
            or not isinstance(system, int)
            or not 0 <= system < B
        ):
            raise ValueError("Select a valid graph for expert export")
        self.register_buffer("charge", charge[system : system + 1].detach().clone())
        self.register_buffer("spin", spin[system : system + 1].detach().clone())
        self.category_names = tuple(spec.name for spec in backbone.condition_specs)
        for name in self.category_names:
            self.register_buffer(
                "category_"+name,
                data["conditions"][name][system:system+1].detach().clone(),
            )
        self.required_systems = (
            B if backbone.mole_expert_coefficient_norm.mode == "absolute_l1" else None
        )
        self.composition_include_self = backbone.composition_include_self
        self.num_elements = backbone.max_num_elements
        self.dataset_mapping = (
            None
            if not backbone.use_dataset_embedding
            else dict(backbone.dataset_embedding.label_mapping)
        )
        self.dataset = (
            None
            if self.dataset_mapping is None
            else self.dataset_mapping[data[self.keys["dataset"]][system]]
        )
        composition = None
        if backbone.use_composition_embedding:
            numbers = validate_atomic_numbers(
                data[self.keys["atomic_numbers"]], num_embeddings=self.num_elements
            )
            batch = data[self.keys["batch"]]
            composition = torch.bincount(
                numbers[batch == system], minlength=self.num_elements
            )
        self.register_buffer("composition", composition)

    def forward(self, data):
        r"""校验本次各图的有效路由条件与选定导出条件相同。
        """
        charge = data[self.keys["charge"]]
        spin = data[self.keys["spin"]]
        B = charge.shape[0]
        if (
            B < 1
            or spin.shape[0] != B
            or charge.shape[1:] != self.charge.shape[1:]
            or spin.shape[1:] != self.spin.shape[1:]
        ):
            raise ValueError(
                "Merged expert graph conditions require matching nonempty batches"
            )
        if self.required_systems is not None and B != self.required_systems:
            raise ValueError(
                "Merged pnorm coefficients require the original number of systems"
            )
        if not torch.equal(charge, self.charge.to(charge).expand_as(charge)):
            raise ValueError("Charge differs from the merged expert condition")
        if not torch.equal(spin, self.spin.to(spin).expand_as(spin)):
            raise ValueError("Spin differs from the merged expert condition")
        for name in self.category_names:
            value = data["conditions"][name]
            expected = getattr(self,"category_"+name)
            if value.shape != (B,) or not torch.equal(value,expected.to(value).expand_as(value)):
                raise ValueError("Prepared category differs from the merged expert condition")
        if self.dataset_mapping is not None:
            labels = data[self.keys["dataset"]]
            if len(labels) != B or any(
                label not in self.dataset_mapping
                or self.dataset_mapping[label] != self.dataset
                for label in labels
            ):
                raise ValueError("Dataset differs from the merged expert condition")
        if self.composition is not None:
            numbers = validate_atomic_numbers(
                data[self.keys["atomic_numbers"]], num_embeddings=self.num_elements
            )
            batch = data[self.keys["batch"]].long()
            counts = torch.bincount(
                batch * self.num_elements + numbers, minlength=B * self.num_elements
            ).reshape(B, self.num_elements)
            expected = self.composition.to(counts)
            if self.composition_include_self:
                equal = torch.equal(counts, expected.expand_as(counts))
            else:
                total = counts.sum(-1, keepdim=True)
                reference_total = expected.sum()
                if reference_total == 0:
                    equal = bool((total == 0).all())
                else:
                    equal = bool(
                        (total > 0).all()
                        and torch.equal(counts * reference_total, expected * total)
                    )
            if not equal:
                raise ValueError("Composition differs from the merged expert condition")
