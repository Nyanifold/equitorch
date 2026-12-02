r"""Allegro 跨步CG路径的副本对应、参数列和归一化映射。

独立通道与重复路径按来源实际元数据组织，参数变换可微并登记于完整会话。
"""

from collections import defaultdict, deque
import math
import torch

from ...irreps import IrrepsOrderPlan
from ...core._indexing import gather_axis
from ...irreps.tensor_product import cg_couplings
from ..base.session import ConversionSession
from ..base.report import ConversionError


class ContracterConversionPlan:
    r"""将来源跨步路径出现列映射为规范副本参数。

    $$
     w_{c,p}^{eqt}=\sqrt{f_{o(p)}}\,w_{c,\pi(p)}^{source}.
    $$

    检查表示、通道/路径共享和归一化声明，逐出现匹配路径，重复指令保留独立坐标。

    Args:
        reference (nn.Module): 具有实际块序、指令及通道策略的来源Contracter。
        target (equitorch.nn.models.allegro.Contracter): 对应规范副本/独立路径的equitorch组合。

    Attributes:
        source_indices: 每个目标参数列对应的来源出现列，形成完整匹配。
        scales: 每列sqrt(核心输出副本数学路径数)。
        shape: (C,P)或通道共享(P,)目标参数形状。
    """

    def __init__(self, reference, target):
        if (
            reference.mul,
            reference.path_channel_coupling,
            reference.irrep_normalization,
        ) != (target.mul, target.path_channel_coupling, target.irrep_normalization):
            raise ValueError("Allegro channel/path sharing or normalization differs")
        orders = tuple(
            IrrepsOrderPlan.from_spec(blocks)
            for blocks in (
                reference.irreps_in1,
                reference.irreps_in2,
                reference.irreps_out,
            )
        )
        if any(
            a.canonical_irreps != b.canonical_irreps
            for a, b in zip(orders, target.input_orders)
        ):
            raise ValueError("Allegro source/target representations differ")
        copies = []
        for order in orders:
            offsets = {block.irrep: block.copy_start for block in order.layout.blocks}
            copies.append(
                tuple(
                    offsets[ir] + order.copy_ranges[i][0]
                    for i, (_, ir) in enumerate(order.blocks)
                )
            )
        paths = reference.instructions
        if paths is None:
            paths = [
                (i, j, k)
                for k, (_, out) in enumerate(orders[2].blocks)
                for i, (_, left) in enumerate(orders[0].blocks)
                for j, (_, right) in enumerate(orders[1].blocks)
                if out in cg_couplings(left, right)
            ]
        slots = defaultdict(deque)
        for index, path in enumerate(paths):
            slots[tuple(copies[axis][i] for axis, i in enumerate(path))].append(index)
        indices = []
        for path in target.path_keys:
            if not slots[path]:
                raise ValueError("Allegro source/target path occurrences differ")
            indices.append(slots[path].popleft())
        if any(slots.values()) or len(indices) != reference.num_paths:
            raise ValueError("Allegro source has unmatched independent path parameters")
        self.source_indices = tuple(indices)
        self.scales = tuple(
            math.sqrt(target.path_fans[path[2]]) for path in target.path_keys
        )
        self.shape = tuple(target.weights.shape)

    def __call__(self, value):
        r"""按列读取来源权重并乘归一化比例，保留参数AD。

        Args:
            value (torch.Tensor): 来源独立路径参数。

        Returns:
            torch.Tensor: shape声明的规范副本参数。
        """
        return gather_axis(
            value.reshape(self.shape),
            torch.tensor(self.source_indices, device=value.device),
            dim=-1,
        ) * value.new_tensor(self.scales)


def map_contracter(session, reference, target):
    r"""在完整会话登记Contracter的独立路径参数变换。

    Args:
        session (ConversionSession): 所属未提交会话。
        reference (nn.Module): 实际来源Contracter。
        target (equitorch.nn.models.allegro.Contracter): 参数空间与数学配置对应的equitorch组合。

    Raises:
        ConversionError: 路径出现数、表示、通道共享或归一化不匹配。
    """
    try:
        plan = ContracterConversionPlan(reference, target)
    except ValueError as error:
        session.report.unsupported.append(str(error))
        raise ConversionError(str(error), session.report) from error
    session.replace_identity(
        session.source_name(reference, "weights"),
        session.target_name(target, "weights"),
        operation="actual CG copy-path occurrences and declared channel sharing",
        transform=plan,
    )


def convert_contracter(reference, target):
    r"""创建独立收缩会话、覆盖检查并提交参数。

    Args:
        reference (nn.Module): 来源Contracter，提供真实CG/路径元数据。
        target (equitorch.nn.models.allegro.Contracter): 对应独立通道和路径参数的equitorch收缩。

    Returns:
        ConversionReport: 参数变换及固定CG计划的可执行报告。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_contracter(session, reference, target)
    return session.finish(
        source_constant=lambda key: (
            "Actual source fixed CG table" if key == "w3j" else None
        ),
        target_constant=lambda key: (
            "Declared TP CG constants" if ".backend." in key else None
        ),
    )
