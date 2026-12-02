"""Fairchem 测试工具：参考模型组装 + 权重迁移。

按 19 号 §6：对拍必须 import 原始框架类；equitorch 侧只负责组装。
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn

sys.path.insert(0, "references/fairchem/src")

from fairchem.core.models.uma.escn_md import (  # noqa: E402
    Linear_Energy_Head,
    Linear_Force_Head,
    MLP_EFS_Head,
)
from fairchem.core.models.uma.escn_md import (  # noqa: E402
    eSCNMDBackbone as RefBackbone,
)

from equitorch.convert.models.fairchem import (  # noqa: E402
    convert_energy_block,
    convert_gradient_model,
    convert_linear_force_head,
    convert_weights,
)
from equitorch.nn.models.fairchem import (  # noqa: E402
    FairchemEnergyModel,
    FairchemGradientModel,
    eSCNMDBackbone,
)


class RefData(dict):
    """dict wrapper，兼容参考 `data_dict.get(\"dataset\", default=None)`。"""

    def get(self, key, default=None):
        return super().get(key, default)


def build_reference_backbone(cfg: dict):
    torch.manual_seed(cfg.get("seed", 0))
    return RefBackbone(**cfg, radius_pbc_version=1, max_neighbors=20)


def build_eqt_backbone(cfg: dict):
    torch.manual_seed(cfg.get("seed", 0))
    return eSCNMDBackbone(**cfg)


def transfer_backbone_weights(ref_backbone, eqt_backbone):
    return convert_weights(ref_backbone, eqt_backbone)


def build_energy_model(cfg: dict, direct_forces: bool = True):
    """构建 equitorch 能量模型（energy_block 与参考 Linear_Energy_Head 同构）。"""
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    transfer_backbone_weights(ref_bb, our_bb)

    ref_head = Linear_Energy_Head(ref_bb, reduce="sum")
    energy_block = nn.Linear(cfg["sphere_channels"], 1)
    convert_energy_block(ref_head.energy_block, energy_block)

    model = FairchemEnergyModel(
        our_bb, energy_block=energy_block, reduce="sum", direct_forces=direct_forces
    )
    ref_force_head = None
    if direct_forces:
        ref_force_head = Linear_Force_Head(ref_bb)
        convert_linear_force_head(ref_force_head, model.direct_force_head)
    return ref_bb, ref_head, ref_force_head, model


def build_gradient_model(cfg: dict):
    """Construct current UMA EFS composition and convert its whole state once."""
    ref_bb = build_reference_backbone(cfg)
    our_bb = build_eqt_backbone(cfg)
    ref_head = MLP_EFS_Head(ref_bb, reduce="sum", wrap_property=False)
    reference = nn.Module()
    reference.add_module("backbone", ref_bb)
    reference.add_module("head", ref_head)
    model = FairchemGradientModel(our_bb, reduce="sum")
    convert_gradient_model(reference, model)
    return ref_bb, ref_head, model


__all__ = [
    "RefData",
    "build_reference_backbone",
    "build_eqt_backbone",
    "transfer_backbone_weights",
    "build_energy_model",
    "build_gradient_model",
]
