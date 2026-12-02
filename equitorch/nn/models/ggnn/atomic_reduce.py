r"""GGNN 的线性原子能量读出、物种标定与图归约。
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn

from ....irreps.o3 import Irreps
from ....core.scatter import ScatterSum
from .linear import Linear
from ...mlp import _resolve_keys
from ....data.species import validate_type_indices
from .scale import SpeciesWiseRescale


class AtomicReduce(nn.Module):
    r"""以两层偶标量线性读出生成标定原子能量并按图求和。

    数学定义为

    $$
     e_i=s_{z_i}L_2L_1x_i+b_{z_i},\qquad E_b=\sum_{i:b(i)=b}e_i.
    $$

    中间偶标量宽度为输入规范第一块维数整除二，两层之间直接执行线性映射。

    字典接口

    - 读取 x (N,D) 和 atom_types (N,)。
    - 有 batch 时使用 natoms 长度作图数，缺少 natoms 时由非空 batch 推导。
    - 写 atomic_energy (N,1)、total_energy (B,)，无 batch 时总能量为零维标量。
    - 更新并返回传入字典，各键经过 key_mapping 解析。

    Args:
        irreps_x: 规范扁平节点表示。
        shift: Python float 或按原子序数索引的平移列表。
        scale: Python float 或按原子序数索引的缩放列表。
        type_map (dict[int,int]): 模型物种行顺序。
        use_bias_in_linear: 两个线性读出的标量偏置开关。
        key_mapping: 本模块图字段名的重映射。
    """

    def __init__(
        self,
        irreps_x: Irreps,
        shift: Union[float, list],
        scale: Union[float, list],
        type_map,
        use_bias_in_linear: bool,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        irreps_x = Irreps(irreps_x)
        first_mul, first_ir = irreps_x[0]
        hidden_dim = (first_mul * first_ir.dim) // 2
        scalar = (0, 1 if irreps_x.has_parity else None)
        hidden_irreps = Irreps([(hidden_dim, scalar)])
        self.linear_out1 = Linear(irreps_x, hidden_irreps, biases=use_bias_in_linear)
        self.linear_out2 = Linear(
            hidden_irreps, Irreps([(1, scalar)]), biases=use_bias_in_linear
        )
        self.rescale_atomic_energy = SpeciesWiseRescale(
            shift, scale, type_map=type_map, train_shift=False, train_scale=False
        )
        self.graph_sum = ScatterSum()

        self._keys = _resolve_keys(
            key_mapping,
            {
                "x": "x",
                "atom_types": "atom_types",
                "batch": "batch",
                "natoms": "natoms",
                "total_energy": "total_energy",
                "atomic_energy": "atomic_energy",
            },
        )

    def forward(self, batch):
        r"""写入标定的原子能量与图总能量。

        Args:
            batch (dict): 含节点特征、类型及可选图编号/计数的工作字典。

        Returns:
            dict: 更新后的同一工作字典。
        """
        x = batch[self._keys["x"]]
        atom_types = batch[self._keys["atom_types"]]
        if atom_types.shape != x.shape[:1]:
            raise ValueError("Atomic readout requires one atom_types id per node")
        atom_types = validate_type_indices(
            atom_types, self.rescale_atomic_energy.scale.shape[0]
        )
        x = self.linear_out1(x)
        x = self.linear_out2(x)
        atomic_energy = self.rescale_atomic_energy(x, atom_types)

        if self._keys["batch"] in batch:
            natoms = batch.get(self._keys["natoms"])
            if natoms is None:
                num_graphs = (
                    batch[self._keys["batch"]].max() + 1
                    if batch[self._keys["batch"]].numel()
                    else 0
                )
            else:
                num_graphs = natoms.shape[0]
            output = self.graph_sum(
                atomic_energy.squeeze(-1), batch[self._keys["batch"]], num_graphs
            )
        else:
            output = torch.sum(atomic_energy)
        total_energy = output

        batch[self._keys["total_energy"]] = total_energy
        batch[self._keys["atomic_energy"]] = atomic_energy
        return batch


__all__ = ["AtomicReduce"]
