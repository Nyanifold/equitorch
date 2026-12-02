r"""NequIP 的归一化截止字段与 ZBL 屏蔽原子对能量。

共享标量径向核计算距离函数，图模块处理端点类型与原子能量累加。
"""

import math

import torch
from torch import nn

from ....constants.elements import atomic_number
from ....core._indexing import gather_axis
from ....core.radial_functions import polynomial_cutoff, screened_coulomb
from ....core.scatter import ScatterSum
from ....data import keys
from ....data.species import edge_type_pairs
from ...mlp import _resolve_keys
from .embedding import with_edge_vectors_


class AddRadialCutoffToData(nn.Module):
    r"""向图中写入归一化多项式边截断。

    数学定义为

    $$
    \begin{gathered}
    c_e=f_{\rm polynomial}(r_e/r_{c,e})
    \end{gathered}
    $$

    字典接口

    - 必需读取 缺少 `edge_cutoff` 时读取 `norm_length`。
    - 条件读取 已有 `edge_cutoff` 时直接返回。
    - 写入与输出 缺少时写 `edge_cutoff`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 固定键名。

    Args:
        p (float): 多项式指数，至少为二。

    Shape: 形状
        读取 norm_length (E,1)，写入同形状 edge_cutoff。
    """

    def __init__(self, p=6.0):
        super().__init__()
        if not math.isfinite(p) or p < 2:
            raise ValueError("Polynomial exponent must be finite and at least two")
        self.p = float(p)

    def forward(self, data):
        r"""在缺少边截止字段时计算归一化多项式包络。

        Args:
            data (dict): 缺少 edge_cutoff 时需含 norm_length (E,1) 的工作字典。

        Returns:
            dict: 存在或补充 edge_cutoff 后的同一字典对象。
        """
        if keys.EDGE_CUTOFF_KEY not in data:
            distance = data[keys.NORM_LENGTH_KEY]
            data[keys.EDGE_CUTOFF_KEY] = self.weight(distance)
        return data

    def weight(self, distance):
        r"""计算归一化距离的多项式包络并施加上界掩码。

        Args:
            distance (torch.Tensor): 归一化距离张量，物理输入为非负。

        Returns:
            torch.Tensor: 与输入同形状的 polynomial_cutoff(distance,p) 乘以 distance<1。
        """
        return polynomial_cutoff(distance, self.p) * (distance < 1)


class ZBL(nn.Module):
    r"""按 NequIP ZBL 约定添加原子对势能。

    数学定义为

    $$
    \begin{gathered}
    \Delta e_i=\frac12\sum_{e:\,\mathrm{edge}[0,e]=i}f_{\rm cutoff}(r_e/r_{c,e})\,k_C\frac{Z_sZ_t}{r_e}\sum_n a_n e^{-b_nr_e/a(Z_s,Z_t)}
    \end{gathered}
    $$

    k_C 按 metal/real 单位取实际库仑常数，每条有向边先乘 1/2 再汇入接收端。

    字典接口

    - 必需读取 `atom_types`、`edge_index`、`norm_length`。
    - 条件读取 优先消费 `edge_vectors` 缓存。缺少向量时读取 `pos`、`edge_index`，提供 `cell` 时还读取 `unit_shifts` 和可选 `batch`。长度分支消费或补算 `edge_lengths`。 可选消费先前的 `atomic_energy`。
    - 写入与输出 `per_atom_energy_field`，默认 `atomic_energy`，已有原子能时累加。几何准备可能写 `edge_vectors`、`edge_lengths`。
    - 返回与副作用 更新并返回传入字典。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `per_atom_energy_field` 按显式参数原样使用。

    Args:
        type_names (Sequence[str]): 模型全局类型名。
        chemical_species (Sequence[str]): 按模型类型顺序排列的核元素。
        units (str): metal 或 real 能量单位，距离采用埃。
        polynomial_cutoff_p (float): 归一化多项式指数，至少为二。
        per_atom_energy_field (str): 接收对势项的原子能量字段。
        key_mapping (dict[str, str] | None): 规范图键重映射。

    Shape: 形状
        读取 atom_types (N,)、edge_index (2,E) 及 norm_length (E,1)。
        距离由缓存向量/长度或位置 (N,3) 及周期几何生成。
        写入原子能量 (N_local,C)，对势标量广播至已有能量通道。
        存在幽灵节点时，有向中心须属于局部输出行。

    Note: 说明
        每条有向边在第零端点贡献一半对势能，物理屏蔽与截断常量保留来源
        构造精度，几何与类型索引采用共享图运算。
    """

    def __init__(
        self,
        type_names,
        chemical_species,
        units,
        polynomial_cutoff_p=6.0,
        per_atom_energy_field=keys.PER_ATOM_ENERGY_KEY,
        key_mapping=None,
    ):
        super().__init__()
        if not type_names or len(type_names) != len(chemical_species):
            raise ValueError("Chemical species must match the model type count")
        if units not in ("metal", "real"):
            raise ValueError("ZBL units must be metal or real")
        self.type_names = tuple(type_names)
        self.model_dtype = torch.get_default_dtype()
        numbers = [atomic_number(name) for name in chemical_species]
        self.register_buffer(
            "atomic_numbers", torch.tensor(numbers, dtype=self.model_dtype)
        )
        self.register_buffer(
            "_qqr2exesquare",
            torch.tensor(
                {"metal": 14.399645, "real": 332.06371}[units], dtype=torch.float64
            )
            * 0.5,
        )
        self.cutoff = AddRadialCutoffToData(polynomial_cutoff_p)
        self.per_atom_energy_field = per_atom_energy_field
        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": keys.POSITIONS_KEY,
                "cell": keys.CELL_KEY,
                "batch": keys.BATCH_KEY,
                "unit_shifts": keys.UNIT_SHIFTS_KEY,
                "edge_index": keys.EDGE_INDEX_KEY,
                "edge_vectors": keys.EDGE_VECTORS_KEY,
                "edge_length": keys.EDGE_LENGTH_KEY,
                "atom_types": keys.ATOM_TYPE_KEY,
                "norm_length": keys.NORM_LENGTH_KEY,
            },
        )
        self.scatter = ScatterSum()

    def forward(self, data):
        r"""将屏蔽核势按接收端累加到原子能量。

        Args:
            data (dict): 含模型类型、边拓扑、归一化边长与几何输入的工作字典。

        Returns:
            dict: 写入原子能量和所需几何缓存后的同一字典对象。
        """
        data = with_edge_vectors_(data, self._keys, with_lengths=True)
        edge_index = data[self._keys["edge_index"]]
        types = data[self._keys["atom_types"]].reshape(-1)
        pairs = edge_type_pairs(types, edge_index, num_types=len(self.type_names))
        zi = gather_axis(self.atomic_numbers, pairs[0], dim=0)
        zj = gather_axis(self.atomic_numbers, pairs[1], dim=0)
        radius = data[self._keys["edge_length"]].reshape(-1)
        energy = screened_coulomb(
            radius,
            zi,
            zj,
            screening_length=0.46850,
            exponent=0.23,
            coefficients=(0.02817, 0.28022, 0.50986, 0.18175),
            decays=(0.20162, 0.40290, 0.94229, 3.19980),
            coulomb=self._qqr2exesquare,
        ).unsqueeze(-1)
        normalized = data[self._keys["norm_length"]]
        cutoff = self.cutoff.weight(normalized).to(self.model_dtype)
        previous = data.get(self.per_atom_energy_field)
        rows = types.shape[0] if previous is None else previous.shape[0]
        atomic = self.scatter(energy * cutoff, edge_index[0], rows)
        data[self.per_atom_energy_field] = (
            atomic if previous is None else atomic + previous
        )
        return data
