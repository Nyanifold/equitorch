"""为批次中的每个图显式建立统一的物种顺序。"""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import torch

from ..constants.elements import atomic_number, COVALENT_RADII


def _integer_tensor(value: torch.Tensor, name: str) -> torch.Tensor:
    if value.dtype not in (
        torch.int8,
        torch.uint8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        raise ValueError(f"{name} must be an integer tensor")
    return value.long()


def validate_type_indices(
    indices: torch.Tensor, num_types: int, *, name: str = "atom_types"
) -> torch.Tensor:
    r"""通过设备端断言验证从零开始的模型全局表索引。

    数学定义为

    $$
    \begin{gathered}
    t\in\mathbb Z^{\mathcal S},\qquad0\le t_i<K
    \end{gathered}
    $$

    Args:
        indices: 任意声明行形状的整数标签，转换为 int64 前拒绝布尔和浮点张量。
        num_types: 模型参数表行数。
        name: 验证错误中使用的字段名。

    Returns:
        形状和设备相同、范围为 [0,num_types) 的 int64 索引。
            范围断言保留在导出及编译后的计算图中。
    """
    if isinstance(num_types, bool) or not isinstance(num_types, int) or num_types < 1:
        raise ValueError("num_types must be a positive integer")
    values = _integer_tensor(indices, name)
    torch._assert_async(
        ((values >= 0) & (values < num_types)).all(),
        f"{name} outside declared type domain",
    )
    return values


def validate_atomic_numbers(
    numbers: torch.Tensor, *, num_embeddings: int
) -> torch.Tensor:
    r"""直接查原子序数表前验证规范正原子序数。

    数学定义为

    $$
    \begin{gathered}
    Z\in\mathbb Z_{>0}^{N},\qquad Z_i<K\ \text{(声明表上界时)}
    \end{gathered}
    $$

    Args:
        numbers: 一维整数原子序数 (N,)。
        num_embeddings: 实际嵌入表的排他上界，原子序数索引从一开始。

    Returns:
        保留输入设备的 int64 原子序数，按实际正整数值直接索引。
    """
    if numbers.ndim != 1:
        raise ValueError("atomic_numbers must be a one-dimensional integer tensor")
    values = validate_type_indices(numbers, num_embeddings, name="atomic_numbers")
    torch._assert_async((values > 0).all(), "atomic_numbers must be positive")
    return values


def edge_type_pairs(
    atom_types: torch.Tensor | None,
    edge_index: torch.Tensor | None,
    num_types: int,
    *,
    provided: torch.Tensor | None = None,
) -> torch.Tensor:
    r"""读取并验证调用方两行端点对应的模型类型。

    Args:
        atom_types (torch.Tensor | None): 零基节点类型，形状 (N,) 或 (N,1)。
        edge_index (torch.Tensor | None): 整数端点索引 (2,E)，行顺序由调用方声明。
        num_types (int): 模型全局物种表行数。
        provided (torch.Tensor | None): 权威端点类型 (2,E)。提供时仅消费该张量。

    Returns:
        torch.Tensor: 与所消费输入同设备的 int64 端点类型 (2,E)。
            类型与索引为离散量，空边域合法。

    Raises:
        ValueError: 张量形状、整数类型或设备与声明不符。
        RuntimeError: 类型或端点超出相应索引范围。
    """
    if provided is not None:
        if provided.ndim != 2 or provided.shape[0] != 2:
            raise ValueError("Edge type storage must have shape (2,E)")
        return validate_type_indices(provided, num_types, name="edge_type")
    if atom_types is None or edge_index is None:
        raise ValueError("Node types and edge indices are required to gather edge types")
    if atom_types.ndim != 1 and not (
        atom_types.ndim == 2 and atom_types.shape[1] == 1
    ):
        raise ValueError("Node types require integer (N,) or (N,1) storage")
    if edge_index.ndim != 2 or edge_index.shape[0] != 2:
        raise ValueError("Edge indices require integer (2,E) storage")
    if atom_types.device != edge_index.device:
        raise ValueError("Node types and edge indices must share a device")
    values = validate_type_indices(atom_types.reshape(-1), num_types)
    indices = _integer_tensor(edge_index, "edge_index")
    torch._assert_async(
        ((indices >= 0) & (indices < values.shape[0])).all(),
        "Edge endpoint outside declared node domain",
    )
    return values.index_select(0, indices.reshape(-1)).reshape(2, indices.shape[1])


@dataclass(frozen=True)
class SpeciesTable:
    r"""定义模型参数表的有序物种轴。

    $$
    \tau(Z_k)=k,\qquad 0\le k<T.
    $$

    Args:
        atomic_numbers (tuple[int, ...]): 元素表支持范围内唯一的正原子序数，
            顺序对应模型类型 0 到 T-1。

    Note:
        所有结构共享该模型级顺序。encode 在准备阶段解析原子序数。
    """

    atomic_numbers: tuple[int, ...]

    def __post_init__(self):
        numbers = tuple(self.atomic_numbers)
        if (
            not numbers
            or any(
                isinstance(z, bool)
                or not isinstance(z, int)
                or z < 1
                or z >= len(COVALENT_RADII)
                for z in numbers
            )
            or len(set(numbers)) != len(numbers)
        ):
            raise ValueError(
                "SpeciesTable requires unique positive integer atomic numbers"
            )
        object.__setattr__(self, "atomic_numbers", numbers)

    @classmethod
    def from_names(cls, names: Sequence[str]) -> SpeciesTable:
        r"""按元素符号的声明顺序建立模型表。

        Args:
            names (typing.Sequence[str]): 唯一元素符号序列。

        Returns:
            SpeciesTable: 对应正原子序数的模型表。
        """
        return cls(tuple(atomic_number(name) for name in names))

    @classmethod
    def from_type_map(cls, mapping: Mapping[int, int]) -> SpeciesTable:
        r"""由原子序数到零基类型的双射建立模型表。

        Args:
            mapping (typing.Mapping[int, int]): 类型值连续覆盖 0 到 T-1。

        Returns:
            SpeciesTable: 按模型类型排序的物种表。
        """
        if (
            not mapping
            or any(
                isinstance(i, bool) or not isinstance(i, int) for i in mapping.values()
            )
            or set(mapping.values()) != set(range(len(mapping)))
        ):
            raise ValueError("Type map must be a bijection onto 0..num_types-1")
        return cls(
            tuple(z for z, _ in sorted(mapping.items(), key=lambda pair: pair[1]))
        )

    def encode(self, numbers: torch.Tensor) -> torch.Tensor:
        r"""在数据准备阶段按模型表编码原子序数。

        Args:
            numbers (torch.Tensor): 整数原子序数向量 (N,)。

        Returns:
            torch.Tensor: 同设备的模型类型 (N,)，dtype 为 int64。

        Raises:
            ValueError: 输入形状或类型不符，或原子序数未在模型表中声明。
        """
        if numbers.ndim != 1:
            raise ValueError("atomic_numbers must be a one-dimensional integer tensor")
        values = _integer_tensor(numbers, "atomic_numbers")
        lookup = torch.full(
            (max(self.atomic_numbers) + 1,), -1, dtype=torch.long, device=values.device
        )
        declared = torch.tensor(
            self.atomic_numbers, dtype=torch.long, device=values.device
        )
        lookup[declared] = torch.arange(len(declared), device=values.device)
        in_range = (values >= 0) & (values < lookup.numel())
        encoded = lookup[values.clamp(0, lookup.numel() - 1)]
        known = in_range & (encoded >= 0)
        if not torch.all(known):
            raise ValueError(
                f"Unknown atomic numbers: {values[~known].unique().tolist()}"
            )
        return encoded
