"""由实际副本路径识别可批量缩并的连接结构。"""

from dataclasses import dataclass
from itertools import product


@dataclass(frozen=True)
class TensorProductExecutionGroup:
    r"""单个基础耦合块的副本连接与原权重列映射。

    数学定义为

    $$
    \begin{gathered}
    \mathcal P_g\subseteq A_g\times B_g\times T_g,\qquad\mathcal P=\bigcup_g\mathcal P_g
    \end{gathered}
    $$

    每组保存同一基础耦合块的实际副本路径及原始权重列坐标。pattern 描述笛卡尔积、对齐、两端到第三端的绑定或稀疏连接。

    Attributes:
        blocks: 两个输入和输出的基础块索引。
        branch: SO(2) 分支或 None。
        pattern: cartesian、aligned、pair_to_first/second/output 或 sparse。
        copies: 三端使用的局部副本索引，包含固定双射排列。
        path_indices: 张量轴顺序对应的原始权重列。
        local_paths: sparse 分支的局部三元组，其余模式为空。
    """

    blocks: tuple[int, int, int]
    branch: str | None
    pattern: str
    copies: tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]
    path_indices: tuple[int, ...]
    local_paths: tuple[tuple[int, int, int], ...] = ()


def tensor_product_execution_groups(paths):
    """按实际连接集合识别三类模式，保留任意双射方向及固定排列。

    Args:
        paths (typing.Sequence[ProductCopyPath | SO2ProductCopyPath]): 已验证且唯一的副本路径序列。

    Returns:
        tuple[TensorProductExecutionGroup, ...]: 按基础耦合块与分支分组的执行计划。
            其余连接以 sparse 保留，每条权重仍对应原始路径列。
    """
    grouped = {}
    for index, path in enumerate(paths):
        key = (*path.input_blocks, path.output_block, getattr(path, "branch", None))
        grouped.setdefault(key, []).append(
            (index, (*path.input_copies, path.output_copy))
        )
    result = []
    for key, records in grouped.items():
        lookup = {triple: index for index, triple in records}
        axes = tuple(
            tuple(sorted({triple[a] for _, triple in records})) for a in range(3)
        )
        count = len(records)
        pattern = "sparse"
        ordered = [triple for _, triple in records]
        copies = axes
        if count == len(axes[0]) * len(axes[1]) * len(axes[2]):
            pattern, ordered = "cartesian", list(product(*axes))
        elif all(len(axis) == count for axis in axes):
            pattern = "aligned"
            ordered = sorted(lookup)
            copies = tuple(tuple(triple[a] for triple in ordered) for a in range(3))
        else:
            for dependent, name in (
                (2, "pair_to_output"),
                (0, "pair_to_first"),
                (1, "pair_to_second"),
            ):
                independent = tuple(a for a in range(3) if a != dependent)
                a, b = independent
                pairs = {(triple[a], triple[b]): triple for triple in lookup}
                if (
                    len(axes[dependent]) == count == len(axes[a]) * len(axes[b])
                    and len(pairs) == count
                ):
                    pattern = name
                    ordered = [pairs[pair] for pair in product(axes[a], axes[b])]
                    updated = list(axes)
                    updated[dependent] = tuple(triple[dependent] for triple in ordered)
                    copies = tuple(updated)
                    break
        local = ()
        if pattern == "sparse":
            positions = tuple(
                {copy: i for i, copy in enumerate(axis)} for axis in copies
            )
            local = tuple(
                tuple(positions[a][triple[a]] for a in range(3)) for triple in ordered
            )
        result.append(
            TensorProductExecutionGroup(
                key[:3],
                key[3],
                pattern,
                copies,
                tuple(lookup[triple] for triple in ordered),
                local,
            )
        )
    return tuple(result)
