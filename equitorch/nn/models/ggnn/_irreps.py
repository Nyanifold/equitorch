"""GGNN 的全偶来源标签到 SO(3) 表示的映射。"""

from ....irreps import Irrep


def so3_blocks(blocks):
    """保留块序和副本数，将全偶标签映射为同阶 SO(3) 标签。"""
    result = []
    for multiplicity, irrep in blocks:
        if getattr(irrep, "p", None) not in (None, 1):
            raise ValueError("GGNN SO(3) requires all-even source labels")
        result.append((multiplicity, Irrep(irrep.l, None)))
    return result
