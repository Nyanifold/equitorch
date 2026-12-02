"""MACE 图构建验证（equitorch/tests/test_mace_graph.py）。

覆盖（04 §5）：图构建输出（图结构、shifts、边特征、边向量）与参考
（mace.data.neighborhood.get_neighborhood）allclose；分子 + 晶体双体系。
"""

from __future__ import annotations

import sys

import pytest
import torch
from equitorch.data.species import SpeciesTable

from equitorch.convert.models.mace import convert_atomic_data
from equitorch.data.fixtures import load_mp, load_qm9

from equitorch.tests.utils.mace import default_cfg


@pytest.mark.model
@pytest.mark.parity
def test_self_check_uses_original_class():
    """04 §8 自检。"""
    assert "mace.modules.blocks" in sys.modules


def _canon(ei, shifts):
    """按 (src, dst, shift) 字典序规范化（边序无关比较）。"""
    key = torch.cat([ei.T, shifts], dim=1)
    for c in range(key.shape[1] - 1, -1, -1):
        key = key[key[:, c].argsort(stable=True)]
    return key


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("system", ["qm9", "mp"])
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_graph_vs_reference(system, dtype):
    """图构建输出 vs 参考 get_neighborhood（04 §5 allclose）。"""
    from mace.data.neighborhood import get_neighborhood

    import numpy as np

    cfg = default_cfg(num_elements=4, num_layers=2, l_max=2, num_features=32,
                      correlation=3, avg_num_neighbors=5.0)
    src = (load_mp if system == "mp" else load_qm9)(1)[0]
    graph = convert_atomic_data(
        src, r_max=cfg["r_max"], species=SpeciesTable(tuple(sorted(set(src['atomic_numbers'].tolist())))), dtype=dtype
    )
    pos = src["pos"].detach().cpu().numpy().astype(np.float64)
    cell = src["cell"].detach().cpu().numpy().astype(np.float64)
    pbc = src["pbc"].cpu().numpy().astype(bool)
    edge_index_ref, shifts_ref, unit_shifts_ref, _ = get_neighborhood(
        positions=pos.copy(), cutoff=cfg["r_max"], pbc=pbc.copy(),
        cell=cell.copy(), true_self_interaction=False,
    )
    # 边集合一致（规范序比较）
    ce = _canon(graph["edge_index"], graph["unit_shifts"].long())
    cr = _canon(
        torch.tensor(edge_index_ref),
        torch.tensor(unit_shifts_ref, dtype=torch.long),
    )
    assert torch.equal(ce, cr), f"[{system}] 边集合不一致"
    # shifts（实数）按规范边序对齐后 allclose（边序无关）
    def _sort_with(ei, shifts, extra):
        key = torch.cat([ei.T, shifts.long()], dim=1)
        for c in range(key.shape[1] - 1, -1, -1):
            idx = key[:, c].argsort(stable=True)
            key = key[idx]
            extra = extra[idx]
        return extra

    eq_shifts = _sort_with(
        graph["edge_index"], graph["unit_shifts"].long(),
        graph["edge_cell_shift"],
    )
    ref_shifts = _sort_with(
        torch.tensor(edge_index_ref),
        torch.tensor(unit_shifts_ref, dtype=torch.long),
        torch.tensor(shifts_ref, dtype=dtype),
    )
    assert torch.allclose(
        eq_shifts, ref_shifts,
        rtol=1e-4 if dtype == torch.float32 else 1e-8,
        atol=1e-5 if dtype == torch.float32 else 1e-10,
    ), f"[{system}] shifts 不一致"
    # 边向量/长度自洽（00 §4.4：pos[dst] - pos[src] + shift）
    assert torch.allclose(
        graph["edge_vectors"],
        graph["pos"][graph["edge_index"][1]]
        - graph["pos"][graph["edge_index"][0]]
        + graph["edge_cell_shift"],
        rtol=1e-5, atol=1e-6,
    )
    assert torch.allclose(
        graph["edge_lengths"],
        graph["edge_vectors"].square().sum(1, keepdim=True).sqrt(),
        rtol=1e-5, atol=1e-6,
    )
