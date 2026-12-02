"""EquiformerV2 图构建输出验证（04 §5）：equitorch `convert_atomic_data`。

规范依据: dev-docs/04-testing-spec.md §5（图构建输出验证）、
dev-docs/19-network-migration.md §6（分子 + 晶体双体系）。

覆盖: 分子（QM9，无 PBC）+ 晶体（MP，PBC + 周期邻居）双体系，
fp32 + fp64，图结构 / shifts / 边向量 / 边长度 / 截断语义。
"""

from __future__ import annotations

import pytest
import torch

from equitorch.convert.models.equiformer_v2 import convert_atomic_data
from equitorch.data import load_mp, load_qm9
from equitorch.data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_CELL_SHIFT_KEY,
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    TOTAL_ENERGY_KEY,
)


def _graph(src: dict, cutoff: float, dtype: torch.dtype) -> dict:
    return convert_atomic_data(src, cutoff, dtype)


class TestEquiformerV2GraphBuild:
    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("kind", ["qm9", "mp"])
    def test_graph_consistency(self, kind: str, dtype: torch.dtype):
        src = (load_qm9 if kind == "qm9" else load_mp)(num=1, dtype=dtype)[0]
        cutoff = 4.0
        graph = _graph(src, cutoff, dtype)

        assert set(graph) >= {
            POSITIONS_KEY, "atomic_numbers", EDGE_INDEX_KEY,
            EDGE_VECTORS_KEY, EDGE_LENGTH_KEY, EDGE_CELL_SHIFT_KEY,
            BATCH_KEY, CELL_KEY, PBC_KEY,
        }
        pos = graph[POSITIONS_KEY]
        ei = graph[EDGE_INDEX_KEY]
        vec = graph[EDGE_VECTORS_KEY]
        length = graph[EDGE_LENGTH_KEY]
        shift = graph[EDGE_CELL_SHIFT_KEY]

        assert pos.shape[-1] == 3
        assert ei.dtype == torch.long and ei.shape[0] == 2
        E = ei.shape[1]
        assert vec.shape == (E, 3)
        assert length.shape == (E, 1)
        assert shift.shape == (E, 3)

        # 定义一致：vec = pos[dst] - pos[src] + edge_cell_shift
        expected_vec = pos[ei[1]] - pos[ei[0]] + shift
        assert torch.allclose(vec, expected_vec, rtol=1e-5, atol=1e-6), (
            f"{kind}: edge_vectors 与 pos/shift 定义不一致"
        )
        assert torch.allclose(
            length, vec.norm(dim=-1, keepdim=True), rtol=1e-5, atol=1e-6
        ), f"{kind}: edge_lengths 与 edge_vectors.norm 不一致"

        # 截断语义（ASE 邻接表 + 浮点误差）
        assert length.max().item() <= cutoff + 1e-6, (
            f"{kind}: 存在超过 cutoff 的边 {length.max().item():.3e}"
        )

    @pytest.mark.model
    @pytest.mark.parity
    def test_graph_pbc_semantics(self):
        cutoff = 4.0
        mp_src = load_mp(num=1)[0]
        qm9_src = load_qm9(num=1)[0]
        mp_graph = _graph(mp_src, cutoff, torch.float32)
        qm9_graph = _graph(qm9_src, cutoff, torch.float32)

        # 晶体：存在跨周期边界边（边向量 ≠ 位置差）
        mp_vec = mp_graph[EDGE_VECTORS_KEY]
        mp_ei = mp_graph[EDGE_INDEX_KEY]
        mp_pos = mp_graph[POSITIONS_KEY]
        has_periodic = (mp_vec - (mp_pos[mp_ei[1]] - mp_pos[mp_ei[0]])) \
            .abs().sum() > 0
        assert has_periodic

        # 分子：无周期偏移
        qm9_shift = qm9_graph[EDGE_CELL_SHIFT_KEY]
        assert qm9_shift.abs().sum() == 0

        # 无真自环（晶体允许 i==j 且 shift≠0 的周期镜像对）
        qm9_ei = qm9_graph[EDGE_INDEX_KEY]
        assert (qm9_ei[0] != qm9_ei[1]).all()
        mp_self = mp_ei[0] == mp_ei[1]
        if mp_self.any():
            assert mp_graph[EDGE_CELL_SHIFT_KEY][mp_self].abs().sum() > 0

        # 输出键集语义：能量/力由模型产出，图构建不产出
        assert TOTAL_ENERGY_KEY not in qm9_graph
        assert FORCES_KEY not in qm9_graph

    @pytest.mark.model
    @pytest.mark.parity
    def test_convert_output_declared_source_tuple(self):
        from equitorch.convert.models.equiformer_v2 import convert_output
        data = {"total_energy": torch.tensor([1.0]), "forces": torch.zeros(2, 3)}
        energy, forces = convert_output(data)
        assert energy is data["total_energy"] and forces is data["forces"]
        assert convert_output(data, regress_forces=False) is data["total_energy"]
