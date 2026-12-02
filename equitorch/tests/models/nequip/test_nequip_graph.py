"""NequIP 图构建输出验证（04 §5）：equitorch `convert_atomic_data` vs 参考
`compute_neighborlist_`（ase 后端，与 equitorch 同算法）逐键 allclose。

规范依据: dev-docs/04-testing-spec.md §5（图构建输出 allclose）/§6（原始
框架对照）/§8（自检）、dev-docs/19-network-migration.md §6（分子 + 晶体
双体系）、dev-docs/00-conventions.md §1.1（容差 1e-4/1e-5）。

覆盖: 分子（QM9，无 PBC）+ 晶体（MP，PBC + 周期邻居）双体系，
fp32 + fp64，图结构 / shifts / 边向量 / 边长度逐键 allclose。
"""

from __future__ import annotations

from equitorch.data.species import SpeciesTable

import sys

import pytest
import torch

from equitorch.convert.models.nequip import convert_atomic_data
from equitorch.data import load_mp, load_qm9
from equitorch.data.keys import (
    EDGE_INDEX_KEY,
    EDGE_LENGTH_KEY,
    EDGE_VECTORS_KEY,
    UNIT_SHIFTS_KEY,
    EDGE_CELL_SHIFT_KEY,
)
from equitorch.tests.utils import nequip as tn
from equitorch.tests.utils.metrics import _compare


def _eqt_graph(src: dict, r_max: float, type_names: list[str], dtype: torch.dtype):
    """equitorch 图（`convert_atomic_data` 输出，04 §9 函数 1）。"""
    graph = convert_atomic_data(
        src, r_max=r_max, species=SpeciesTable.from_names(type_names), dtype=dtype
    )
    return graph


class TestNequipGraphBuild:
    # ------------------------------------------------------------------
    # 自检（04 §8：证明使用了原始框架类）
    # ------------------------------------------------------------------

    @pytest.mark.model
    @pytest.mark.parity
    def test_self_check_uses_original_class(self):
        """04 §8 自检：本文件确实 import 了原始 NequIP 类。"""
        assert "nequip.nn.interaction_block" in sys.modules, (
            "SELF-CHECK FAILED: nequip.nn.interaction_block not in sys.modules"
        )

    # ------------------------------------------------------------------
    # 图构建 allclose（04 §5；分子 + 晶体双体系）
    # ------------------------------------------------------------------

    @pytest.mark.model
    @pytest.mark.parity
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize("kind", ["qm9", "mp"])
    def test_graph_output_allclose(self, kind: str, dtype: torch.dtype):
        """equitorch 图 vs 参考图：edge_index / edge_cell_shift / edge_vectors /
        edge_lengths 逐键 allclose（04 §5 键清单，容差 00 §1.1）。"""
        if kind == "qm9":
            src = load_qm9(num=1, dtype=dtype)[0]
        else:
            src = load_mp(num=1, dtype=dtype)[0]
        type_names = tn.type_names_for([src])
        r_max = 5.0

        # 参考图（原始 NequIP neighborlist，ase 后端）
        ref_ei, ref_shifts, ref_vec, ref_len = tn.reference_graph(src, r_max)
        # equitorch 图
        graph = _eqt_graph(src, r_max, type_names, dtype)

        assert torch.equal(graph[EDGE_INDEX_KEY].to(ref_ei.device), ref_ei), (
            f"{kind}: edge_index 不一致"
        )
        assert torch.equal(graph[UNIT_SHIFTS_KEY].to(ref_shifts.device), ref_shifts)
        cartesian_shifts = ref_shifts @ graph["cell"][0]
        _compare(cartesian_shifts, graph[EDGE_CELL_SHIFT_KEY],
                 f"{kind} canonical Cartesian shifts", representation_axes=(-1,))
        _compare(ref_vec, graph[EDGE_VECTORS_KEY], f"{kind} edge vectors",
                 representation_axes=(-1,))
        _compare(ref_len, graph[EDGE_LENGTH_KEY], f"{kind} edge lengths",
                 representation_axes=())

    @pytest.mark.model
    @pytest.mark.parity
    def test_graph_pbc_semantics(self):
        """图结构语义：晶体含周期偏移边（unit_shifts 非全零）、
        分子无边偏移（全零）、无自环。"""
        r_max = 5.0
        mp_src = load_mp(num=1)[0]
        qm9_src = load_qm9(num=1)[0]

        mp_graph = _eqt_graph(mp_src, r_max, tn.type_names_for([mp_src]),
                              torch.float32)
        qm9_graph = _eqt_graph(qm9_src, r_max, tn.type_names_for([qm9_src]),
                               torch.float32)

        # 晶体：存在跨周期边界边（整数偏移非全零）
        assert mp_graph[UNIT_SHIFTS_KEY].abs().sum() > 0
        # 分子：无周期偏移
        assert qm9_graph[UNIT_SHIFTS_KEY].abs().sum() == 0
        # 无自环（参考 self_interaction=False）：分子恒成立；晶体允许
        # 周期镜像自边（i==j 且 shift≠0 的镜像对，ase 不排除此类）
        ei = qm9_graph[EDGE_INDEX_KEY]
        assert (ei[0] != ei[1]).all()
        ei = mp_graph[EDGE_INDEX_KEY]
        self_edge = ei[0] == ei[1]
        if self_edge.any():
            assert mp_graph[UNIT_SHIFTS_KEY][self_edge].abs().sum() > 0, (
                "晶体自边必须为周期镜像对（非零偏移）"
            )
        # 边向量模长 = 边长度（定义一致）
        assert torch.allclose(
            qm9_graph[EDGE_VECTORS_KEY].norm(dim=1, keepdim=True),
            qm9_graph[EDGE_LENGTH_KEY],
            rtol=1e-5, atol=1e-6,
        )
