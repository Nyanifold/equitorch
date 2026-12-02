"""Tests for primitives/scatter.py — C17 ScatterSum, C18 GraphSoftmax."""

import math
import torch
import pytest
from equitorch import ScatterSum
from equitorch import ScatterSoftmax

class TestScatterSum:
    @pytest.mark.unit
    def test_sum(self):
        sc = ScatterSum()
        # 边 0→1, 1→0, 2→1 → 节点 0 得 1, 节点 1 得 2, 节点 2 得 0
        ei = torch.tensor([[0, 1, 2], [1, 0, 1]])
        x = torch.ones(3, 2)
        y = sc(x, ei, 3)
        assert torch.allclose(y, torch.tensor([[1.0, 1], [2, 2], [0, 0]]))

    @pytest.mark.unit
    def test_avg_neighbors(self):
        sc = ScatterSum(normalize="avg_neighbors")
        ei = torch.tensor([[0, 1, 2], [1, 0, 1]])
        x = torch.ones(3, 2)
        y = sc(x, ei, 3)
        assert torch.allclose(y[0], torch.tensor([1.0, 1]))
        assert torch.allclose(y[1], torch.tensor([1.0, 1]))  # 2/2

    @pytest.mark.unit
    def test_sqrt_degree(self):
        sc = ScatterSum(normalize="sqrt_degree")
        ei = torch.tensor([[0, 1], [1, 0]])
        x = torch.ones(2, 1)
        y = sc(x, ei, 2)
        # 每节点 1 个邻居 → 1/√1 = 1
        assert torch.allclose(y, torch.ones(2, 1))

    @pytest.mark.unit
    def test_weighted_sum(self):
        """Weighted scatter: out = Σ w_e * x_e."""
        sc = ScatterSum()
        ei = torch.tensor([[0, 1], [1, 0]])
        x = torch.ones(2, 1)
        w = torch.tensor([2.0, 3.0])
        y = sc(x, ei, 2, weights=w)
        # node 0: dst=0 → edge 1→0 weight 3 → 3*1=3
        # node 1: dst=1 → edge 0→1 weight 2 → 2*1=2
        assert torch.allclose(y, torch.tensor([[3.0], [2.0]]))

    @pytest.mark.unit
    def test_weighted_avg(self):
        """Weighted average: out = Σ w_e·x_e / Σ w_e per node."""
        sc = ScatterSum(normalize="weighted_avg")
        ei = torch.tensor([[0, 1], [1, 0]])
        x = torch.ones(2, 1)
        w = torch.tensor([2.0, 3.0])
        y = sc(x, ei, 2, weights=w)
        # node 0: (3*1)/3 = 1; node 1: (2*1)/2 = 1
        assert torch.allclose(y, torch.ones(2, 1))

    @pytest.mark.unit
    def test_weighted_sqrt(self):
        """Weighted sqrt: out = Σ w_e·x_e / √(Σ w_e) per node."""
        sc = ScatterSum(normalize="weighted_sqrt")
        ei = torch.tensor([[0, 1], [1, 0]])
        x = torch.ones(2, 1)
        w = torch.tensor([2.0, 3.0])
        y = sc(x, ei, 2, weights=w)
        # node 0: 3/√3 = √3; node 1: 2/√2 = √2
        assert torch.allclose(y[0], torch.full((1,), 3.0 / math.sqrt(3)))
        assert torch.allclose(y[1], torch.full((1,), 2.0 / math.sqrt(2)))

    @pytest.mark.unit
    def test_weighted_requires_weights(self):
        """Weighted modes reject missing weights."""
        sc = ScatterSum(normalize="weighted_avg")
        with pytest.raises(ValueError):
            sc(torch.ones(2, 1), torch.tensor([[0], [0]]), 1)

    @pytest.mark.unit
    def test_num_nodes_inferred(self):
        sc = ScatterSum()
        ei = torch.tensor([[0, 1], [1, 0]])
        y = sc(torch.ones(2, 1), ei)  # 不传 num_nodes
        assert y.shape == (2, 1)

    @pytest.mark.unit
    def test_weighted_factor_broadcast(self):
        """手动传入归一化因子(2026-08-09 确认):normalize=None + 权重。

        因子(全局常数/查表结果)直接乘,不触发任何 degree 归一——
        normalize 路径的权重是动态加权归一(weighted degree),与
        因子语义互斥(因子会被吃进 degree)。"""
        ei = torch.tensor([[0, 1], [1, 0]])
        x = torch.ones(2, 1)
        # 标量因子 2.0:y = 2·x(因子直接生效)
        y = ScatterSum()(x, ei, 2, weights=torch.tensor(2.0))
        assert torch.allclose(y, torch.full((2, 1), 2.0))
        # 长度 1 因子同
        y1 = ScatterSum()(x, ei, 2, weights=torch.tensor([2.0]))
        assert torch.allclose(y1, torch.full((2, 1), 2.0))
        # 逐边查表因子
        y2 = ScatterSum()(x, ei, 2, weights=torch.tensor([2.0, 3.0]))
        assert torch.allclose(y2, torch.tensor([[3.0], [2.0]]))


class TestScatterSoftmax:
    @pytest.mark.unit
    def test_basic(self):
        sm = ScatterSoftmax()
        # 节点 0: 边 0; 节点 1: 边 1,2
        ei = torch.tensor([[0, 1, 1], [0, 1, 1]])
        x = torch.tensor([[0.0], [1.0], [2.0]])
        y = sm(x, ei, 2)
        # 节点 0: softmax([0]) = [1]
        # 节点 1: softmax([1,2]) = [0.2689, 0.7311]
        assert abs(y[0].item() - 1.0) < 1e-5
        assert abs(y[1].item() - 0.2689) < 1e-3
        assert abs(y[2].item() - 0.7311) < 1e-3

    @pytest.mark.unit
    def test_sums_to_one(self):
        sm = ScatterSoftmax()
        ei = torch.tensor([[0, 1, 1, 2], [0, 1, 1, 2]])
        x = torch.randn(4, 1)
        y = sm(x, ei, 3)
        # 每节点邻居权重和 = 1
        assert abs(y[0].item() - 1.0) < 1e-5
        assert abs(y[1].item() + y[2].item() - 1.0) < 1e-5
        assert abs(y[3].item() - 1.0) < 1e-5


    @pytest.mark.unit
    def test_1d_preserves_shape(self):
        """13 号 C18 规范来源 EquiformerV3 保留输入形状:1D 进 1D 出。"""
        sm = ScatterSoftmax()
        ei = torch.tensor([0, 1, 1])
        x = torch.tensor([0.0, 1.0, 2.0])
        y = sm(x, ei, 2)
        assert y.shape == (3,)
        assert abs(y[0].item() - 1.0) < 1e-5
        assert abs(y[1].item() - 0.2689) < 1e-3

    @pytest.mark.unit
    def test_weighted_rescale(self):
        """逐边权重乘在 shifted-exp 上(13 号数学:可乘逐边包络 rescale)。"""
        sm = ScatterSoftmax()
        ei = torch.tensor([[0, 1, 1], [0, 1, 1]])
        x = torch.tensor([0.0, 1.0, 2.0])
        w = torch.tensor([1.0, 0.5, 2.0])
        y = sm(x, ei, 2, weights=w)
        # 节点 0:exp(0)=1 → 1·1 / 1 = 1
        # 节点 1:exp(1−1)=1、exp(2−1)=e;w·e = [0.5, 2e]
        #   y1 = 0.5/(0.5+2e),y2 = 2e/(0.5+2e)(权重参与分母)
        denom = 0.5 + 2.0 * math.e
        assert abs(y[0].item() - 1.0) < 1e-5
        assert abs(y[1].item() - 0.5 / denom) < 1e-5
        assert abs(y[2].item() - 2.0 * math.e / denom) < 1e-5

    @pytest.mark.unit
    def test_weights_ones_equals_plain(self):
        sm = ScatterSoftmax()
        ei = torch.tensor([0, 1, 1, 2])
        x = torch.randn(4)
        y0 = sm(x, ei, 3)
        y1 = sm(x, ei, 3, weights=torch.ones(4))
        assert torch.allclose(y0, y1)

    @pytest.mark.unit
    def test_exp_dropout(self):
        """exp-dropout(13 号规范来源特性 2):只删 exp 输出,保持和=1。"""
        sm = ScatterSoftmax(exp_dropout=0.5)
        sm.train()
        ei = torch.tensor([0, 1, 1, 1])
        x = torch.randn(4)
        y = sm(x, ei, 2)
        assert y.shape == (4,) and torch.isfinite(y).all()
        # 每目标节点邻居权重和 = 1(被置零的贡献同时退出分母);
        # 全部被置零的节点允许和为 0(分母 clamp 后为 0)
        y_sum = torch.zeros(2)
        y_sum.scatter_add_(0, ei, y)
        for n in range(2):
            if y_sum[n].item() > 1e-10:
                assert abs(y_sum[n].item() - 1.0) < 1e-5, f"node {n}"
        # eval 模式 = 无 dropout 的确定性输出
        sm.eval()
        y_eval = sm(x, ei, 2)
        y0 = ScatterSoftmax()(x, ei, 2)
        assert torch.allclose(y_eval, y0)


class TestScatterN1024:
    """goal 非平凡：N=1024 边/节点规模（C17/C18 图域原语）。"""

    @pytest.mark.unit
    def test_scatter_sum_n1024(self):
        torch.manual_seed(0)
        sc = ScatterSum()
        E = 1024 * 16  # 16 边/节点
        x = torch.randn(E, 128)  # C=128 通道（goal 标准）
        dst = torch.randint(0, 1024, (E,))
        y = sc(x, dst, num_nodes=1024)
        assert y.shape == (1024, 128) and torch.isfinite(y).all()
        # 手动逐位（抽样节点）
        for n in [0, 511, 1023]:
            mask = dst == n
            y_man = x[mask].sum(0)
            assert (y[n] - y_man).abs().max() < 1e-5

    @pytest.mark.unit
    def test_scatter_weighted_degree(self):
        """weighted degree：权重和 vs 入边计数（13 号确认）。"""
        torch.manual_seed(0)
        sc = ScatterSum()
        dst = torch.tensor([0, 0, 0, 1, 1, 2])
        x = torch.randn(6, 8)
        w = torch.tensor([1.0, 1.0, 2.0, 1.0, 0.5, 3.0])
        y = sc(x, dst, num_nodes=3, weights=w)
        # 节点 0 的权重和 = 4（入边 3 条）
        y_man = (x * w[:, None])[dst == 0].sum(0)
        assert (y[0] - y_man).abs().max() < 1e-6
        # weighted degree 归一化（sqrt_degree 模式用权重和）
        sc_n = ScatterSum(normalize="weighted_sqrt")
        y_n = sc_n(x, dst, num_nodes=3, weights=w)
        assert (y_n[0] - y[0] / (4.0**0.5)).abs().max() < 1e-6

    @pytest.mark.unit
    def test_scatter_softmax_n1024(self):
        torch.manual_seed(0)
        sm = ScatterSoftmax()
        E = 1024 * 16
        logits = torch.randn(E)
        dst = torch.randint(0, 1024, (E,))
        w = sm(logits, dst, 1024)
        assert w.shape == (E,) and torch.isfinite(w).all()
        # 逐目标节点和 = 1
        y_sum = torch.zeros(1024)
        y_sum.scatter_add_(0, dst, w)
        assert (y_sum - 1.0).abs().max() < 1e-5

