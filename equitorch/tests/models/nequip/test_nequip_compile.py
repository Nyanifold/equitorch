"""NequIP 整网 torch.compile 测试（19 §6：CUDA 必须、CPU 可选不阻塞）。

规范依据:
- dev-docs/19-network-migration.md §6（网络级 compile 强制；2026-08-10 平台
  补充：CUDA 必须，CPU (inductor) 可选不阻塞）
- dev-docs/04-testing-spec.md §2（compiled 与 eager 一致；warmup 生效确认）

**compile 支持范围（实测记录，2026-08-10）**:
- 前向 + 一阶反向：equitorch 整网 compiled 与 eager 一致 ✅（本文件验证）。
- 二阶 HVP（compiled 双重反向）：torch 2.13 AOTAutograd 硬限制
  （`CompiledFunctionBackward.backward` 无条件 raise "torch.compile with
  aot_autograd does not currently support double backward"）。最小函数
  `torch.compile(x.pow(3).sum())` 同样失败 → 与 equitorch 实现无关；参考 NequIP
  在 fullgraph 下甚至无法完成一阶编译（其 grad_output 未设置
  `trace_autograd_ops=True`）。二阶 compile 用例按"仅记录"处理
  （19 §6：不阻塞验收），eager 二阶由 test_nequip_model.py 全量验证。

compile 模式：`torch.compile(model, fullgraph=True, dynamic=False)`。
平台：CUDA 可用 → 验证；无 CUDA → skip。
"""

from __future__ import annotations

import pytest
import torch

from equitorch.data import load_qm9
from equitorch.data.keys import POSITIONS_KEY, TOTAL_ENERGY_KEY
from equitorch.tests.utils import nequip as tn

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="compile 验证为 CUDA 要求（19 §6 平台补充：CPU 可选不阻塞）",
)


class TestNequipCompile:
    """整网 compile 一致性（equitorch 模型 vs equitorch 模型 eager 对照）。"""

    @staticmethod
    def _build():
        cfg = tn.default_cfg(num_features=16, radial_mlp_width=16)
        with tn.default_dtype(torch.float32):
            model = tn.build_eqt_model(cfg)
        model.train().to("cuda")
        src = load_qm9(num=1, dtype=torch.float32)[0]
        data = tn.fixture_data(src, cfg, torch.float32)
        data = {k: v.to("cuda") for k, v in data.items()}
        return model, data

    @pytest.mark.model
    @pytest.mark.compile
    @pytest.mark.cuda
    def test_compile_forward_backward(self):
        """compiled 与 eager：前向 + 一阶反向一致（04 §2 item 2/5）。"""
        model, data = self._build()
        compiled = torch.compile(model, fullgraph=True, dynamic=False)

        # warmup（编译期生效确认，04 §2 item 4）：不得在 no_grad 下调用——
        # no_grad 内 clone 产生 requires_grad=False 张量，grad_output 的
        # requires_grad 断言在 trace 期常量化为 False → fullgraph 图断裂。
        _ = compiled({k: v.clone() for k, v in data.items()})
        torch.cuda.synchronize()

        def forward(m):
            d = {k: v.clone() for k, v in data.items()}
            return m(d)[TOTAL_ENERGY_KEY]

        # 注意：**不能**在 no_grad 下求值——ForceStressOutput 内部
        # autograd.grad 要求能量有计算图，no_grad 下 clone 产出
        # requires_grad=False（2026-08-10 修复；allclose 只看数值）。
        e_eager = forward(model)
        e_comp = forward(compiled)
        torch.cuda.synchronize()
        assert torch.allclose(e_comp, e_eager, atol=1e-5), "compiled 前向不一致"

        def grad_of(m):
            d = {k: v.clone() for k, v in data.items()}
            E = m(d)[TOTAL_ENERGY_KEY].sum()
            return torch.autograd.grad(E, d[POSITIONS_KEY])[0]

        g_eager = grad_of(model)
        g_comp = grad_of(compiled)
        torch.cuda.synchronize()
        assert torch.allclose(g_comp, g_eager, atol=1e-5), "compiled 反向不一致"

    @pytest.mark.model
    @pytest.mark.compile
    @pytest.mark.cuda
    def test_compile_smoke_no_graph_break(self):
        """compile 生效确认（04 §2 item 4）：编译期可 trace 且无图断裂。"""
        model, data = self._build()
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        out = compiled({k: v.clone() for k, v in data.items()})
        torch.cuda.synchronize()
        assert torch.isfinite(out[TOTAL_ENERGY_KEY]).all()

    @pytest.mark.model
    @pytest.mark.compile
    @pytest.mark.cuda
    def test_compile_second_order_recorded_limitation(self):
        """二阶 compile：记录 torch 2.13 硬限制（仅记录，不阻塞验收，19 §6）。

        最小函数 `torch.compile(x.pow(3).sum())` 的二阶 HVP 亦触发同一
        RuntimeError（debug/nn/nequip_compile_double_backward_probe.py 实测）
        → 与 equitorch 实现无关，为 AOTAutograd 对 compiled 双重反向的全局限制。
        本用例将限制钉死为显式记录：torch 版本修复后可由此解除并恢复验证。
        """
        model, data = self._build()
        compiled = torch.compile(model, fullgraph=True, dynamic=False)
        _ = compiled({k: v.clone() for k, v in data.items()})
        torch.cuda.synchronize()
        v = torch.randn_like(data[POSITIONS_KEY])

        def hvp_of(m):
            d = {k: v.clone() for k, v in data.items()}
            E = m(d)[TOTAL_ENERGY_KEY].sum()
            g = torch.autograd.grad(E, d[POSITIONS_KEY], create_graph=True)[0]
            return torch.autograd.grad((g * v).sum(), d[POSITIONS_KEY])[0]

        # eager 二阶可用（对照）
        _ = hvp_of(model)

        with pytest.raises(RuntimeError, match="double backward"):
            _ = hvp_of(compiled)
