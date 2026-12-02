r"""SO(2) 实表示的标量与复数门控。

real 模式为同一频率副本的余弦、正弦分量共享实门值。
complex 模式使用成对的实、虚门值执行复乘，构造器声明零频配对及通道。
前向分别接收 gated 和 gates，保持对应表示与门值轴的明确匹配。
"""

from __future__ import annotations

from typing import Literal
from .._gating import multiply_by_copy, gate_copy_groups

import torch
import torch.nn as nn

from ...irreps.o2 import IrrepsO2
from ...irreps.channeled import ChanneledIrreps
from ...irreps.blocks import IrrepsLayout


class GateO2(nn.Module):
    r"""SO(2) 实表示的实标量与不变复标量门。

    使用 SO2RealIrreps 体系，m=0 为一维实标量，m>=1 为二维 (cos,sin) 对。

    数学定义为

    $$
    \begin{gathered}
    y_{a\alpha c}=\phi(g_{ac})x_{a\alpha c}\quad\text{(real)},\qquad \widetilde y_{ac}=\phi_{\mathbb C}(g_{ac})\widetilde x_{ac}\quad\text{(complex)}
    \end{gathered}
    $$

    实数门在同一副本的余弦与正弦之间共享。复数门按实际复乘应用，门本身按 SO(2) 平凡标量处理。

    Args:
        act_gates (typing.Callable | None): 门值激活函数，可采用 None、普通函数
            torch.sigmoid 或 nn.SiLU() 等模块。复数模式对实部和虚部分别激活，
            $\varphi_C(z)=\varphi(\mathrm{Re}\,z)+i\varphi(\mathrm{Im}\,z)$。
        irreps_gated: 受门控特征的 SO2RealIrreps，或其 ChanneledIrreps 包装。
        component_order: 每个存储位置对应的规范 SO(2) 分量索引。实数门支持固定
            双射，门保留规范副本序，角动量与来源标签由调用方布局计划负责。
        mode: real 为每个副本提供一个标量并广播到 dim(m) 个分量，默认
            $N_g=\sum_m\mu_m$，也可显式指定共享组数。complex 为每个复分量提供
            门，$N_g=\sum_m\mu_m\dim(m)$，要求 m=0 块的副本数为偶数。
        gate_groups (typing.Sequence[int] | None): 每个实表示副本对应的可选不变标量
            共享组，仅适用于 real 模式。分组与分量路由在构造时合并，避免混合
            精度下发生两次有舍入的梯度归约。共享语义由调用方声明。
        accumulation (str): wide 或 input，控制重复门值归约。input 保留实际
            fp16/bf16 index_add 舍入及显式 JVP/VJP 规则，作用于实数门展开。

    Attributes:
        num_gates: 扁平布局中的门标量数。
        irreps_gated: 受门控特征的 SO2RealIrreps。

    Raises:
        ValueError: 前向门数不匹配，或 complex 模式构造时 m=0 副本数为奇数。

    Example: 示例
        ```python
        gate = SO2RealGate(torch.sigmoid, SO2RealIrreps("3x0 + 4x1"), mode='real')
        gate.num_gates  # 7
        y = gate(gated, gates)
        ```
    """

    def __init__(
        self,
        act_gates,
        irreps_gated: IrrepsO2 | ChanneledIrreps,
        mode: Literal["real", "complex"] = "real",
        *,
        component_order: tuple[int, ...] | None = None,
        gate_groups=None,
        accumulation="wide",
    ):
        super().__init__()
        if accumulation not in ("wide", "input"):
            raise ValueError("Gate accumulation must be wide or input")
        self.accumulation = accumulation
        if mode not in ("real", "complex"):
            raise ValueError(f"Unknown mode: {mode!r}")
        self.mode = mode
        self.layout = IrrepsLayout(irreps_gated, IrrepsO2)
        irreps_gated = self.layout.irreps
        if irreps_gated.has_parity and mode == "complex":
            raise ValueError(
                "O(2) GateO2 requires mode='real'; 'complex' breaks reflection equivariance"
            )
        self.irreps_gated = irreps_gated
        self.irreps_out = irreps_gated
        self.act_gates = act_gates

        # 门数(扁平布局):real → Σμ_m;complex → Σ μ_m·dim(m)
        if mode == "real":
            self.gate_groups = gate_copy_groups(self.layout.num_copies, gate_groups)
            self.num_gates = max(self.gate_groups) + 1 if self.gate_groups else 0
        else:
            if gate_groups is not None:
                raise ValueError("Shared scalar gate groups require real mode")
            self.gate_groups = tuple(range(self.layout.num_copies))
            self.num_gates = sum(mul * ir.dim for mul, ir in irreps_gated)
            # m=0 块 μ₀ 必须偶数(配对成复门;channeled 时按 base 校验)
            m0 = irreps_gated.get_mul(0)
            m0_base = m0
            if m0_base % 2 != 0:
                raise ValueError(
                    f"mode='complex': m=0 block must have even mul to "
                    f"pair into complex gates, got {m0_base} (base)"
                )

        canonical = tuple(range(self.layout.dim))
        self.component_order = (
            canonical if component_order is None else tuple(component_order)
        )
        if (
            any(
                isinstance(index, bool) or not isinstance(index, int)
                for index in self.component_order
            )
            or tuple(sorted(self.component_order)) != canonical
        ):
            raise ValueError(
                "component_order must be a permutation of the declared representation components"
            )
        if mode != "real" and self.component_order != canonical:
            raise ValueError(
                "Noncanonical component storage is defined only for real scalar gates"
            )
        indices = [self.gate_groups[copy] for copy in self.layout.component_copies]
        self.register_buffer(
            "gate_indices",
            torch.tensor(
                [indices[index] for index in self.component_order], dtype=torch.long
            ),
            persistent=False,
        )

    def forward(
        self,
        gated: torch.Tensor,
        gates: torch.Tensor,
    ) -> torch.Tensor:
        r"""应用 SO(2) 门控 $y=\phi(gates)\cdot gated$。

        Args:
            gated: 构造时声明的特征存储，普通表示为 (...,D)，ChanneledIrreps 为
                (...,D,C)，每个 |m| 块使用 (dim(m),mul) 布局。
            gates: (...,num_gates) 或通道在末尾的 (...,N_g,C)。act_gates=None 时直接使用。

        Returns:
            与 gated 同形状的特征。

        Raises:
            ValueError: 门数量与 num_gates 不匹配。
        """
        self.layout.validate(gated)
        channeled = self.layout.channeled
        expected = list(gated.shape)
        expected[-2 if channeled else -1] = self.num_gates
        if tuple(gates.shape) != tuple(expected):
            raise ValueError(
                f"gates must have shape {tuple(expected)}, got {tuple(gates.shape)}"
            )

        gate_vals = gates
        if self.act_gates is not None:
            gate_vals = self.act_gates(gates)

        if self.mode == "real":
            return multiply_by_copy(
                gated,
                gate_vals,
                self.gate_indices,
                channeled=channeled,
                accumulation=self.accumulation,
            )
        return self._apply_gates(gated, gate_vals)

    def _apply_gates(
        self,
        x: torch.Tensor,
        gv: torch.Tensor,
    ) -> torch.Tensor:
        r"""在规范(component,copy)存储中应用复数扩展门。
        """
        outputs = []
        channeled = self.layout.channeled
        for block in self.layout.blocks:
            off, stop = block.start, block.stop
            mul, d = block.multiplicity, block.irrep.dim
            if d == 1:
                if channeled:
                    xa = x[..., off : stop : 2, :]
                    xb = x[..., off + 1 : stop : 2, :]
                    ga = gv[..., off : stop : 2, :]
                    gb = gv[..., off + 1 : stop : 2, :]
                    ya = ga * xa - gb * xb
                    yb = ga * xb + gb * xa
                    out = torch.stack([ya, yb], dim=-2)
                    outputs.append(out.flatten(-3, -2))
                else:
                    xa = x[..., off : stop : 2]
                    xb = x[..., off + 1 : stop : 2]
                    ga = gv[..., off : stop : 2]
                    gb = gv[..., off + 1 : stop : 2]
                    ya = ga * xa - gb * xb
                    yb = ga * xb + gb * xa
                    out = torch.stack([ya, yb], dim=-1)
                    outputs.append(out.flatten(-2))
            else:
                if channeled:
                    blk = x[..., off : stop, :]
                    x_c, x_s = blk[..., :mul, :], blk[..., mul:, :]
                    g = gv[..., off : stop, :]
                    g_c, g_s = g[..., :mul, :], g[..., mul:, :]
                    y_c = g_c * x_c - g_s * x_s
                    y_s = g_c * x_s + g_s * x_c
                    outputs.append(torch.cat([y_c, y_s], dim=-2))
                else:
                    blk = x[..., off : stop]
                    x_c, x_s = blk[..., :mul], blk[..., mul:]
                    g = gv[..., off : stop]
                    g_c, g_s = g[..., :mul], g[..., mul:]
                    y_c = g_c * x_c - g_s * x_s
                    y_s = g_c * x_s + g_s * x_c
                    outputs.append(torch.cat([y_c, y_s], dim=-1))
        return torch.cat(outputs, dim=-2 if channeled else -1) if outputs else x.clone()

    def extra_repr(self) -> str:
        r"""返回门控模块摘要。"""
        return f"{self.num_gates} gates, mode={self.mode}, gated={self.irreps_gated}"


SO2RealGate = GateO2
