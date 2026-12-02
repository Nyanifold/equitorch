r"""字典字段的自动微分与能量模型的物理导数组合。

GradientOutput 对已计算的标量字段求指定输入梯度，输出键由构造器声明。
ForceStressOutput 包装能量函数，按模式准备位置或边几何的梯度连接，
组织力、应力和位力输出。两类接口分别声明字段消费和返回策略。
"""

from __future__ import annotations

from typing import Optional
import math

import torch
import torch.nn as nn
import torch._functorch.config as _functorch_config
from ...data.keys import (
    BATCH_KEY,
    CELL_KEY,
    EDGE_VECTORS_KEY,
    FORCES_KEY,
    POSITIONS_KEY,
    STRESS_KEY,
    TOTAL_ENERGY_KEY,
    VIRIAL_KEY,
    PTR_KEY,
)
from ..mlp import _resolve_keys
from .physical_readout import scalar_gradients
from ...processing import apply_graph_strain


class GradientOutput(nn.Module):
    r"""对数据字典中标量字段求负梯度。

    对 keys 中各键 k，计算 $-\frac{\partial s}{\partial k}$，其中 s 为调用方预先写入
    的 data[scalar_key]，并保存为 prefix+k+suffix。create_graph 由训练模式决定，retain_graph 始终为 True。

    数学定义为

    $$
    \begin{gathered}
    g_k=-\frac{\partial\sum s}{\partial x_k}
    \end{gathered}
    $$

    字典接口

    - 必需读取 `scalar_key` 指定的标量字段，默认 `total_energy`，以及 `keys` 中实际存在的求导字段。
    - 条件读取 `keys` 中缺失的输入跳过。若没有实际求导字段，不读取 `scalar_key`。 `keys` 缺省为空列表。
    - 写入与输出 `prefix + k + suffix`，仅为存在且梯度非 None 的输入 k 写入，默认形如 `grad_pos`。
    - 返回与副作用 返回输入的浅副本，共享输入张量。对实际求导变量原位启用梯度。
    - 字段命名 字段由 `scalar_key`、`keys`、`prefix`、`suffix` 直接声明。

    Args:
        scalar_key: 已存在的数据标量键。
        keys: 求导输入键，例如 ["pos"] 或 ["pos","_displacement"]。
        prefix: 梯度输出键前缀，默认 grad_。
        suffix: 梯度输出键后缀，默认为空。

    Shape:
        目标张量全部元素求和，每个梯度与对应求导变量形状一致。

    Note:
        求导变量须在产生目标的计算发生时已启用梯度。模块对现有张量启用梯度
        属性，目标已有依赖由此前计算确定。训练设置 create_graph=True，常量导数
        仍可能没有导数图，调用方应按实际连接处理后续求导。
    """

    def __init__(
        self,
        scalar_key: str = "total_energy",
        keys: list[str] | None = None,
        prefix: str = "grad_",
        suffix: str = "",
    ):
        super().__init__()
        self.scalar_key = scalar_key
        self.keys = keys or []
        self.prefix = prefix
        self.suffix = suffix

    def forward(self, data: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        r"""计算 data[scalar_key] 的梯度。

        Args:
            data: 包含预先计算标量的输入字典，self.keys 中列出的输入将设置
                requires_grad_(True)。

        Returns:
            添加 prefix+k+suffix 梯度张量后的数据字典。
        """
        data = dict(data)  # shallow copy
        training = self.training

        # 确保目标字段参与自动微分。
        for k in self.keys:
            if k in data:
                data[k] = data[k].requires_grad_(True)

        present_keys = [k for k in self.keys if k in data]
        if len(present_keys) > 0:
            scalar = data[self.scalar_key]
            grads = scalar_gradients(
                scalar,
                [data[k] for k in present_keys],
                create_graph=training,
                # 始终保留计算图：返回的 scalar 供调用方继续反向/二阶
                # （MACE 原 retain_graph=True 同款；eval 下 create_graph
                # 关闭但图仍需保留，否则后续 dE/dpos 报 "second time"）
                retain_graph=True,
                allow_unused=True,
            )
            for k, g in zip(present_keys, grads):
                if g is not None:
                    data[f"{self.prefix}{k}{self.suffix}"] = -g

        return data

    def extra_repr(self) -> str:
        r"""返回模块摘要。"""
        return (
            f"scalar_key={self.scalar_key!r}, "
            f"keys={self.keys}, "
            f"prefix={self.prefix!r}, suffix={self.suffix!r}"
        )


# ---------------------------------------------------------------------------
# ForceStressOutput（C21 力/应力读出，2026-08-13 从 nequip/grad_output.py
# NequIP 与 MACE 共用此实现。
# ---------------------------------------------------------------------------


#: 边力键（参考 AtomicDataDict.EDGE_FORCE_KEY）
EDGE_FORCES_KEY = "edge_forces"

# torch.compile 兼容：autograd.grad 注册进图（equitorch GradientOutput 原语
# 同款路径，19 §6 网络级 compile 强制）。torch 2.13 以
# ``trace_autograd_ops`` 配置取代 allow_in_graph。
torch._dynamo.allow_in_graph(torch.autograd.grad)
torch._dynamo.config.trace_autograd_ops = True

# compiled 二阶反向支持（19 §6）：AOTAutograd donated-buffer 优化要求
# backward(create_graph=False, retain_graph=False)，与 compiled 二阶 HVP
# 冲突（RuntimeError: ...donated buffers...）。禁用该纯内存优化（不影响
# 数值），使 compiled 前向+反向+二阶与 eager 一致（04 §2 / 19 §6）。
_functorch_config.donated_buffer = False


class ForceStressOutput(nn.Module):
    r"""将能量模型包装为力、应力和位力输出。

    对 data 字典输入输出的能量模型使用自动微分计算
    $F_i=-\partial E/\partial\mathbf{r}_i$、位移导数位力及
    $\text{stress}=-\text{virial}/|\det(\text{cell})|$。

    数学定义为

    $$
    \begin{gathered}
    \mathbf F_i=-\frac{\partial E}{\partial\mathbf r_i},\qquad\mathcal V=-\frac{\partial E}{\partial\epsilon},\qquad\sigma=-\mathcal V/V
    \end{gathered}
    $$

    字典接口

    - 必需读取 能量子模块消费的全部输入。位置分支读取 `pos`，边分支读取 `edge_vectors`。子模块结果须含 `total_energy`。
    - 条件读取 `compute_stress=True` 时消费可选 `cell`。位置与应变分支存在 `batch` 时必须提供 `ptr`。没有晶胞时 `stress` 为已声明的空张量。
    - 写入与输出 位置分支写 `forces`。应力分支还写 `virial`、`stress`，临时写 `_displacement` 并在返回前移除，返回中恢复原 `pos`、`cell`。边分支写 `edge_forces`。
    - 返回与副作用 导数路径在输入浅副本上调用子模块，返回其结果字典。`do_derivatives=False` 直接返回子模块输出。
    - 字段命名 所列为默认实际键名，经过本模块 `key_mapping` 解析后使用。 `_displacement` 是固定内部键。

    Args:
        func: 输入输出均为数据字典的能量模型。
        do_derivatives: False 时仅返回能量。
        key_mapping: 默认数据键重映射。
        stress_limit: 可选有限正应力分量上限，绝对值达到或超过上限的分量置零，
            使用 MACE 的逐分量数值保护规则。
        allow_unused: 是否对未连接的求导输入返回规范零力与零位力，默认 False
            保留严格 NequIP 契约。
        compute_stress: 是否对应变求导并返回应力与位力，False 只计算位置力，
            允许零体积晶胞。

    Shape: 形状
        位置 (N,3)、共享晶胞 (3,3) 或逐图晶胞 (B,3,3)、batch (N,) 与显式
        ptr (B+1,) 生成 forces (N,3) 及 stress/virial (B,3,3)。关闭应力时仅
        添加位置力。应力模式缺少晶胞时返回结构性空应力。预计算 edge_vectors
        选择来源 LAMMPS 的 edge_forces=+dE/dvector 推理读出，该分支输出采用
        来源要求的分离导数图。

    Note: 说明
        位置或边输入须在前向之前启用梯度。训练保留力、应力与位力图及晶胞
        连接，求值采用 create_graph=False，体积保留实际晶胞连接。导数执行内部
        启用梯度，结束后恢复调用方模式。
    """

    def __init__(
        self,
        func: nn.Module,
        do_derivatives: bool = True,
        key_mapping: Optional[dict[str, str]] = None,
        *,
        stress_limit: float | None = None,
        allow_unused: bool = False,
        compute_stress: bool = True,
    ):
        super().__init__()
        if not isinstance(compute_stress, bool):
            raise ValueError("compute_stress must be boolean")
        if stress_limit is not None and (
            isinstance(stress_limit, bool)
            or not isinstance(stress_limit, (int, float))
            or not math.isfinite(stress_limit)
            or stress_limit <= 0
        ):
            raise ValueError("stress_limit must be finite and positive")
        self.func = func
        self.do_derivatives = do_derivatives
        self.stress_limit = stress_limit
        self.allow_unused = allow_unused
        self.compute_stress = compute_stress
        self._keys = _resolve_keys(
            key_mapping,
            {
                "pos": POSITIONS_KEY,
                "cell": CELL_KEY,
                "batch": BATCH_KEY,
                "ptr": PTR_KEY,
                "total_energy": TOTAL_ENERGY_KEY,
                "forces": FORCES_KEY,
                "stress": STRESS_KEY,
                "virial": VIRIAL_KEY,
                "edge_vectors": EDGE_VECTORS_KEY,
                "edge_forces": EDGE_FORCES_KEY,
            },
        )
        # torchscript/空张量兼容（参考同名 buffer）
        self.register_buffer("_empty", torch.Tensor())

    def forward(self, data: dict) -> dict:
        r"""在启用梯度的上下文中计算能量及声明的导数输出。

        求导输入须预先启用梯度。封装恢复调用方梯度模式并保留其输入字典。
        仅能量执行遵循调用方原有梯度模式。
        """
        if not self.do_derivatives:
            return self.func(data)
        with torch.enable_grad():
            return self._derivatives(dict(data))

    def _derivatives(self, data):
        if self._keys["edge_vectors"] in data:
            vectors = data[self._keys["edge_vectors"]]
            if not vectors.requires_grad:
                raise ValueError(
                    "Edge derivative input must require gradients before forward"
                )
            result = self.func(data)
            (gradient,) = scalar_gradients(
                result[self._keys["total_energy"]],
                (vectors,),
                create_graph=False,
                retain_graph=True,
            )
            result[self._keys["edge_forces"]] = gradient
            return result

        pos = data[self._keys["pos"]]
        if not pos.requires_grad:
            raise ValueError(
                "Position derivative input must require gradients before forward"
            )
        if not self.compute_stress:
            result = self.func(data)
            (gradient,) = scalar_gradients(
                result[self._keys["total_energy"]], (pos,),
                create_graph=self.training, retain_graph=True, allow_unused=self.allow_unused,
            )
            result[self._keys["forces"]] = -gradient if gradient is not None else torch.zeros_like(pos)
            return result
        batched = self._keys["batch"] in data
        if batched:
            if self._keys["ptr"] not in data:
                raise ValueError(
                    "Batched force/stress input requires explicit ptr metadata"
                )
            num_batch = data[self._keys["ptr"]].shape[0] - 1
            batch = data[self._keys["batch"]]
        else:
            num_batch, batch = 1, None
        has_cell = self._keys["cell"] in data
        if has_cell:
            original_cell = data[self._keys["cell"]]
            cell = original_cell.reshape(-1, 3, 3)
            if cell.shape[0] not in (1, num_batch):
                raise ValueError(
                    "Cell count must be one shared cell or one cell per graph"
                )
            cell = cell.expand(num_batch, 3, 3)
            volume = torch.linalg.det(cell).abs().reshape(num_batch, 1, 1)
            torch._assert_async(
                torch.all(torch.isfinite(volume) & (volume > 0)),
                "Stress readout requires finite nonzero cell volume",
            )
        displacement = pos.new_zeros(num_batch, 3, 3) * (pos.sum() * 0.0)
        strained_pos, strained_cell = apply_graph_strain(
            pos, displacement, batch, cell=cell if has_cell else None
        )
        data["_displacement"] = displacement
        data[self._keys["pos"]] = strained_pos
        if has_cell:
            data[self._keys["cell"]] = strained_cell
        result = self.func(data)
        position_gradient, strain_gradient = scalar_gradients(
            result[self._keys["total_energy"]],
            (pos, displacement),
            create_graph=self.training,
            retain_graph=True,
            allow_unused=self.allow_unused,
        )
        if position_gradient is None:
            position_gradient = torch.zeros_like(pos)
        # An unused strain has a structural zero stress, including when cell
        # is live. Dividing that zero by volume would invent a cell AD edge.
        strain_unused = strain_gradient is None
        if strain_gradient is None:
            strain_gradient = torch.zeros_like(displacement)
        result[self._keys["forces"]] = -position_gradient
        result[self._keys["virial"]] = -strain_gradient
        result[self._keys["stress"]] = (
            (strain_gradient if strain_unused else strain_gradient / volume)
            if has_cell
            else self._empty
        )
        if has_cell and self.stress_limit is not None:
            stress = result[self._keys["stress"]]
            result[self._keys["stress"]] = torch.where(
                stress.abs() < self.stress_limit, stress, torch.zeros_like(stress)
            )
        result[self._keys["pos"]] = pos
        if has_cell:
            result[self._keys["cell"]] = original_cell
        result.pop("_displacement", None)
        return result
