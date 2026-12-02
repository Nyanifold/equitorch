"""带显式基与参数契约的对称多项式缩并。"""

from __future__ import annotations

import math
import torch
from torch import nn

from ._parameters import FixedParameter
from ._execution import RebuildableExecution
from ._contraction_program import BasisContractionProgram
from ._indexing import gather_axis

from ..irreps import Irreps, IrrepsLayout, ChanneledIrreps
from ..irreps.contraction import ContractionPlan


class _ContractionExecution(RebuildableExecution):
    def __init__(self, plan):
        super().__init__()
        self.plan = plan
        self.polynomial = plan.build_polynomial()
        self.register_buffer("anchor", torch.empty(0), persistent=False)
        self._build_execution()

    execution_members = ("operation", "inference_operation")

    def _build_execution(self):
        import cuequivariance_torch as cuet

        dtype = torch.float64 if self.anchor.dtype == torch.float64 else torch.float32
        self.operation = BasisContractionProgram(
            self.plan, device=self.anchor.device, dtype=dtype
        )
        # uniform_1d's generated higher VJPs can leave structurally absent
        # derivative buffers unwritten (notably H_weight,weight=0). Retain its
        # fused forward only when neither reverse nor forward AD is active.
        self.inference_operation = (
            cuet.SegmentedPolynomial(
                self.polynomial, method="uniform_1d", math_dtype=dtype
            ).to(self.anchor)
            if self.anchor.is_cuda
            and self.execution_policy == "auto"
            and self.polynomial.all_same_segment_shape()
            else None
        )
        self._finalize_execution()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._build_execution()
        return self

    def forward(self, weights, features):
        if (
            self.inference_operation is not None
            and not torch.is_grad_enabled()
            and torch.autograd.forward_ad._current_level < 0
        ):
            return self.inference_operation([weights, features])[0]
        return self.operation(weights, features)


class SymmetricContraction(nn.Module):
    r"""通过构造期 ContractionPlan 缩并对称幂。

    数学定义为

    $$
    \begin{gathered}
    y_{k m c}=\sum_{\nu,\alpha}w_{k\nu\alpha c}\!\sum_{a_1\cdots a_\nu}U^{k m,\nu\alpha}_{a_1\cdots a_\nu}\prod_{q=1}^{\nu}x_{a_q c}
    \end{gathered}
    $$

    nu 是多项式次数，alpha 枚举声明基中的耦合路径。nu=0 给出常量项。外部权重与内部权重使用相同的路径坐标。

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 基础表示或显式带通道表示。
        irreps_out (Irreps | ChanneledIrreps | str | tuple): 包含独立副本的完整输出基础存储。
        correlation (int | dict): 最大多项式次数或逐输出标签字典，零表示常数项。
        internal_weights (bool): 是否持有独立活跃参数坐标和固定非活跃状态。
        basis_order (typing.Sequence[tuple[int, int | None]] | None): 定义耦合基的输入块标签顺序。
        basis_mode (str): per_irrep、joint 约简基或 recursive 未约简基。

    Shape: 形状
        输入始终采用 (...,D_in,C) 显式系数与通道轴。权重为 (...,weight_numel)，
        支持共享或前导轴广播。内部非活跃坐标保持固定，外部权重生产者通过
        ContractionWeights 声明可训练性。输出为 (...,D_out,C)，保留不可达的零输出块。

    Attributes:
        plan: 公开的基底及次数、输出副本权重分段规范。
        weight_numel: 包括活跃及非活跃存储的逻辑权重坐标数。
        weights: 内部活跃可训练坐标或 None。
        frozen_weights: 内部非活跃固定坐标或 None。
        active_irreps: 实际可达输出子空间的抽象表示，与完整输出存储分别声明。

    Note: 说明
        递归基保留声明的冗余参数路径，即使相同输入多项式使其抵消。
        segment.active 记录原始基活跃性，polynomial_active 决定输出可达性。
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        correlation,
        internal_weights=True,
        basis_order=None,
        *,
        basis_mode="per_irrep",
    ):
        super().__init__()
        if isinstance(irreps_in, tuple):
            irreps_in = ChanneledIrreps(*irreps_in)
        declaration = IrrepsLayout(irreps_in)
        self.C = declaration.channels
        self.input_layout = IrrepsLayout(ChanneledIrreps(declaration.irreps, self.C))
        if isinstance(irreps_out, (ChanneledIrreps, tuple)):
            self.output_layout = IrrepsLayout(irreps_out)
            if self.output_layout.channels != self.C:
                raise ValueError("Contraction input/output channels differ")
        else:
            self.output_layout = IrrepsLayout(
                ChanneledIrreps(Irreps(irreps_out), self.C)
            )
        self.irreps_in, self.irreps_out = (
            self.input_layout.irreps,
            self.output_layout.irreps,
        )
        self.plan = ContractionPlan(
            self.irreps_in,
            self.irreps_out,
            correlation,
            channels=self.C,
            basis_order=basis_order,
            basis_mode=basis_mode,
        )
        self.correlation = self.plan.correlation
        self.weight_numel = self.plan.weight_numel
        self.num_paths = self.plan.num_paths
        self.active_irreps = self.plan.active_irreps
        self.internal_weights = internal_weights
        active = len(self.plan.trainable_indices)
        fixed = len(self.plan.frozen_indices)
        self.register_parameter(
            "weights",
            nn.Parameter(torch.empty(active)) if internal_weights and active else None,
        )
        self.register_parameter(
            "frozen_weights",
            FixedParameter(torch.zeros(fixed)) if internal_weights and fixed else None,
        )
        if self.weights is not None:
            nn.init.uniform_(self.weights, -0.5, 0.5)
        combined = self.plan.trainable_indices + self.plan.frozen_indices
        inverse = [0] * self.weight_numel
        for source, target in enumerate(combined):
            inverse[target] = source
        self.register_buffer(
            "weight_permutation",
            torch.tensor(inverse, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "input_permutation",
            torch.tensor(self.plan.input_permutation, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "output_permutation",
            torch.tensor(self.plan.output_permutation, dtype=torch.long),
            persistent=False,
        )
        self.execution = (
            _ContractionExecution(self.plan) if self.active_irreps else None
        )

    @property
    def basis_input_order(self):
        r"""返回实际耦合输入块顺序。"""
        return self.plan.basis_input_order

    def forward(self, x, weight=None):
        r"""按声明的存储应用共享或可广播外部权重。"""
        if x.ndim < 2 or tuple(x.shape[-2:]) != (self.irreps_in.dim, self.C):
            raise ValueError("Invalid contraction coefficient/channel shape")
        prefix = x.shape[:-2]
        if weight is None:
            if not self.internal_weights:
                raise ValueError("Weights required when internal_weights=False")
            parts = [
                part for part in (self.weights, self.frozen_weights) if part is not None
            ]
            weight = (
                gather_axis(torch.cat(parts), self.weight_permutation, dim=-1)
                if parts
                else x.new_empty(0)
            )
        if weight.ndim < 1 or weight.shape[-1] != self.weight_numel:
            raise ValueError("Contraction weight dimension mismatch")
        axes = weight.shape[:-1]
        if len(axes) > len(prefix) or any(
            a not in (1, b) for a, b in zip(reversed(axes), reversed(prefix))
        ):
            raise ValueError(
                "Weight leading axes cannot expand contraction sample/focus shape"
            )
        if self.execution is None:
            return (
                x.new_zeros((*prefix, self.irreps_out.dim, self.C))
                + x.square().sum(dim=(-2, -1), keepdim=True) * 0
                + weight.square().sum() * 0
            )
        N = math.prod(prefix)
        weights = weight.expand(*prefix, self.weight_numel).reshape(
            N, self.weight_numel
        )
        features = gather_axis(x, self.input_permutation, dim=-2).reshape(
            N, self.irreps_in.dim * self.C
        )
        out = self.execution(weights, features).reshape(
            *prefix, self.irreps_out.dim, self.C
        )
        return gather_axis(out, self.output_permutation, dim=-2)
