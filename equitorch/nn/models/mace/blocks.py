r"""MACE 的类型嵌入、径向、标量读出与多体产品组合。

参考实现为 [blocks.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/blocks.py) 和 [gate.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/modules/gate.py)。模块连接
逐表示线性、径向基与包络、标量激活及条件对称缩并。特征采用规范扁平
(m,基础副本,独立通道) 存储，各类声明自己的输入输出轴和参数。
"""

from __future__ import annotations

from .radial import AgnesiTransform, SoftTransform

from typing import Callable, Optional

import torch
import torch.nn as nn

from ....irreps.o3 import Irrep, Irreps
from ....irreps import ChanneledIrreps, IrrepsReshape, IrrepsOrderPlan
from ....core.activations import Gate
from ....core._indexing import gather_axis
from ....core.radials import PolynomialCutoff, RadialBasis
from ....core.symmetric_contraction import SymmetricContraction
from ....core.linears import PerIrrepLinear
from ....core.normalized_activation import NormalizedActivation
from ...scalar_network import sampled_second_moment_scale
from ...readouts.scaling import ScalarScaleShift, scale_shift


class ScaleShiftBlock(ScalarScaleShift):
    r"""通过共享标量运算应用 MACE 逐头仿射缓冲区。

    数学定义为

    $$
    \begin{gathered}
    y_i=s_{h_i}x_i+b_{h_i}
    \end{gathered}
    $$

    Args:
        scale (float | typing.Sequence[float] | torch.Tensor): 标量或逐头缩放，保留为实际缓冲区。
        shift (float | typing.Sequence[float] | torch.Tensor): 标量或逐头偏移，独立于原子基线能量。

    Shape: 形状
        节点标量交互能量 (N,) 与选定头 (N,) 生成 (N,) 输出。
    """

    def __init__(self, scale, shift):
        super().__init__(
            torch.tensor(scale, dtype=torch.get_default_dtype()),
            torch.tensor(shift, dtype=torch.get_default_dtype()),
            scale_mode="indexed",
            shift_mode="indexed",
        )


# ---------------------------------------------------------------------------
# 节点嵌入（C20：one-hot → Linear 组合）
# ---------------------------------------------------------------------------


class LinearNodeEmbeddingBlock(nn.Module):
    r"""one-hot 节点属性 → 标量特征（MACE `LinearNodeEmbeddingBlock` 同构）。

    参考：`o3.Linear(node_attr_irreps, node_feats_irreps)` —— 密集线性
    查表（one-hot × 权重）。equitorch 侧：`PerIrrepLinear(channel_normalize=True)`。

    数学定义为

    $$
    \begin{gathered}
    h_i=W\operatorname{onehot}(z_i)
    \end{gathered}
    $$

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 输入 irreps（`num_elements x 0e` one-hot）。
        irreps_out (Irreps | ChanneledIrreps | str | tuple): 输出 irreps（`C0 x 0e` 标量）。
    """

    def __init__(self, irreps_in, irreps_out):
        super().__init__()
        self.linear = PerIrrepLinear(
            irreps_in, irreps_out, bias=False, channel_normalize=True
        )

    def forward(self, node_attrs: torch.Tensor) -> torch.Tensor:
        """one-hot 节点属性 → 标量特征。"""
        return self.linear(node_attrs)


# ---------------------------------------------------------------------------
# 读出头
# ---------------------------------------------------------------------------


class LinearReadoutBlock(nn.Module):
    r"""线性读出头（MACE `LinearReadoutBlock` 同构）。

    `o3.Linear(irreps_in → len(heads) x 0e)`：输出逐 head 标量能量。

    数学定义为

    $$
    \begin{gathered}
    e_i=L(x_i)
    \end{gathered}
    $$

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 输入 irreps。
        irrep_out (Irreps | str): 输出 irreps（默认 `1x0e`）。
    """

    def __init__(self, irreps_in, irrep_out="1x0e"):
        super().__init__()
        self.linear = PerIrrepLinear(
            irreps_in, Irreps(irrep_out), bias=False, channel_normalize=True
        )

    def forward(
        self, x: torch.Tensor, heads: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """读出头前向。"""
        return self.linear(x)


class NonLinearReadoutBlock(nn.Module):
    r"""非线性读出头（Mace `NonLinearReadoutBlock` 同构）。

    结构：`linear_1`（hidden → MLP_irreps）→ 缩放激活（`act·cst`）→
    `linear_2`（MLP_irreps → `len(heads) x 0e`）。

    数学定义为

    $$
    \begin{gathered}
    e_i=L_2\!\left(M_{h_i}\odot\phi(L_1x_i)\right)
    \end{gathered}
    $$

    多头且传入 heads 时 M 是头 one-hot 广播掩码，其余调用使用全部隐藏值。

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 输入 irreps。
        MLP_irreps (Irreps | str): 隐藏标量 irreps（参考要求纯标量块）。
        gate: 激活函数（`torch.nn.functional.silu`）。
        irrep_out (Irreps | str): 输出 irreps。
        num_heads: 输出 head 数。
    """

    def __init__(
        self,
        irreps_in,
        MLP_irreps,
        gate: Optional[Callable],
        irrep_out="1x0e",
        num_heads: int = 1,
    ):
        super().__init__()
        self.hidden_irreps = Irreps(MLP_irreps)
        if (
            isinstance(num_heads, bool)
            or not isinstance(num_heads, int)
            or num_heads < 1
        ):
            raise ValueError("num_heads must be a positive integer")
        self.num_heads = num_heads
        self.hidden_per_head = self.hidden_irreps.dim // num_heads
        self.linear_1 = PerIrrepLinear(
            irreps_in, self.hidden_irreps, bias=False, channel_normalize=True
        )
        self.non_linearity = NormalizedActivation(
            gate if gate is not None else torch.nn.functional.silu,
            mode="second_moment",
            n_samples=1_000_000,
            seed=0,
        )
        self.linear_2 = PerIrrepLinear(
            self.hidden_irreps, Irreps(irrep_out), bias=False, channel_normalize=True
        )

    def forward(
        self, x: torch.Tensor, heads: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """读出头前向（`linear_1 → act → linear_2`）。"""
        x = self.non_linearity(self.linear_1(x))
        if self.num_heads > 1 and heads is not None:
            mask = torch.nn.functional.one_hot(heads, self.num_heads).to(x)
            x = scale_shift(
                x.unflatten(-1, (self.num_heads, self.hidden_per_head)),
                scale=mask[:, :, None],
            ).reshape_as(x)
        return self.linear_2(x)


class AtomicEnergiesBlock(nn.Module):
    r"""原子能量表（MACE `AtomicEnergiesBlock` 同构）。

    buffer `atomic_energies` `[n_heads, n_elements]`；前向 one-hot
    查表（matmul）→ `(..., n_heads)`。

    数学定义为

    $$
    \begin{gathered}
    e_{ih}=\sum_z a_{iz}E_{hz}
    \end{gathered}
    $$

    Args:
        atomic_energies (torch.Tensor | numpy.ndarray | typing.Sequence): `np.ndarray` / `torch.Tensor` `[H,E]`，单 head 可为 `[E]`。
    """

    atomic_energies: torch.Tensor

    def __init__(self, atomic_energies):
        super().__init__()
        self.register_buffer(
            "atomic_energies",
            torch.as_tensor(atomic_energies, dtype=torch.get_default_dtype()),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """one-hot `(..., E)` → `(..., H)` 原子能量。"""
        energies = torch.atleast_2d(self.atomic_energies).T.to(
            dtype=x.dtype, device=x.device
        )
        return torch.matmul(x, energies)


# ---------------------------------------------------------------------------
# 径向嵌入（C15 + C16 组合）
# ---------------------------------------------------------------------------


class RadialEmbeddingBlock(nn.Module):
    r"""径向嵌入（MACE `RadialEmbeddingBlock` 同构）。

    `edge_feats = Bessel(edge_lengths) · PolynomialCutoff(edge_lengths)`；
    同时返回 `cutoff`（(E, 1)，供 interaction 层乘入 TP 权重）。

    数学定义为

    $$
    \begin{gathered}
    R_e=B(T(r_e,z_s,z_t)),\qquad c_e=f_{\rm cutoff}(r_e)
    \end{gathered}
    $$

    apply_cutoff=True 时返回 c_e R_e，并将独立 cutoff 输出置空。

    Args:
        r_max: 截断半径。
        num_bessel: Bessel 基函数数。
        num_polynomial_cutoff: 截断多项式阶数 p。
        radial_type: `'bessel'`（默认，也支持 `'gaussian'` / `'chebyshev'`）。
        distance_transform: `'None'` / `'Agnesi'` / `'Soft'`。
        apply_cutoff: 是否乘截断。
    """

    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        radial_type: str = "bessel",
        distance_transform: str = "None",
        apply_cutoff: bool = True,
    ):
        super().__init__()
        if radial_type == "bessel":
            self.bessel_fn = RadialBasis(
                num_basis=num_bessel,
                r_cut=r_max,
                kind="bessel_sin",
                trainable=False,
                zero_policy="undefined",
            )
        elif radial_type == "gaussian":
            self.bessel_fn = RadialBasis(
                num_basis=num_bessel,
                r_cut=r_max,
                kind="gaussian",
                trainable=False,
                gaussian_width=r_max / max(num_bessel - 1, 1),
            )
        elif radial_type == "chebyshev":
            self.bessel_fn = RadialBasis(
                num_basis=num_bessel,
                r_cut=r_max,
                kind="chebyshev",
                trainable=False,
                input_scale=1.0,
                input_shift=0.0,
                order_start=1,
            )
        else:
            raise ValueError(f"Unknown radial_type: {radial_type}")
        self.radial_type = radial_type
        if distance_transform == "Agnesi":
            self.distance_transform = AgnesiTransform()
        elif distance_transform == "Soft":
            self.distance_transform = SoftTransform()
        elif distance_transform != "None":
            raise ValueError(f"Unknown distance_transform: {distance_transform}")
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff)
        self.out_dim = num_bessel
        self.apply_cutoff = apply_cutoff

    def forward(
        self,
        edge_lengths: torch.Tensor,  # (E, 1)
        node_attrs: torch.Tensor,
        edge_index: torch.Tensor,
        atomic_numbers: torch.Tensor,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """径向特征 `(E, num_basis)` + 截断 `(E, 1)`。

        与参考一致：`apply_cutoff=True` 时 cutoff 乘入径向特征且返回
        `None`（交互消费已乘包络的特征）；`False` 时返回原始径向 + cutoff。
        """
        r = edge_lengths.squeeze(-1)
        # CutoffEnvelope 为纯权重函数（2026-08-11）：env(r) 标量→标量
        cutoff = self.cutoff_fn(r).unsqueeze(-1)  # (E, 1)
        if hasattr(self, "distance_transform"):
            r = self.distance_transform(
                r.unsqueeze(-1), node_attrs, edge_index, atomic_numbers
            ).squeeze(-1)
        radial = self.bessel_fn(r)
        if self.radial_type == "chebyshev":
            # The reference torch.special kernel has no autograd registration.
            # Its detached basis still multiplies the differentiable cutoff.
            radial = radial.detach()
        if self.apply_cutoff:
            return radial * cutoff, None
        return radial, cutoff


# ---------------------------------------------------------------------------
# 门控非线性（C10 组合）
# ---------------------------------------------------------------------------


class GatedEquivariantBlock(nn.Module):
    r"""组合 MACE 标量激活与共享不变标量门。

    数学定义为

    $$
    \begin{gathered}
    y=\phi_s(s)\oplus\bigoplus_a[\phi_g(g_a)x_a]
    \end{gathered}
    $$

    Args:
        irreps_scalars (Irreps | str | typing.Iterable): 有序标量特征块。
        act_scalars (typing.Sequence[Callable | None]): 来源标量激活，首项作用于全部
            标量值，与 MACE 一致。
        irreps_gates (Irreps | str | typing.Iterable): 有序 O(3) 偶标量或 SO(3) 标量门。
        act_gates (typing.Sequence[Callable | None]): 来源门激活，首项作用于全部门，
            None 保留原值。
        irreps_gated (Irreps | str | typing.Iterable): 有序受门控特征块。

    Shape: 形状
        规范扁平输入为 (...,dim(irreps_in))，输出为 (...,dim(irreps_out))。
        合并平凡块内门先于标量特征，基础副本保留实际原始来源信息。

    Attributes:
        input_order_plan: 规范输入到原始门、标量及特征分组的计划。
        gated_order_plan: 原始受门控块与副本区间。
        output_order_plan: 原始激活输出到规范表示的计划。
        gates: 各实际受门控块使用的共享纯 Gate。

    Note: 说明
        标量输出宇称遵循来源激活声明。来源声明与共享前向激活不同的配置需
        单独验证物理变换规律。
    """

    def __init__(self, irreps_scalars, act_scalars, irreps_gates, act_gates, irreps_gated):
        super().__init__()
        scalar_plan, gate_plan, self.gated_order_plan = (
            IrrepsOrderPlan.from_spec(value)
            if str(value).strip()
            else IrrepsOrderPlan([])
            for value in (irreps_scalars, irreps_gates, irreps_gated)
        )
        scalar_blocks = scalar_plan.blocks
        gate_blocks = gate_plan.blocks
        gated_blocks = self.gated_order_plan.blocks
        if any(ir.l != 0 for _, ir in scalar_blocks):
            raise ValueError("Scalar features must have l=0")
        if any(ir.l != 0 or ir.p not in (1, None) for _, ir in gate_blocks):
            raise ValueError("Gate scalars must be even O(3) or SO(3) scalars")
        if gate_plan.layout.num_copies != self.gated_order_plan.layout.num_copies:
            raise ValueError("Gate count must equal the gated representation copy count")
        act_scalars, act_gates = list(act_scalars), list(act_gates)
        if len(act_scalars) == 1 and len(scalar_blocks) > 1:
            act_scalars *= len(scalar_blocks)
        if len(act_scalars) < len(scalar_blocks):
            raise ValueError("Scalar output declarations require an activation per block")

        self.input_order_plan = IrrepsOrderPlan([
            *gate_blocks, *scalar_blocks, *gated_blocks,
        ])
        self._irreps_in = self.input_order_plan.canonical_irreps
        self._scalar_start = gate_plan.layout.dim
        self._scalar_stop = self._scalar_start + scalar_plan.layout.dim
        self._gated_slices = self.input_order_plan.source_block_slices[
            len(gate_blocks) + len(scalar_blocks):
        ]
        self._gate_slices = self.gated_order_plan.source_copy_slices
        self.gates = nn.ModuleList(
            Gate(None, Irreps([(mul, ir)])) for mul, ir in gated_blocks
        )
        scalar_activation = act_scalars[0] if act_scalars else None
        self._scalar_act = (
            NormalizedActivation(
                scalar_activation, mode="second_moment", n_samples=1_000_000, seed=0
            )
            if scalar_activation is not None else None
        )
        self._gate_act = act_gates[0] if act_gates else None
        self._gate_cst = (
            sampled_second_moment_scale(self._gate_act)
            if self._gate_act is not None else 1.0
        )
        scalar_output = self._scalar_output_blocks(scalar_blocks, act_scalars)
        self.output_order_plan = IrrepsOrderPlan([*scalar_output, *gated_blocks])
        self._irreps_out = self.output_order_plan.canonical_irreps
        self.register_buffer(
            "_input_index",
            torch.tensor(self.input_order_plan.from_canonical, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "_output_index",
            torch.tensor(self.output_order_plan.to_canonical, dtype=torch.long),
            persistent=False,
        )

    @staticmethod
    def _scalar_output_blocks(blocks, activations):
        r"""保留实际来源标量输出的宇称及未合并表示块次序。
        """
        output = []
        for (mul, ir), activation in zip(blocks, activations):
            parity = ir.p
            if activation is not None and parity == -1:
                value = torch.linspace(0, 10, 256)
                positive, negative = activation(value), activation(-value)
                if (positive - negative).abs().max() < 1e-5:
                    parity = 1
                elif (positive + negative).abs().max() < 1e-5:
                    parity = -1
                else:
                    raise ValueError("Odd scalar activation must have definite parity")
            output.append((mul, Irrep(0, parity)))
        return output

    @property
    def irreps_in(self) -> Irreps:
        r"""返回包含已消费门值的规范输入表示。"""
        return self._irreps_in

    @property
    def irreps_out(self) -> Irreps:
        r"""返回规范输出表示。"""
        return self._irreps_out

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        r"""在固定布局上应用来源标量规则与共享纯标量门。"""
        self.input_order_plan.layout.validate(features)
        raw = gather_axis(features, self._input_index, dim=-1)
        scalars = raw[..., self._scalar_start:self._scalar_stop]
        if self._scalar_act is not None:
            scalars = self._scalar_act(scalars)
        if not self.gates:
            return gather_axis(scalars, self._output_index, dim=-1)
        parts = [scalars]
        values = raw[..., :self._scalar_start]
        if self._gate_act is not None:
            values = self._gate_act(values) * self._gate_cst
        for (start, stop), (gate_start, gate_stop), gate in zip(
            self._gated_slices, self._gate_slices, self.gates
        ):
            parts.append(gate(raw[..., start:stop], values[..., gate_start:gate_stop]))
        return gather_axis(torch.cat(parts, dim=-1), self._output_index, dim=-1)


# ---------------------------------------------------------------------------
# 对称收缩乘积块（C05 组合）
# ---------------------------------------------------------------------------


class EquivariantProductBasisBlock(nn.Module):
    r"""对称收缩 + 线性（MACE `EquivariantProductBasisBlock` 同构）。

    前向：`x = SC(node_feats, sum_e node_attrs[e] * weight_table[e])` →
    `linear(x)`（+ 可选 `sc` 残差）。

    权重：`ContractionWeights` 按 degree/output-copy 分段存储
    `(num_elements, P_segment, C)`，保留各段真实冻结状态。转换读取来源
    U 基和输入顺序，执行稠密基变换及目标归一化；属性系数线性混合元素行。

    数学定义为

    $$
    \begin{gathered}
    y=L\operatorname{SymmetricContraction}(x;w(a))+\operatorname{sc},\qquad w(a)=\sum_z a_zW_z
    \end{gathered}
    $$

    Args:
        node_feats_irreps (Irreps | ChanneledIrreps | str | tuple): 输入特征 irreps（interaction 输出，均匀 C）。
        target_irreps (Irreps | ChanneledIrreps | str | tuple): 目标 irreps（hidden）。
        correlation: 相关阶。
        use_sc: 是否加残差 `sc`。
        num_elements: 元素数（权重表行数）。
        use_agnostic_product (bool): 使用单行共享权重，完全不依赖 node_attrs。
        basis_mode: per_irrep reduced 或 recursive unreduced coupling 基。
    """

    def __init__(
        self,
        node_feats_irreps,
        target_irreps,
        correlation: int,
        use_sc: bool = True,
        num_elements: Optional[int] = None,
        use_agnostic_product: bool = False,
        basis_mode: str = "per_irrep",
    ):
        super().__init__()
        self.use_agnostic_product = use_agnostic_product
        self.use_sc = use_sc
        self.symmetric_contractions = SymmetricContraction(
            irreps_in=node_feats_irreps,
            irreps_out=target_irreps,
            correlation=correlation,
            internal_weights=False,
            basis_mode=basis_mode,
        )
        self.input_reshape = IrrepsReshape(
            ChanneledIrreps(
                self.symmetric_contractions.irreps_in, self.symmetric_contractions.C
            )
        )
        self.output_reshape = IrrepsReshape(
            ChanneledIrreps(
                self.symmetric_contractions.irreps_out, self.symmetric_contractions.C
            )
        )
        self.weight_numel = self.symmetric_contractions.weight_numel
        from ...contraction import ContractionWeights, mace_trainability

        self.contraction_weights = ContractionWeights(
            self.symmetric_contractions.plan,
            1 if use_agnostic_product else num_elements,
            trainability=mace_trainability(self.symmetric_contractions.plan),
        )
        self.linear = PerIrrepLinear(
            target_irreps, target_irreps, bias=False, channel_normalize=True
        )

    def forward(
        self,
        node_feats: torch.Tensor,
        sc: Optional[torch.Tensor],
        node_attrs: Optional[torch.Tensor],
    ) -> torch.Tensor:
        r"""按属性系数混合缩并权重，投影后可选加入自连接。

        Args:
            node_feats (torch.Tensor): 扁平环境系数 (N,D_in*C)。
            sc (torch.Tensor | None): 匹配的自连接 (N,D_out*C)。
            node_attrs (torch.Tensor | None): 条件权重表的实系数 (N,num_elements)，
                类型无关模式使用共享行，可为 None。

        Returns:
            torch.Tensor: 扁平输出 (N,D_out*C)。
        """
        x3 = self.input_reshape.to_channels(node_feats)
        if not self.use_agnostic_product and node_attrs is None:
            raise ValueError("Conditional product-basis requires node_attrs")
        weight = (
            self.contraction_weights.shared()
            if self.use_agnostic_product
            else self.contraction_weights.mix(node_attrs)
        )
        x = self.symmetric_contractions(x3, weight)
        x = self.output_reshape.to_flat(x)
        x = self.linear(x)
        if self.use_sc and sc is not None:
            return x + sc
        return x
