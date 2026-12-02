r"""DeePTB-E3（SLEM / LEM）核心组件与等变读出模块。

全部等变张量沿特征末轴采用 `equitorch` 规范 `ir_mul`（块内 `(m, copy)`）布局，
所有参数、子模块与缓冲区均在 `__init__` 阶段显式注册，不硬编码 `dtype` / `device`，
且不使用会阻断 `torch.compile(fullgraph=True)` 的动态布尔索引或就地切片赋值。

对称性契约：
- `DeePTBCutoff`、`DeePTBScalarMLP`、`SeparableLayerNorm`、`DeePTBGate`、
  `DeePTBE3ElementLinear`、`DeePTBInitLayer`、`DeePTBScaleShift`、`DeePTBReadout`
  均为严格 $O(3)$ 等变/不变；
- `DeePTBSO2Linear` 为与原版 `dptb.nn.tensor_product.SO2_Linear` 保持无损权重转换与
  数值等价，在局部边系内采用无宇称 $SO(2)$ 复数混合，因此仅满足 $SO(3)$ 等变（破坏空间反演 $-I$）。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math

import torch
from torch import nn
import torch.nn.functional as F

from ....core import (
    Gate,
    IrrepsFactorize,
    O2AlignedToO3,
    O3ToO2Aligned,
    PerIrrepLinear,
    RadialBasis,
    RepresentationMatrix,
    SO2Linear,
    ScalarActivation,
    ScatterSum,
    SplitIrreps,
)
from ....core._indexing import gather_axis
from ....core.radial_functions import polynomial_cutoff
from ....core.scalar_functions import shifted_softplus
from ....irreps import Irrep, Irreps, IrrepsO2, IrrepsOrderPlan
from ...geometry import EdgeFrame
from ...routing import IrrepsRoute
from ...scalar_network import (
    ScalarLayerNorm,
    ScaledScalarLinear,
    sampled_second_moment_scale,
)
from .orbitals import OrbitalPairSpec


class _ConcatCanonicalIrreps(nn.Module):
    r"""将多个规范 `ir_mul` 表示张量拼接并重排至合并后的规范 `ir_mul` 布局。

    Args:
        irreps_list (Sequence[Irreps]): 按顺序待拼接的规范不可约表示列表。
    """

    def __init__(self, irreps_list: Sequence[Irreps]) -> None:
        super().__init__()
        raw_blocks = [(mul, ir) for irs in irreps_list for mul, ir in irs]
        plan = IrrepsOrderPlan(raw_blocks, storage="ir_mul")
        self.irreps_out = plan.canonical_irreps
        self.register_buffer(
            "perm", torch.tensor(plan.to_canonical, dtype=torch.long), persistent=False
        )

    def forward(self, *tensors: torch.Tensor) -> torch.Tensor:
        r"""沿末轴拼接并收集至规范 `ir_mul` 顺序。"""
        combined = torch.cat(tensors, dim=-1)
        return gather_axis(combined, self.perm, dim=-1)


class _RoutedPerIrrepLinear(nn.Module):
    r"""允许输出含输入缺失 `(l, p)` 块的等变线性层（缺失块经 `IrrepsRoute` 零嵌入）。

    对齐 `e3nn.o3.Linear` 在残差捷径中当 `irreps_out` 包含 `irreps_in` 未出现的宇称块
    （例如由自然宇称球谐表示升维至含双宇称隐藏表示）时的零填充行为。
    """

    def __init__(
        self,
        irreps_in: Irreps,
        irreps_out: Irreps,
        *,
        bias: bool = True,
        channel_normalize: bool = True,
    ) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        active_out = Irreps(
            [(mul, ir) for mul, ir in self.irreps_out if self.irreps_in.get_mul(ir.l, ir.p) > 0]
        )
        self.linear = PerIrrepLinear(
            self.irreps_in,
            active_out,
            bias=bias,
            channel_normalize=channel_normalize,
        )
        self.route = IrrepsRoute(active_out, self.irreps_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""应用分块线性映射并将活跃输出路由至完整 `irreps_out`。"""
        return self.route(self.linear(x))


class DeePTBCutoff(nn.Module):
    r"""DeePTB 径向截断包络（支持 `polynomial` 与分段 `cosine` 及逐物种对 `r_max`）。

    设边长为 $r$、有效截断半径为 $r_c$（单值或物种对均值 $\tfrac{1}{2}(r_{c,i}+r_{c,j})$）：
    - `polynomial`：

      $$
      f_{\text{poly}}(r) = \mathbf{1}_{r < r_c}\left[1 - \frac{(p+1)(p+2)}{2}u^p
      + p(p+2)u^{p+1} - \frac{p(p+1)}{2}u^{p+2}\right], \quad u = \frac{r}{r_c}.
      $$

    - `cosine`（起始衰减比例 $\rho \in [0, 1)$，$r_d = \rho r_c$）：

      $$
      f_{\text{cos}}(r) = \mathbf{1}_{r < r_c}\cdot\frac{1}{2}\left[
      \cos\!\left(\frac{\pi}{r_c - r_d}\bigl(\operatorname{clip}(r, r_d, r_c) - r_d\bigr)\right) + 1\right].
      $$

    Args:
        r_max (float | int | Mapping[str, float]): 全局截断半径，或化学符号到截断半径的字典。
        orbital_spec (OrbitalPairSpec | None): 当 `r_max` 为包含多种截断值的字典时必需，
            用于按物种对构建查表缓冲区。
        cutoff_type (str): `"polynomial"` 或 `"cosine"`。
        polynomial_cutoff_p (float): 多项式截断指数 $p \ge 2$。
        r_start_cos_ratio (float): 余弦截断起始衰减比例 $\rho \in [0, 1)$。

    Shape:
        - `edge_lengths`: `(E,)`
        - `bond_types`: `(E,)` int64（仅多物种不同 `r_max` 时使用）
        - Output: `(cutoff_coeffs, edge_mask)`，形状均为 `(E,)`
    """

    def __init__(
        self,
        r_max: float | int | Mapping[str, float],
        *,
        orbital_spec: OrbitalPairSpec | None = None,
        cutoff_type: str = "polynomial",
        polynomial_cutoff_p: float = 6.0,
        r_start_cos_ratio: float = 0.8,
    ) -> None:
        super().__init__()
        if cutoff_type not in ("polynomial", "cosine"):
            raise ValueError(f"Unsupported cutoff_type {cutoff_type!r}; expected 'polynomial' or 'cosine'")
        if polynomial_cutoff_p < 2.0:
            raise ValueError(f"polynomial_cutoff_p must be >= 2.0, got {polynomial_cutoff_p}")
        if not (0.0 <= r_start_cos_ratio < 1.0):
            raise ValueError(f"r_start_cos_ratio must be in [0, 1), got {r_start_cos_ratio}")

        self.cutoff_type = cutoff_type
        self.polynomial_cutoff_p = float(polynomial_cutoff_p)
        self.r_start_cos_ratio = float(r_start_cos_ratio)

        if isinstance(r_max, (int, float)) and not isinstance(r_max, bool):
            self.r_max = float(r_max)
            self.per_bond = False
            self.register_buffer("pair_r_max", None, persistent=False)
        elif isinstance(r_max, Mapping):
            if len(r_max) == 0:
                raise ValueError("r_max mapping must not be empty")
            vals = [float(v) for v in r_max.values()]
            self.r_max = max(vals)
            if len(r_max) == 1 or len(set(vals)) == 1:
                self.per_bond = False
                self.register_buffer("pair_r_max", None, persistent=False)
            else:
                if orbital_spec is None:
                    raise ValueError("orbital_spec is required when r_max is a multi-valued mapping")
                pair_vals: list[float] = []
                for bond in orbital_spec.bond_types:
                    iatom, jatom = bond.split("-")
                    if iatom not in r_max or jatom not in r_max:
                        raise KeyError(f"Species {iatom!r} or {jatom!r} missing from r_max dict")
                    pair_vals.append(0.5 * (float(r_max[iatom]) + float(r_max[jatom])))
                self.per_bond = True
                self.register_buffer(
                    "pair_r_max",
                    torch.tensor(pair_vals, dtype=torch.float64),
                    persistent=False,
                )
        else:
            raise TypeError("r_max must be float, int, or Mapping[str, float]")

        if self.r_max <= 0.0:
            raise ValueError(f"r_max must be positive, got {self.r_max}")

    def forward(
        self,
        edge_lengths: torch.Tensor,
        bond_types: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""计算各边截断包络系数与有效边布尔掩码。"""
        if self.per_bond:
            if bond_types is None:
                raise ValueError("bond_types is required for per-species r_max cutoff")
            rc = self.pair_r_max[bond_types].to(dtype=edge_lengths.dtype)
        else:
            rc = edge_lengths.new_full((), self.r_max)

        active = edge_lengths < rc
        if self.cutoff_type == "polynomial":
            u = edge_lengths / rc
            u_safe = torch.where(active, u, torch.ones_like(u))
            coeffs = polynomial_cutoff(u_safe, self.polynomial_cutoff_p)
            coeffs = torch.where(active, coeffs, torch.zeros_like(coeffs))
        else:
            r_decay = self.r_start_cos_ratio * rc
            clamped = torch.clamp(edge_lengths, min=r_decay, max=rc)
            phase = (math.pi / (rc - r_decay)) * (clamped - r_decay)
            coeffs = 0.5 * (torch.cos(phase) + 1.0)
            coeffs = torch.where(active, coeffs, torch.zeros_like(coeffs))
        return coeffs, coeffs > 0


class DeePTBScalarMLP(nn.Module):
    r"""无偏置方差缩放标量多层感知机（对齐原版 `ScalarMLPFunction`）。

    第 $0$ 层权重缩放为 $1/\sqrt{h_{\mathrm{in}}}$，第 $k > 0$ 层缩放为
    $\mathrm{cst}_{\phi}/\sqrt{h_{\mathrm{in}}}$，其中 $\mathrm{cst}_{\phi}$ 由
    `sampled_second_moment_scale` 确定。激活函数仅作用于隐藏层。

    $$
    h^{(k+1)} = \phi_k\!\left(h^{(k)}\,\frac{c_k}{\sqrt{d_k}} W^{(k)}\right),
    \qquad c_0 = 1,\quad c_{k>0} = \mathrm{cst}_\phi.
    $$

    Args:
        in_features (int): 输入标量宽度。
        latent_dimensions (Sequence[int]): 隐藏层宽度列表（可为空）。
        out_features (int): 输出标量宽度。
        nonlinearity (str | None): `"silu"`、`"ssp"` 或 `None`。
        initialization (str): `"uniform"`、`"normal"` 或 `"orthogonal"`。

    Shape:
        - Input: `(..., in_features)`
        - Output: `(..., out_features)`
    """

    def __init__(
        self,
        in_features: int,
        latent_dimensions: Sequence[int],
        out_features: int,
        *,
        nonlinearity: str | None = "silu",
        initialization: str = "uniform",
    ) -> None:
        super().__init__()
        if nonlinearity not in (None, "silu", "ssp"):
            raise ValueError(f"Unsupported nonlinearity {nonlinearity!r}")
        if initialization not in ("uniform", "normal", "orthogonal"):
            raise ValueError(f"Unsupported initialization {initialization!r}")

        act_fn = {
            None: None,
            "silu": F.silu,
            "ssp": shifted_softplus,
        }[nonlinearity]
        nonlin_const = sampled_second_moment_scale(act_fn) if act_fn is not None else 1.0

        dims = [int(in_features), *(int(d) for d in latent_dimensions), int(out_features)]
        self.in_features = dims[0]
        self.out_features = dims[-1]
        self.nonlinearity = nonlinearity
        self.initialization = initialization
        self.dims = tuple(dims)

        num_layers = len(dims) - 1
        layers: list[ScaledScalarLinear] = []
        norm_from_last = 1.0
        for idx, (h_in, h_out) in enumerate(zip(dims[:-1], dims[1:])):
            apply_act = act_fn is not None and idx < num_layers - 1
            init_mode = "normal" if initialization == "orthogonal" else initialization
            layer = ScaledScalarLinear(
                h_in,
                h_out,
                scale=norm_from_last / math.sqrt(float(h_in)),
                scale_operation="multiply",
                bias=False,
                init_mode=init_mode,
                activation=act_fn if apply_act else None,
            )
            if initialization == "orthogonal":
                nn.init.orthogonal_(layer.weight, gain=math.sqrt(max(h_in, h_out)))
            layers.append(layer)
            if apply_act:
                norm_from_last = nonlin_const
        self.layers = nn.ModuleList(layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""依次应用各方差缩放线性层与隐藏激活。"""
        out = x
        for i, layer in enumerate(self.layers):
            _ = i
            out = layer(out)
        return out


class DeePTBRadialFunction(nn.Module):
    r"""`DeePTBSO2Linear` 内部径向调制 MLP（`Linear + ScalarLayerNorm + SiLU`）。

    Args:
        channels_list (Sequence[int]): 包含输入宽度、隐藏宽度与输出宽度的通道列表（长度 $\ge 2$）。

    Shape:
        - Input: `(..., channels_list[0])`
        - Output: `(..., channels_list[-1])`
    """

    def __init__(self, channels_list: Sequence[int]) -> None:
        super().__init__()
        if len(channels_list) < 2:
            raise ValueError("channels_list must have at least input and output dimensions")
        self.channels_list = tuple(int(c) for c in channels_list)
        modules: list[nn.Module] = []
        in_ch = self.channels_list[0]
        for idx in range(1, len(self.channels_list)):
            out_ch = self.channels_list[idx]
            modules.append(nn.Linear(in_ch, out_ch, bias=True))
            in_ch = out_ch
            if idx < len(self.channels_list) - 1:
                modules.append(ScalarLayerNorm(out_ch))
                modules.append(nn.SiLU())
        self.net = nn.Sequential(*modules)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        r"""前向求值径向调制权重。"""
        return self.net(inputs)


class SeparableLayerNorm(nn.Module):
    r"""规范 `ir_mul` 布局下的可分离等变层归一化（对齐原版 `SeperableLayerNorm`）。

    对 `0e` 偶标量先减均值再除 $(\|x_{0e}-\mu_{0e}\|_2 + \epsilon)$；对所有非 `0e`
    表示（含 `0o` 伪标量与全部 $l \ge 1$ 块）按统一能量加权方差计算
    $(v + \epsilon)^{-1/2}$ 并逐副本仿射缩放。该模块严格满足 $O(3)$ 等变，并修复了原版
    `affine=False` 分支的未定义变量缺陷。

    $$
    \tilde{x}_{0e} = \gamma_{0e} \odot \frac{x_{0e} - \bar{x}_{0e}}{\|x_{0e} - \bar{x}_{0e}\|_2 + \epsilon} + \beta_{0e},
    \qquad
    \tilde{x}_{\neq 0e} = \gamma_{\neq 0e} \odot \frac{x_{\neq 0e}}{\sqrt{\sum_{k \neq 0e} w_k x_k^2 + \epsilon}}.
    $$

    Args:
        irreps (Irreps | str): 规范 $O(3)$ 不可约表示。
        eps (float): 数值稳定常数 $\epsilon$。
        affine (bool): 是否学习逐副本缩放 `affine_weight` 与 `0e` 偏置 `affine_bias`。
        normalization (str): `"component"` 或 `"norm"`。
        std_balance_degrees (bool): `normalization="component"` 且 $l_{\max} > 0$ 时是否按
            角动量块均衡加权方差。

    Shape:
        - Input: `(N, irreps.dim)`
        - Output: `(N, irreps.dim)`
    """

    def __init__(
        self,
        irreps: Irreps | str,
        *,
        eps: float = 1e-5,
        affine: bool = True,
        normalization: str = "component",
        std_balance_degrees: bool = True,
    ) -> None:
        super().__init__()
        if normalization not in ("component", "norm"):
            raise ValueError(f"Unsupported normalization {normalization!r}")
        self.irreps = Irreps(irreps)
        if len(self.irreps) > 0 and not self.irreps.has_parity:
            raise ValueError("SeparableLayerNorm requires O(3) irreps with parity")
        self.eps = float(eps)
        self.affine = bool(affine)
        self.normalization = normalization
        self.std_balance_degrees = bool(std_balance_degrees)
        self.lmax = self.irreps.lmax
        self.num_scalar = self.irreps.get_mul(0, 1)
        self.num_features = sum(mul for mul, _ in self.irreps)
        self.has_rest = self.irreps.dim > self.num_scalar

        # Non-0e copy indices in canonical ir_mul layout (for broadcasting affine_weight)
        rest_copy_indices: list[int] = []
        copy_offset = self.num_scalar
        for mul, ir in self.irreps:
            if ir.l == 0 and ir.p == 1:
                continue
            for _m in range(ir.dim):
                rest_copy_indices.extend(range(copy_offset, copy_offset + mul))
            copy_offset += mul
        self.register_buffer(
            "rest_copy_indices",
            torch.tensor(rest_copy_indices, dtype=torch.long),
            persistent=False,
        )

        # Balance degree weights aligned to DeePTB norm.py lines 77-87
        num_l_gt_0_blocks = sum(1 for _, ir in self.irreps if ir.l > 0)
        if self.std_balance_degrees and num_l_gt_0_blocks > 0:
            balance_per_copy: list[float] = []
            for mul, ir in self.irreps:
                if ir.l == 0:
                    w = float(self.lmax) / float(num_l_gt_0_blocks)
                else:
                    w = (1.0 / float(ir.dim) / float(mul)) / float(num_l_gt_0_blocks)
                balance_per_copy.extend([w] * mul)
            # Expand to non-0e components in canonical ir_mul order
            rest_weights = [balance_per_copy[idx] for idx in rest_copy_indices]
            self.register_buffer(
                "rest_balance_weight",
                torch.tensor(rest_weights, dtype=torch.float64),
                persistent=False,
            )
        else:
            self.register_buffer("rest_balance_weight", None, persistent=False)

        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(1, self.num_features))
            self.affine_bias = (
                nn.Parameter(torch.zeros(1, self.num_scalar))
                if self.num_scalar > 0
                else None
            )
        else:
            self.register_parameter("affine_weight", None)
            self.register_parameter("affine_bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""执行可分离等变层归一化（无就地切片，零输入梯度安全）。"""
        parts: list[torch.Tensor] = []
        if self.num_scalar > 0:
            x0 = x[:, : self.num_scalar]
            x0_centered = x0 - x0.mean(dim=-1, keepdim=True)
            sq0 = x0_centered.pow(2).sum(dim=-1, keepdim=True)
            nz0 = sq0 > 0
            safe_sq0 = torch.where(nz0, sq0, torch.ones_like(sq0))
            norm0 = torch.where(nz0, torch.sqrt(safe_sq0), torch.zeros_like(sq0))
            scalar_inv = 1.0 / (norm0 + self.eps)
            if self.affine:
                y0 = x0_centered * (scalar_inv * self.affine_weight[:, : self.num_scalar])
                if self.affine_bias is not None:
                    y0 = y0 + self.affine_bias
            else:
                y0 = x0_centered * scalar_inv
            parts.append(y0)

        if self.has_rest:
            x_rest = x[:, self.num_scalar :]
            if self.lmax > 0:
                if self.normalization == "norm":
                    var = x_rest.pow(2).sum(dim=-1, keepdim=True)
                elif self.std_balance_degrees and self.rest_balance_weight is not None:
                    w_bal = self.rest_balance_weight.to(dtype=x.dtype)
                    var = (x_rest.pow(2) * w_bal).sum(dim=-1, keepdim=True)
                else:
                    var = x_rest.pow(2).sum(dim=-1, keepdim=True)
            else:
                if self.normalization == "norm":
                    var = x_rest.pow(2).sum(dim=-1, keepdim=True)
                else:
                    var = x_rest.pow(2).mean(dim=-1, keepdim=True)
            feat_inv = (var + self.eps).pow(-0.5)
            if self.affine:
                w_rest = gather_axis(self.affine_weight, self.rest_copy_indices, dim=-1)
                y_rest = x_rest * (feat_inv * w_rest)
            else:
                y_rest = x_rest * feat_inv
            parts.append(y_rest)

        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=-1)


class DeePTBGate(nn.Module):
    r"""DeePTB 门控激活（`0e -> silu`、`0o -> tanh`、门控 `0e -> sigmoid` 缩放 $l \ge 1$）。

    基于 `equitorch.core.SplitIrreps`、`ScalarActivation` 与 `Gate` 组合，严格保持
    $O(3)$ 等变与规范 `ir_mul` 布局。

    Args:
        irreps_out (Irreps | str): 门控输出的目标规范 $O(3)$ 表示。

    Attributes:
        irreps_in (Irreps): 含附加 `0e` 门控副本的规范输入表示。
        irreps_out (Irreps): 目标输出表示。
    """

    def __init__(self, irreps_out: Irreps | str) -> None:
        super().__init__()
        self.irreps_out = Irreps(irreps_out)
        if not self.irreps_out.has_parity:
            raise ValueError("DeePTBGate requires O(3) irreps with parity")

        self.num_scalar_0e = self.irreps_out.get_mul(0, 1)
        self.num_scalar_0o = self.irreps_out.get_mul(0, -1)
        self.irreps_gated = Irreps(
            [(mul, ir) for mul, ir in self.irreps_out if ir.l > 0]
        )
        self.num_gates = sum(mul for mul, _ in self.irreps_gated)

        in_blocks: list[tuple[int, Irrep]] = []
        total_0e = self.num_scalar_0e + self.num_gates
        if total_0e > 0:
            in_blocks.append((total_0e, Irrep(0, 1)))
        if self.num_scalar_0o > 0:
            in_blocks.append((self.num_scalar_0o, Irrep(0, -1)))
        in_blocks.extend(list(self.irreps_gated))
        self.irreps_in = Irreps(in_blocks)

        split_counts: list[int] = []
        if total_0e > 0:
            split_counts.append(1)
        if self.num_scalar_0o > 0:
            split_counts.append(1)
        if len(self.irreps_gated) > 0:
            split_counts.append(len(self.irreps_gated))
        self.split = SplitIrreps(self.irreps_in, split_counts)

        self.act_0e = (
            ScalarActivation(F.silu, scale=sampled_second_moment_scale(F.silu))
            if self.num_scalar_0e > 0
            else None
        )
        self.act_0o = (
            ScalarActivation(torch.tanh, scale=sampled_second_moment_scale(torch.tanh))
            if self.num_scalar_0o > 0
            else None
        )
        self.gate = (
            Gate(
                act_gates=ScalarActivation(
                    torch.sigmoid, scale=sampled_second_moment_scale(torch.sigmoid)
                ),
                irreps_gated=self.irreps_gated,
            )
            if self.num_gates > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        r"""按声明块拆分并应用标量激活与 $l \ge 1$ 门控。"""
        chunks = list(self.split(x))
        cursor = 0
        out_parts: list[torch.Tensor] = []
        gates: torch.Tensor | None = None

        if self.num_scalar_0e + self.num_gates > 0:
            chunk_0e = chunks[cursor]
            cursor += 1
            if self.num_scalar_0e > 0 and self.num_gates > 0:
                s0e, gates = chunk_0e.split([self.num_scalar_0e, self.num_gates], dim=-1)
                out_parts.append(self.act_0e(s0e))
            elif self.num_scalar_0e > 0:
                out_parts.append(self.act_0e(chunk_0e))
            else:
                gates = chunk_0e

        if self.num_scalar_0o > 0:
            chunk_0o = chunks[cursor]
            cursor += 1
            out_parts.append(self.act_0o(chunk_0o))

        if self.gate is not None:
            chunk_gated = chunks[cursor]
            assert gates is not None
            out_parts.append(self.gate(chunk_gated, gates))

        if len(out_parts) == 1:
            return out_parts[0]
        return torch.cat(out_parts, dim=-1)


class DeePTBE3ElementLinear(nn.Module):
    r"""基于动态标量权重的逐副本缩放与 `0e` 偏移（对齐原版 `E3ElementLinear`）。

    $$
    y^{l,p}_{a m} = s^{l,p}_a x^{l,p}_{a m} + \mathbf{1}_{l=0,\, p=+1}\, b_a.
    $$

    内部复用 `equitorch.core.Gate(act_gates=None)` 缩放全部分量，并通过无就地拼接对
    `0e` 块施加偏移，确保高阶自动微分与 `torch.compile(fullgraph=True)` 稳定。

    Args:
        irreps_in (Irreps | str): 规范 $O(3)$ 不可约表示。

    Shape:
        - `x`: `(N, irreps_in.dim)`
        - `weights`: `(N, num_scales + num_shifts)` 或 `(N, num_scales)`
        - Output: `(N, irreps_in.dim)`
    """

    def __init__(self, irreps_in: Irreps | str) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.num_scales = sum(mul for mul, _ in self.irreps_in)
        self.num_shifts = self.irreps_in.get_mul(0, 1)
        self.weight_numel = self.num_scales + self.num_shifts
        self.scaler = Gate(act_gates=None, irreps_gated=self.irreps_in)

    def forward(
        self, x: torch.Tensor, weights: torch.Tensor | None = None
    ) -> torch.Tensor:
        r"""应用外部动态缩放与可选 `0e` 偏移。"""
        if weights is None:
            return x
        scales = weights[:, : self.num_scales]
        out = self.scaler(x, scales)
        if self.num_shifts > 0 and weights.shape[-1] > self.num_scales:
            shifts = weights[:, self.num_scales : self.num_scales + self.num_shifts]
            if self.irreps_in.dim == self.num_shifts:
                return out + shifts
            return torch.cat((out[:, : self.num_shifts] + shifts, out[:, self.num_shifts :]), dim=-1)
        return out


class DeePTBEdgeFrame(nn.Module):
    r"""为 `DeePTBSO2Linear` 预计算欧拉对齐边局部坐标架与逐阶 Wigner-$D$ 矩阵。

    采用 `EdgeFrame(reference="euler", roll_mode="fixed", inverse_rescale=False)`，
    其正向矩阵 $D_{\mathrm{fwd}}^l = D^l(R_y(-\theta)R_z(-\phi))$ 将边方向对齐至局部 $+Z$，
    逆向矩阵 $D_{\mathrm{inv}}^l = (D_{\mathrm{fwd}}^l)^{\mathsf T}$ 与原版 DeePTB
    `batch_wigner_D(l_max, alpha, beta, 0)` 在 $l = 0\dots 8$ 上精确一致。

    Args:
        l_max (int): 最高角动量阶数 $L_{\max}$。

    Shape:
        - Input `edge_vectors`: `(E, 3)` 笛卡尔边向量（从中心指向邻居）。
        - Output: `(d_fwd_by_l, d_inv_by_l)`，两列表各含 $L_{\max}+1$ 个 `(E, 2l+1, 2l+1)` 张量。
    """

    def __init__(self, l_max: int) -> None:
        super().__init__()
        self.l_max = int(l_max)
        irreps = Irreps.spherical(self.l_max)
        self.rep_matrix = RepresentationMatrix(irreps)
        self.edge_frame = EdgeFrame(
            irreps,
            mmax=self.l_max,
            reference="euler",
            roll_mode="fixed",
            inverse_rescale=False,
            matrix_format="packed",
        )
        self._block_sizes = tuple((2 * l_val + 1) ** 2 for l_val in range(self.l_max + 1))

    def forward(
        self, edge_vectors: torch.Tensor
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        r"""一次计算 $l = 0 \dots L_{\max}$ 的正、逆 Wigner-$D$ 矩阵块。"""
        d_fwd_flat, d_inv_flat = self.edge_frame(edge_vectors, self.rep_matrix.calculator)
        fwd_chunks = d_fwd_flat.split(self._block_sizes, dim=-1)
        inv_chunks = d_inv_flat.split(self._block_sizes, dim=-1)
        e_count = edge_vectors.shape[0]
        d_fwd_by_l = [
            chunk.reshape(e_count, 2 * l_val + 1, 2 * l_val + 1)
            for l_val, chunk in enumerate(fwd_chunks)
        ]
        d_inv_by_l = [
            chunk.reshape(e_count, 2 * l_val + 1, 2 * l_val + 1)
            for l_val, chunk in enumerate(inv_chunks)
        ]
        return d_fwd_by_l, d_inv_by_l


class DeePTBSO2Linear(nn.Module):
    r"""边对齐局部无宇称 $SO(2)$ 复数线性混合层（对齐原版 `SO2_Linear`）。

    先用边对齐 Wigner-$D$ 将输入特征旋入局部 $+Z$ 边系并重排为无宇称 $SO(2)$
    频率块（`O3ToO2Aligned(..., o2=False)`），再执行 `SO2Linear(mixing="complex", bias=True)`
    与可选前置/后置径向调制，最后逆旋转回全局表示（`O2AlignedToO3(..., o2=False)`）。

    $$
    \tilde{x} = P_{M} D(R_e) x,
    \qquad
    \tilde{y} = \begin{cases}
    \operatorname{SO2Linear}\bigl(w_{\mathrm{rad}}(z_e) \odot \tilde{x}\bigr), & D_{\mathrm{in}} \le D_{\mathrm{out}}, \\
    w_{\mathrm{rad}}(z_e) \odot \operatorname{SO2Linear}(\tilde{x}), & D_{\mathrm{in}} > D_{\mathrm{out}},
    \end{cases}
    \qquad
    y = D(R_e)^{\mathsf T} P_{M}^{\mathsf T} \tilde{y}.
    $$

    Args:
        irreps_in (Irreps | str): 规范 $O(3)$ 输入表示（满足 $l_{\max,\mathrm{in}} \ge l_{\max,\mathrm{out}}$）。
        irreps_out (Irreps | str): 规范 $O(3)$ 输出表示。
        radial_emb (bool): 是否启用基于边标量潜变量 `latents` 的径向调制分支。
        latent_dim (int | None): `radial_emb=True` 时的输入潜变量维度。
        radial_channels (Sequence[int] | None): 径向 MLP 的隐藏层宽度列表。
        own_edge_frame (bool): 是否自带 `DeePTBEdgeFrame`（独立调用时为 `True`，
            骨干共享边架时可设为 `False` 以避免重复缓冲区）。

    Shape:
        - `x`: `(E, irreps_in.dim)`
        - `edge_vectors`: `(E, 3)`（当 `edge_frames=None` 时必需）
        - `latents`: `(E, latent_dim)`（当 `radial_emb=True` 时必需）
        - Output: `(E, irreps_out.dim)`

    Note:
        **对称性说明**：为与原版 DeePTB-E3 保持权重和数值严格等价，本模块保留无宇称
        $SO(2)$ 复数混合（$m=0$ 跨 $s_0 = p(-1)^l$ 宇称全连接并统一加偏置；$m \ge 1$ 采用
        $\begin{pmatrix}A&-B\\B&A\end{pmatrix}$ 无 $J$-twist 复数耦合），因此本模块仅严格满足
        $SO(3)$ 旋转等变，不满足空间反演 $-I$ 下的 $O(3)$ 等变。
    """

    def __init__(
        self,
        irreps_in: Irreps | str,
        irreps_out: Irreps | str,
        *,
        radial_emb: bool = False,
        latent_dim: int | None = None,
        radial_channels: Sequence[int] | None = None,
        own_edge_frame: bool = True,
    ) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        if self.irreps_in.lmax < self.irreps_out.lmax:
            raise ValueError(
                f"DeePTBSO2Linear requires irreps_in.lmax ({self.irreps_in.lmax}) "
                f">= irreps_out.lmax ({self.irreps_out.lmax})"
            )
        self.lmax_in = max(0, self.irreps_in.lmax)
        self.lmax_out = max(0, self.irreps_out.lmax)
        self.mmax = self.lmax_out
        self.front = self.irreps_in.dim <= self.irreps_out.dim
        self.use_radial_emb = bool(radial_emb)

        self.edge_frame = DeePTBEdgeFrame(self.lmax_in) if own_edge_frame else None
        self.to_o2 = O3ToO2Aligned(
            self.irreps_in, mmax=self.mmax, matrix_format="packed", o2=False
        )
        self.from_o2 = O2AlignedToO3(
            self.irreps_out, mmax=self.lmax_out, matrix_format="packed", o2=False
        )

        so2_in = IrrepsO2(
            [
                (sum(mul for mul, ir in self.irreps_in if ir.l >= m), m)
                for m in range(self.mmax + 1)
            ]
        )
        so2_out = IrrepsO2(
            [
                (sum(mul for mul, ir in self.irreps_out if ir.l >= m), m)
                for m in range(self.lmax_out + 1)
            ]
        )
        self.so2_in = so2_in
        self.so2_out = so2_out
        self.so2_linear = SO2Linear(so2_in, so2_out, bias=True, mixing="complex")

        # Precompute radial weight expansion indices for m=0 (x1) and m>=1 (cos & sin, x2)
        if self.use_radial_emb:
            if latent_dim is None:
                raise ValueError("latent_dim must be provided when radial_emb=True")
            channels = list(radial_channels) if radial_channels is not None else [128, 128]
            if self.front:
                # DeePTB builds m_in_num over 0..lmax_in when front=True
                radial_out_dim = sum(
                    sum(mul for mul, ir in self.irreps_in if ir.l >= m)
                    for m in range(self.lmax_in + 1)
                )
                target_so2 = so2_in
            else:
                radial_out_dim = sum(
                    sum(mul for mul, ir in self.irreps_out if ir.l >= m)
                    for m in range(self.lmax_out + 1)
                )
                target_so2 = so2_out
            self.radial_out_dim = radial_out_dim
            self.radial_emb = DeePTBRadialFunction([int(latent_dim), *channels, radial_out_dim])
            expand_idx: list[int] = []
            off = 0
            for mul, ir in target_so2:
                if ir.m == 0:
                    expand_idx.extend(range(off, off + mul))
                else:
                    expand_idx.extend(range(off, off + mul))
                    expand_idx.extend(range(off, off + mul))
                off += mul
            self.register_buffer(
                "radial_expand_indices",
                torch.tensor(expand_idx, dtype=torch.long),
                persistent=False,
            )
        else:
            self.radial_out_dim = 0
            self.radial_emb = None
            self.register_buffer("radial_expand_indices", None, persistent=False)

    def _pack_frames(
        self,
        d_fwd_by_l: list[torch.Tensor],
        d_inv_by_l: list[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        e_count = d_fwd_by_l[0].shape[0]
        fwd_parts = []
        for _mul, ir in self.irreps_in:
            l_val = ir.l
            k = min(self.mmax, l_val)
            block = d_fwd_by_l[l_val][:, l_val - k : l_val + k + 1, :]
            fwd_parts.append(block.reshape(e_count, -1))
        inv_parts = []
        for _mul, ir in self.irreps_out:
            inv_parts.append(d_inv_by_l[ir.l].reshape(e_count, -1))
        return torch.cat(fwd_parts, dim=-1), torch.cat(inv_parts, dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        edge_vectors: torch.Tensor | None = None,
        latents: torch.Tensor | None = None,
        *,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]] | None = None,
    ) -> torch.Tensor:
        r"""执行局部旋转、$SO(2)$ 复数线性混合、可选径向调制与全局回升。"""
        if edge_frames is None:
            if edge_vectors is None or self.edge_frame is None:
                raise ValueError("Provide edge_frames or construct with own_edge_frame=True and pass edge_vectors")
            edge_frames = self.edge_frame(edge_vectors)
        d_fwd_by_l, d_inv_by_l = edge_frames
        d_fwd_packed, d_inv_packed = self._pack_frames(d_fwd_by_l, d_inv_by_l)

        x_local = self.to_o2(x, d_fwd_packed)
        if self.radial_emb is not None:
            if latents is None:
                raise ValueError("latents must be provided when radial_emb=True")
            rad_w = self.radial_emb(latents)
            rad_expanded = gather_axis(rad_w, self.radial_expand_indices, dim=-1)
            if self.front:
                y_local = self.so2_linear(x_local * rad_expanded)
            else:
                y_local = self.so2_linear(x_local) * rad_expanded
        else:
            y_local = self.so2_linear(x_local)
        return self.from_o2(y_local, d_inv_packed)


def _init_res_update_param(
    res_update_ratios: float | Sequence[float] | None,
) -> torch.Tensor:
    if res_update_ratios is None:
        return torch.zeros(1)
    ratio = torch.as_tensor(res_update_ratios, dtype=torch.get_default_dtype())
    if not bool((ratio > 0.0).all() and (ratio < 1.0).all()):
        raise ValueError("res_update_ratios must lie strictly in (0, 1)")
    return torch.special.logit(ratio).clamp(-6.0, 6.0)


class DeePTBInitLayer(nn.Module):
    r"""DeePTB-E3（SLEM / LEM）初始环境嵌入层。

    由 Bessel 径向基、截断包络与两体标量 MLP 生成初始边潜变量 $z_e^{(0)}$ 及
    外权球谐投影，再按中心节点聚合得到初始节点特征；`with_hidden=True`（SLEM）时
    额外构造未截断调制的隐藏边特征并应用 `SeparableLayerNorm`。该层严格满足 $O(3)$ 等变。

    Args:
        num_types (int): 独热化学编码宽度（常规为物种数，通用模式为 `95`）。
        n_radial_basis (int): 可训练 Bessel 径向基数目。
        r_max (float | int | Mapping[str, float]): 全局或逐物种截断半径。
        irreps_sh (Irreps): 自然宇称单副本球谐表示 `Irreps.spherical(lmax)`。
        orbital_spec (OrbitalPairSpec | None): 多物种字典 `r_max` 时必需的轨道规格。
        avg_num_neighbors (float | Sequence[float] | None): 邻居数归一化常数，默认 `1.0`。
        env_embed_multiplicity (int): 初始等变表示每个 $(l, p)$ 的副本数。
        two_body_latent_channels (Sequence[int]): 两体标量 MLP 隐藏宽度。
        latent_dim (int): 边标量潜变量宽度。
        r_start_cos_ratio (float): 余弦截断起始衰减比例。
        polynomial_cutoff_p (float): 多项式截断指数。
        cutoff_type (str): `"polynomial"` 或 `"cosine"`。
        with_hidden (bool): `True` 对应 SLEM（输出独立 `hidden_features`），
            `False` 对应 LEM。
    """

    def __init__(
        self,
        *,
        num_types: int,
        n_radial_basis: int,
        r_max: float | int | Mapping[str, float],
        irreps_sh: Irreps,
        orbital_spec: OrbitalPairSpec | None = None,
        avg_num_neighbors: float | Sequence[float] | None = None,
        env_embed_multiplicity: int = 32,
        two_body_latent_channels: Sequence[int] = (128, 128),
        latent_dim: int = 128,
        r_start_cos_ratio: float = 0.8,
        polynomial_cutoff_p: float = 6.0,
        cutoff_type: str = "polynomial",
        with_hidden: bool = True,
    ) -> None:
        super().__init__()
        self.num_types = int(num_types)
        self.with_hidden = bool(with_hidden)
        self.irreps_sh = Irreps(irreps_sh)
        self.irreps_out = Irreps([(int(env_embed_multiplicity), ir) for _, ir in self.irreps_sh])

        self.cutoff = DeePTBCutoff(
            r_max,
            orbital_spec=orbital_spec,
            cutoff_type=cutoff_type,
            polynomial_cutoff_p=polynomial_cutoff_p,
            r_start_cos_ratio=r_start_cos_ratio,
        )
        self.r_max = self.cutoff.r_max

        avg_val = 1.0 if avg_num_neighbors is None else avg_num_neighbors
        self.register_buffer(
            "env_sum_normalizations",
            torch.as_tensor(avg_val, dtype=torch.get_default_dtype()).rsqrt(),
        )

        self.bessel = RadialBasis(
            num_basis=int(n_radial_basis),
            r_cut=self.r_max,
            kind="bessel_sin",
            trainable=True,
            amplitude=2.0 / self.r_max,
            zero_policy="undefined",
        )
        self.two_body_latent = DeePTBScalarMLP(
            in_features=2 * self.num_types + int(n_radial_basis),
            latent_dimensions=two_body_latent_channels,
            out_features=int(latent_dim),
            nonlinearity="silu",
            initialization="uniform",
        )
        self.env_weighter = PerIrrepLinear(
            self.irreps_sh,
            self.irreps_out,
            bias=False,
            internal_weights=False,
            channel_normalize=False,
        )
        self.env_embed_mlp = DeePTBScalarMLP(
            in_features=int(latent_dim),
            latent_dimensions=(),
            out_features=self.env_weighter.weight_numel,
            nonlinearity=None,
            initialization="uniform",
        )
        self.sln_n = SeparableLayerNorm(
            self.irreps_out,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )
        self.sln_h = (
            SeparableLayerNorm(
                self.irreps_out,
                eps=1e-5,
                affine=True,
                normalization="component",
                std_balance_degrees=True,
            )
            if self.with_hidden
            else None
        )
        # Preserve reference lem.InitLayer.sln_e for lossless state_dict/parameter conversion
        self.sln_e = (
            SeparableLayerNorm(
                self.irreps_out,
                eps=1e-5,
                affine=True,
                normalization="component",
                std_balance_degrees=True,
            )
            if not self.with_hidden
            else None
        )
        self.scatter_sum = ScatterSum()

    def forward(
        self,
        edge_index: torch.Tensor,
        atom_types: torch.Tensor,
        bond_types: torch.Tensor,
        edge_sh: torch.Tensor,
        edge_lengths: torch.Tensor,
        node_one_hot: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        r"""计算初始潜变量、节点特征、边特征（及 SLEM 隐藏特征）、截断系数与边掩码。

        Note:
            `edge_index` 遵循 `equitorch` `[src, dst]` 约定：`edge_center = edge_index[1]`，
            `edge_neighbor = edge_index[0]`。
        """
        edge_neighbor = edge_index[0]
        edge_center = edge_index[1]
        num_nodes = node_one_hot.shape[0]

        edge_invariants = self.bessel(edge_lengths)
        cutoff_coeffs, edge_mask = self.cutoff(edge_lengths, bond_types)
        mask_col = edge_mask.unsqueeze(-1)

        two_body_in = torch.cat(
            (
                gather_axis(node_one_hot, edge_center, dim=0),
                gather_axis(node_one_hot, edge_neighbor, dim=0),
                edge_invariants,
            ),
            dim=-1,
        )
        new_latents = self.two_body_latent(two_body_in)
        latents = cutoff_coeffs.unsqueeze(-1) * new_latents
        latents = torch.where(mask_col, latents, torch.zeros_like(latents))

        weights_e = self.env_embed_mlp(latents)
        edge_features = self.env_weighter(edge_sh, weights_e)
        edge_features = torch.where(mask_col, edge_features, torch.zeros_like(edge_features))

        node_features = self.scatter_sum(edge_features, edge_center, num_nodes=num_nodes)
        if self.env_sum_normalizations.ndim < 1:
            norm_const = self.env_sum_normalizations.to(dtype=node_features.dtype)
        else:
            norm_const = gather_axis(
                self.env_sum_normalizations, atom_types, dim=0
            ).to(dtype=node_features.dtype).unsqueeze(-1)
        node_features = self.sln_n(node_features * norm_const)

        if self.with_hidden:
            assert self.sln_h is not None
            weights_h = self.env_embed_mlp(new_latents)
            hidden_features = self.env_weighter(edge_sh, weights_h)
            hidden_features = self.sln_h(hidden_features)
            hidden_features = torch.where(
                mask_col, hidden_features, torch.zeros_like(hidden_features)
            )
            return latents, node_features, edge_features, hidden_features, cutoff_coeffs, edge_mask

        return latents, node_features, edge_features, cutoff_coeffs, edge_mask


class DeePTBSlemUpdateHidden(nn.Module):
    r"""SLEM 隐藏边特征与标量潜变量更新子模块（对齐原版 `slem.UpdateHidden`）。"""

    def __init__(
        self,
        *,
        num_types: int,
        irreps_fea: Irreps,
        irreps_hidden_in: Irreps,
        irreps_hidden_out: Irreps,
        latent_dim: int,
        latent_channels: Sequence[int] = (128, 128),
        radial_emb: bool = False,
        radial_channels: Sequence[int] = (128, 128),
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.irreps_fea = Irreps(irreps_fea)
        self.irreps_hidden_in = Irreps(irreps_hidden_in)
        self.irreps_hidden_out = Irreps(irreps_hidden_out)
        self.res_update = bool(res_update)
        self.num_scalar_out = self.irreps_hidden_out.get_mul(0, 1)

        self.activation = DeePTBGate(self.irreps_hidden_out)
        self.ln = ScalarLayerNorm(int(latent_dim))
        self.ln_o = ScalarLayerNorm(int(latent_dim))
        self.sln = SeparableLayerNorm(
            self.irreps_hidden_in,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )
        self.concat_in = _ConcatCanonicalIrreps((self.irreps_fea, self.irreps_hidden_in))
        self.tp = DeePTBSO2Linear(
            self.concat_in.irreps_out,
            self.activation.irreps_in,
            radial_emb=radial_emb,
            latent_dim=latent_dim,
            radial_channels=radial_channels,
            own_edge_frame=False,
        )
        self.lin_post = PerIrrepLinear(
            self.activation.irreps_out,
            self.irreps_hidden_out,
            bias=True,
            channel_normalize=True,
        )
        self.linear_res = (
            _RoutedPerIrrepLinear(
                self.irreps_hidden_in,
                self.irreps_hidden_out,
                bias=True,
                channel_normalize=True,
            )
            if self.res_update
            else None
        )
        self.latents = DeePTBScalarMLP(
            in_features=int(latent_dim) + self.num_scalar_out + 2 * int(num_types),
            latent_dimensions=latent_channels,
            out_features=int(latent_dim),
            nonlinearity="silu",
            initialization="uniform",
        )
        self.hid_weighter = DeePTBE3ElementLinear(self.irreps_hidden_out)
        self.hid_embed_mlps = DeePTBScalarMLP(
            in_features=int(latent_dim),
            latent_dimensions=(),
            out_features=self.hid_weighter.weight_numel,
            nonlinearity="silu",
            initialization="normal",
        )
        res_param = _init_res_update_param(res_update_ratios)
        if res_update_ratios_learnable:
            self._res_update_params = nn.Parameter(res_param)
        else:
            self.register_buffer("_res_update_params", res_param)

    def forward(
        self,
        latents: torch.Tensor,
        node_features: torch.Tensor,
        hidden_features: torch.Tensor,
        node_one_hot: torch.Tensor,
        edge_index: torch.Tensor,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]],
        cutoff_coeffs: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""更新 SLEM 隐藏边表示与标量边潜变量。"""
        edge_neighbor = edge_index[0]
        edge_center = edge_index[1]
        mask_col = edge_mask.unsqueeze(-1)

        normed_hidden = self.sln(hidden_features)
        tp_in = self.concat_in(gather_axis(node_features, edge_center, dim=0), normed_hidden)
        new_hidden = self.tp(tp_in, latents=latents, edge_frames=edge_frames)
        new_hidden = self.activation(new_hidden)
        new_hidden = self.lin_post(new_hidden)

        scalars = new_hidden[:, : self.num_scalar_out]
        weights = self.hid_embed_mlps(self.ln(latents))
        new_hidden = self.hid_weighter(new_hidden, weights)

        latent_in = torch.cat(
            (
                gather_axis(node_one_hot, edge_center, dim=0),
                self.ln_o(latents),
                scalars,
                gather_axis(node_one_hot, edge_neighbor, dim=0),
            ),
            dim=-1,
        )
        new_latents = cutoff_coeffs.unsqueeze(-1) * self.latents(latent_in)

        if self.res_update:
            assert self.linear_res is not None
            update_coeff = self._res_update_params.sigmoid().to(dtype=new_hidden.dtype)
            coeff_old = torch.rsqrt(update_coeff.square() + 1.0)
            coeff_new = update_coeff * coeff_old
            out_hidden = coeff_new * new_hidden + coeff_old * self.linear_res(hidden_features)
            out_latents = coeff_new * new_latents + coeff_old * latents
        else:
            out_hidden = new_hidden
            out_latents = new_latents

        out_hidden = torch.where(mask_col, out_hidden, torch.zeros_like(out_hidden))
        out_latents = torch.where(mask_col, out_latents, torch.zeros_like(out_latents))
        return out_hidden, out_latents


class DeePTBSlemUpdateEdge(nn.Module):
    r"""SLEM 边特征更新子模块（对齐原版 `slem.UpdateEdge`）。"""

    def __init__(
        self,
        *,
        irreps_in: Irreps,
        irreps_hidden: Irreps,
        irreps_out: Irreps,
        latent_dim: int,
        radial_emb: bool = False,
        radial_channels: Sequence[int] = (128, 128),
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_hidden = Irreps(irreps_hidden)
        self.irreps_out = Irreps(irreps_out)
        self.res_update = bool(res_update)

        self.edge_weighter = DeePTBE3ElementLinear(self.irreps_out)
        self.edge_embed_mlps = DeePTBScalarMLP(
            in_features=int(latent_dim),
            latent_dimensions=(),
            out_features=self.edge_weighter.weight_numel,
            nonlinearity="silu",
            initialization="normal",
        )
        self.activation = DeePTBGate(self.irreps_out)
        self.concat_in = _ConcatCanonicalIrreps(
            (self.irreps_in, self.irreps_hidden, self.irreps_in)
        )
        self.tp = DeePTBSO2Linear(
            self.concat_in.irreps_out,
            self.activation.irreps_in,
            radial_emb=radial_emb,
            latent_dim=latent_dim,
            radial_channels=radial_channels,
            own_edge_frame=False,
        )
        self.lin_post = PerIrrepLinear(
            self.activation.irreps_out,
            self.irreps_out,
            bias=True,
            channel_normalize=True,
        )
        self.linear_res = (
            _RoutedPerIrrepLinear(
                self.irreps_in,
                self.irreps_out,
                bias=True,
                channel_normalize=True,
            )
            if self.res_update
            else None
        )
        res_param = _init_res_update_param(res_update_ratios)
        if res_update_ratios_learnable:
            self._res_update_params = nn.Parameter(res_param)
        else:
            self.register_buffer("_res_update_params", res_param)

    def forward(
        self,
        latents: torch.Tensor,
        node_features: torch.Tensor,
        hidden_features: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]],
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        r"""结合中心节点、隐藏边与邻居节点特征更新边表示。"""
        edge_neighbor = edge_index[0]
        edge_center = edge_index[1]
        mask_col = edge_mask.unsqueeze(-1)

        tp_in = self.concat_in(
            gather_axis(node_features, edge_center, dim=0),
            hidden_features,
            gather_axis(node_features, edge_neighbor, dim=0),
        )
        new_edge = self.tp(tp_in, latents=latents, edge_frames=edge_frames)
        new_edge = self.activation(new_edge)
        new_edge = self.lin_post(new_edge)
        weights = self.edge_embed_mlps(latents)
        new_edge = self.edge_weighter(new_edge, weights)

        if self.res_update:
            assert self.linear_res is not None
            update_coeff = self._res_update_params.sigmoid().to(dtype=new_edge.dtype)
            coeff_old = torch.rsqrt(update_coeff.square() + 1.0)
            coeff_new = update_coeff * coeff_old
            out_edge = coeff_new * new_edge + coeff_old * self.linear_res(edge_features)
        else:
            out_edge = new_edge
        return torch.where(mask_col, out_edge, torch.zeros_like(out_edge))


class DeePTBUpdateNode(nn.Module):
    r"""SLEM / LEM 节点特征更新子模块（对齐 `slem.UpdateNode` 与 `lem.UpdateNode`）。

    `norm_edge_input=True` 时（LEM 模式）对输入的边特征额外执行 `sln_e`。
    """

    def __init__(
        self,
        *,
        irreps_in: Irreps,
        irreps_edge_in: Irreps,
        irreps_out: Irreps,
        latent_dim: int,
        radial_emb: bool = False,
        radial_channels: Sequence[int] = (128, 128),
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
        avg_num_neighbors: float | Sequence[float] | None = None,
        norm_edge_input: bool = False,
    ) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_edge_in = Irreps(irreps_edge_in)
        self.irreps_out = Irreps(irreps_out)
        self.res_update = bool(res_update)
        self.norm_edge_input = bool(norm_edge_input)

        avg_val = 1.0 if avg_num_neighbors is None else avg_num_neighbors
        self.register_buffer(
            "env_sum_normalizations",
            torch.as_tensor(avg_val, dtype=torch.get_default_dtype()).rsqrt(),
        )
        self.env_weighter = DeePTBE3ElementLinear(self.irreps_out)
        self.sln = SeparableLayerNorm(
            self.irreps_in,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )
        self.sln_e = (
            SeparableLayerNorm(
                self.irreps_edge_in,
                eps=1e-5,
                affine=True,
                normalization="component",
                std_balance_degrees=True,
            )
            if self.norm_edge_input
            else None
        )
        self.env_embed_mlps = DeePTBScalarMLP(
            in_features=int(latent_dim),
            latent_dimensions=(),
            out_features=self.env_weighter.weight_numel,
            nonlinearity="silu",
            initialization="normal",
        )
        self.activation = DeePTBGate(self.irreps_out)
        self.concat_in = _ConcatCanonicalIrreps((self.irreps_in, self.irreps_edge_in))
        self.tp = DeePTBSO2Linear(
            self.concat_in.irreps_out,
            self.activation.irreps_in,
            radial_emb=radial_emb,
            latent_dim=latent_dim,
            radial_channels=radial_channels,
            own_edge_frame=False,
        )
        self.lin_post = PerIrrepLinear(
            self.activation.irreps_out,
            self.irreps_out,
            bias=True,
            channel_normalize=True,
        )
        self.linear_res = (
            _RoutedPerIrrepLinear(
                self.irreps_in,
                self.irreps_out,
                bias=True,
                channel_normalize=True,
            )
            if self.res_update
            else None
        )
        res_param = _init_res_update_param(res_update_ratios)
        if res_update_ratios_learnable:
            self._res_update_params = nn.Parameter(res_param)
        else:
            self.register_buffer("_res_update_params", res_param)
        self.scatter_sum = ScatterSum()

    def forward(
        self,
        latents: torch.Tensor,
        node_features: torch.Tensor,
        edge_side_features: torch.Tensor,
        atom_types: torch.Tensor,
        edge_index: torch.Tensor,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]],
        edge_mask: torch.Tensor,
    ) -> torch.Tensor:
        r"""沿中心节点聚合等变消息并可选执行残差更新。"""
        edge_center = edge_index[1]
        num_nodes = node_features.shape[0]
        mask_col = edge_mask.unsqueeze(-1)

        normed_node = self.sln(node_features)
        edge_part = self.sln_e(edge_side_features) if self.sln_e is not None else edge_side_features
        tp_in = self.concat_in(gather_axis(normed_node, edge_center, dim=0), edge_part)
        message = self.tp(tp_in, latents=latents, edge_frames=edge_frames)
        message = self.activation(message)
        message = self.lin_post(message)

        weights = self.env_embed_mlps(latents)
        weighted_msg = self.env_weighter(message, weights)
        weighted_msg = torch.where(mask_col, weighted_msg, torch.zeros_like(weighted_msg))

        new_node = self.scatter_sum(weighted_msg, edge_center, num_nodes=num_nodes)
        if self.env_sum_normalizations.ndim < 1:
            norm_const = self.env_sum_normalizations.to(dtype=new_node.dtype)
        else:
            norm_const = gather_axis(
                self.env_sum_normalizations, atom_types, dim=0
            ).to(dtype=new_node.dtype).unsqueeze(-1)
        new_node = new_node * norm_const

        if self.res_update:
            assert self.linear_res is not None
            update_coeff = self._res_update_params.sigmoid().to(dtype=new_node.dtype)
            coeff_old = torch.rsqrt(update_coeff.square() + 1.0)
            coeff_new = update_coeff * coeff_old
            return coeff_new * new_node + coeff_old * self.linear_res(node_features)
        return new_node


class DeePTBSlemLayer(nn.Module):
    r"""单层 SLEM 严格局域等变消息传递层（对齐原版 `slem.Layer`）。"""

    def __init__(
        self,
        *,
        num_types: int,
        avg_num_neighbors: float | Sequence[float] | None,
        irreps_in: Irreps,
        irreps_out: Irreps,
        irreps_hidden_in: Irreps,
        irreps_hidden_out: Irreps,
        tp_radial_emb: bool = False,
        tp_radial_channels: Sequence[int] = (128, 128),
        latent_channels: Sequence[int] = (128, 128),
        latent_dim: int = 128,
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.irreps_hidden_in = Irreps(irreps_hidden_in)
        self.irreps_hidden_out = Irreps(irreps_hidden_out)

        self.hidden_update = DeePTBSlemUpdateHidden(
            num_types=num_types,
            irreps_fea=self.irreps_in,
            irreps_hidden_in=self.irreps_hidden_in,
            irreps_hidden_out=self.irreps_hidden_out,
            latent_dim=latent_dim,
            latent_channels=latent_channels,
            radial_emb=tp_radial_emb,
            radial_channels=tp_radial_channels,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
        )
        self.edge_update = DeePTBSlemUpdateEdge(
            irreps_in=self.irreps_in,
            irreps_hidden=self.irreps_hidden_out,
            irreps_out=self.irreps_out,
            latent_dim=latent_dim,
            radial_emb=tp_radial_emb,
            radial_channels=tp_radial_channels,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
        )
        self.node_update = DeePTBUpdateNode(
            irreps_in=self.irreps_in,
            irreps_edge_in=self.irreps_hidden_out,
            irreps_out=self.irreps_out,
            latent_dim=latent_dim,
            radial_emb=tp_radial_emb,
            radial_channels=tp_radial_channels,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
            avg_num_neighbors=avg_num_neighbors,
            norm_edge_input=False,
        )
        self.sln_n = SeparableLayerNorm(
            self.irreps_in,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )
        self.sln_h = SeparableLayerNorm(
            self.irreps_hidden_out,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )

    def forward(
        self,
        latents: torch.Tensor,
        node_features: torch.Tensor,
        hidden_features: torch.Tensor,
        edge_features: torch.Tensor,
        node_one_hot: torch.Tensor,
        edge_index: torch.Tensor,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]],
        atom_types: torch.Tensor,
        cutoff_coeffs: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""顺序执行隐藏更新、边更新与节点更新。"""
        mask_col = edge_mask.unsqueeze(-1)
        n_node = self.sln_n(node_features)
        hidden_features, latents = self.hidden_update(
            latents, n_node, hidden_features, node_one_hot, edge_index, edge_frames, cutoff_coeffs, edge_mask
        )
        n_hidden = torch.where(mask_col, self.sln_h(hidden_features), torch.zeros_like(hidden_features))
        edge_features = self.edge_update(
            latents, n_node, n_hidden, edge_features, edge_index, edge_frames, edge_mask
        )
        node_features = self.node_update(
            latents, node_features, n_hidden, atom_types, edge_index, edge_frames, edge_mask
        )
        return latents, hidden_features, node_features, edge_features


class DeePTBLemUpdateEdge(nn.Module):
    r"""LEM 边特征与标量潜变量联合更新子模块（对齐原版 `lem.UpdateEdge`）。"""

    def __init__(
        self,
        *,
        num_types: int,
        node_irreps_in: Irreps,
        irreps_in: Irreps,
        irreps_out: Irreps,
        latent_dim: int,
        latent_channels: Sequence[int] = (128, 128),
        radial_emb: bool = False,
        radial_channels: Sequence[int] = (128, 128),
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.node_irreps_in = Irreps(node_irreps_in)
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)
        self.res_update = bool(res_update)
        self.num_scalar_out = self.irreps_out.get_mul(0, 1)

        self.edge_weighter = DeePTBE3ElementLinear(self.irreps_out)
        self.edge_embed_mlps = DeePTBScalarMLP(
            in_features=int(latent_dim),
            latent_dimensions=(),
            out_features=self.edge_weighter.weight_numel,
            nonlinearity="silu",
            initialization="normal",
        )
        self.ln = ScalarLayerNorm(int(latent_dim))
        self.activation = DeePTBGate(self.irreps_out)
        self.concat_in = _ConcatCanonicalIrreps(
            (self.node_irreps_in, self.irreps_in, self.node_irreps_in)
        )
        self.tp = DeePTBSO2Linear(
            self.concat_in.irreps_out,
            self.activation.irreps_in,
            radial_emb=radial_emb,
            latent_dim=latent_dim,
            radial_channels=radial_channels,
            own_edge_frame=False,
        )
        self.latents = DeePTBScalarMLP(
            in_features=int(latent_dim) + self.num_scalar_out + 2 * int(num_types),
            latent_dimensions=latent_channels,
            out_features=int(latent_dim),
            nonlinearity="silu",
            initialization="uniform",
        )
        self.sln_e = SeparableLayerNorm(
            self.irreps_in,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )
        self.sln_n = SeparableLayerNorm(
            self.node_irreps_in,
            eps=1e-5,
            affine=True,
            normalization="component",
            std_balance_degrees=True,
        )
        self.lin_post = PerIrrepLinear(
            self.activation.irreps_out,
            self.irreps_out,
            bias=True,
            channel_normalize=True,
        )
        self.linear_res = (
            _RoutedPerIrrepLinear(
                self.irreps_in,
                self.irreps_out,
                bias=True,
                channel_normalize=True,
            )
            if self.res_update
            else None
        )
        res_param = _init_res_update_param(res_update_ratios)
        if res_update_ratios_learnable:
            self._res_update_params = nn.Parameter(res_param)
        else:
            self.register_buffer("_res_update_params", res_param)

    def forward(
        self,
        latents: torch.Tensor,
        node_features: torch.Tensor,
        node_one_hot: torch.Tensor,
        edge_features: torch.Tensor,
        edge_index: torch.Tensor,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]],
        cutoff_coeffs: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""同步更新 LEM 边等变特征与边标量潜变量。"""
        edge_neighbor = edge_index[0]
        edge_center = edge_index[1]
        mask_col = edge_mask.unsqueeze(-1)

        normed_node = self.sln_n(node_features)
        normed_edge = self.sln_e(edge_features)
        tp_in = self.concat_in(
            gather_axis(normed_node, edge_center, dim=0),
            normed_edge,
            gather_axis(normed_node, edge_neighbor, dim=0),
        )
        new_edge = self.tp(tp_in, latents=latents, edge_frames=edge_frames)
        new_edge = self.activation(new_edge)
        new_edge = self.lin_post(new_edge)

        scalars = new_edge[:, : self.num_scalar_out]
        weights = self.edge_embed_mlps(latents)
        new_edge = self.edge_weighter(new_edge, weights)

        latent_in = torch.cat(
            (
                gather_axis(node_one_hot, edge_center, dim=0),
                self.ln(latents),
                scalars,
                gather_axis(node_one_hot, edge_neighbor, dim=0),
            ),
            dim=-1,
        )
        new_latents = cutoff_coeffs.unsqueeze(-1) * self.latents(latent_in)

        if self.res_update:
            assert self.linear_res is not None
            update_coeff = self._res_update_params.sigmoid().to(dtype=new_edge.dtype)
            coeff_old = torch.rsqrt(update_coeff.square() + 1.0)
            coeff_new = update_coeff * coeff_old
            out_edge = coeff_new * new_edge + coeff_old * self.linear_res(edge_features)
            out_latents = coeff_new * new_latents + coeff_old * latents
        else:
            out_edge = new_edge
            out_latents = new_latents

        out_edge = torch.where(mask_col, out_edge, torch.zeros_like(out_edge))
        out_latents = torch.where(mask_col, out_latents, torch.zeros_like(out_latents))
        return out_edge, out_latents


class DeePTBLemLayer(nn.Module):
    r"""单层 LEM 局域等变消息传递层（对齐原版 `lem.Layer`）。"""

    def __init__(
        self,
        *,
        num_types: int,
        avg_num_neighbors: float | Sequence[float] | None,
        irreps_in: Irreps,
        irreps_out: Irreps,
        tp_radial_emb: bool = False,
        tp_radial_channels: Sequence[int] = (128, 128),
        latent_channels: Sequence[int] = (128, 128),
        latent_dim: int = 128,
        res_update: bool = True,
        res_update_ratios: float | Sequence[float] | None = None,
        res_update_ratios_learnable: bool = False,
    ) -> None:
        super().__init__()
        self.irreps_in = Irreps(irreps_in)
        self.irreps_out = Irreps(irreps_out)

        self.edge_update = DeePTBLemUpdateEdge(
            num_types=num_types,
            node_irreps_in=self.irreps_in,
            irreps_in=self.irreps_in,
            irreps_out=self.irreps_out,
            latent_dim=latent_dim,
            latent_channels=latent_channels,
            radial_emb=tp_radial_emb,
            radial_channels=tp_radial_channels,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
        )
        self.node_update = DeePTBUpdateNode(
            irreps_in=self.irreps_in,
            irreps_edge_in=self.irreps_out,
            irreps_out=self.irreps_out,
            latent_dim=latent_dim,
            radial_emb=tp_radial_emb,
            radial_channels=tp_radial_channels,
            res_update=res_update,
            res_update_ratios=res_update_ratios,
            res_update_ratios_learnable=res_update_ratios_learnable,
            avg_num_neighbors=avg_num_neighbors,
            norm_edge_input=True,
        )

    def forward(
        self,
        latents: torch.Tensor,
        node_features: torch.Tensor,
        edge_features: torch.Tensor,
        node_one_hot: torch.Tensor,
        edge_index: torch.Tensor,
        edge_frames: tuple[list[torch.Tensor], list[torch.Tensor]],
        atom_types: torch.Tensor,
        cutoff_coeffs: torch.Tensor,
        edge_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r"""依次更新边表示、边潜变量与节点表示。"""
        edge_features, latents = self.edge_update(
            latents, node_features, node_one_hot, edge_features, edge_index, edge_frames, cutoff_coeffs, edge_mask
        )
        node_features = self.node_update(
            latents, node_features, edge_features, atom_types, edge_index, edge_frames, edge_mask
        )
        return latents, node_features, edge_features


class DeePTBScaleShift(nn.Module):
    r"""逐物种 / 逐有向键类型的等变缩放与 `0e` 平移（对齐 `E3PerSpeciesScaleShift` / `E3PerEdgeSpeciesScaleShift`）。

    $$
    y^{l,p}_{a m} = s^{l,p}_{t, a}\, x^{l,p}_{a m} + \mathbf{1}_{l=0,\, p=+1}\, b_{t, a}.
    $$

    在规范 `ir_mul` 布局下执行，通过显式 `edge_mask` 屏蔽零截断失活边（替代原版
    `x[:, 0] != 0` 的启发式判断），严格保持 $O(3)$ 等变与静态图编译兼容。

    Args:
        num_entries (int): 查表行数（节点级为 `num_types`，边级为 `num_types ** 2`）。
        irreps_in (Irreps | str): 规范 $O(3)$ 表示。
        scales (float | torch.Tensor | None): 初始缩放系数，默认 `1.0`。
        shifts (float | torch.Tensor | None): 初始 `0e` 平移系数，默认 `0.0`。
        scales_trainable (bool): 缩放是否注册为 `nn.Parameter`。
        shifts_trainable (bool): 平移是否注册为 `nn.Parameter`。

    Shape:
        - `x`: `(M, irreps_in.dim)`
        - `type_indices`: `(M,)` int64
        - `mask`: 可选 `(M,)` bool（失活位置输出清零）
        - Output: `(M, irreps_in.dim)`
    """

    def __init__(
        self,
        num_entries: int,
        irreps_in: Irreps | str,
        *,
        scales: float | torch.Tensor | None = 1.0,
        shifts: float | torch.Tensor | None = 0.0,
        scales_trainable: bool = False,
        shifts_trainable: bool = False,
    ) -> None:
        super().__init__()
        self.num_entries = int(num_entries)
        self.irreps_in = Irreps(irreps_in)
        self.num_scales = sum(mul for mul, _ in self.irreps_in)
        self.num_shifts = self.irreps_in.get_mul(0, 1)
        self.scales_trainable = bool(scales_trainable)
        self.shifts_trainable = bool(shifts_trainable)
        self.scaler = Gate(act_gates=None, irreps_gated=self.irreps_in)

        if scales is not None:
            s_tensor = torch.as_tensor(scales, dtype=torch.get_default_dtype())
            if s_tensor.numel() == 1:
                s_tensor = torch.ones(self.num_entries, self.num_scales, dtype=s_tensor.dtype) * s_tensor.reshape(())
            if s_tensor.shape != (self.num_entries, self.num_scales):
                raise ValueError(
                    f"scales must have shape {(self.num_entries, self.num_scales)}, got {tuple(s_tensor.shape)}"
                )
            if self.scales_trainable:
                self.scales = nn.Parameter(s_tensor.clone())
            else:
                self.register_buffer("scales", s_tensor.clone())
        else:
            if self.scales_trainable:
                self.register_parameter("scales", None)
            else:
                self.register_buffer("scales", None)

        if shifts is not None and self.num_shifts > 0:
            b_tensor = torch.as_tensor(shifts, dtype=torch.get_default_dtype())
            if b_tensor.numel() == 1:
                b_tensor = torch.ones(self.num_entries, self.num_shifts, dtype=b_tensor.dtype) * b_tensor.reshape(())
            if b_tensor.shape != (self.num_entries, self.num_shifts):
                raise ValueError(
                    f"shifts must have shape {(self.num_entries, self.num_shifts)}, got {tuple(b_tensor.shape)}"
                )
            if self.shifts_trainable:
                self.shifts = nn.Parameter(b_tensor.clone())
            else:
                self.register_buffer("shifts", b_tensor.clone())
        else:
            if self.shifts_trainable:
                self.register_parameter("shifts", None)
            else:
                self.register_buffer("shifts", None)

    def forward(
        self,
        x: torch.Tensor,
        type_indices: torch.Tensor,
        mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""按类型索引执行等变缩放、偶标量偏移及可选掩码清零。"""
        out = x
        if self.scales is not None:
            scale_vals = gather_axis(self.scales, type_indices, dim=0).to(dtype=out.dtype)
            out = self.scaler(out, scale_vals)
        if self.shifts is not None and self.num_shifts > 0:
            shift_vals = gather_axis(self.shifts, type_indices, dim=0).to(dtype=out.dtype)
            if self.irreps_in.dim == self.num_shifts:
                out = out + shift_vals
            else:
                out = torch.cat(
                    (out[:, : self.num_shifts] + shift_vals, out[:, self.num_shifts :]),
                    dim=-1,
                )
        if mask is not None:
            out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
        return out


class DeePTBReadout(nn.Module):
    r"""DeePTB-E3 轨道约化矩阵元（RME）到上三角轨道块矩阵的 CG 逆展开读出。

    对每个上三角角动量对 $(l_1, l_2) \in \{s, p, d, f, g\}^2$（$l_1 \le l_2$），复用
    `equitorch.core.IrrepsFactorize` 构造正交 CG 逆展开基，将规范 `ir_mul` 耦合特征
    展开为 $(2l_1+1)\times(2l_2+1)$ 轨道矩阵块并按 `OrbitalPairSpec.orbpairtype_maps`
    顺序拼接。严格满足 $O(3)$ 等变，通过 `_apply` 在精度迁移时重新构造高精度 FP64 CG 矩阵。

    $$
    H^{(l_1, l_2)}_{m_1 m_2} = \sum_{l_3 = |l_1 - l_2|}^{l_1 + l_2} \sum_{m_3 = -l_3}^{l_3}
    \sqrt{2 l_3 + 1}\, \begin{pmatrix} l_1 & l_2 & l_3 \\ m_1 & m_2 & m_3 \end{pmatrix}
    r^{l_3}_{m_3}.
    $$

    Args:
        orbital_spec (OrbitalPairSpec): 轨道基组与上三角壳层对规格。
        factorize (bool): `True` 输出 CG 逆展开后的上三角轨道块张量（对应原版
            `transform=True`）；`False` 直接输出规范 `ir_mul` 耦合 RME（对应原版
            `transform=False`）。

    Shape:
        - `node_rme`: `(N, orbital_spec.reduced_matrix_element)`
        - `edge_rme`: `(E, orbital_spec.reduced_matrix_element)`
        - Output: `(node_out, edge_out)`，与输入同形状
    """

    def __init__(
        self,
        orbital_spec: OrbitalPairSpec,
        *,
        factorize: bool = True,
    ) -> None:
        super().__init__()
        self.orbital_spec = orbital_spec
        self.factorize = bool(factorize)
        self.pair_types = orbital_spec.pair_types
        self._pair_meta: tuple[tuple[str, str, int, int, int, int], ...] = tuple(
            (
                pt,
                pt.replace("-", "_"),
                orbital_spec.pair_type_angular_momenta[pt][0],
                orbital_spec.pair_type_angular_momenta[pt][1],
                orbital_spec.pair_type_counts[pt],
                (2 * orbital_spec.pair_type_angular_momenta[pt][0] + 1)
                * (2 * orbital_spec.pair_type_angular_momenta[pt][1] + 1),
            )
            for pt in self.pair_types
        )

        target_dtype = torch.get_default_dtype()
        factorizers: dict[str, IrrepsFactorize] = {}
        for pt, safe_key, l1, l2, _n_pairs, _n_rme in self._pair_meta:
            factorizers[safe_key] = IrrepsFactorize(
                Irrep(l1, (-1) ** l1),
                Irrep(l2, (-1) ** l2),
                channeled=False,
                dtype=torch.float64,
            ).to(dtype=target_dtype)
            self.register_buffer(
                f"gather_{safe_key}",
                torch.tensor(orbital_spec.pair_type_canonical_indices[pt], dtype=torch.long),
                persistent=False,
            )
        self.factorizers = nn.ModuleDict(factorizers)

    def _apply(self, fn, recurse: bool = True):
        first_key = self._pair_meta[0][1] if self._pair_meta else None
        previous_dtype = (
            self.factorizers[first_key].to_irreps.dtype if first_key is not None else None
        )
        super()._apply(fn, recurse=recurse)
        if first_key is not None:
            target = self.factorizers[first_key].to_irreps
            if target.dtype != previous_dtype:
                for _pt, safe_key, l1, l2, _n_pairs, _n_rme in self._pair_meta:
                    self.factorizers[safe_key] = IrrepsFactorize(
                        Irrep(l1, (-1) ** l1),
                        Irrep(l2, (-1) ** l2),
                        channeled=False,
                        dtype=torch.float64,
                    ).to(device=target.device, dtype=target.dtype)
        return self

    def expand_tensor(self, rme: torch.Tensor) -> torch.Tensor:
        r"""将单个规范 `ir_mul` 耦合 RME 张量展开为上三角轨道矩阵块。"""
        if not self.factorize:
            return rme
        batch = rme.shape[0]
        parts: list[torch.Tensor] = []
        for _pt, safe_key, _l1, _l2, n_pairs, n_rme in self._pair_meta:
            idx = getattr(self, f"gather_{safe_key}")
            gathered = gather_axis(rme, idx, dim=-1).reshape(batch, n_pairs, n_rme)
            blocks = self.factorizers[safe_key](gathered)
            parts.append(blocks.reshape(batch, n_pairs * n_rme))
        if len(parts) == 1:
            return parts[0]
        return torch.cat(parts, dim=-1)

    def forward(
        self, node_rme: torch.Tensor, edge_rme: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""对节点与边 RME 应用（或透传）轨道块 CG 逆展开。"""
        return self.expand_tensor(node_rme), self.expand_tensor(edge_rme)
