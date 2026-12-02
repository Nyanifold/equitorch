r"""DeePTB-E3（SLEM / LEM + e3tb）跨框架无损权重、输入转换与数值对拍。

来源锚点为 `references/DeePTB`（commit `597a0361d1111f4a6dce66996b366fd43442816c`）中的
`dptb.nn.deeptb.NNENV`（`embedding.method in {"slem", "lem"}`、`prediction.method == "e3tb"`、
`overlap=False`）。本模块基于 `ConversionSession` 与 `verify_pair` 规划全部参数与缓冲区的
可微坐标映射，覆盖：

1. `DeePTBSO2LinearConversionPlan`：将原版 `SO2_Linear` 中 `(-m, +m)`（`sin/cos`）排列与
   未排序 `e3nn.o3.Irreps` 副本精确映射为 `equitorch` `SO2Linear(mixing="complex")` 的
   `(+m, -m)`（`cos/sin`）排列（虚部块变号 $W_v = -W_i$）及规范副本序；
2. `DeePTBOrbitalRMEPlan`：在原版 `mul_ir` 上三角 `orbpair_irreps` 耦合 RME 与规范
   `ir_mul` 耦合 RME 之间执行无损置换，并映射 `E3PerSpeciesScaleShift` /
   `E3PerEdgeSpeciesScaleShift` 的逐副本缩放和平移表；
3. 边方向对齐：原版 `[center, neighbor]` 边索引与 `edge_cell_shift` 显式映射为
   `equitorch` 规范 `[src, dst]`（`src=neighbor, dst=center`）及 `unit_shifts = -edge_cell_shift`，
   保证中心到邻居的相对位移向量与高阶导数完全一致。
"""

from __future__ import annotations

import copy
from collections.abc import Mapping

import torch
from torch import nn

from ...core._indexing import gather_axis
from ...data.keys import (
    ATOM_TYPE_KEY,
    BATCH_KEY,
    CELL_KEY,
    EDGE_FEATURES_KEY,
    EDGE_INDEX_KEY,
    NODE_FEATURES_KEY,
    PBC_KEY,
    POSITIONS_KEY,
    UNIT_SHIFTS_KEY,
)
from ...irreps import Irreps, IrrepsOrderPlan
from ...nn.models.deeptb_e3 import (
    DeePTBE3,
    DeePTBInitLayer,
    DeePTBLemLayer,
    DeePTBLemUpdateEdge,
    DeePTBSO2Linear,
    DeePTBScalarMLP,
    DeePTBScaleShift,
    DeePTBSlemLayer,
    DeePTBSlemUpdateEdge,
    DeePTBSlemUpdateHidden,
    DeePTBUpdateNode,
    OrbitalPairSpec,
    SeparableLayerNorm,
)
from ..base.report import ConversionReport
from ..base.session import ConversionSession
from ..base.verification import (
    VerificationError,
    VerificationReport,
    compare_outputs,
    compare_tensor,
    finite_difference_jvp,
)
from ..modules.linear import LinearConversionPlan


def _order_plan_from_e3nn(e3_irreps) -> IrrepsOrderPlan:
    return IrrepsOrderPlan.from_spec(
        [(int(mul), (int(ir.l), int(ir.p))) for mul, ir in e3_irreps],
        storage="mul_ir",
    )


def _copy_perm_from_order_plan(plan: IrrepsOrderPlan) -> list[int]:
    """返回从来源块副本序重排至规范 `Irreps` 副本序的索引列表。"""
    src_lookup: dict[tuple[str, int], int] = {}
    cursor = 0
    for (mul, ir), (c_start, _c_stop) in zip(plan.blocks, plan.copy_ranges):
        key = str(ir)
        for c in range(mul):
            src_lookup[(key, c_start + c)] = cursor + c
        cursor += mul
    return [
        src_lookup[(str(ir), c)]
        for mul, ir in plan.canonical_irreps
        for c in range(mul)
    ]


def _so2_m_copy_perm(plan: IrrepsOrderPlan, m: int) -> list[int]:
    """返回单个磁量子数阶 `m` 上从来源副本序重排至规范 `Irreps` 副本序的索引列表。"""
    src_keys: list[tuple[str, int]] = []
    for (mul, ir), (c_start, c_stop) in zip(plan.blocks, plan.copy_ranges):
        if ir.l >= m:
            key = str(ir)
            for c in range(c_start, c_stop):
                src_keys.append((key, c))
    src_lookup = {k: i for i, k in enumerate(src_keys)}
    dst_indices: list[int] = []
    for mul, ir in plan.canonical_irreps:
        if ir.l >= m:
            key = str(ir)
            for c in range(mul):
                dst_indices.append(src_lookup[(key, c)])
    return dst_indices


class DeePTBSO2LinearConversionPlan:
    r"""将原版 `dptb.nn.tensor_product.SO2_Linear` 参数可微地映射至 `DeePTBSO2Linear`。

    处理三项结构变换：
    1. 未排序/未合并的 `e3nn.o3.Irreps` 副本序 $\to$ `equitorch` 规范 `(l, p)`（同阶 `e < o`）副本序；
    2. 若输出直连 `e3nn.nn.Gate`（`src_gated_irreps` 非空），将门控 `0e` 副本由 `e3nn` 门控
       顺序（同阶 `o < e` 或原序）重排至 `equitorch` 规范被门控块顺序（同阶 `e < o`）；
    3. $m \ge 1$ 基底由原版 `(-m, +m)`（`sin/cos`）切换为 `equitorch` `(+m, -m)`（`cos/sin`），
       复数混合矩阵由 $\begin{pmatrix}W_r & -W_i \\ W_i & W_r\end{pmatrix}$ 共轭为
       $W_u = W_r,\ W_v = -W_i$。

    Args:
        source (nn.Module): 原版 `dptb.nn.tensor_product.SO2_Linear` 实例。
        target (DeePTBSO2Linear): 目标 `DeePTBSO2Linear` 实例。
        src_gated_irreps (object | None): 若 `source` 输出直接送入 `e3nn.nn.Gate`，传入其
            被门控非标量表示 `irreps_gated`（以及 `num_scalar_0e` 偶标量数），以精确对齐
            `0e` 门控副本与被门控块的对应关系。
        num_scalar_0e (int): 输出中非门控 `0e` 标量的副本数（位于 `0e` 块最前方）。
    """

    def __init__(
        self,
        source: nn.Module,
        target: DeePTBSO2Linear,
        *,
        src_gated_irreps=None,
        num_scalar_0e: int = 0,
    ) -> None:
        self.in_plan = _order_plan_from_e3nn(source.irreps_in)
        self.out_plan = _order_plan_from_e3nn(source.irreps_out)
        if self.in_plan.canonical_irreps != target.irreps_in:
            raise ValueError(
                f"SO2_Linear irreps_in mismatch: {self.in_plan.canonical_irreps} vs {target.irreps_in}"
            )
        if self.out_plan.canonical_irreps != target.irreps_out:
            raise ValueError(
                f"SO2_Linear irreps_out mismatch: {self.out_plan.canonical_irreps} vs {target.irreps_out}"
            )
        if bool(source.front) != bool(target.front):
            raise ValueError("SO2_Linear front radial modulation flag differs")
        if bool(source.radial_emb) != bool(target.use_radial_emb):
            raise ValueError("SO2_Linear radial_emb flag differs")

        self.lmax_in = target.lmax_in
        self.lmax_out = target.lmax_out
        self.front = target.front

        self.in_perms: tuple[tuple[int, ...], ...] = tuple(
            tuple(_so2_m_copy_perm(self.in_plan, m)) for m in range(self.lmax_out + 1)
        )
        out_perms_list = [
            _so2_m_copy_perm(self.out_plan, m) for m in range(self.lmax_out + 1)
        ]

        # When feeding into Gate, permute the trailing gate 0e copies inside the 0e block
        # so each gate stays paired with its corresponding (l > 0, p) gated copy after e < o sorting.
        if src_gated_irreps is not None:
            gated_plan = _order_plan_from_e3nn(src_gated_irreps)
            gated_copy_perm = _copy_perm_from_order_plan(gated_plan)
            num_0e_total = target.irreps_out.get_mul(0, 1)
            if num_scalar_0e + len(gated_copy_perm) != num_0e_total:
                raise ValueError(
                    f"Gate 0e count mismatch: {num_scalar_0e} + {len(gated_copy_perm)} != {num_0e_total}"
                )
            # In canonical out_perms_list[0], positions [0..num_0e_total) are the 0e copies:
            # [0..num_scalar_0e) are scalar 0e, [num_scalar_0e..num_0e_total) are gate 0e.
            m0_perm = list(out_perms_list[0])
            gate_src_indices = m0_perm[num_scalar_0e:num_0e_total]
            m0_perm[num_scalar_0e:num_0e_total] = [
                gate_src_indices[i] for i in gated_copy_perm
            ]
            out_perms_list[0] = m0_perm

        self.out_perms: tuple[tuple[int, ...], ...] = tuple(
            tuple(p) for p in out_perms_list
        )

        # Radial output permutation across all m blocks (0..lmax_in if front else 0..lmax_out)
        if target.use_radial_emb:
            rad_plan = self.in_plan if self.front else self.out_plan
            rad_lmax = self.lmax_in if self.front else self.lmax_out
            rad_perm: list[int] = []
            offset = 0
            for m in range(rad_lmax + 1):
                if (not self.front) and m == 0:
                    local_perm = list(self.out_perms[0])
                else:
                    local_perm = _so2_m_copy_perm(rad_plan, m)
                rad_perm.extend(offset + idx for idx in local_perm)
                offset += len(local_perm)
            if len(rad_perm) != target.radial_out_dim:
                raise ValueError("SO2_Linear radial output dimension mismatch")
            self.radial_perm: tuple[int, ...] | None = tuple(rad_perm)
        else:
            self.radial_perm = None

    def map_weights(self, *src_weights: torch.Tensor) -> torch.Tensor:
        r"""将 `(fc_m0.weight, m_linear[0].fc.weight, ...)` 拼接为 `so2_linear.weights`。"""
        if len(src_weights) != self.lmax_out + 1:
            raise ValueError(
                f"Expected {self.lmax_out + 1} source SO2 weight matrices, got {len(src_weights)}"
            )
        parts: list[torch.Tensor] = []
        # m = 0
        w0 = src_weights[0]
        in_idx0 = torch.tensor(self.in_perms[0], dtype=torch.long, device=w0.device)
        out_idx0 = torch.tensor(self.out_perms[0], dtype=torch.long, device=w0.device)
        w0_mapped = gather_axis(gather_axis(w0, out_idx0, dim=0), in_idx0, dim=1)
        parts.append(w0_mapped.reshape(-1))

        # m >= 1: Wu = W_r, Wv = -W_i
        for m in range(1, self.lmax_out + 1):
            wm = src_weights[m]
            c_out = len(self.out_perms[m])
            in_idx = torch.tensor(self.in_perms[m], dtype=torch.long, device=wm.device)
            out_idx = torch.tensor(self.out_perms[m], dtype=torch.long, device=wm.device)
            w_r = gather_axis(gather_axis(wm[:c_out], out_idx, dim=0), in_idx, dim=1)
            w_i = gather_axis(gather_axis(wm[c_out:], out_idx, dim=0), in_idx, dim=1)
            parts.append(torch.cat((w_r, -w_i), dim=0).reshape(-1))
        return torch.cat(parts, dim=0)

    def map_bias(self, src_bias: torch.Tensor) -> torch.Tensor:
        r"""重排 `fc_m0.bias` 至规范 `m=0` 副本顺序。"""
        out_idx0 = torch.tensor(self.out_perms[0], dtype=torch.long, device=src_bias.device)
        return gather_axis(src_bias, out_idx0, dim=0)

    def map_radial_final_weight(self, src_weight: torch.Tensor) -> torch.Tensor:
        r"""重排 `radial_emb` 末层线性权重行至规范逐 `m` 顺序。"""
        assert self.radial_perm is not None
        idx = torch.tensor(self.radial_perm, dtype=torch.long, device=src_weight.device)
        return gather_axis(src_weight, idx, dim=0)

    def map_radial_final_bias(self, src_bias: torch.Tensor) -> torch.Tensor:
        r"""重排 `radial_emb` 末层线性偏置至规范逐 `m` 顺序。"""
        assert self.radial_perm is not None
        idx = torch.tensor(self.radial_perm, dtype=torch.long, device=src_bias.device)
        return gather_axis(src_bias, idx, dim=0)


class DeePTBOrbitalRMEPlan:
    r"""原版上三角 `mul_ir` 耦合 RME 与规范 `ir_mul` 耦合 RME 的双向置换计划。

    Args:
        orbital_spec (OrbitalPairSpec): 目标轨道基组规格。

    Attributes:
        to_canonical (tuple[int, ...]): 原版 `mul_ir` RME $\to$ 规范 `ir_mul` RME 的分量置换。
        from_canonical (tuple[int, ...]): 规范 `ir_mul` RME $\to$ 原版 `mul_ir` RME 的分量置换。
        scale_perm (tuple[int, ...]): 原版 `ScaleShift.scales` 列到规范副本序的置换。
        shift_perm (tuple[int, ...]): 原版 `ScaleShift.shifts` 列到规范 `0e` 副本序的置换。
    """

    def __init__(self, orbital_spec: OrbitalPairSpec) -> None:
        self.orbital_spec = orbital_spec
        self.to_canonical = orbital_spec.rme_order_plan.to_canonical
        self.from_canonical = orbital_spec.rme_order_plan.from_canonical
        scale_perm, shift_perm = orbital_spec.raw_copy_to_canonical_copy_perm()
        self.scale_perm = tuple(scale_perm)
        self.shift_perm = tuple(shift_perm)

    def rme_to_canonical(self, rme_raw: torch.Tensor) -> torch.Tensor:
        r"""将原版 `NNENV(transform=False)` 输出的 RME 转为规范 `ir_mul` 布局。"""
        idx = torch.tensor(self.to_canonical, dtype=torch.long, device=rme_raw.device)
        return gather_axis(rme_raw, idx, dim=-1)

    def rme_to_reference(self, rme_canonical: torch.Tensor) -> torch.Tensor:
        r"""将 `DeePTBE3(factorize=False)` 输出的规范 `ir_mul` RME 转为原版上三角顺序。"""
        idx = torch.tensor(self.from_canonical, dtype=torch.long, device=rme_canonical.device)
        return gather_axis(rme_canonical, idx, dim=-1)

    def map_scales(self, src_scales: torch.Tensor) -> torch.Tensor:
        r"""重排原版 `E3PerSpeciesScaleShift` / `E3PerEdgeSpeciesScaleShift` 的缩放表。"""
        idx = torch.tensor(self.scale_perm, dtype=torch.long, device=src_scales.device)
        return gather_axis(src_scales, idx, dim=1)

    def map_shifts(self, src_shifts: torch.Tensor) -> torch.Tensor:
        r"""重排原版 `E3PerSpeciesScaleShift` / `E3PerEdgeSpeciesScaleShift` 的 `0e` 平移表。"""
        idx = torch.tensor(self.shift_perm, dtype=torch.long, device=src_shifts.device)
        return gather_axis(src_shifts, idx, dim=1)


def _extract_scalar_mlp_hidden_dims(src_mlp: nn.Module) -> list[int]:
    """从原版 `ScalarMLPFunction._forward` 中提取隐藏层宽度列表。"""
    weights: list[torch.Tensor] = []
    idx = 0
    while hasattr(src_mlp._forward, f"_weight_{idx}"):
        weights.append(getattr(src_mlp._forward, f"_weight_{idx}"))
        idx += 1
    if not weights:
        raise ValueError("Reference ScalarMLPFunction has no _weight_* parameters")
    return [int(w.shape[1]) for w in weights[:-1]]


def build_deeptb_e3_from_source(reference: nn.Module) -> DeePTBE3:
    r"""从原版 `dptb.nn.deeptb.NNENV` 实例提取完整配置并构造匹配的 `DeePTBE3`。

    Args:
        reference (nn.Module): 原版 `NNENV` 实例（`method == "e3tb"`，
            `embedding` 为 `Slem` 或 `Lem`，`overlap=False`）。

    Returns:
        DeePTBE3: 配置、dtype、device 与训练模式均与来源对齐的目标模型（权重尚未拷贝）。
    """
    if getattr(reference, "method", None) != "e3tb":
        raise ValueError(
            f"Only e3tb NNENV models are supported, got method={getattr(reference, 'method', None)!r}"
        )
    if hasattr(reference, "overlap") and isinstance(reference.overlap, nn.Module):
        raise ValueError("SK overlap branch (overlap=True) is outside DeePTB-E3 scope")
    if hasattr(reference, "edge_prediction_h2"):
        raise ValueError("Trinity two-body SK branch is outside DeePTB-E3 scope")

    emb = reference.embedding
    emb_cls = type(emb).__name__
    if emb_cls == "Slem":
        backbone = "slem"
    elif emb_cls == "Lem":
        backbone = "lem"
    else:
        raise ValueError(f"Unsupported DeePTB embedding {emb_cls!r}; expected 'Slem' or 'Lem'")

    idp = reference.idp
    spec = OrbitalPairSpec(
        dict(idp.basis),
        chemical_symbol_to_type=dict(idp.chemical_symbol_to_type),
    )

    n_layers = len(emb.layers)
    init = emb.init_layer
    n_radial_basis = int(init.bessel.num_basis)
    if init.r_max_dict is not None:
        r_max: float | dict[str, float] = {
            str(k): float(v.item()) for k, v in init.r_max_dict.items()
        }
    else:
        r_max = float(init.r_max.item())

    if backbone == "slem":
        hidden_e3 = emb.layers[0].irreps_hidden_out
    elif n_layers > 1:
        hidden_e3 = emb.layers[0].irreps_out
    else:
        model_opts = getattr(reference, "model_options", {})
        hidden_e3 = model_opts.get("embedding", {}).get("irreps_hidden", emb.layers[0].irreps_in)
    irreps_hidden = _order_plan_from_e3nn(hidden_e3).canonical_irreps if not isinstance(hidden_e3, str) else Irreps(hidden_e3)

    avg_t = init.env_sum_normalizations.detach().to(torch.float64).pow(-2)
    avg_num_neighbors: float | list[float] = (
        float(avg_t.item()) if avg_t.ndim == 0 else [float(v) for v in avg_t.tolist()]
    )

    first_tp = emb.layers[0].node_update.tp
    tp_radial_emb = bool(first_tp.radial_emb)
    if tp_radial_emb:
        linears = [m for m in first_tp.radial_emb.net if isinstance(m, nn.Linear)]
        tp_radial_channels = [int(m.out_features) for m in linears[:-1]]
    else:
        tp_radial_channels = []

    latent_channels = _extract_scalar_mlp_hidden_dims(init.two_body_latent)
    latent_dim = int(emb.latent_dim)
    res_update = bool(emb.layers[0].res_update)
    res_param = emb.layers[0].node_update._res_update_params
    res_update_ratios_learnable = isinstance(res_param, nn.Parameter)
    res_ratio_val = float(res_param.detach().sigmoid().item()) if res_param.numel() == 1 else None
    if res_ratio_val is not None and abs(res_ratio_val - 0.5) < 1e-7:
        res_ratio_val = None

    emb_opts = getattr(reference, "model_options", {}).get("embedding", {})
    sh_normalized = bool(emb_opts.get("sh_normalized", True))
    sh_normalization = str(emb_opts.get("sh_normalization", "component"))
    env_embed_multiplicity = int(init.irreps_out[0].mul)
    universal = bool(emb.onehot.universal)
    scales_trainable = bool(getattr(reference.node_prediction_h, "scales_trainable", False))
    shifts_trainable = bool(getattr(reference.node_prediction_h, "shifts_trainable", False))
    factorize = bool(getattr(reference, "transform", True))

    anchor = emb.out_node.weight
    target = DeePTBE3(
        orbital_spec=spec,
        backbone=backbone,
        n_layers=n_layers,
        n_radial_basis=n_radial_basis,
        r_max=r_max,
        irreps_hidden=irreps_hidden,
        avg_num_neighbors=avg_num_neighbors,
        r_start_cos_ratio=float(init.r_start_cos_ratio),
        polynomial_cutoff_p=float(init.polynomial_cutoff_p),
        cutoff_type=str(init.cutoff_type),
        env_embed_multiplicity=env_embed_multiplicity,
        sh_normalized=sh_normalized,
        sh_normalization=sh_normalization,
        tp_radial_emb=tp_radial_emb,
        tp_radial_channels=tp_radial_channels,
        latent_channels=latent_channels,
        latent_dim=latent_dim,
        res_update=res_update,
        res_update_ratios=res_ratio_val,
        res_update_ratios_learnable=res_update_ratios_learnable,
        universal=universal,
        scales_trainable=scales_trainable,
        shifts_trainable=shifts_trainable,
        factorize=factorize,
    ).to(device=anchor.device, dtype=anchor.dtype)
    target.train(reference.training)
    return target


def _map_scalar_mlp(
    session: ConversionSession,
    src_mlp: nn.Module,
    tgt_mlp: DeePTBScalarMLP,
    *,
    last_col_perm: tuple[int, ...] | None = None,
) -> None:
    num_layers = len(tgt_mlp.layers)
    for idx, layer in enumerate(tgt_mlp.layers):
        src_key = session.source_name(src_mlp._forward, f"_weight_{idx}")
        tgt_key = session.target_name(layer, "weight")
        if last_col_perm is not None and idx == num_layers - 1:
            perm = last_col_perm
            session.add(
                src_key,
                tgt_key,
                operation="permute scalar MLP output columns to canonical irrep copy order",
                transform=lambda w, p=perm: gather_axis(
                    w, torch.tensor(p, dtype=torch.long, device=w.device), dim=1
                ),
            )
        else:
            session.add(src_key, tgt_key)


def _map_sln(
    session: ConversionSession,
    src_sln: nn.Module,
    tgt_sln: SeparableLayerNorm,
) -> None:
    plan = _order_plan_from_e3nn(src_sln.irreps)
    if plan.canonical_irreps != tgt_sln.irreps:
        raise ValueError(
            f"SeparableLayerNorm irreps mismatch: {plan.canonical_irreps} vs {tgt_sln.irreps}"
        )
    copy_perm = tuple(_copy_perm_from_order_plan(plan))
    if tgt_sln.affine:
        session.add(
            session.source_name(src_sln, "affine_weight"),
            session.target_name(tgt_sln, "affine_weight"),
            operation="permute SeparableLayerNorm affine_weight to canonical copy order",
            transform=lambda w, p=copy_perm: gather_axis(
                w, torch.tensor(p, dtype=torch.long, device=w.device), dim=1
            ),
        )
        if tgt_sln.affine_bias is not None:
            session.add(
                session.source_name(src_sln, "affine_bias"),
                session.target_name(tgt_sln, "affine_bias"),
            )


def _map_e3_linear(
    session: ConversionSession,
    src_lin: nn.Module,
    tgt_lin: nn.Module,
) -> None:
    primitive = tgt_lin.linear if hasattr(tgt_lin, "linear") else tgt_lin
    plan = LinearConversionPlan(src_lin, primitive)
    session.add(
        session.source_name(src_lin, "weight"),
        session.target_name(primitive, "weights"),
        operation="e3nn Linear to canonical PerIrrepLinear (transpose + path_weight)",
        transform=plan,
    )
    if primitive.bias is not None:
        session.add(
            session.source_name(src_lin, "bias"),
            session.target_name(primitive, "bias"),
        )


def _map_so2_linear(
    session: ConversionSession,
    src_so2: nn.Module,
    tgt_so2: DeePTBSO2Linear,
    *,
    src_gate: nn.Module | None = None,
    tgt_gate=None,
) -> None:
    src_gated_irreps = None
    num_scalar_0e = 0
    if src_gate is not None and tgt_gate is not None:
        src_gated_irreps = src_gate.mul.irreps_in1
        num_scalar_0e = tgt_gate.num_scalar_0e
    plan = DeePTBSO2LinearConversionPlan(
        src_so2,
        tgt_so2,
        src_gated_irreps=src_gated_irreps,
        num_scalar_0e=num_scalar_0e,
    )
    src_w_names = [session.source_name(src_so2.fc_m0, "weight")] + [
        session.source_name(m_mod.fc, "weight") for m_mod in src_so2.m_linear
    ]
    session.add(
        src_w_names,
        session.target_name(tgt_so2.so2_linear, "weights"),
        operation="DeePTB SO2_Linear (-m,+m) to canonical SO2Linear (+m,-m, Wv=-Wi)",
        transform=plan.map_weights,
    )
    session.add(
        session.source_name(src_so2.fc_m0, "bias"),
        session.target_name(tgt_so2.so2_linear, "bias"),
        operation="permute SO2_Linear m=0 bias to canonical copy order",
        transform=plan.map_bias,
    )
    if tgt_so2.radial_emb is not None:
        src_net = src_so2.radial_emb.net
        tgt_net = tgt_so2.radial_emb.net
        if len(src_net) != len(tgt_net):
            raise ValueError("SO2_Linear radial_emb depth mismatch")
        last_linear_idx = max(
            i for i, m in enumerate(tgt_net) if isinstance(m, nn.Linear)
        )
        for idx, (s_mod, t_mod) in enumerate(zip(src_net, tgt_net)):
            if isinstance(t_mod, nn.Linear):
                if idx == last_linear_idx:
                    session.add(
                        session.source_name(s_mod, "weight"),
                        session.target_name(t_mod, "weight"),
                        operation="permute SO2_Linear radial final weight rows to canonical m order",
                        transform=plan.map_radial_final_weight,
                    )
                    session.add(
                        session.source_name(s_mod, "bias"),
                        session.target_name(t_mod, "bias"),
                        operation="permute SO2_Linear radial final bias to canonical m order",
                        transform=plan.map_radial_final_bias,
                    )
                else:
                    session.add(
                        session.source_name(s_mod, "weight"),
                        session.target_name(t_mod, "weight"),
                    )
                    session.add(
                        session.source_name(s_mod, "bias"),
                        session.target_name(t_mod, "bias"),
                    )
            elif isinstance(t_mod, nn.LayerNorm):
                session.add(
                    session.source_name(s_mod, "weight"),
                    session.target_name(t_mod, "weight"),
                )
                session.add(
                    session.source_name(s_mod, "bias"),
                    session.target_name(t_mod, "bias"),
                )


def _element_linear_col_perm(src_elem: nn.Module, tgt_elem) -> tuple[int, ...]:
    plan = _order_plan_from_e3nn(src_elem.irreps_in)
    if plan.canonical_irreps != tgt_elem.irreps_in:
        raise ValueError("E3ElementLinear irreps mismatch")
    scale_perm = _copy_perm_from_order_plan(plan)
    shift_perm = [tgt_elem.num_scales + i for i in range(tgt_elem.num_shifts)]
    return tuple(scale_perm + shift_perm)


def _map_layer_norm(
    session: ConversionSession, src_ln: nn.Module, tgt_ln: nn.Module
) -> None:
    session.add(session.source_name(src_ln, "weight"), session.target_name(tgt_ln, "weight"))
    session.add(session.source_name(src_ln, "bias"), session.target_name(tgt_ln, "bias"))


def _map_init_layer(
    session: ConversionSession, src_init: nn.Module, tgt_init: DeePTBInitLayer
) -> None:
    r_max = float(src_init.bessel.r_max)
    session.add(
        session.source_name(src_init.bessel, "bessel_weights"),
        session.target_name(tgt_init.bessel, "frequencies"),
        operation="scale Bessel weights by 1/r_max",
        transform=lambda w, r=r_max: w / r,
    )
    session.add(
        session.source_name(src_init, "env_sum_normalizations"),
        session.target_name(tgt_init, "env_sum_normalizations"),
    )
    _map_scalar_mlp(session, src_init.two_body_latent, tgt_init.two_body_latent)
    _map_scalar_mlp(session, src_init.env_embed_mlp, tgt_init.env_embed_mlp)
    _map_sln(session, src_init.sln_n, tgt_init.sln_n)
    if tgt_init.sln_h is not None:
        _map_sln(session, src_init.sln_h, tgt_init.sln_h)
    if tgt_init.sln_e is not None:
        _map_sln(session, src_init.sln_e, tgt_init.sln_e)


def _map_slem_update_hidden(
    session: ConversionSession,
    src_mod: nn.Module,
    tgt_mod: DeePTBSlemUpdateHidden,
) -> None:
    _map_layer_norm(session, src_mod.ln, tgt_mod.ln)
    _map_layer_norm(session, src_mod.ln_o, tgt_mod.ln_o)
    _map_sln(session, src_mod.sln, tgt_mod.sln)
    _map_so2_linear(session, src_mod.tp, tgt_mod.tp, src_gate=src_mod.activation, tgt_gate=tgt_mod.activation)
    _map_e3_linear(session, src_mod.lin_post, tgt_mod.lin_post)
    if tgt_mod.linear_res is not None:
        _map_e3_linear(session, src_mod.linear_res, tgt_mod.linear_res)
    _map_scalar_mlp(session, src_mod.latents, tgt_mod.latents)
    col_perm = _element_linear_col_perm(src_mod._hid_weighter, tgt_mod.hid_weighter)
    _map_scalar_mlp(
        session, src_mod.hid_embed_mlps, tgt_mod.hid_embed_mlps, last_col_perm=col_perm
    )
    session.add(
        session.source_name(src_mod, "_res_update_params"),
        session.target_name(tgt_mod, "_res_update_params"),
    )


def _map_slem_update_edge(
    session: ConversionSession,
    src_mod: nn.Module,
    tgt_mod: DeePTBSlemUpdateEdge,
) -> None:
    col_perm = _element_linear_col_perm(src_mod._edge_weighter, tgt_mod.edge_weighter)
    _map_scalar_mlp(
        session, src_mod.edge_embed_mlps, tgt_mod.edge_embed_mlps, last_col_perm=col_perm
    )
    _map_so2_linear(session, src_mod.tp, tgt_mod.tp, src_gate=src_mod.activation, tgt_gate=tgt_mod.activation)
    _map_e3_linear(session, src_mod.lin_post, tgt_mod.lin_post)
    if tgt_mod.linear_res is not None:
        _map_e3_linear(session, src_mod.linear_res, tgt_mod.linear_res)
    session.add(
        session.source_name(src_mod, "_res_update_params"),
        session.target_name(tgt_mod, "_res_update_params"),
    )


def _map_update_node(
    session: ConversionSession,
    src_mod: nn.Module,
    tgt_mod: DeePTBUpdateNode,
) -> None:
    session.add(
        session.source_name(src_mod, "env_sum_normalizations"),
        session.target_name(tgt_mod, "env_sum_normalizations"),
    )
    _map_sln(session, src_mod.sln, tgt_mod.sln)
    if tgt_mod.sln_e is not None:
        _map_sln(session, src_mod.sln_e, tgt_mod.sln_e)
    col_perm = _element_linear_col_perm(src_mod._env_weighter, tgt_mod.env_weighter)
    _map_scalar_mlp(
        session, src_mod.env_embed_mlps, tgt_mod.env_embed_mlps, last_col_perm=col_perm
    )
    _map_so2_linear(session, src_mod.tp, tgt_mod.tp, src_gate=src_mod.activation, tgt_gate=tgt_mod.activation)
    _map_e3_linear(session, src_mod.lin_post, tgt_mod.lin_post)
    if tgt_mod.linear_res is not None:
        _map_e3_linear(session, src_mod.linear_res, tgt_mod.linear_res)
    session.add(
        session.source_name(src_mod, "_res_update_params"),
        session.target_name(tgt_mod, "_res_update_params"),
    )


def _map_lem_update_edge(
    session: ConversionSession,
    src_mod: nn.Module,
    tgt_mod: DeePTBLemUpdateEdge,
) -> None:
    col_perm = _element_linear_col_perm(src_mod._edge_weighter, tgt_mod.edge_weighter)
    _map_scalar_mlp(
        session, src_mod.edge_embed_mlps, tgt_mod.edge_embed_mlps, last_col_perm=col_perm
    )
    _map_layer_norm(session, src_mod.ln, tgt_mod.ln)
    _map_so2_linear(session, src_mod.tp, tgt_mod.tp, src_gate=src_mod.activation, tgt_gate=tgt_mod.activation)
    _map_scalar_mlp(session, src_mod.latents, tgt_mod.latents)
    _map_sln(session, src_mod.sln_e, tgt_mod.sln_e)
    _map_sln(session, src_mod.sln_n, tgt_mod.sln_n)
    _map_e3_linear(session, src_mod.lin_post, tgt_mod.lin_post)
    if tgt_mod.linear_res is not None:
        _map_e3_linear(session, src_mod.linear_res, tgt_mod.linear_res)
    session.add(
        session.source_name(src_mod, "_res_update_params"),
        session.target_name(tgt_mod, "_res_update_params"),
    )


def _map_scale_shift(
    session: ConversionSession,
    src_ss: nn.Module,
    tgt_ss: DeePTBScaleShift,
    rme_plan: DeePTBOrbitalRMEPlan,
) -> None:
    if tgt_ss.scales is not None:
        session.add(
            session.source_name(src_ss, "scales"),
            session.target_name(tgt_ss, "scales"),
            operation="permute ScaleShift scales from raw orbpair_irreps to canonical copy order",
            transform=rme_plan.map_scales,
        )
    if tgt_ss.shifts is not None:
        session.add(
            session.source_name(src_ss, "shifts"),
            session.target_name(tgt_ss, "shifts"),
            operation="permute ScaleShift 0e shifts from raw orbpair_irreps to canonical copy order",
            transform=rme_plan.map_shifts,
        )


def _conversion_session(reference: nn.Module, target: DeePTBE3) -> ConversionSession:
    session = ConversionSession(reference, target)
    with session.planning():
        emb_src = reference.embedding
        emb_tgt = target.backbone
        if (type(emb_src).__name__.lower()) != target.backbone_type:
            raise ValueError(
                f"Backbone mismatch: source {type(emb_src).__name__} vs target {target.backbone_type}"
            )
        if len(emb_src.layers) != len(emb_tgt.layers):
            raise ValueError("Layer count mismatch between source and target")

        _map_init_layer(session, emb_src.init_layer, emb_tgt.init_layer)
        for src_layer, tgt_layer in zip(emb_src.layers, emb_tgt.layers):
            if isinstance(tgt_layer, DeePTBSlemLayer):
                _map_slem_update_hidden(session, src_layer.hidden_update, tgt_layer.hidden_update)
                _map_slem_update_edge(session, src_layer.edge_update, tgt_layer.edge_update)
                _map_update_node(session, src_layer.node_update, tgt_layer.node_update)
                _map_sln(session, src_layer.sln_n, tgt_layer.sln_n)
                _map_sln(session, src_layer.sln_h, tgt_layer.sln_h)
            elif isinstance(tgt_layer, DeePTBLemLayer):
                _map_lem_update_edge(session, src_layer.edge_update, tgt_layer.edge_update)
                _map_update_node(session, src_layer.node_update, tgt_layer.node_update)
            else:
                raise TypeError(f"Unexpected target layer type: {type(tgt_layer)}")

        _map_e3_linear(session, emb_src.out_node, emb_tgt.out_node)
        _map_e3_linear(session, emb_src.out_edge, emb_tgt.out_edge)

        rme_plan = DeePTBOrbitalRMEPlan(target.orbital_spec)
        _map_scale_shift(session, reference.node_prediction_h, target.node_scale_shift, rme_plan)
        _map_scale_shift(session, reference.edge_prediction_h, target.edge_scale_shift, rme_plan)
    return session


def convert_deeptb_e3_model(
    reference: nn.Module, target: DeePTBE3 | None = None
) -> tuple[DeePTBE3, ConversionReport]:
    r"""将原版 `dptb.nn.deeptb.NNENV` 转换为权重严格等价的 `DeePTBE3`。

    Args:
        reference (nn.Module): 原版 `NNENV`（SLEM / LEM + e3tb，`overlap=False`）。
        target (DeePTBE3 | None): 可选预构造目标模型；`None` 时自动调用
            `build_deeptb_e3_from_source` 构造。

    Returns:
        tuple[DeePTBE3, ConversionReport]: 已加载全部参数和缓冲区的 `DeePTBE3` 与完整转换报告。
    """
    if target is None:
        target = build_deeptb_e3_from_source(reference)
    session = _conversion_session(reference, target)
    for item in session.report.transforms:
        if session.report.target[item.target].trainable is None:
            continue
        flags = {session.report.source[name].trainable for name in item.sources}
        if len(flags) == 1 and None not in flags:
            target.get_parameter(item.target).requires_grad_(flags.pop())
    report = session.finish(
        source_constant=lambda _: "Fixed reference e3nn / SeparableLayerNorm / CG buffer",
        target_constant=lambda _: "Analytically reconstructed equitorch SH / Wigner-D / CG / index buffer",
    )
    target.train(reference.training)
    return target, report


def convert_deeptb_e3_inputs(
    source_data: Mapping[str, torch.Tensor],
    *,
    orbital_spec: OrbitalPairSpec | None = None,
) -> dict[str, torch.Tensor]:
    r"""将原版 DeePTB `AtomicDataDict` 转换为 `equitorch` `DeePTBE3` 规范输入字典。

    关键约定映射：
    - `edge_index` 由原版 `[center, neighbor]` 翻转为规范 `[src, dst]`（`src=neighbor`, `dst=center`）；
    - 若存在非零周期晶胞 `cell` 与 `edge_cell_shift`，设置 `unit_shifts = -edge_cell_shift`，
      使得 `-edge_displacements(pos, edge_index, unit_shifts, cell, batch)` 逐位等于原版
      `pos[neighbor] - pos[center] + edge_cell_shift @ cell`；
    - 保留 `pos` 与 `cell` 原始张量引用以维持自动微分计算图。

    Args:
        source_data (Mapping[str, torch.Tensor]): 原版 DeePTB 输入字典。
        orbital_spec (OrbitalPairSpec | None): 可选轨道规格（当输入仅含 `atomic_numbers` 时
            用于辅助推导 `atom_types`）。

    Returns:
        dict[str, torch.Tensor]: `DeePTBE3` 可直接消费的规范输入字典。
    """
    out: dict[str, torch.Tensor] = {
        POSITIONS_KEY: source_data[POSITIONS_KEY],
        EDGE_INDEX_KEY: source_data[EDGE_INDEX_KEY].flip(0).contiguous(),
    }
    if ATOM_TYPE_KEY in source_data:
        out[ATOM_TYPE_KEY] = source_data[ATOM_TYPE_KEY].reshape(-1).to(dtype=torch.long)
    elif "atomic_numbers" in source_data:
        out["atomic_numbers"] = source_data["atomic_numbers"].reshape(-1).to(dtype=torch.long)
        if orbital_spec is not None:
            z_map = {z: tid for tid, z in enumerate(orbital_spec.atomic_numbers)}
            z_list = out["atomic_numbers"].detach().cpu().tolist()
            out[ATOM_TYPE_KEY] = torch.tensor(
                [z_map[int(z)] for z in z_list],
                dtype=torch.long,
                device=out["atomic_numbers"].device,
            )
    else:
        raise KeyError("source_data must provide 'atom_types' or 'atomic_numbers'")

    if "atomic_numbers" in source_data:
        out["atomic_numbers"] = source_data["atomic_numbers"].reshape(-1).to(dtype=torch.long)
    if BATCH_KEY in source_data and source_data[BATCH_KEY] is not None:
        out[BATCH_KEY] = source_data[BATCH_KEY].reshape(-1).to(dtype=torch.long)
    if PBC_KEY in source_data and source_data[PBC_KEY] is not None:
        out[PBC_KEY] = source_data[PBC_KEY]

    cell = source_data.get(CELL_KEY)
    if cell is not None and bool(cell.abs().sum() > 1e-10):
        out[CELL_KEY] = cell
        if "edge_cell_shift" in source_data and source_data["edge_cell_shift"] is not None:
            out[UNIT_SHIFTS_KEY] = -source_data["edge_cell_shift"]
        elif UNIT_SHIFTS_KEY in source_data and source_data[UNIT_SHIFTS_KEY] is not None:
            out[UNIT_SHIFTS_KEY] = -source_data[UNIT_SHIFTS_KEY]
    return out


def verify_deeptb_e3_equivalence(
    reference: nn.Module,
    target: DeePTBE3,
    source_data: Mapping[str, torch.Tensor],
    *,
    check_parameters: bool = True,
    input_hvp_projections: int = 3,
    parameter_hvp_projections: int = 3,
    seed: int = 0,
    atol: float | None = None,
    rtol: float | None = None,
) -> VerificationReport:
    r"""对原版 `NNENV` 与转换后 `DeePTBE3` 执行端到端前向、一阶与二阶导数数值对拍。

    检验内容包括：

    - `node_features` 与 `edge_features` 前向等价（`factorize=True` 比对展开轨道块，
      `factorize=False` 经 `DeePTBOrbitalRMEPlan` 对齐后比对耦合 RME）；
    - 多方向一阶坐标方向导数 $\nabla_{\mathbf{r}} L \cdot \mathbf{v}$：以 `DeePTBE3`
      解析自动微分对比未修改原版 `NNENV` 的六阶中心差分 JVP；
    - 多方向二阶坐标 HVP $\nabla_{\mathbf{r}}(\nabla_{\mathbf{r}} L \cdot \mathbf{v})$：
      校验 `DeePTBE3` 解析二阶自动微分与一阶梯度六阶差分一致，并在 `fp64` 下额外核对
      方向曲率 $\mathbf{v}^\top H \mathbf{v}$ 与未修改原版 `NNENV` 六阶二阶差分模板一致；
    - 当 `check_parameters=True` 时，经 `ConversionSession` 的可微参数映射执行全部可训练
      参数的解析一阶梯度回拉、多方向解析权重 HVP，以及交叉二阶导
      $\partial_\theta (\nabla_{\mathbf{r}} L \cdot \mathbf{v})$（原版采用固定坐标参数梯度
      的六阶坐标差分，`DeePTBE3` 采用解析二阶自动微分）。

    Note:
        原版 `references/DeePTB/dptb/nn/tensor_product.py` 中 `SO2_Linear.forward` 在末段
        以 `out[:, slice_in] = rotated.reshape(n, -1)` 原地覆写了 `einsum` 保存的切片视图，
        因此在 `pos.requires_grad=True` 时原版 PyTorch 自动微分会抛出 inplace 版本冲突；
        而 `pos.requires_grad=False` 时原版支持完整参数一阶与二阶解析自动微分。
        `equitorch` 的 `DeePTBE3` 全链路无原地改写，原生支持任意阶坐标与参数解析自动微分。
        本函数全程不对原版模型打补丁，对原版坐标方向导与交叉二阶导使用收敛六阶差分完成验证。

    Args:
        reference (nn.Module): 未修改的原版 `dptb.nn.deeptb.NNENV` 实例。
        target (DeePTBE3): 转换后的 `DeePTBE3` 实例。
        source_data (Mapping[str, torch.Tensor]): 原版 DeePTB 输入字典。
        check_parameters (bool): 是否开启全参数梯度回拉、交叉二阶导与参数 HVP 检验。
        input_hvp_projections (int): 坐标一阶方向导与二阶 HVP 的随机方向数。
        parameter_hvp_projections (int): 参数 HVP 随机投影方向数。
        seed (int): 随机方向生成器种子。
        atol (float | None): 一阶与前向绝对容差；`None` 时按输入精度选取默认预算。
        rtol (float | None): 一阶与前向相对容差；`None` 时按输入精度选取默认预算。

    Returns:
        VerificationReport: 包含前向、一阶/二阶坐标与参数导数误差指标的完整验证报告。
    """
    from torch.func import functional_call

    pos_raw = source_data[POSITIONS_KEY]
    is_double = pos_raw.dtype == torch.float64
    atol_1 = (1e-10 if is_double else 1e-5) if atol is None else float(atol)
    rtol_1 = (1e-8 if is_double else 1e-4) if rtol is None else float(rtol)
    atol_2 = 1e-8 if is_double else 1e-4
    rtol_2 = 1e-6 if is_double else 1e-3

    rme_plan = DeePTBOrbitalRMEPlan(target.orbital_spec)
    native_base = convert_deeptb_e3_inputs(source_data, orbital_spec=target.orbital_spec)
    anchor = target.backbone.out_node.weights

    def _run_reference(module: nn.Module, pos_val: torch.Tensor) -> dict[str, torch.Tensor]:
        ref_in = {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in source_data.items()
            if k
            not in (
                "edge_vectors",
                "edge_lengths",
                "node_attrs",
                "node_features",
                "edge_features",
                "edge_overlap",
            )
        }
        ref_in[POSITIONS_KEY] = pos_val
        ref_out = module(ref_in)
        nf = ref_out[NODE_FEATURES_KEY]
        ef = ref_out[EDGE_FEATURES_KEY]
        return {
            NODE_FEATURES_KEY: nf,
            EDGE_FEATURES_KEY: ef,
            "combined_features": torch.cat((nf, ef), dim=0),
        }

    def _make_target_inputs(pos_val: torch.Tensor) -> dict[str, torch.Tensor]:
        tgt_in = {
            k: (v.to(anchor.device) if isinstance(v, torch.Tensor) else v)
            for k, v in native_base.items()
        }
        tgt_in[POSITIONS_KEY] = pos_val.to(device=anchor.device, dtype=anchor.dtype)
        return tgt_in

    def _extract_target_outputs(
        tgt_out: Mapping[str, torch.Tensor], ref_like: torch.Tensor
    ) -> dict[str, torch.Tensor]:
        nf = tgt_out[NODE_FEATURES_KEY]
        ef = tgt_out[EDGE_FEATURES_KEY]
        if not target.factorize:
            nf = rme_plan.rme_to_reference(nf)
            ef = rme_plan.rme_to_reference(ef)
        nf = nf.to(device=ref_like.device, dtype=ref_like.dtype)
        ef = ef.to(device=ref_like.device, dtype=ref_like.dtype)
        return {
            NODE_FEATURES_KEY: nf,
            EDGE_FEATURES_KEY: ef,
            "combined_features": torch.cat((nf, ef), dim=0),
        }

    def _run_target(module: nn.Module, pos_val: torch.Tensor) -> dict[str, torch.Tensor]:
        return _extract_target_outputs(module(_make_target_inputs(pos_val)), pos_val)

    states = {
        module: module.training
        for model in (reference, target)
        for module in model.modules()
    }
    try:
        reference.eval()
        target.eval()
        pos_detached = pos_raw.detach().clone()

        # 1. Forward parity
        with torch.no_grad():
            ref_out = _run_reference(reference, pos_detached)
            tgt_out_fwd = _run_target(target, pos_detached)
        report = compare_outputs(
            ref_out,
            tgt_out_fwd,
            {
                NODE_FEATURES_KEY: (-1,),
                EDGE_FEATURES_KEY: (-1,),
                "combined_features": (-1,),
            },
            atol=atol_1,
            rtol=rtol_1,
        )

        # Deterministic unit-norm covector projection over combined_features
        # (unit norm keeps |L| = O(1) so fp32 finite-difference roundoff stays well below 1e-5)
        combined_shape = ref_out["combined_features"].shape
        covector = torch.linspace(
            -0.73,
            1.17,
            int(ref_out["combined_features"].numel()),
            dtype=pos_raw.dtype,
            device=pos_raw.device,
        ).reshape(combined_shape)
        covector = covector / covector.norm().clamp_min(1e-12)

        def _ref_scalar(pos_val: torch.Tensor) -> torch.Tensor:
            with torch.no_grad():
                return (_run_reference(reference, pos_val.detach())["combined_features"] * covector).sum()

        def _tgt_scalar(pos_val: torch.Tensor) -> torch.Tensor:
            return (_run_target(target, pos_val)["combined_features"] * covector).sum()

        # In fp32, evaluate target 1st-grad FD oracle in fp64 (exact same weights cast to fp64)
        # so the FD oracle has zero fp32 cancellation noise while still checking fp32 analytic HVP.
        target_fd_oracle = target if is_double else copy.deepcopy(target).to(dtype=torch.float64)
        covector_fd = covector if is_double else covector.to(dtype=torch.float64)

        def _tgt_grad_fn_fd(pos_val: torch.Tensor) -> torch.Tensor:
            p = pos_val.detach().clone().requires_grad_(True)
            tgt_in = {
                k: (
                    v.to(
                        device=anchor.device,
                        dtype=(torch.float64 if v.is_floating_point() else v.dtype),
                    )
                    if isinstance(v, torch.Tensor)
                    else v
                )
                for k, v in native_base.items()
            }
            tgt_in[POSITIONS_KEY] = p.to(device=anchor.device, dtype=torch.float64)
            tgt_out = _extract_target_outputs(target_fd_oracle(tgt_in), p)
            loss_val = (tgt_out["combined_features"] * covector_fd).sum()
            return torch.autograd.grad(loss_val, p)[0].detach()

        # 2. Input 1st-order directional derivatives & 2nd-order HVP
        gen = torch.Generator(device="cpu").manual_seed(seed + 1009)
        pos_directions: list[torch.Tensor] = []
        for _ in range(max(1, int(input_hvp_projections))):
            v = torch.randn(pos_raw.shape, generator=gen, dtype=pos_raw.dtype).to(pos_raw.device)
            v = v / v.norm().clamp_min(1e-12)
            pos_directions.append(v)

        with torch.enable_grad():
            pos_tgt = pos_detached.clone().requires_grad_(True)
            loss_tgt = _tgt_scalar(pos_tgt)
            g_pos_tgt = torch.autograd.grad(loss_tgt, pos_tgt, create_graph=True)[0]

            fd_step = 0.004 if is_double else 0.04
            fd_jvp_atol = atol_1 if is_double else atol_2
            fd_jvp_rtol = rtol_1 if is_double else rtol_2
            for idx, direction in enumerate(pos_directions):
                # 1st-order directional derivative vs unmodified reference 6th-order FD
                ref_jvp = finite_difference_jvp(
                    _ref_scalar,
                    (pos_detached,),
                    (direction,),
                    step=fd_step,
                    atol=fd_jvp_atol,
                    rtol=fd_jvp_rtol,
                    seed=seed,
                )
                tgt_jvp = (g_pos_tgt.detach() * direction).sum()
                report.comparisons[f"input_gradient/dir_{idx}"] = compare_tensor(
                    ref_jvp.reshape(1),
                    tgt_jvp.reshape(1),
                    representation_axes=(0,),
                    atol=fd_jvp_atol,
                    rtol=fd_jvp_rtol,
                    name=f"input_gradient/dir_{idx}",
                )

                # 2nd-order analytic HVP of DeePTBE3 vs 6th-order FD of its 1st-order grad
                hvp_tgt = torch.autograd.grad(
                    (g_pos_tgt * direction).sum(),
                    pos_tgt,
                    retain_graph=(idx + 1 < len(pos_directions)),
                )[0].detach()
                hvp_fd = finite_difference_jvp(
                    _tgt_grad_fn_fd,
                    (pos_detached.to(dtype=torch.float64),),
                    (direction.to(dtype=torch.float64),),
                    step=0.004,
                    atol=1e-8,
                    rtol=1e-6,
                    seed=seed,
                ).to(dtype=pos_raw.dtype)
                report.comparisons[f"input_hvp/dir_{idx}"] = compare_tensor(
                    hvp_fd,
                    hvp_tgt,
                    representation_axes=(-1,),
                    atol=atol_2,
                    rtol=rtol_2,
                    name=f"input_hvp/dir_{idx}",
                )

                # In fp64, also compare directional curvature v^T H v against unmodified reference
                if is_double:
                    h2 = 0.004
                    f0 = _ref_scalar(pos_detached)
                    fp1 = _ref_scalar(pos_detached + h2 * direction)
                    fm1 = _ref_scalar(pos_detached - h2 * direction)
                    fp2 = _ref_scalar(pos_detached + 2.0 * h2 * direction)
                    fm2 = _ref_scalar(pos_detached - 2.0 * h2 * direction)
                    fp3 = _ref_scalar(pos_detached + 3.0 * h2 * direction)
                    fm3 = _ref_scalar(pos_detached - 3.0 * h2 * direction)
                    ref_curv = (
                        2.0 * (fp3 + fm3)
                        - 27.0 * (fp2 + fm2)
                        + 270.0 * (fp1 + fm1)
                        - 490.0 * f0
                    ) / (180.0 * h2 * h2)
                    tgt_curv = (direction * hvp_tgt).sum()
                    report.comparisons[f"input_hvp/ref_curvature_dir_{idx}"] = compare_tensor(
                        ref_curv.reshape(1),
                        tgt_curv.reshape(1),
                        representation_axes=(0,),
                        atol=atol_2,
                        rtol=rtol_2,
                        name=f"input_hvp/ref_curvature_dir_{idx}",
                    )

        report.scope.update({"input_gradients", "input_hvp"})
        report.derivative_objective = (
            "covector(combined_features) [ref pos-AD via 6th-order FD due to upstream SO2_Linear inplace]"
        )

        # 3. Parameter gradients, cross 2nd derivatives, and multi-direction parameter HVP
        if not check_parameters:
            report.not_checked["parameter_gradients"] = "check_parameters=False"
            return report

        session = _conversion_session(reference, target)
        used = {key for item in session.report.transforms for key in item.sources}
        for key, entry in session.report.source.items():
            if key not in used and entry.trainable is None:
                session.report.ignore(
                    key, "Fixed reference e3nn / SeparableLayerNorm / CG buffer"
                )
        for key, entry in session.report.target.items():
            if not session.has_mapping(key) and entry.trainable is None:
                session.report.generate(
                    key, "Analytically reconstructed equitorch SH / Wigner-D / CG / index buffer"
                )
        session.report.require_complete()
        session.report.validate_modules(reference, target)

        source_all = dict(reference.named_parameters(remove_duplicate=False))
        source_all.update(dict(reference.named_buffers(remove_duplicate=False)))
        active = {
            name: value
            for name, value in reference.named_parameters()
            if value.requires_grad
        }
        mapped = session.report.mapped_parameters(source_all, target=target)
        expected_targets = {
            name for name, _ in target.named_parameters(remove_duplicate=False)
        }
        if set(mapped) != expected_targets:
            raise VerificationError(
                "Executable parameter map must cover every target parameter"
            )

        active_names = tuple(active.keys())
        active_params = tuple(active.values())

        with torch.enable_grad():
            # Unmodified reference with fixed pos -> exact analytic 1st & 2nd parameter AD
            loss_ref_p = (
                _run_reference(reference, pos_detached)["combined_features"] * covector
            ).sum()
            ref_param_grads = torch.autograd.grad(
                loss_ref_p,
                active_params,
                create_graph=bool(parameter_hvp_projections),
                allow_unused=True,
            )

            # Target via functional_call in source parameter coordinates -> exact analytic 1st, cross & 2nd AD
            pos_tgt_p = pos_detached.clone().requires_grad_(True)
            tgt_out_p = _extract_target_outputs(
                functional_call(
                    target,
                    mapped,
                    (_make_target_inputs(pos_tgt_p),),
                    tie_weights=True,
                ),
                pos_tgt_p,
            )
            loss_tgt_p = (tgt_out_p["combined_features"] * covector).sum()
            tgt_all_grads = torch.autograd.grad(
                loss_tgt_p,
                (pos_tgt_p, *active_params),
                create_graph=True,
                allow_unused=True,
            )
            tgt_pos_grad_p = tgt_all_grads[0]
            tgt_param_grads = tgt_all_grads[1:]

            for name, p, g_ref, g_tgt in zip(
                active_names, active_params, ref_param_grads, tgt_param_grads
            ):
                if (g_ref is None) != (g_tgt is None):
                    raise VerificationError(
                        f"parameter_gradient/{name}: active status mismatch "
                        f"(ref={g_ref is not None}, tgt={g_tgt is not None})"
                    )
                if g_ref is None:
                    continue
                report.comparisons[f"parameter_gradient/{name}"] = compare_tensor(
                    g_ref.detach(),
                    g_tgt.detach(),
                    representation_axes=tuple(range(p.ndim)),
                    atol=atol_1,
                    rtol=rtol_1,
                    name=f"parameter_gradient/{name}",
                )

            # Cross 2nd derivative: d/dtheta (grad_pos L · tangent)
            tangent = pos_directions[0]
            tgt_mixed = torch.autograd.grad(
                (tgt_pos_grad_p * tangent).sum(),
                active_params,
                allow_unused=True,
                retain_graph=bool(parameter_hvp_projections),
            )

            def _ref_param_grads_at(pos_val: torch.Tensor) -> tuple[torch.Tensor, ...]:
                loss_val = (
                    _run_reference(reference, pos_val.detach())["combined_features"] * covector
                ).sum()
                grads = torch.autograd.grad(loss_val, active_params, allow_unused=True)
                return tuple(
                    torch.zeros_like(p) if g is None else g.detach()
                    for p, g in zip(active_params, grads)
                )

            # Adaptive 6th-order central FD of reference analytic parameter gradients wrt pos
            norm_t = max(1.0, float(torch.linalg.vector_norm(tangent).item()))
            step_m = (0.004 if is_double else 0.04) / norm_t
            cache_m: dict[float, tuple[torch.Tensor, ...]] = {}

            def _sample_m(dist: float) -> tuple[torch.Tensor, ...]:
                if dist not in cache_m:
                    cache_m[dist] = _ref_param_grads_at(pos_detached + dist * tangent)
                return cache_m[dist]

            def _stencil_m(h: float) -> tuple[torch.Tensor, ...]:
                plus = [_sample_m(k * h) for k in (1, 2, 3)]
                minus = [_sample_m(-k * h) for k in (1, 2, 3)]
                return tuple(
                    (45.0 * (a - d) - 9.0 * (b - e) + (c - f)) / (60.0 * h)
                    for a, b, c, d, e, f in zip(*plus, *minus)
                )

            coarse_m = _stencil_m(step_m)
            ref_mixed = coarse_m
            converged_m = False
            failures_m: list[str] = []
            for _ in range(4):
                step_m /= 2.0
                fine_m = _stencil_m(step_m)
                try:
                    for name, a, b in zip(active_names, coarse_m, fine_m):
                        if a.numel():
                            compare_tensor(
                                a,
                                b,
                                representation_axes=tuple(range(a.ndim)),
                                atol=atol_2,
                                rtol=rtol_2,
                                name=f"source_mixed_fd_convergence/{name}",
                            )
                except VerificationError as err:
                    failures_m.append(f"step={step_m:.3e}: {err}")
                    coarse_m = fine_m
                else:
                    ref_mixed = fine_m
                    converged_m = True
                    break
            if not converged_m:
                raise VerificationError(
                    "Source mixed FD did not converge: " + "; ".join(failures_m)
                )

            for name, p, m_ref, m_tgt in zip(
                active_names, active_params, ref_mixed, tgt_mixed
            ):
                m_tgt_t = torch.zeros_like(p) if m_tgt is None else m_tgt.detach()
                report.comparisons[f"input_parameter_mixed/{name}"] = compare_tensor(
                    m_ref,
                    m_tgt_t,
                    representation_axes=tuple(range(p.ndim)),
                    atol=atol_2,
                    rtol=rtol_2,
                    name=f"input_parameter_mixed/{name}",
                )

            # Multi-direction analytic parameter HVP on both unmodified reference and target
            p_gen = torch.Generator(device="cpu").manual_seed(seed + 2027)
            for proj_idx in range(int(parameter_hvp_projections)):
                p_dirs = tuple(
                    torch.randn(p.shape, generator=p_gen, dtype=p.dtype).to(p.device)
                    for p in active_params
                )
                ref_inner = sum(
                    (g * d).sum()
                    for g, d in zip(ref_param_grads, p_dirs)
                    if g is not None
                )
                tgt_inner = sum(
                    (g * d).sum()
                    for g, d in zip(tgt_param_grads, p_dirs)
                    if g is not None
                )
                keep = proj_idx + 1 < int(parameter_hvp_projections)
                ref_hvp = torch.autograd.grad(
                    ref_inner, active_params, allow_unused=True, retain_graph=keep
                )
                tgt_hvp = torch.autograd.grad(
                    tgt_inner, active_params, allow_unused=True, retain_graph=keep
                )
                for name, p, hr, ht in zip(active_names, active_params, ref_hvp, tgt_hvp):
                    hr_t = torch.zeros_like(p) if hr is None else hr.detach()
                    ht_t = torch.zeros_like(p) if ht is None else ht.detach()
                    report.comparisons[f"parameter_hvp/{proj_idx}/{name}"] = compare_tensor(
                        hr_t,
                        ht_t,
                        representation_axes=tuple(range(p.ndim)),
                        atol=atol_2,
                        rtol=rtol_2,
                        name=f"parameter_hvp/{proj_idx}/{name}",
                    )

        report.scope.update({"parameter_gradients", "input_parameter_mixed"})
        if parameter_hvp_projections > 0:
            report.scope.add("parameter_hvp")
        report.parameter_objective = (
            "covector(combined_features) in source parameter coordinates "
            f"(analytic param grad & {parameter_hvp_projections}-dir param HVP; "
            "6th-order pos-FD for source cross 2nd deriv)"
        )
        return report
    finally:
        for module, was_training in states.items():
            module.train(was_training)


__all__ = [
    "DeePTBSO2LinearConversionPlan",
    "DeePTBOrbitalRMEPlan",
    "build_deeptb_e3_from_source",
    "convert_deeptb_e3_model",
    "convert_deeptb_e3_inputs",
    "verify_deeptb_e3_equivalence",
]
