r"""SO(3)/O(3) 带权张量积与完整无参数张量积。

multiplicity 与独立通道 C 分别声明。基础副本路径确定表示连接，
通道模式确定两输入与输出的通道匹配，权重按通道与路径组织。

可分组的路径使用批量 SegmentedPolynomial 执行。其余 uuu 路径使用
基于 e3nn 指令的计算图，u1u 和 uu1 路径使用分段多项式执行。
后端由数学路径、模式及执行配置选择，接口保留同一参数坐标与归一化。
"""

from __future__ import annotations

from typing import Literal, Optional

import torch
import torch.nn as nn

import cuequivariance as cue
import cuequivariance_torch as cuet

from ._execution import RebuildableExecution, weighted_tp_grouping_enabled
from ._indexing import gather_axis
from ..irreps.o3 import Irreps
from ..irreps.blocks import IrrepsLayout
from ..irreps.channeled import ChanneledIrreps
from ..irreps.layout import TransposeIrrepsLayout

from ..irreps.tensor_product import (
    TensorProductPlan,
    representation_copies,
)


# ---------------------------------------------------------------------------
# helpers（共享：解析/布局/权重契约）
# ---------------------------------------------------------------------------


def _to_cue_irreps(irreps: Irreps) -> cue.Irreps:
    r"""将equitorch表示转换为O(3)或SO(3)的cue.Irreps。
    """
    group = "O3" if irreps.has_parity else "SO3"
    return cue.Irreps(group, str(irreps))


def _group_class(irreps: Irreps):
    r"""依据表示的宇称声明选择O(3)或SO(3)群类。
    """
    return cue.O3 if irreps.has_parity else cue.SO3


def _sort_irreps(irreps: Irreps) -> Irreps:
    # 排序键与 Irreps 构造一致（2026-08-14：同 l 时 e<o，用户确认）
    pairs = sorted(irreps, key=lambda x: (x[1].l, -x[1].p if x[1].p is not None else 2))
    return Irreps(pairs)


def _declared_channels(layouts, mode):
    r"""独立于各基础多重度验证通道角色。
    """
    if mode not in ("uuu", "u1u", "uu1"):
        raise ValueError(f"Unknown tensor-product mode: {mode}")
    channels = layouts[0].channels
    expected = (channels, 1 if mode == "u1u" else channels)
    if len(layouts) == 3:
        expected += (1 if mode == "uu1" else channels,)
    if tuple(layout.channels for layout in layouts) != expected:
        raise ValueError(
            f"Declared tensor-product channels must follow {mode}: {expected}"
        )
    return channels




# ---------------------------------------------------------------------------
# 后端模块（实现策略，00 §5.3 变体）
# ---------------------------------------------------------------------------


class _E3nnTPBackend(nn.Module):
    r"""按 e3nn uuu 指令执行共享或逐样本权重张量积。

    构造期使用 eager 图并恢复调用方全局 jit_mode，计算图支持输入与参数的
    自动微分。输入按 mul_ir 存储，权重按路径优先、通道在内排列。

    Args:
        base_in1: 第一输入的基础表示。
        base_in2: 第二输入的基础表示。
        base_out: 基础输出表示。
        C: 逐一匹配的通道数。
        expand_paths: 实际基础副本三元组。
    """

    def __init__(self, base_in1, base_in2, base_out, C, expand_paths):
        super().__init__()
        import e3nn.o3
        from e3nn.util.jit import get_optimization_defaults, set_optimization_defaults

        def _s(ir):
            # e3nn 仅 O(3)（parity 必须 ±1）；SO(3)（p=None）等价于全 e
            return str(ir) if ir.p is not None else f"{ir.l}e"

        s1 = "+".join(f"{C}x{_s(ir)}" for mul, ir in base_in1 for _ in range(mul))
        s2 = "+".join(f"{C}x{_s(ir)}" for mul, ir in base_in2 for _ in range(mul))
        s3 = "+".join(f"{C}x{_s(ir)}" for mul, ir in base_out for _ in range(mul))
        # 指令 = expand_paths 子集（副本段三元组 (I,J,K)，与自定义 paths 一致）
        instr = [
            (first, second, output, "uuu", True)
            for first, second, output in expand_paths
        ]
        # Shared and per-sample weights use the matching e3nn execution graph.
        _saved_jit_mode = get_optimization_defaults()["jit_mode"]
        try:
            # 强制 eager（见类 docstring，2026-08-14）：避免外部 jit_mode
            # 污染导致 fx 图构造期被 script、阻断 dynamo 追踪
            set_optimization_defaults(jit_mode="eager")
            self._tp = e3nn.o3.TensorProduct(
                s1,
                s2,
                s3,
                instr,
                irrep_normalization="component",
                path_normalization="element",
                shared_weights=False,
                internal_weights=False,
            )
            self._tp_shared = e3nn.o3.TensorProduct(
                s1,
                s2,
                s3,
                instr,
                irrep_normalization="component",
                path_normalization="element",
                shared_weights=True,
                internal_weights=False,
            )
        finally:
            set_optimization_defaults(jit_mode=_saved_jit_mode)
        # 后端生成的 CG、mask 和空权重是派生常量，切换执行方式共享参数状态。
        for module in self.modules():
            module._non_persistent_buffers_set.update(module._buffers)
        self.weight_numel = self._tp.weight_numel

    def forward(self, x1_e, x2_e, w_e):
        r"""应用共享(W,)或逐样本(N,W)的系数声明。
        """
        if w_e.ndim == 1:
            return self._tp_shared(x1_e, x2_e, w_e)
        return self._tp(x1_e, x2_e, w_e)


class _CuetExecution(RebuildableExecution):
    r"""随模块device/dtype变换选择并重建cuet执行对象。

    执行构造依据模块实际设备，避免仅凭CUDA可用性给CPU模块选择GPU内核。
    内核math_dtype也需与模块计算精度一致，因此重建位于Module.to流程，
    不发生在前向或编译期间。
    """

    def _initialize_execution(self, polynomial):
        self._poly = polynomial
        self.register_buffer("_execution_anchor", torch.empty(0), persistent=False)
        self._build_execution()

    execution_members = ("_tp",)

    def _build_execution(self):
        anchor = self._execution_anchor
        method = self.execution_method(anchor, "fused_tp")
        math_dtype = torch.float64 if anchor.dtype == torch.float64 else torch.float32
        self._tp = cuet.SegmentedPolynomial(
            self._poly, method=method, math_dtype=math_dtype
        ).to(anchor)
        self._finalize_execution()

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        self._build_execution()
        return self


class _CuetTPBackend(_CuetExecution):
    r"""用分段多项式执行 u1u 或 uu1 带权耦合。

    操作数按基础副本分段，独立通道由模式声明。数学描述符在构造期建立，
    设备或精度切换时重建相应执行对象。
    """

    def __init__(self, base_in1, base_in2, base_out, C, mode, expand_paths):
        super().__init__()
        G = _group_class(base_in1)
        cue1 = _to_cue_irreps(base_in1)
        cue2 = _to_cue_irreps(base_in2)
        cue3 = _to_cue_irreps(base_out)
        segs1 = representation_copies(base_in1)
        segs2 = representation_copies(base_in2)
        segs3 = representation_copies(base_out)
        sub = "uv,iu,jv,ku+ijk" if mode == "u1u" else "uw,iu,ju,kw+ijk"
        d = cue.SegmentedTensorProduct.from_subscripts(sub)
        for a, i, dim in segs1:
            d.add_segment(1, (dim, C))
        for a, i, dim in segs2:
            d.add_segment(2, (dim, C if mode != "u1u" else 1))
        for a, i, dim in segs3:
            d.add_segment(3, (dim, C if mode != "uu1" else 1))
        for first, second, output in expand_paths:
            _, ir1 = cue1[segs1[first][0]]
            _, ir2 = cue2[segs2[second][0]]
            _, ir3 = cue3[segs3[output][0]]
            for cg in G.clebsch_gordan(ir1, ir2, ir3):
                d.add_path((C, 1), first, second, output, c=cg)
        d = d.normalize_paths_for_operand(-1)
        poly = cue.SegmentedPolynomial.eval_last_operand(d)
        self._initialize_execution(poly)
        self.weight_numel = int(poly.inputs[0].size)

    def forward(self, inputs):
        r"""调用cuet带权张量积后端执行前向。
        """
        return self._tp([value.contiguous() for value in inputs])[0]


class _CuetFullTPBackend(_CuetExecution):
    """按基础耦合块批量执行 multiplicity 的无权重完整张量积。"""

    def __init__(self, plan):
        super().__init__()
        base_in1, base_in2 = plan.irreps_in1, plan.irreps_in2
        C, mode = plan.channels, plan.mode
        G = _group_class(base_in1)
        cue1, cue2 = list(_to_cue_irreps(base_in1)), list(_to_cue_irreps(base_in2))
        subscripts = {
            "uuu": "aiu,bju,abku+ijk",
            "u1u": "aiu,bjv,abku+ijk",
            "uu1": "aiu,bju,abk+ijk",
        }[mode]
        d = cue.SegmentedTensorProduct.from_subscripts(subscripts)
        for mu, ir in base_in1:
            d.add_segment(0, (mu, ir.dim, C))
        for mu, ir in base_in2:
            d.add_segment(1, (mu, ir.dim, 1 if mode == "u1u" else C))
        for first, second, output in plan.paths:
            mu, ir1 = cue1[first]
            nu, ir2 = cue2[second]
            out = plan.output_blocks[output][1]
            _, ir3 = _to_cue_irreps(Irreps([(1, out)]))[0]
            shape = (mu, nu, out.dim) + (() if mode == "uu1" else (C,))
            d.add_segment(2, shape)
            for cg in G.clebsch_gordan(ir1, ir2, ir3):
                d.add_path(first, second, output, c=cg)
        # 与 _CuetTPBackend 一致：输出 operand 路径归一化（否则 CG 缩放
        # 与带权重 TP 不同，2026-08-12 对拍修复）
        d = d.normalize_paths_for_operand(-1)
        poly = cue.SegmentedPolynomial.eval_last_operand(d)
        self._initialize_execution(poly)

    def forward(self, x1_c, x2_c):
        r"""调用cuet完整张量积后端执行前向。
        """
        return self._tp([x1_c.contiguous(), x2_c.contiguous()])[0]


# ---------------------------------------------------------------------------
# TensorProduct（薄壳）
# ---------------------------------------------------------------------------


class TensorProduct(nn.Module):
    r"""加权 SO(3)/O(3) 张量积。

    通道耦合模式按模块统一声明：

    - `uuu`：三端通道数相同（逐一对应），每条路径持有逐通道 `(C,)` 权重。
    - `u1u`：第二输入为单通道（由全部输出通道共享），输出保持 `C` 通道。
    - `uu1`：两输入通道逐一对应并归约为单通道输出。

    uuu 模式逐通道计算

    $$z_{n,m_3,K,r}=\sum_{(I,J,K)\in\mathcal{P}}W_{r,I,J,K}
        \sum_{m_1,m_2}C^{(I,J,K)}_{m_1m_2m_3}
        x_{1,n,m_1,I,r}x_{2,n,m_2,J,r}.$$

    I=(a,i) 为全局副本指标，a 为块、i 为块内副本，路径集包含合法 CG 三元组。
    权重为 $W\in\mathbb{R}^{C\times|\mathcal{P}|}$，元素数为 $C|\mathcal P|$。
    仅在选定的表示块三元组内采用全部副本组合时，路径数才是 $\sum_{(a,b,c)}\mu_a\mu_b\mu_c$。
    u1u 广播第二输入，uu1 对通道求和。结构化路径使用分组分段多项式，其他路径按模式选择通用后端。
    后端布局由固定计划桥接。

    Example: 示例
        ```python
        tp = TensorProduct(
            ChanneledIrreps(Irreps("4x0e+2x1o"), 16),
            Irreps("1x0e+1x1o"),
            ChanneledIrreps(Irreps("4x0e+2x1o+1x2e"), 16), mode="u1u")
        tp.C  # 16，独立于基础副本数显式声明
        y = tp(x1, x2)  # x1 为 (N,D_base1,16)，x2 为 (N,D_base2)
        ```

    两输入共同变换时，固定 CG 映射满足交织关系
    C(rho_1(g) tensor rho_2(g))=rho_out(g)C。路径权重承载平凡表示，
    O(3) 下为偶标量，SO(3) 或 SO(2) 下为不变标量。因此对固定权重有

    $$
     F(\rho_1(g)x,\rho_2(g)y;w)=\rho_{\rm out}(g)F(x,y;w).
    $$

    若外部权重由输入生成，还须满足 w(rho_1(g)x,rho_2(g)y)=w(x,y)。

    Args:
        irreps_in1 (Irreps | ChanneledIrreps | str | tuple): 基础副本声明，普通
            Irreps 声明 C=1，ChanneledIrreps 声明独立 C，第一输入始终保留通道轴。
        irreps_in2 (Irreps | ChanneledIrreps | str | tuple): 第二输入的基础副本与
            模式通道声明。u1u 的普通表示使用 (N,D2)，显式单通道表示使用 (N,D2,1)。
        irreps_out (Irreps | ChanneledIrreps | str | tuple): 基础输出副本。uu1 的
            普通表示返回 (N,D3)，显式单通道表示返回 (N,D3,1)。
        mode: 通道耦合模式 `"uuu"`、`"u1u"` 或 `"uu1"`，分别表示三端通道逐一对应、
            第二输入单通道共享、以及双输入通道对应后归约为单通道输出。
        paths: 可选基础表示块路径子集 `[(i1, i2, i3), ...]`，其中 `i1, i2, i3`
            分别为第一输入、第二输入与输出表示序列从零开始的规范块号；`None` 枚举全部合法 CG 三元组。
        copy_paths (typing.Sequence[tuple[int, int, int]] | None): 可选全局输入、
            输入及输出副本三元组，仅保留声明连接与独立参数。
        internal_weights: 是否持有 (C,num_copy_paths) 权重，采用方差保持随机初始化。
            外部权重在前向传入，模块不保存该权重。

    Attributes:
        input_transposes: 构造期共享块布局计划，uuu 后端将基础副本与 C 展开，
            其他模式转置基础副本并保留独立 C。
        output_transpose: 固定逆向后端布局计划。

    Raises:
        ValueError: 混合使用 SO(3) 与 O(3) 表示。
        ValueError: 操作数通道声明与模式不匹配。
        ValueError: 缺少合法 CG 路径。

    Note:
        与 e3nn instruction 的对应：将 equitorch 的某个基础副本在 e3nn 侧展开为
        multiplicity 等于独立通道数 C 的重复块后，`uuu` 对应 e3nn `uuu`，
        `u1u` 对应第二输入 multiplicity 轴 v 长度为 1 的 `uvu`，`uu1` 对应
        输出 multiplicity 轴 w 长度为 1 的 `uuw`（注意轴长度为 1 与索引为 1 的区别）。
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        irreps_out,
        mode: Literal["uuu", "u1u", "uu1"] = "uuu",
        paths: Optional[list[tuple[int, int, int]]] = None,
        internal_weights: bool = True,
        *,
        copy_paths=None,
    ):
        super().__init__()

        first, second, last = (
            IrrepsLayout(value) for value in (irreps_in1, irreps_in2, irreps_out)
        )
        self.input_layouts, self.output_layout = (first, second), last
        C = _declared_channels((first, second, last), mode)
        base_in1, base_in2, base_out = first.irreps, second.irreps, last.irreps
        if (
            base_in1.has_parity != base_in2.has_parity
            or base_in2.has_parity != base_out.has_parity
        ):
            raise ValueError("Cannot mix SO(3) and O(3) in TensorProduct")
        self.irreps_in1, self.irreps_in2, self.irreps_out = (
            layout.irreps * layout.channels for layout in (first, second, last)
        )
        self.mode = mode
        self.C = C
        self.irreps_in1_base = base_in1
        self.irreps_in2_base = base_in2
        self.irreps_out_base = base_out
        self.input_transposes = nn.ModuleList(
            TransposeIrrepsLayout(layout.irreps * layout.channels if mode == "uuu" else layout.irreps)
            for layout in (first, second)
        )
        self.output_transpose = TransposeIrrepsLayout(
            last.irreps * last.channels if mode == "uuu" else last.irreps
        )

        self.plan = TensorProductPlan(
            base_in1,
            base_in2,
            base_out,
            mode=mode,
            channels=C,
            paths=paths,
            copy_paths=copy_paths,
        )
        self.paths = list(self.plan.paths)
        self._expand_paths = list(self.plan.weight_paths)

        # 后端选择（2026-08-08 用户决定）：
        # uuu → e3nn；u1u/uu1 → cuet fused_tp
        self.grouped_execution = weighted_tp_grouping_enabled() and any(
            group.pattern != "sparse" and len(group.path_indices) > 1
            for group in self.plan.execution_groups
        )
        if self.grouped_execution:
            from ._weighted_tp import GroupedWeightedTP

            labels = [
                tuple(ir for _, ir in _to_cue_irreps(layout.irreps))
                for layout in (first, second, last)
            ]
            G = _group_class(base_in1)
            coefficients = []
            for group in self.plan.execution_groups:
                irreps = tuple(label[index] for label, index in zip(labels, group.blocks))
                cg = G.clebsch_gordan(*irreps)[0].astype("float64")
                scale = self.plan.copy_paths[group.path_indices[0]].wigner3j_scale
                coefficients.append(cg * (scale / float((cg * cg).sum()) ** 0.5))
            self.backend = GroupedWeightedTP(
                self.plan, (first, second, last), coefficients,
            )
        elif mode == "uuu":
            self.backend = _E3nnTPBackend(
                base_in1, base_in2, base_out, C, self._expand_paths
            )
        else:
            self.backend = _CuetTPBackend(
                base_in1, base_in2, base_out, C, mode, self._expand_paths
            )

        self.internal_weights = internal_weights
        if internal_weights:
            # W ∈ R^{C×|P|}（channel 行 × path 列，2026-08-08 语义）
            self.weights = nn.Parameter(torch.randn(C, len(self._expand_paths)))
        else:
            self.register_buffer("weights", None)

    @property
    def weight_numel(self) -> int:
        r"""返回扁平权重向量的元素数量。"""
        return int(self.backend.weight_numel)

    @property
    def weight_paths(self) -> tuple[tuple[int, int, int], ...]:
        r"""按实际路径权重列顺序返回展开的副本三元组。

        paths 描述基础块选择并可保留调用方顺序，后端展开副本后按字典序排列三元组。
        转换时必须使用该不可变列计划确定实际参数顺序。
        """
        return tuple(self._expand_paths)

    @property
    def num_paths(self) -> int:
        r"""返回基础路径数量。"""
        return len(self.paths)

    def forward(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""按规范三维布局逐通道计算张量积。

        Args:
            x1: (N,D_base1,C)，块内采用 (m,i,r) 顺序，i 为基础副本索引。
            x2: uuu/uu1 模式为 (N,D_base2,C)。u1u 模式在构造时声明普通扁平
                或显式单通道存储。
            weight: 可选共享权重 (C,|P|) 或逐样本权重 (N,C,|P|)。

        Returns:
            uuu/u1u 为 (N,D_base3,C)，uu1 按输出声明返回扁平或显式单通道存储。

        Note:
            外部路径权重为不变标量，条件权重生成器须保持两输入共同群作用下的不变性。
        """
        if x1.ndim != 3:
            raise ValueError(
                "TP first input requires explicit batch/coefficient/channel axes"
            )
        N = x1.shape[0]
        C = self.C
        dim_b_out = self.irreps_out_base.dim

        w = weight if weight is not None else self.weights
        if w is None:
            raise ValueError("Weights required when internal_weights=False")

        expected_first = (self.irreps_in1_base.dim, C)
        expected_second = (self.irreps_in2_base.dim, 1 if self.mode == "u1u" else C)
        if x1.ndim != 3 or tuple(x1.shape[1:]) != expected_first:
            raise ValueError("TP first input coefficient/channel shape differs")
        if self.mode == "u1u" and not self.input_layouts[1].channeled:
            valid_second = x2.shape == (N, expected_second[0])
        else:
            valid_second = x2.shape == (N, *expected_second)
        if not valid_second:
            raise ValueError("TP second input coefficient/channel shape differs")
        paths = len(self.plan.copy_paths)
        if w.shape not in ((C, paths), (N, C, paths)):
            raise ValueError("TP weight copy-path/channel shape differs")
        if N == 0:
            shape = (N, dim_b_out) if self.mode == "uu1" else (N, dim_b_out, C)
            output = (
                x1.new_zeros(shape)
                + (x1.square().sum() + x2.square().sum() + w.square().sum()) * 0
            )
            return (
                output.unsqueeze(-1)
                if self.mode == "uu1" and self.output_layout.channeled
                else output
            )

        if self.grouped_execution:
            packed_weight = w.transpose(-1, -2).reshape(-1, self.weight_numel)
            result = self.backend(
                [packed_weight,
                 x1.reshape(N, self.input_layouts[0].flat_dim),
                 x2.reshape(N, self.input_layouts[1].flat_dim)]
            ).reshape(N, dim_b_out, self.output_layout.channels)
            return (
                result if self.mode != "uu1" or self.output_layout.channeled
                else result.squeeze(-1)
            )

        if self.mode == "uuu":
            # e3nn 后端：mul_ir 副本序 + 指令序权重
            x1_e = self.input_transposes[0](x1.flatten(1))
            x2_e = self.input_transposes[1](x2.flatten(1))
            if w.ndim == 3:
                w_e = w.permute(0, 2, 1).reshape(N, self.weight_numel)  # (N, |P|·C)
            else:
                w_e = w.t().reshape(-1)  # shared (|P|·C,)
            y_e = self.backend(x1_e, x2_e, w_e)
            return self.output_transpose.mul_ir_to_ir_mul(y_e).reshape(N, dim_b_out, C)

        # u1u/uu1：cuet 后端（副本段序 + 段序权重）
        x1_c = self.input_transposes[0](x1.transpose(1, 2)).transpose(1, 2).flatten(1)
        if self.mode == "u1u":
            if self.input_layouts[1].channeled:
                x2 = x2[..., 0]
            x2_c = self.input_transposes[1](x2.unsqueeze(1)).squeeze(1)
        else:
            x2_c = self.input_transposes[1](x2.transpose(1, 2)).transpose(1, 2).flatten(1)
        if w.ndim == 3:
            w_c = w.permute(0, 2, 1).reshape(N, self.weight_numel)
        else:
            w_c = w.t().reshape(1, -1)
        y_c = self.backend([w_c, x1_c, x2_c])
        output_channels = self.output_layout.channels
        result = self.output_transpose.mul_ir_to_ir_mul(
            y_c.reshape(N, dim_b_out, output_channels).transpose(1, 2)
        ).transpose(1, 2)
        return result if self.mode != "uu1" or self.output_layout.channeled else result.squeeze(-1)

    def extra_repr(self) -> str:
        r"""返回张量积模块摘要。"""
        return (
            f"{self.irreps_in1} ⊗ {self.irreps_in2} → "
            f"{self.irreps_out} | mode={self.mode} | C={self.C}"
        )


# ---------------------------------------------------------------------------
# FullTensorProduct（薄壳）
# ---------------------------------------------------------------------------


class FullTensorProduct(nn.Module):
    r"""在规范输出存储中计算独立的无权重 CG 乘积。

    数学定义为

    $$
    \begin{gathered}
    z^{l_3,p_3,\alpha}_{m_3,(a,b),c}=s_\alpha\sum_{m_1,m_2}\mathrm{CG}^{l_3m_3}_{l_1m_1,l_2m_2}\,x^{l_1p_1}_{a m_1 c}y^{l_2p_2}_{b m_2 c}
    \end{gathered}
    $$

    alpha 标识角动量耦合路径，每对输入副本生成独立输出。u1u 将第二输入的通道固定为 1。uu1 对共同通道求和并按通道数开平方归一化。s 包含声明的 CG 与路径归一化。

    Args:
        irreps_in1 (Irreps | ChanneledIrreps | str | tuple): 基础副本声明，普通
            Irreps 声明 C=1，ChanneledIrreps 显式声明独立通道。
        irreps_in2 (Irreps | ChanneledIrreps | str | tuple): 第二输入表示，u1u 模式使用单通道。
        mode: uuu 共享通道，u1u 广播单通道属性，uu1 对通道缩并并保留副本对。
        irreps_out_filter (typing.Iterable[Irrep | str] | None): 可选保留输出表示标签。

    Shape: 形状
        第一输入为 (N,D1,C)，uuu 的第二输入为 (N,D2,C)。u1u 的普通属性为
        (N,D2)，显式带通道属性为 (N,D2,1)。输出为 (N,D_out,C)，存储在构造时固定。
        uu1 的第二输入为 (N,D2,C)，输出 C_out=1。第一输入显式声明通道时
        返回 (N,D_out,1)，普通 Irreps 声明 C=1 时返回 (N,D_out)。

    Attributes:
        input_transposes: 共享的固定基础副本与分量块转置计划，后端准备时保留独立 C 轴。

    Note: 说明
        每对合法输入副本生成独立输出副本。规范存储合并相同表示块并保留各副本，
        plan.output_blocks 记录合并前的路径来源。所有维度语义由构造参数声明。
        u1u 的第二输入在后端保持单通道，存储由全部输出通道共享。
        uu1 对共同通道求和并按 1/sqrt(C) 归一化，保留每个输入副本对。
        后端按基础表示耦合块批量处理 multiplicity。
    """

    def __init__(
        self,
        irreps_in1,
        irreps_in2,
        mode: Literal["uuu", "u1u", "uu1"] = "uuu",
        irreps_out_filter=None,
    ):
        super().__init__()
        first, second = (IrrepsLayout(value) for value in (irreps_in1, irreps_in2))
        self.input_layouts = (first, second)
        if mode not in ("uuu", "u1u", "uu1"):
            raise ValueError("FullTensorProduct supports uuu/u1u/uu1 only")
        C = _declared_channels((first, second), mode)
        base_in1, base_in2 = first.irreps, second.irreps
        if base_in1.has_parity != base_in2.has_parity:
            raise ValueError("Cannot mix SO(3) and O(3) in FullTensorProduct")
        self.irreps_in1 = base_in1 * first.channels
        self.irreps_in2 = base_in2 * second.channels
        self.mode, self.C = mode, C
        self.irreps_in1_base = base_in1
        self.irreps_in2_base = base_in2
        self.input_transposes = nn.ModuleList(
            TransposeIrrepsLayout(layout.irreps) for layout in (first, second)
        )

        # filter 解析（可选：限制输出 ir 集合）
        if irreps_out_filter is not None:
            irreps_out_filter = {
                Irreps(f"1x{ir}")[0][1] if isinstance(ir, str) else ir
                for ir in irreps_out_filter
            }

        self.plan = TensorProductPlan(
            base_in1, base_in2, mode=mode, channels=C, output_filter=irreps_out_filter
        )
        self._out_pairs = list(self.plan.output_blocks)
        self.paths = list(self.plan.paths)
        self.irreps_out = self.plan.irreps_out
        self.irreps_out_base = self.irreps_out
        self.output_channels = 1 if mode == "uu1" else C
        self.output_channeled = mode != "uu1" or first.channeled
        self.output_layout = IrrepsLayout(
            ChanneledIrreps(self.irreps_out, self.output_channels)
            if self.output_channeled
            else self.irreps_out
        )
        self.path_output_irreps = tuple(ir for _, ir in self._out_pairs)
        self.path_multiplicities = tuple(mul for mul, _ in self._out_pairs)
        self._expand_paths = []
        output_labels = list(_to_cue_irreps(self.irreps_out))
        for index, path in enumerate(self.plan.copy_paths):
            ir = path.irreps[2]
            _, cue_ir = output_labels[path.output_block]
            self._expand_paths.append((*path.inputs, index, ir, cue_ir))

        self.backend = _CuetFullTPBackend(self.plan)

        self.register_buffer(
            "_merge_expand",
            torch.tensor(self.plan.segment_to_canonical, dtype=torch.long),
            persistent=False,
        )

    @property
    def num_paths(self) -> int:
        r"""返回基础路径数量。"""
        return len(self.paths)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        r"""计算无参数完整张量积的前向输出。"""
        if x1.ndim != 3 or tuple(x1.shape[1:]) != (self.irreps_in1_base.dim, self.C):
            raise ValueError("FullTP first input coefficient/channel shape differs")
        N = x1.shape[0]
        C = self.C
        expected = (N, self.irreps_in2_base.dim)
        if self.mode == "u1u":
            valid = x2.shape == (
                (*expected, 1) if self.input_layouts[1].channeled else expected
            )
        else:
            valid = x2.shape == (*expected, C)
        if not valid:
            raise ValueError("FullTP second input coefficient/channel shape differs")

        x1_c = self.input_transposes[0](x1.transpose(1, 2)).transpose(1, 2).flatten(1)
        if self.mode == "u1u":
            if self.input_layouts[1].channeled:
                x2 = x2[..., 0]
            x2_c = self.input_transposes[1](x2.unsqueeze(1)).squeeze(1)
        else:
            x2_c = self.input_transposes[1](x2.transpose(1, 2)).transpose(1, 2).flatten(1)

        y_c = self.backend(x1_c, x2_c)  # (N, Σ 输出段 (d,C)) 段序

        seg = y_c.reshape(N, self.irreps_out.dim, self.output_channels)
        result = gather_axis(seg, self._merge_expand, dim=1)
        return result if self.output_channeled else result.squeeze(-1)

    def extra_repr(self) -> str:
        r"""返回完整张量积模块摘要。"""
        return (
            f"{self.irreps_in1} ⊗ {self.irreps_in2} → "
            f"{self.irreps_out} | mode={self.mode} | C={self.C}"
        )
