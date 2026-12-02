"""SO(3)/O(3) 分块对角线性映射与标量条件双线性映射。"""

from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from ..irreps.o3 import Irreps
from ..irreps.channeled import ChanneledIrreps
from ..irreps.blocks import IrrepsLayout


# ---------------------------------------------------------------------------
# C01 PerIrrepLinear
# ---------------------------------------------------------------------------


class PerIrrepLinear(nn.Module):
    r"""在每个 (l,p) 块内独立混合基础副本和通道。

    每块采用形状为 `(mu_out*C_out,mu_in*C_in)` 的矩阵，全部磁量子数分量
    共享该矩阵。每个标量输出副本和通道均可拥有独立偏置，偏置仅作用于 0e
    或 SO(3) 标量。存储固定为 ir_mul 扁平布局 `(...,dim*channels)`。

    数学定义为

    $$
    \begin{gathered}
    y^{l,p}_{a m c}=s_{l,p}\sum_{b,c^\prime}W^{l,p}_{ac,bc^\prime}x^{l,p}_{bmc^\prime}+\mathbf1_{l=0,\ p\ne-1}\,b_{ac}
    \end{gathered}
    $$

    同一 irrep 的所有 m 共用一套矩阵。s 是声明的通道归一化，关闭时为 1。

    权重和合法偏置的每个坐标均承载平凡表示。固定参数 theta 时，
    f(rho_in(g)x;theta)=rho_out(g)f(x;theta)。外部参数若由输入生成，
    需满足 theta(rho_in(g)x)=theta(x)，各样本及特征组可使用不同的不变系数。

    Args:
        irreps_in: 普通或显式带通道的输入表示。
        irreps_out: 输出表示，其标签必须存在于输入中。
        bias: 是否分配独立标量输出偏置。
        weight_init: uniform、normal 或 zero 初始化。
        internal_weights: 是否持有内部权重，否则需要传入外部权重。
        channel_normalize: 前向时应用 `1/sqrt(mu_in*C_in)`，或将其折入初始化。
        matrix_execution: matmul 或 einsum。einsum 在同一次缩并中保留共享批次轴，
            以保留低精度梯度归约行为。

    Attributes:
        input_layout: 构造期输入块计划。
        output_layout: 构造期输出块计划。
        weight_shapes: 各表示标签字符串对应的矩阵形状。
        weight_offsets: 扁平权重张量中的半开区间。
        bias: 扁平独立标量偏置或 None。
        bias_numel: 标量输出副本数乘以输出通道数。
    """

    def __init__(
        self,
        irreps_in: Irreps | ChanneledIrreps,
        irreps_out: Irreps | ChanneledIrreps,
        bias: bool = True,
        weight_init: str = "uniform",  # uniform|normal|zero
        internal_weights: bool = True,
        channel_normalize: bool = False,
        matrix_execution: str = "matmul",
    ):
        super().__init__()
        if matrix_execution not in ("matmul", "einsum"):
            raise ValueError("Unknown linear matrix execution strategy")
        self.matrix_execution = matrix_execution

        self.input_layout = IrrepsLayout(irreps_in)
        self.output_layout = IrrepsLayout(irreps_out)
        irreps_in, C_in = self.input_layout.irreps, self.input_layout.channels
        irreps_out, C_out = self.output_layout.irreps, self.output_layout.channels
        if irreps_in.has_parity != irreps_out.has_parity:
            raise ValueError("Input and output must use the same representation group")

        self.irreps_in = irreps_in
        self.irreps_out = irreps_out
        self.C_in = C_in
        self.C_out = C_out
        self.internal_weights = internal_weights
        self.channel_normalize = channel_normalize

        # 真 mul D = μ·C；权重块 (D_out, D_in)，字典序拼接扁平
        self.weight_shapes: dict[str, tuple[int, int]] = {}
        self.weight_offsets: dict[str, tuple[int, int]] = {}
        self.bias_numel = (
            sum(
                mul * C_out for mul, ir in irreps_out if ir.l == 0 and ir.p in (1, None)
            )
            if bias
            else 0
        )
        self.register_parameter(
            "bias",
            nn.Parameter(torch.zeros(self.bias_numel)) if self.bias_numel else None,
        )
        self._l0_segments: list[tuple[int, int, int, int]] = []
        offset = 0
        out_offset = bias_offset = 0

        for mul_out, ir_out in irreps_out:
            mul_in = irreps_in.get_mul(ir_out.l, ir_out.p)
            if mul_in == 0:
                raise ValueError(
                    f"irreps_out contains {mul_out}x{ir_out} which is not "
                    f"in irreps_in {irreps_in}"
                )
            key = str(ir_out)
            D_out = mul_out * C_out
            D_in = mul_in * C_in
            size = D_out * D_in
            self.weight_shapes[key] = (D_out, D_in)
            self.weight_offsets[key] = (offset, offset + size)
            offset += size

            if bias and ir_out.l == 0 and (ir_out.p is None or ir_out.p == 1):
                self._l0_segments.append(
                    (out_offset, out_offset + D_out, bias_offset, bias_offset + D_out)
                )
                bias_offset += D_out
            out_offset += D_out * ir_out.dim

        self.weight_numel = offset

        if internal_weights:
            self.weights = nn.Parameter(torch.empty(offset))
            self._init_weights(weight_init)
        else:
            self.register_parameter("weights", None)

        # 静态块表（compile 友好，2026-08-10）：每 (l,p) 输出块的
        # (输入区间, 权重区间, dim, D_in, D_out) —— 与上方循环一致。
        self._blocks: list[tuple[int, int, int, int, int, int, int]] = []
        in_starts = {
            (block.irrep.l, block.irrep.p): block.start * C_in
            for block in self.input_layout.blocks
        }
        for mul_out, ir_out in irreps_out:
            w_s, w_e = self.weight_offsets[str(ir_out)]
            D_out, D_in = self.weight_shapes[str(ir_out)]
            mul_in = irreps_in.get_mul(ir_out.l, ir_out.p)
            in_s = in_starts[(ir_out.l, ir_out.p)]
            in_e = in_s + mul_in * C_in * ir_out.dim
            self._blocks.append((in_s, in_e, w_s, w_e, ir_out.dim, D_in, D_out))

    def _init_weights(self, init: str):
        """Variance-preserving init per block (00-conventions §5.1.1).

        `channel_normalize=True` 时 init 方差 1（系数在 forward 显式乘
        1/√fan_in）；`False` 时系数折叠进 init（std=1/√fan_in）。
        """
        w = self.weights
        for key, (D_out, D_in) in self.weight_shapes.items():
            s, e = self.weight_offsets[key]
            fan_in = D_in  # = μ_in·C_in
            if init == "uniform":
                if self.channel_normalize:
                    k = math.sqrt(3.0)  # U(-√3, √3) 方差 = 1
                else:
                    k = math.sqrt(3.0 / fan_in) if fan_in > 0 else 1.0
                nn.init.uniform_(w[s:e], -k, k)
            elif init == "normal":
                std = (
                    1.0
                    if self.channel_normalize
                    else (math.sqrt(1.0 / fan_in) if fan_in > 0 else 1.0)
                )
                nn.init.normal_(w[s:e], 0, std)
            elif init == "zero":
                nn.init.zeros_(w[s:e])
            else:
                raise ValueError(f"Unknown weight_init: {init}")

    def forward(
        self,
        x: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""逐不可约表示应用线性变换。

        Args:
            x: ir_mul 扁平布局的 `(...,total_dim_in)` 特征，块内副本数为 μ*C。
            weight: 可选扁平权重 `(...,weight_numel)`，按块切片并重塑为
                `(D_out,D_in)`。internal_weights=False 时必须提供。输入、权重和
                偏置的前导轴共同广播，包括空输出表示。
            bias: 可选独立标量偏置 `(...,bias_numel)`，覆盖内部偏置，批次轴需与 x 广播。

        Returns:
            ir_mul 扁平布局的 `(...,total_dim_out)` 输出。

        Raises:
            ValueError: internal_weights=False 且未提供 weight。

        Note:
            外部权重与偏置在群作用下保持不变。由输入生成这些系数时，生成器也须满足该条件。
        """
        if x.ndim < 1 or x.shape[-1] != self.input_layout.flat_dim:
            raise ValueError(
                f"Expected flat input dimension {self.input_layout.flat_dim}"
            )
        w_flat = self.weights if weight is None else weight
        if w_flat is None:
            raise ValueError("Weights must be provided when internal_weights=False")

        if w_flat.ndim < 1 or w_flat.shape[-1] != self.weight_numel:
            raise ValueError(f"Expected weight dimension {self.weight_numel}")
        b = self.bias if bias is None else bias
        if b is not None and (b.ndim < 1 or b.shape[-1] != self.bias_numel):
            raise ValueError(f"Expected bias dimension {self.bias_numel}")

        batch_shape = torch.broadcast_shapes(
            x.shape[:-1], w_flat.shape[:-1], () if b is None else b.shape[:-1]
        )
        x = x.expand(*batch_shape, self.input_layout.flat_dim)
        out_chunks = []
        # 静态块列表（构造期预计算；forward 不出现对象键 dict——
        # torch.compile 友好，2026-08-10）
        for in_start, in_end, w_s, w_e, dim, D_in, D_out in self._blocks:
            w = w_flat[..., w_s:w_e].reshape(*w_flat.shape[:-1], D_out, D_in)
            # 块内 (m, t)：真 mul t = i·C + r，C 最内（channel-mixed）
            x_block = x[..., in_start:in_end].reshape(*x.shape[:-1], dim, D_in)
            y_block = (
                torch.einsum("...mi,...oi->...mo", x_block, w)
                if self.matrix_execution == "einsum"
                else torch.matmul(x_block, w.transpose(-1, -2))
            )
            y_block = y_block.flatten(-2)
            if self.channel_normalize:
                y_block = y_block * (1.0 / math.sqrt(D_in))
            out_chunks.append(y_block)

        if len(out_chunks) == 1:
            y = out_chunks[0]
        else:
            y = torch.cat(out_chunks, dim=-1) if out_chunks else x[..., :0]

        if b is not None:
            for out_start, out_stop, bias_start, bias_stop in self._l0_segments:
                y[..., out_start:out_stop] = (
                    y[..., out_start:out_stop] + b[..., bias_start:bias_stop]
                )

        return y

    def extra_repr(self) -> str:
        r"""返回线性层摘要。"""
        return (
            f"{self.irreps_in} → {self.irreps_out} "
            f"| C_in={self.C_in} C_out={self.C_out}"
        )


class PerIrrepsBilinear(nn.Module):
    r"""以不变标量属性调制同标签 SO(3)/O(3) 特征。

    $$
     y^{l,p}_{mo}=s_{l,p}\sum_{i,a}W^{l,p}_{oia}x^{l,p}_{mi}u_a+b_o.
    $$

    所有表示分量共享同一矩阵，偏置仅作用于偶标量或 SO(3) 标量。
    前向直接收缩特征、属性和三阶权重。

    属性 u 承载平凡表示，外部路径权重也须在 x 与 u 的共同群作用下保持不变。
    由输入生成外部权重时，生成器须满足这一条件，才能保持条件双线性映射的等变性。

    Args:
        irreps_in (Irreps | str | typing.Sequence): 普通 ir_mul 扁平输入表示。
        irreps_attr (Irreps | str | typing.Sequence): 由 0e 或 SO(3) 标量组成的属性。
        irreps_out (Irreps | str | typing.Sequence): 普通 ir_mul 扁平输出表示。
            缺少同标签输入的块，其双线性项为零。
        bias (bool): 是否为合法标量输出分配独立偏置。
        weight_init (str): uniform、normal 或 zero。
        internal_weights (bool): 是否持有内部权重。False 时由 forward 传入 weight。
        channel_normalize (bool): True 时前向显式乘 1/sqrt(mul_in*mul_attr)，
            权重初始方差为一。False 时该尺度折入初始化。

    Shape:
        特征为 (N,D_in)，属性为 (N,A) 或跨样本共享的 (1,A)，输出为 (N,D_out)。

    Attributes:
        input_layout (IrrepsLayout): 第一输入规范块布局。
        attribute_layout (IrrepsLayout): 标量属性布局。
        output_layout (IrrepsLayout): 输出规范块布局。
        weight_shapes (dict[str, tuple[int, int, int]]): 每块的 (mul_out,mul_in,A)。
        weight_offsets (dict[str, tuple[int, int]]): 各块权重的半开区间。
        normalization_scales (tuple[float, ...]): 各块显式归一化系数。

    Note:
        内部模式直接使用 weights，外部模式使用 forward 的 weight 参数。
        该标量条件形式对应全连接张量积的零阶第二输入。
    """

    def __init__(
        self,
        irreps_in,
        irreps_attr,
        irreps_out,
        bias: bool = True,
        weight_init: str = "uniform",  # uniform|normal|zero
        internal_weights: bool = True,
        channel_normalize: bool = False,
    ):
        super().__init__()
        irreps_in = Irreps(irreps_in)
        irreps_attr = Irreps(irreps_attr)
        irreps_out = Irreps(irreps_out)
        for mul, ir in irreps_attr:
            # 仅 0e/0（p∈{+1,None}）：0o 会翻转输出宇称（0o⊗(l,p)→(l,-p)），
            # 与 irreps_out 块一一对应不符（2026-08-13 用户澄清）
            if ir.l != 0 or (ir.p is not None and ir.p != 1):
                raise ValueError(
                    f"PerIrrepsBilinear: irreps_attr 必须为 0e/0（l=0 且 "
                    f"p∈{{+1, None}}），got {mul}x{ir}"
                )
        self.irreps_in = irreps_in
        self.irreps_attr = irreps_attr
        self.irreps_out = irreps_out
        self.input_layout = IrrepsLayout(irreps_in)
        self.attribute_layout = IrrepsLayout(irreps_attr)
        self.output_layout = IrrepsLayout(irreps_out)
        self.mul_attr = sum(mul for mul, _ in irreps_attr)
        self.internal_weights = internal_weights
        self.channel_normalize = channel_normalize

        # 逐 (l, p) 块静态表：(权重偏移, mul_out, mul_in, d, 输入偏移, 输出偏移)
        # mul_in=0 的块（irreps_out 在 irreps_in 无对应）恒 0 输出
        # （2026-08-13，MACE skip_tp 首层 node_feats=1x0e、hidden 含 1o/2e）——
        # 跳过权重/系数，forward 置零（与 e3nn FCTP 无路径块一致）。
        blocks = []
        w_off = 0
        in_off = 0
        out_off = 0
        self.bias: Optional[nn.Parameter] = None
        self._l0_segments: list[tuple[int, int]] = []
        self.weight_shapes = {}
        self.weight_offsets = {}
        input_starts = {
            (block.irrep.l, block.irrep.p): block.start
            for block in IrrepsLayout(irreps_in).blocks
        }
        for mul_out, ir_out in irreps_out:
            mul_in = irreps_in.get_mul(ir_out.l, ir_out.p)
            d = ir_out.dim
            in_off = input_starts.get((ir_out.l, ir_out.p), 0)
            blocks.append((w_off, mul_out, mul_in, d, in_off, out_off))
            self.weight_shapes[str(ir_out)] = (mul_out, mul_in, self.mul_attr)
            self.weight_offsets[str(ir_out)] = (
                w_off,
                w_off + mul_out * mul_in * self.mul_attr,
            )
            if mul_in > 0:
                w_off += mul_out * mul_in * self.mul_attr
            in_off += mul_in * d
            out_off += mul_out * d
            # bias：仅 l=0 且 p∈{+1, None} 的标量块（0o 反演翻转，同 PerIrrepLinear）
            if bias and ir_out.l == 0 and (ir_out.p is None or ir_out.p == 1):
                if self.bias is None:
                    self.bias = nn.Parameter(torch.zeros(mul_out))
                self._l0_segments.append((out_off - mul_out * d, mul_out))
        self._blocks = blocks
        self.weight_numel = w_off

        # 归一化系数（e3nn FCTP 0e 输入净系数，in1_var = in2_var = 1）：
        # channel_normalize=True 时 forward 显式乘；False 时折叠进 init。
        # mul_in=0 块系数 0（恒 0 输出，避免除零）。
        self.normalization_scales = tuple(
            1 / math.sqrt(mul_in * self.mul_attr) if mul_in and self.mul_attr else 0.0
            for _, _, mul_in, _, _, _ in blocks
        )
        if internal_weights and w_off:
            self.weights = nn.Parameter(torch.empty(w_off))
            self._init_weights(weight_init)
        else:
            self.register_parameter("weights", None)

    def _init_weights(self, init: str):
        """Variance-preserving init per block（00-conventions §5.1.1）。

        `channel_normalize=True` 时 init 方差 1（归一化系数在 forward 显式
        乘）；`False` 时系数折叠进 init（std=1/√fan_in，fan_in =
        mul_in·mul_attr）。
        """
        for idx, (w_off, mul_out, mul_in, d, _, _) in enumerate(self._blocks):
            if mul_in == 0:
                continue  # 恒 0 块无权重
            fan_in = mul_in * self.mul_attr
            s, e = w_off, w_off + mul_out * mul_in * self.mul_attr
            w = self.weights[s:e]
            if init == "uniform":
                if self.channel_normalize:
                    k = math.sqrt(3.0)  # U(-√3, √3) 方差 = 1
                else:
                    k = math.sqrt(3.0 / fan_in) if fan_in > 0 else 1.0
                nn.init.uniform_(w, -k, k)
            elif init == "normal":
                std = (
                    1.0
                    if self.channel_normalize
                    else (math.sqrt(1.0 / fan_in) if fan_in > 0 else 1.0)
                )
                nn.init.normal_(w, 0, std)
            elif init == "zero":
                nn.init.zeros_(w)
            else:
                raise ValueError(f"Unknown weight_init: {init}")

    def forward(
        self,
        x: torch.Tensor,
        attr: torch.Tensor,
        weight: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        r"""逐不可约表示计算双线性映射 $y=W(x\otimes a)$。

        Args:
            x: ir_mul 布局的 `(N,dim_in)` 特征。
            attr: 由 irreps_attr 展平得到的 `(N,mul_attr)` 标量通道。
            weight: 可选扁平外部权重 `(...,weight_numel)`，internal_weights=False
                时必须提供，支持逐样本前导维。

        Returns:
            ir_mul 布局的 `(N,dim_out)` 输出。

        Note:
            外部权重在特征与标量属性的共同群作用下保持不变，条件生成器须遵循这一作用律。
        """
        if x.ndim != 2 or x.shape[-1] != self.irreps_in.dim:
            raise ValueError(f"Expected x with shape (N, {self.irreps_in.dim})")
        if (
            attr.ndim != 2
            or attr.shape[-1] != self.mul_attr
            or attr.shape[0] not in (1, x.shape[0])
        ):
            raise ValueError(
                f"Expected attributes with shape (N, {self.mul_attr}) or (1, {self.mul_attr})"
            )
        w_flat = self.weights if self.internal_weights else weight
        if w_flat is None and self.weight_numel == 0:
            w_flat = x.new_empty(0)
        if w_flat is None:
            raise ValueError("Weights must be provided when internal_weights=False")
        if w_flat.ndim < 1 or w_flat.shape[-1] != self.weight_numel:
            raise ValueError(f"Expected weight dimension {self.weight_numel}")
        N = x.shape[0]
        out = []
        for idx, (w_off, mul_out, mul_in, d, in_off, out_off) in enumerate(
            self._blocks
        ):
            if mul_in == 0:
                # 输出块在输入无对应 → 恒 0（e3nn FCTP 无路径块同）
                out.append(
                    torch.zeros(
                        *x.shape[:-1], mul_out * d, dtype=x.dtype, device=x.device
                    )
                )
                continue
            size = mul_out * mul_in * self.mul_attr
            w = w_flat[..., w_off : w_off + size].reshape(
                *w_flat.shape[:-1], mul_out, mul_in, self.mul_attr
            )
            xb = x[:, in_off : in_off + mul_in * d].reshape(N, d, mul_in)
            yb = torch.einsum("...mA,...C,...BAC->...mB", xb, attr, w)
            if self.channel_normalize:
                yb = yb * self.normalization_scales[idx]
            out.append(yb.reshape(*yb.shape[:-2], mul_out * d))
        y = torch.cat(out, dim=-1) if out else x.new_zeros((N, 0))

        if self.bias is not None:
            b = self.bias
            for seg_start, mul_out in self._l0_segments:
                y[..., seg_start : seg_start + mul_out] = (
                    y[..., seg_start : seg_start + mul_out] + b
                )
        return y

    def extra_repr(self) -> str:
        r"""返回双线性模块摘要。"""
        return (
            f"{self.irreps_in} × {self.irreps_attr} → {self.irreps_out}"
            f" | mul_attr={self.mul_attr}"
            f" | channel_normalize={self.channel_normalize}"
        )
