"""逐特征组球面门控与等变前馈组合。"""

import torch
from torch import nn

from ..irreps import Irreps, SphericalLayout
from ..core.activations import ScalarActivation
from ..core.spherical_grid import ToSphericalGrid
from ..core.so3_grid import SO3GridProjection
from .gating import spherical_tensor_gate
from .linears import DegreeChannelLinear
from .grid_network import PolynomialGridNetwork
from .scalars import GroupedScalarLinear


class FocusSphericalGate(nn.Module):
    r"""生成逐特征组、逐阶独立不变门并激活标量。

    数学定义为

    $$
    \begin{gathered}
    y^{(0)}_{fc}=\phi(x^{(0)}_{fc}),\qquad y^{(l)}_{mfc}=x^{(l)}_{mfc}\sigma(W_{lfc}x^{(0)}_f+b_{lfc})
    \end{gathered}
    $$

    外部门分支存在时，标量输出为原始标量乘以外部分支的激活值，门也由该分支生成。

    Args:
        layout (SphericalLayout): 显式完整或截断球面系数布局。
        channels (int): 独立特征通道数 C。
        num_focus (int): 特征组数 F。
        activation (typing.Callable | None): 标量激活，None 使用 SiLU。
        bias (bool): 门生成分组线性层是否带偏置。
        dtype (torch.dtype | None): 门计算与参数精度。
        trainable (bool): 门参数是否可训练。

    Shape: 形状
        值为 (...,D,F,C)，可选相同声明存储的门支持 GLU 标量乘积，仅消费其
        不变标量切片。标量激活和门投影使用该切片的独立视图，保留来源低精度
        高阶导数图。重复角动量门按输入精度累加，保留实际分组来源 fp16/bf16 反向运算。
    """

    def __init__(
        self,
        layout,
        channels,
        num_focus=1,
        *,
        activation=None,
        bias=False,
        dtype=None,
        trainable=True,
    ):
        super().__init__()
        if layout.multiplicities != (1,) * (layout.lmax + 1):
            raise ValueError("Focus spherical gates require one copy per degree")
        self.layout, self.channels, self.num_focus = layout, channels, num_focus
        self.scalar_activation = ScalarActivation(
            nn.SiLU() if activation is None else activation
        )
        groups = (
            tuple(range(layout.lmax))
            if layout.is_full_so3 and layout.order == "l_major"
            else tuple(
                degree - 1
                for degree in SphericalLayout(
                    layout.lmax,
                    layout.mmax,
                    order=layout.order,
                    multiplicities=(0,) + (1,) * layout.lmax,
                ).copy_degrees
            )
        )
        self.vector_gate = spherical_tensor_gate(
            layout.lmax,
            layout.mmax,
            channels,
            order=layout.order,
            include_scalar=False,
            gate_groups=groups,
            accumulation="input",
        )
        self.gate_generator = (
            GroupedScalarLinear(
                num_focus,
                channels,
                layout.lmax * channels,
                bias=bias,
                dtype=dtype,
                trainable=trainable,
            )
            if layout.lmax
            else None
        )
        if self.gate_generator is not None:
            nn.init.normal_(self.gate_generator.weight, std=0.01)

    def forward(self, values, *, gate=None):
        r"""应用不变标量或 GLU 分支，并将各阶门广播至对应 m 块。"""
        if values.shape[-3:] != (self.layout.dim, self.num_focus, self.channels):
            raise ValueError("Focus gate coefficient/focus/channel shape differs")
        if gate is not None and gate.shape != values.shape:
            raise ValueError("External scalar gate source shape differs")
        source_values = values if gate is None else gate
        source = source_values.select(-3, 0)
        scalar = self.scalar_activation(source_values.narrow(-3, 0, 1))
        if gate is not None:
            scalar = values.narrow(-3, 0, 1) * scalar
        if self.gate_generator is None:
            return scalar
        gates = torch.sigmoid(
            self.gate_generator(source.to(self.gate_generator.weight.dtype))
        ).to(source.dtype)
        gates = gates.unflatten(-1, (self.layout.lmax, self.channels))
        # Focus is a batch axis of the pure gate. This also retains the
        # source's low-precision reduction order over coefficient copies.
        vectors = values[..., 1:, :, :].movedim(-2, -3)
        output = self.vector_gate(vectors, gates)
        return (
            torch.cat((scalar.movedim(-2, -3), output), -2)
            .movedim(-3, -2)
            .to(values.dtype)
        )


class EquivariantFeedForward(nn.Module):
    r"""将逐阶标量线性层与门控或多项式网格网络组合。

    数学定义为

    $$
    \begin{gathered}
    y=L_{\rm out}\!\left(\mathcal A(L_{\rm in}(x))\right)
    \end{gathered}
    $$

    Args:
        lmax (int): 最高球面角动量 L。
        channels (int): 输入与输出通道数 C。
        hidden_channels (int): 隐藏标量宽度。
        activation (typing.Callable | None): 系数门控的标量激活模块。
        glu (bool): 是否将隐藏通道拆分为值与门分支。
        grid (str): none、s2_equiangular、s2_lebedev 或 so3。
        operation (str): product、mlp 或 branch 多项式网格组合。
        branches (int): 不变标量路由网格分支数。
        kmax (int): SO(3) 网格坐标系阶数。
        bias (bool): 是否启用仅作用于标量的线性及门偏置。
        dtype (torch.dtype | None): 矩阵参数精度。
        trainable (bool): 学习参数是否计算梯度。

    Shape: 形状
        (...,D,1,C) 映射至相同形状，D=(L+1)^2。主干单特征组轴显式保留，
        隐藏 GLU 与坐标系坐标保留为独立参数。
    """

    def __init__(
        self,
        lmax,
        channels,
        hidden_channels,
        *,
        activation=None,
        glu=True,
        grid="none",
        operation="product",
        branches=1,
        kmax=1,
        bias=False,
        dtype=None,
        trainable=True,
    ):
        super().__init__()
        if grid not in ("none", "s2_equiangular", "s2_lebedev", "so3"):
            raise ValueError("Unknown feed-forward grid")
        self.layout = SphericalLayout(lmax, lmax)
        self.channels, self.hidden_channels = channels, hidden_channels
        self.grid, self.glu, self.operation, self.branches = (
            grid,
            bool(glu),
            operation,
            branches,
        )
        self.num_frames = 2 * kmax + 1 if grid == "so3" else 1
        parameter_dtype = torch.get_default_dtype() if dtype is None else dtype
        compute_dtype = (
            torch.float64 if parameter_dtype == torch.float64 else torch.float32
        )
        width = (
            2 * self.num_frames * hidden_channels
            if grid != "none"
            else hidden_channels * (2 if glu else 1)
        )
        self.input_linear = DegreeChannelLinear(
            self.layout,
            channels,
            width,
            num_focus=1,
            bias=bias,
            dtype=dtype,
            trainable=trainable,
        )
        if grid == "none":
            self.activation = FocusSphericalGate(
                self.layout,
                hidden_channels,
                activation=activation,
                bias=bias,
                dtype=compute_dtype,
                trainable=trainable,
            )
        else:
            spec = Irreps(lmax)
            if grid == "so3":
                projection = SO3GridProjection(
                    spec, kmax=kmax, basis="sezm", dtype=compute_dtype
                )
            else:
                options = {}
                if grid == "s2_equiangular":
                    resolution = max(2 * lmax + 4, 3 * lmax + 2 + (lmax % 2))
                    options["grid_precision"] = (resolution, resolution)
                projection = ToSphericalGrid(
                    spec,
                    grid="equiangular" if grid == "s2_equiangular" else "lebedev",
                    projection_scale="e3nn",
                    dtype=compute_dtype,
                    **options,
                )
            self.activation = PolynomialGridNetwork(
                projection,
                hidden_channels,
                1,
                operation=operation,
                branches=branches,
                scalar_bias=bias,
                dtype=compute_dtype,
                trainable=trainable,
            )
        self.output_linear = DegreeChannelLinear(
            self.layout,
            self.num_frames * hidden_channels,
            channels,
            num_focus=1,
            bias=bias,
            dtype=dtype,
            trainable=trainable,
        )
        nn.init.zeros_(self.output_linear.weight)

    def forward(self, x):
        r"""执行声明的隐藏投影、标量或网格组合及输出映射。"""
        hidden = self.input_linear(x)
        if self.grid == "none" and self.glu:
            value, gate = hidden.chunk(2, -1)
            hidden = self.activation(value, gate=gate)
        else:
            hidden = self.activation(hidden)
        return self.output_linear(hidden)
