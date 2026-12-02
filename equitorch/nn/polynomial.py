"""使用完整 CG 乘积与纯门控的共享多项式特征组合。"""

from __future__ import annotations

import math
import torch
from torch import nn
from ..irreps import Irreps, ChanneledIrreps, IrrepsLayout, SO2RealIrreps
from ..core import SO2FullTensorProduct, SO2Linear
from ..irreps.layout import IrrepsReshape
from ..core.tensor_product import TensorProduct
from ..core.activations import ScalarActivation
from ..core.symmetric_contraction import SymmetricContraction


class BilinearGatedProduct(nn.Module):
    r"""拆分配对特征，计算选定对角 CG 乘积并施加门控。

    数学定义为

    $$
    \begin{gathered}
    y=\phi(s)\oplus\operatorname{TP}_{\mathcal P}(x_A,x_B;\phi(g))
    \end{gathered}
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 基础表示，普通表示声明
            C=1，ChanneledIrreps 声明独立 C，结构以偶标量或 SO(3) 标量块起始。
        storage (str): declared 遵循给定表示类型，flat 为图组合显式将 C 折入实际副本数。

    Shape: 形状
        输入平凡标量先包含不变路径门，再包含标量特征。高阶块包含两组等大小
        副本，输出将 SiLU 标量特征与门控选定乘积按规范顺序拼接。

    Note: 说明
        该共享网络组合采用 TensorProduct、显式副本路径与标量 SiLU 保留受约束
        副本共享，路径权重由输入门坐标提供。

    Attributes:
        scalar_slice: 激活标量特征的固定半开区间。
        feature_slices: 配对高阶特征分支的固定区间，记录起止、分量维数及各分支副本数。
    """

    def __init__(self, irreps, *, storage="declared"):
        super().__init__()
        if storage not in ("declared", "flat"):
            raise ValueError("Bilinear storage must be declared or flat")
        self.layout = IrrepsLayout(irreps)
        base, self.C = self.layout.irreps, self.layout.channels
        self.storage = (
            "flat" if storage == "flat" or not self.layout.channeled else "channeled"
        )
        self.target_irreps = base * self.C
        if (
            not self.target_irreps
            or self.target_irreps[0][1].l != 0
            or any(ir.l == 0 and ir.p == -1 for _, ir in self.target_irreps)
        ):
            raise ValueError("Bilinear features require even/SO(3) scalar features")
        self.scalar_dim = self.target_irreps[0][0]
        higher = Irreps([(mul, ir) for mul, ir in self.target_irreps if ir.l > 0])
        highbase = Irreps([(mul // self.C, ir) for mul, ir in higher])
        self.higher_irreps = higher
        self.scalar_activation = ScalarActivation(nn.SiLU())
        if higher:
            from ..irreps.tensor_product import TensorProductPlan

            full = TensorProductPlan(
                highbase,
                base,
                mode="uuu",
                channels=self.C,
                output_filter={ir for _, ir in base},
            )
            selected = [
                path
                for path in full.copy_paths
                if path.irreps[0].l >= path.irreps[1].l
                and path.input_copies[0] == path.input_copies[1]
            ]
            if any(
                self.target_irreps.get_mul(path.irreps[0].l, path.irreps[0].p)
                != self.target_irreps.get_mul(path.irreps[1].l, path.irreps[1].p)
                for path in selected
            ):
                raise ValueError("Bilinear uuu paths require matching multiplicities")
            counts = {}
            for path in selected:
                ir = path.irreps[2]
                counts[ir] = counts.get(ir, 0) + 1
            outputbase = Irreps([(mul, ir) for ir, mul in counts.items()])
            blocks = {block.irrep: block for block in IrrepsLayout(outputbase).blocks}
            positions = {ir: 0 for ir in counts}
            chosen = []
            for path in selected:
                ir = path.irreps[2]
                chosen.append((*path.inputs, blocks[ir].copy_start + positions[ir]))
                positions[ir] += 1
            self.product = TensorProduct(
                ChanneledIrreps(highbase, self.C),
                ChanneledIrreps(base, self.C),
                ChanneledIrreps(outputbase, self.C),
                mode="uuu",
                internal_weights=False,
                copy_paths=chosen,
            )
            self.path_records = self.product.plan.copy_paths
            self.num_gates = self.product.weight_numel
            self.product_irreps = outputbase * self.C
        else:
            self.product = None
            self.path_records = ()
            self.num_gates = 0
            self.product_irreps = Irreps([])
        scalar_ir = self.target_irreps[0][1]
        flat_in = Irreps(
            [
                (self.num_gates + self.scalar_dim, scalar_ir),
                *[(mul * 2, ir) for mul, ir in higher],
            ]
        )
        flat_out = Irreps([(self.scalar_dim, scalar_ir), *self.product_irreps])
        self.input_view = IrrepsReshape(
            ChanneledIrreps(Irreps([(mu // self.C, ir) for mu, ir in flat_in]), self.C)
        )
        self.output_view = IrrepsReshape(
            ChanneledIrreps(Irreps([(mu // self.C, ir) for mu, ir in flat_out]), self.C)
        )
        self.scalar_slice = (self.num_gates, self.num_gates + self.scalar_dim)
        self.feature_slices = tuple(
            (
                block.start * self.C,
                block.stop * self.C,
                block.irrep.dim,
                block.multiplicity * self.C // 2,
            )
            for block in self.input_view.layout.blocks
            if block.irrep.l > 0
        )
        self.irreps_in = (
            flat_in
            if self.storage == "flat"
            else ChanneledIrreps(self.input_view.layout.irreps, self.C)
        )
        self.irreps_out = (
            flat_out
            if self.storage == "flat"
            else ChanneledIrreps(self.output_view.layout.irreps, self.C)
        )

    def forward(self, x):
        r"""计算标量激活与受约束双线性特征分支。"""
        if self.storage != "flat":
            x = self.input_view.to_flat(x)
        if x.shape[-1] != self.input_view.layout.flat_dim:
            raise ValueError("Bilinear input does not match declared feature layout")
        gates = self.scalar_activation(x[..., : self.num_gates])
        first_scalar, last_scalar = self.scalar_slice
        scalar = self.scalar_activation(x[..., first_scalar:last_scalar])
        if self.product is None:
            return (
                scalar
                if self.storage == "flat"
                else self.output_view.to_channels(scalar)
            )
        first, second = [], [torch.ones_like(scalar)]
        for first_component, last_component, dim, mul in self.feature_slices:
            block = x[..., first_component:last_component].unflatten(-1, (dim, 2 * mul))
            first.append(block[..., :mul].flatten(-2))
            second.append(block[..., mul:].flatten(-2))
        a = torch.cat(first, dim=-1).unflatten(
            -1, (self.product.irreps_in1_base.dim, self.C)
        )
        b = torch.cat(second, dim=-1).unflatten(
            -1, (self.product.irreps_in2_base.dim, self.C)
        )
        prefix = x.shape[:-1]
        N = math.prod(prefix)
        weights = gates.reshape(N, len(self.path_records), self.C).transpose(-1, -2)
        value = self.product(
            a.reshape(N, self.product.irreps_in1_base.dim, self.C),
            b.reshape(N, self.product.irreps_in2_base.dim, self.C),
            weights,
        )
        value = value.reshape(*prefix, self.product_irreps.dim)
        # Product scalar copies follow activated scalar copies in canonical 0e.
        result = torch.cat((scalar, value), dim=-1)
        return (
            result if self.storage == "flat" else self.output_view.to_channels(result)
        )


class SymmetricPolynomial(nn.Module):
    r"""按显式基础副本和通道组合对称缩并。

    数学定义为

    $$
    \begin{gathered}
    y_{k m c}=\sum_{\nu,\alpha}w_{k\nu\alpha c}\sum_{a_1\cdots a_\nu}U^{k m,\nu\alpha}_{a_1\cdots a_\nu}\prod_{q=1}^{\nu}x_{a_q c}
    \end{gathered}
    $$

    Args:
        irreps (Irreps | ChanneledIrreps | str | tuple): 普通表示声明 C=1 和扁平
            存储，ChanneledIrreps 声明独立 C 与系数、通道存储，各块副本数可不同。
        degree (int): 最大对称多项式次数。
        basis_mode (str): joint 独立基或 recursive 未约简路径。递归模式保留
            多项式零空间原始路径，结构不可达占位段使用固定零状态。
        storage (str): declared 遵循给定表示类型，flat 使用显式 IrrepsReshape
            将通道折入实际副本数。

    Shape: 形状
        普通或扁平输入输出为 (...,D*C)，声明带通道时为 (...,D,C)，各前导
        样本及特征组轴独立保留。
    """

    def __init__(self, irreps, degree=3, *, basis_mode="joint", storage="declared"):
        super().__init__()
        if storage not in ("declared", "flat"):
            raise ValueError("Polynomial storage must be declared or flat")
        self.layout = IrrepsLayout(irreps)
        base, self.C = self.layout.irreps, self.layout.channels
        self.storage = (
            "flat" if storage == "flat" or not self.layout.channeled else "channeled"
        )
        self.reshape = IrrepsReshape(ChanneledIrreps(base, self.C))
        self.irreps_in = self.irreps_out = (
            Irreps([(mul * self.C, ir) for mul, ir in base])
            if self.storage == "flat"
            else ChanneledIrreps(base, self.C)
        )
        if basis_mode not in ("joint", "recursive"):
            raise ValueError("Symmetric polynomial basis must be joint or recursive")
        self.contraction = SymmetricContraction(
            ChanneledIrreps(base, self.C),
            base,
            degree,
            basis_mode=basis_mode,
            internal_weights=basis_mode == "joint",
        )
        self.weights = (
            nn.Parameter(torch.empty(len(self.contraction.plan.trainable_indices)))
            if basis_mode == "recursive"
            else None
        )
        self.register_buffer(
            "weight_indices",
            torch.tensor(self.contraction.plan.trainable_indices, dtype=torch.long),
            persistent=False,
        )
        if self.weights is not None:
            nn.init.uniform_(self.weights, -0.5, 0.5)

    def forward(self, x):
        r"""在显式系数与通道轴上计算参数化多项式。"""
        weight = self.weights
        if weight is not None and weight.numel() != self.contraction.weight_numel:
            weight = weight.new_zeros(self.contraction.weight_numel).scatter(
                0, self.weight_indices, weight
            )
        values = self.reshape.to_channels(x) if self.storage == "flat" else x
        output = self.contraction(values, weight)
        return self.reshape.to_flat(output) if self.storage == "flat" else output


class SO2Polynomial(nn.Module):
    r"""保留连续 SO(2) 乘积全部中间频率后学习投影。

    数学定义为

    $$
    \begin{gathered}
    h_1=x,\quad h_k=\operatorname{SO2FullTP}(h_{k-1},x),\qquad y=\operatorname{SO2Linear}(h_\nu)
    \end{gathered}
    $$

    Args:
        irreps_in (SO2RealIrreps | ChanneledIrreps | str | tuple): SO(2) 输入，允许非均匀 multiplicity。
        irreps_out (SO2RealIrreps | ChanneledIrreps | str | tuple): 独立输出频率与通道声明。
        correlation (int): 输入因子数，即正多项式阶数。执行 correlation-1 次完整副本耦合。

    Shape:
        普通表示使用 (...,D)，显式通道使用 (...,D,C)。输入输出各自声明布局，
        中间乘积保持输入通道，最终线性可改变输出通道。同一输入提供 correlation 个因子，correlation=1 时直接执行最终线性。
    """

    def __init__(self, irreps_in, irreps_out, correlation=2):
        super().__init__()
        if (
            isinstance(correlation, bool)
            or not isinstance(correlation, int)
            or correlation < 1
        ):
            raise ValueError("Correlation must be a positive integer")
        self.products = nn.ModuleList()
        layout = IrrepsLayout(irreps_in, SO2RealIrreps)
        current = irreps_in if layout.channeled else layout.irreps
        for _ in range(correlation - 1):
            product = SO2FullTensorProduct(
                current,
                irreps_in,
                irrep_normalization="none",
                path_normalization="none",
            )
            self.products.append(product)
            current = (
                ChanneledIrreps(product.irreps_out, layout.channels)
                if layout.channeled
                else product.irreps_out
            )
        self.linear = SO2Linear(current, irreps_out, bias=True)

    def forward(self, features):
        """计算连续完整乘积，再按输出频率线性混合。

        Args:
            features (torch.Tensor): irreps_in 声明的 SO(2) 系数。

        Returns:
            torch.Tensor: irreps_out 声明的局部输出。
        """
        value = features
        for product in self.products:
            value = product(value, features)
        return self.linear(value)
