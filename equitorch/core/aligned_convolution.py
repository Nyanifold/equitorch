"""通过边坐标系中的 SO(2) 线性块实现球谐 u1u 卷积。"""

import torch
from torch import nn
from torch.nn import functional as F

from ..irreps import (
    ChanneledIrreps, IrrepsLayout, SO2RealIrreps, SphericalLayout, TensorProductPlan,
)
from .rotation import RepresentationAction, RepresentationMatrix
from .o2.linear import SO2Linear
from .spherical_harmonics import SphericalHarmonics
from .tensor_product import _declared_channels, _group_class, _to_cue_irreps


class AlignedSO3Convolution(nn.Module):
    r"""以局部同频线性块实现与指定球谐 u1u 路径等价的卷积。

    数学定义为

    $$
    \begin{gathered}
    y=D_{\mathrm{out}}(R)^{-1}\,\mathcal K_{\mathrm{SO}(2)}\!\left(D_{\mathrm{in}}(R)x;w\right),\quad R\widehat{\mathbf r}=\widehat{\mathbf z}
    \end{gathered}
    $$

    局部轴上球谐仅保留零磁量子数，SO(2) 核系数由声明的 SO(3) u1u CG 路径确定。实际轴与基的顺序遵循旋转计划。

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 输入特征的 SO(3) 表示，可显式声明独立通道。
        irreps_edge (Irreps | ChanneledIrreps | str | tuple): 单通道边球谐的 SO(3) 表示，最高阶不超过 8。
        irreps_out (Irreps | ChanneledIrreps | str | tuple): 输出的 SO(3) 表示，通道数与输入相同。
        paths (typing.Sequence[tuple[int, int, int]] | None): 可选基础表示块路径，与 TensorProduct 相同。
        copy_paths (typing.Sequence[tuple[int, int, int]] | None): 可选基础副本路径，与 TensorProduct 相同。
        normalization (str): 边球谐的归一化方式。

    Shape:
        输入特征 (E,D_in,C)、非零边向量 (E,3) 与共享或逐边局部权重
        (C,K) 或 (E,C,K)，输出 (E,D_out,C)。

    Note:
        局部权重依 |m| 打包，正频率先存实部再存虚部。使用 `to_so2_weights` 转换原始
        u1u 路径权重。第二个表示声明的是边单位方向的球谐，各同阶副本取相同的值。
        所有频率均保留。模块计算逐边消息，节点归约由调用方处理。
    """

    def __init__(
        self, irreps_in, irreps_edge, irreps_out, *,
        paths=None, copy_paths=None, normalization="component",
    ):
        super().__init__()
        first, edge, out = map(IrrepsLayout, (irreps_in, irreps_edge, irreps_out))
        if any(layout.irreps.has_parity for layout in (first, edge, out)):
            raise ValueError("AlignedSO3Convolution requires SO(3) irreps")
        self.C = _declared_channels((first, edge, out), "u1u")
        self.plan = TensorProductPlan(
            first.irreps, edge.irreps, out.irreps, mode="u1u",
            channels=self.C, paths=paths, copy_paths=copy_paths,
        )
        self.input_matrix = RepresentationMatrix(first.irreps)
        self.output_matrix = RepresentationMatrix(out.irreps)
        self.input_action = RepresentationAction(ChanneledIrreps(first.irreps, self.C))
        self.output_action = RepresentationAction(ChanneledIrreps(out.irreps, self.C))

        input_layout = SphericalLayout.from_irreps(
            first.irreps, first.irreps.lmax, order="m_block"
        )
        output_layout = SphericalLayout.from_irreps(
            out.irreps, out.irreps.lmax, order="m_block"
        )
        self.register_buffer(
            "input_order", torch.tensor(input_layout.full_indices), persistent=False
        )
        self.register_buffer(
            "output_order", torch.tensor(output_layout.full_indices).argsort(), persistent=False
        )
        output_orders = output_layout.order_multiplicities[:len(input_layout.order_sizes)]
        local_output = SO2RealIrreps([(mul, m) for m, mul in enumerate(output_orders)])
        self.local_linear = SO2Linear(
            input_layout.so2_irreps, local_output, bias=False, internal_weights=False
        )
        self.output_padding = output_layout.dim - local_output.dim
        self.local_weight_numel = self.local_linear.weight_numel
        self.weight_numel = self.C * len(self.plan.copy_paths)

        edge_axis = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        harmonics = SphericalHarmonics(edge.irreps.lmax, normalization)(edge_axis)
        cue_inputs = [
            tuple(ir for _, ir in _to_cue_irreps(layout.irreps))
            for layout in (first, edge, out)
        ]
        group = _group_class(first.irreps)
        conversion = torch.zeros(
            self.local_weight_numel, len(self.plan.copy_paths), dtype=torch.float64
        )
        input_copies, output_copies = (
            [
                {label[:2]: index for index, label in enumerate(
                    component for component in layout.components if component[2] == m
                )}
                for m in range(len(layout.order_sizes))
            ]
            for layout in (input_layout, output_layout)
        )
        for column, path in enumerate(self.plan.copy_paths):
            left, direction, right = path.irreps
            labels = (*path.input_blocks, path.output_block)
            cue_labels = tuple(irreps[index] for irreps, index in zip(cue_inputs, labels))
            cg = torch.as_tensor(group.clebsch_gordan(*cue_labels)[0], dtype=torch.float64)
            axis_value = harmonics[direction.l**2:(direction.l + 1)**2]
            aligned = torch.einsum("ijk,j->ki", cg, axis_value)
            aligned = aligned * (path.wigner3j_scale / torch.linalg.vector_norm(cg))
            for m in range(min(left.l, right.l) + 1):
                offset, _ = self.local_linear.weight_offsets[m]
                _, width_in = self.local_linear.weight_shapes[m]
                i = input_copies[m][left.l, path.input_copies[0]]
                o = output_copies[m][right.l, path.output_copy]
                conversion[offset + o * width_in + i, column] = aligned[
                    right.l + m, left.l + m
                ]
                if m:
                    row = o + len(output_copies[m])
                    conversion[offset + row * width_in + i, column] = aligned[
                        right.l - m, left.l + m
                    ]
        self.register_buffer("weight_map", conversion, persistent=False)
        self.register_buffer("inverse_weight_map", torch.linalg.pinv(conversion), persistent=False)
        self.has_unique_inverse = int(torch.linalg.matrix_rank(conversion)) == conversion.shape[1]

    def to_so2_weights(self, weights):
        r"""将 u1u 路径权重映射为 SO(2) 块。

        Args:
            weights (torch.Tensor): 按 `plan.copy_paths` 排列的权重 (...,C,P)。

        Returns:
            torch.Tensor: 按频率打包的局部权重 (...,C,K)。
        """
        if weights.shape[-2:] != (self.C, len(self.plan.copy_paths)):
            raise ValueError("Invalid u1u path-weight shape")
        return weights @ self.weight_map.to(weights).T

    def to_so3_weights(self, weights, *, atol=None, rtol=None):
        r"""将可表示且有唯一原像的局部权重还原为 u1u 权重。

        Args:
            weights (torch.Tensor): 按频率打包的局部权重 (...,C,K)。
            atol (float | None): 回代验证的绝对容差，默认按输入精度选取。
            rtol (float | None): 回代验证的相对容差，默认按输入精度选取。

        Returns:
            torch.Tensor: 按原始路径排列的权重 (...,C,P)。

        Raises:
            ValueError: 路径声明没有唯一逆，或局部权重超出转换映射的值域。
        """
        if weights.shape[-2:] != (self.C, self.local_weight_numel):
            raise ValueError("Invalid SO(2) weight shape")
        if not self.has_unique_inverse:
            raise ValueError("Declared spherical-harmonic paths have no unique inverse")
        result = weights @ self.inverse_weight_map.to(weights).T
        eps = torch.finfo(weights.dtype).eps
        if not torch.allclose(
            self.to_so2_weights(result), weights,
            atol=256 * eps if atol is None else atol,
            rtol=256 * eps if rtol is None else rtol,
        ):
            raise ValueError("SO(2) weights violate the declared u1u path constraints")
        return result

    def forward(self, features, edge_vectors, weights):
        r"""对齐边方向、执行逐频率局部线性映射并旋回全局坐标。

        Args:
            features (torch.Tensor): 逐边输入特征 (E,D_in,C)。
            edge_vectors (torch.Tensor): 有限非零的笛卡尔边向量 (E,3)。
            weights (torch.Tensor): 共享或逐边局部权重 (C,K) 或 (E,C,K)。

        Returns:
            torch.Tensor: 全局表示下的逐边输出 (E,D_out,C)。
        """
        if features.ndim != 3 or edge_vectors.shape != (features.shape[0], 3):
            raise ValueError("Expected (E,D_in,C) features and (E,3) edge vectors")
        if weights.shape not in (
            (self.C, self.local_weight_numel),
            (features.shape[0], self.C, self.local_weight_numel),
        ):
            raise ValueError("Invalid SO(2) weight shape")
        norm = torch.linalg.vector_norm(edge_vectors, dim=-1, keepdim=True)
        torch._assert_async(
            torch.all(torch.isfinite(norm) & (norm > 0)), "Expected finite nonzero edges"
        )
        z = edge_vectors / norm
        reference = F.one_hot(z.abs().argmin(dim=-1), num_classes=3).to(z)
        x = torch.linalg.cross(z, reference)
        x = x / torch.linalg.vector_norm(x, dim=-1, keepdim=True)
        y = torch.linalg.cross(z, x)
        frame = torch.stack((x, y, z), dim=-2)

        local = self.input_action(features, self.input_matrix(frame))
        # u1u 通道独立，局部线性将 C 当作批次轴。
        local = local.index_select(-2, self.input_order).transpose(-2, -1)
        result = self.local_linear(local, weights)
        if self.output_padding:
            result = F.pad(result, (0, self.output_padding))
        result = result.transpose(-2, -1).index_select(-2, self.output_order)
        return self.output_action(result, self.output_matrix(frame.transpose(-2, -1)))
