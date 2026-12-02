r"""从固定多体基构造逐次数张量收缩程序并保留连续导数。
"""

from __future__ import annotations

import torch
from torch import nn


def _program(degree, basis_shape, channels):
    r"""规划一次多线性缩并，不采样随机数或执行前向计算。
    """
    from opt_einsum_fx import optimize_einsums_full

    graph = torch.fx.Graph()
    basis, weight, features = (
        graph.placeholder(name) for name in ("basis", "weight", "features")
    )
    letters = "abcdefgh"[:degree]
    equation = (
        letters
        + "op,npz"
        + "".join(",n" + letter + "z" for letter in letters)
        + "->noz"
    )
    value = graph.call_function(
        torch.einsum, (equation, basis, weight, *([features] * degree))
    )
    graph.output(value)
    traced = torch.fx.GraphModule(nn.Module(), graph)
        # opt_einsum_fx 在缩并的形状传播阶段使用零步长占位张量；
        # 即使阶数达到 8，贪心规划的规模仍受控。
    examples = (
        torch.empty(basis_shape, dtype=torch.float64, device="cpu"),
        torch.empty(8, basis_shape[-1], channels, dtype=torch.float64, device="cpu"),
        torch.empty(
            8,
            basis_shape[0] if degree else 1,
            channels,
            dtype=torch.float64,
            device="cpu",
        ),
    )
    return optimize_einsums_full(
        traced, examples, contract_kwargs={"optimize": "greedy"}
    )


class BasisContractionProgram(nn.Module):
    r"""按既有ContractionPlan执行归一化固定基。

    每个活跃次数和输出副本对应一个构造期张量程序。基的输入轴重复degree次，
    末部为输出表示分量和路径轴，前向联合收缩当前权重及同一输入的重复因子。

    Args:
        plan (equitorch.irreps.ContractionPlan): 基、输出副本及逻辑权重分段的计划。
        device (torch.device | str): 固定执行基的设备。
        dtype (torch.dtype): 实际数学精度，所属执行器选择FP32或FP64。

    Shape:
        weights为(N,weight_numel)，基次序特征为(N,D*C)，
        输出为副本优先的(N,D_out*C)。公共模块负责前导轴广播及布局桥接。

    Note:
        固定基以非持久缓冲区保存，收缩路径由形状占位及贪心规划生成。
        不可达输出保留完整布局，并对声明权重及特征保留二阶结构零连接。
    """

    def __init__(self, plan, *, device, dtype):
        super().__init__()
        self.channels, self.input_dim = plan.channels, plan.irreps_in.dim
        self.math_dtype = dtype
        self.programs = nn.ModuleList()
        records = []
        groups = []
        for multiplicity, ir in plan.irreps_out:
            for copy in range(multiplicity):
                indices = []
                for segment in plan.segments:
                    if (
                        segment.output_irrep != ir
                        or segment.output_copy != copy
                        or not segment.active
                    ):
                        continue
                    basis = plan.basis(segment, normalized=True)
                    index = len(records)
                    name = f"basis_{index}"
                    self.register_buffer(
                        name, basis.to(device=device, dtype=dtype), persistent=False
                    )
                    self.programs.append(
                        _program(segment.degree, basis.shape, plan.channels)
                    )
                    records.append(
                        (segment.start, segment.stop, segment.num_paths, name)
                    )
                    indices.append(index)
                groups.append((ir.dim, tuple(indices)))
        self.records, self.groups = tuple(records), tuple(groups)

    def forward(self, weights, features):
        r"""求值固定张量程序并组装各输出副本。

        Args:
            weights (torch.Tensor): 逻辑权重(N,weight_numel)，包括声明的非活跃坐标。
            features (torch.Tensor): 已按基次序排列的扁平特征(N,D*C)。

        Returns:
            torch.Tensor: 副本优先的(N,D_out*C)，恢复weights的dtype。
        """
        output_dtype = weights.dtype
        w = weights.to(self.math_dtype)
        x = features.to(self.math_dtype).reshape(
            features.shape[0], self.input_dim, self.channels
        )
        terms = []
        for program, (start, stop, paths, name) in zip(self.programs, self.records):
            terms.append(
                program(
                    getattr(self, name),
                    w[:, start:stop].reshape(w.shape[0], paths, self.channels),
                    x,
                )
            )
        # The zero operator remains connected to all declared coordinates at
        # second order. Multiplying before squaring also avoids overflow in a
        # structurally zero term for large but finite inputs.
        zero = (w * 0 * w).sum(-1, keepdim=True) + (features * 0 * features).sum(
            -1, keepdim=True
        ).to(w.dtype)
        outputs = []
        for dimension, indices in self.groups:
            value = zero[:, :, None].expand(-1, dimension, self.channels)
            for index in indices:
                value = value + terms[index]
            outputs.append(value.flatten(1))
        return torch.cat(outputs, dim=-1).to(output_dtype)
