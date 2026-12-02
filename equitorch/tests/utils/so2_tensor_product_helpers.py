"""Shared so2 tensor product helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from collections import Counter
import math
import torch


def _complex_reference(module, x1, x2, weight=None):
    """以复数代数独立执行已声明的数学路径，不读取生产耦合系数。"""
    a, b = (
        value if layout.channeled else value.unsqueeze(-1)
        for value, layout in zip((x1, x2), module.input_layouts)
    )
    prefix = torch.broadcast_shapes(
        a.shape[:-2], b.shape[:-2], () if weight is None else weight.shape[:-2]
    )
    values = []
    for value, layout in zip((a, b), module.input_layouts):
        value = value.expand(*prefix, layout.dim, layout.channels)
        copies = []
        for block in layout.blocks:
            parts = value[..., block.start : block.stop, :].unflatten(
                -2, (block.irrep.dim, block.multiplicity)
            )
            imaginary = (
                torch.zeros_like(parts[..., 0, :, :])
                if block.irrep.m == 0
                else parts[..., 1, :, :]
            )
            z = torch.complex(parts[..., 0, :, :], imaginary)
            copies.extend(z.unbind(-2))
        values.append(copies)
    plan = module.plan
    connection = (a.square().sum() + b.square().sum()) * 0
    if weight is not None:
        connection = connection + weight.square().sum() * 0
        weight = weight.expand(*prefix, module.C, len(plan.copy_paths))
    output = [
        a.new_zeros(*prefix, ir.dim, module.output_layout.channels) + connection
        for mu, ir in plan.irreps_out
        for _ in range(mu)
    ]
    fans = Counter(path.output for path in plan.copy_paths)
    for column, path in enumerate(plan.copy_paths):
        left, right = values[0][path.inputs[0]], values[1][path.inputs[1]]
        if path.branch in ("dot", "cross"):
            z = left.conj() * right
            value = (z.real if path.branch == "dot" else z.imag).unsqueeze(-2)
        else:
            if path.branch == "difference":
                z = (
                    left * right.conj()
                    if path.irreps[0].m > path.irreps[1].m
                    else left.conj() * right
                )
            else:
                z = left * right
            value = (
                z.real.unsqueeze(-2)
                if path.irreps[2].m == 0
                else torch.stack((z.real, z.imag), -2)
            )
        scale = 1.0
        if plan.irrep_normalization == "component" and all(
            ir.m > 0 for ir in path.irreps[:2]
        ):
            scale /= math.sqrt(2)
        if plan.path_normalization == "element":
            scale /= math.sqrt(
                fans[path.output] * (module.C if module.mode == "uu1" else 1)
            )
        value = value * scale
        if weight is not None:
            value = value * weight[..., :, column].unsqueeze(-2)
        if module.mode == "uu1":
            value = value.sum(-1, keepdim=True)
        output[path.output] = output[path.output] + value
    blocks = []
    for block in module.output_layout.blocks:
        blocks.append(
            torch.stack(output[block.copy_start : block.copy_stop], -2).flatten(-3, -2)
        )
    result = torch.cat(blocks, -2)
    return result if module.output_layout.channeled else result.squeeze(-1)
