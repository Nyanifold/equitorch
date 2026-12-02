"""Shared support extracted from test_so2_norm.py."""



import torch

from equitorch import SO2RealIrreps


IR = "3x0 + 4x1 + 2x2"  # 3 块:|m| = 0, 1, 2

D = 3 + 8 + 4  # 15

EPS = 1e-5

def _manual(x, irreps, kind, aggregation, center, gamma, bias, C_eff):
    """手动参考:统计量按 |m| 块聚合(与 EquivariantNorm 同构)。

    x: (N, D, C_eff)。"""
    N = x.shape[0]
    pieces = []
    offset = 0
    for mul, ir in irreps:
        pieces.append(
            x[:, offset : offset + mul * ir.dim].reshape(N, ir.dim, mul, C_eff)
        )
        offset += mul * ir.dim
    means = [
        block.mean(dim=(2,) if kind.startswith("batch") else (2, 3), keepdim=True)
        if center
        else None
        for block in pieces
    ]
    if kind.startswith("batch"):
        means = [
            value.mean(dim=0, keepdim=True) if value is not None else None
            for value in means
        ]
    centered = [
        block - mean if mean is not None else block
        for block, mean in zip(pieces, means)
    ]
    moments = torch.stack(
        [block.square().mean(dim=(1, 2)) for block in centered], dim=1
    )
    if not kind.startswith("batch"):
        moments = moments.mean(dim=-1, keepdim=True)
    if aggregation == "avg_blocks":
        moments = moments.mean(dim=1, keepdim=True).expand_as(moments)
    elif aggregation == "global":
        packed = torch.cat([block.flatten(1, 2) for block in centered], dim=1)
        shared = packed.square().mean(dim=1, keepdim=True)
        if not kind.startswith("batch"):
            shared = shared.mean(dim=-1, keepdim=True)
        moments = shared.expand_as(moments)
    if kind.startswith("batch"):
        moments = moments.mean(dim=0, keepdim=True).expand_as(moments)
    result = []
    for i, (block, (mul, ir)) in enumerate(zip(centered, irreps)):
        block = block / torch.sqrt(moments[:, i, None, None, :] + EPS)
        if gamma is not None:
            block = block * gamma[i].reshape(1, 1, 1, -1)
        if bias is not None and ir.m == 0:
            block = block + bias.reshape(1, 1, 1, -1)
        result.append(block.reshape(N, ir.dim * mul, C_eff))
    return torch.cat(result, dim=1)

def _rotate(x, phi, muls=(3, 4, 2)):
    """SO(2) 旋转:块 m≥1 的 (c,s) 对按 2×2 旋转, m=0 不变。

    支持扁平 (..., D) 与 channeled (..., D, C)。"""
    import math

    channeled = x.ndim >= 3
    out = []
    off = 0
    for m, mul in enumerate(muls):
        d = 1 if m == 0 else 2
        blk = (
            x[..., off : off + mul * d, :] if channeled else x[..., off : off + mul * d]
        )
        if m == 0:
            out.append(blk)
        else:
            c, s = (
                (blk[..., :mul, :], blk[..., mul:, :])
                if channeled
                else (blk[..., :mul], blk[..., mul:])
            )
            rot_c = math.cos(m * phi) * c - math.sin(m * phi) * s
            rot_s = math.sin(m * phi) * c + math.cos(m * phi) * s
            out.append(torch.cat([rot_c, rot_s], dim=-2 if channeled else -1))
        off += mul * d
    return torch.cat(out, dim=-2 if channeled else -1)

def _norm_flat(x, **kw):
    """扁平输入 (N, D) → 视作 C=1。"""
    N, Df = x.shape
    return _manual(x.unsqueeze(-1), SO2RealIrreps(IR), C_eff=1, **kw).squeeze(-1)
