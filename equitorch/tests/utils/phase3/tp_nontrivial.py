"""Shared support extracted from test_tp_nontrivial.py."""


import torch

from equitorch import ChanneledIrreps

from equitorch.core.rotation import RepresentationMatrix

IR = '4x0+2x1+1x2+1x3+1x4'      # dim 31（SO3 无 parity）

C = 128

D_BASE = 31

def _ch():
    return ChanneledIrreps(IR, C)

def _cg_contains(ir1, ir2, ir3):
    """ir3 ∈ ir1 ⊗ ir2（CG 耦合判定）。"""
    from equitorch import Irrep
    return (ir1.p is None or ir2.p is None or
            ir3.p == ir1.p * ir2.p) and \
        abs(ir1.l - ir2.l) <= ir3.l <= ir1.l + ir2.l

def _rot_blocks(irreps):
    """逐 (l,p) (d,d) 旋转块 dict（RepresentationMatrix 摊平格式）。"""
    full = RepresentationMatrix(irreps).from_eulers(
        torch.tensor([0.7]), torch.tensor([1.2]), torch.tensor([0.3])
    ).squeeze(0)
    D = {}
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        D[str(ir)] = full[off:off + d * d].reshape(d, d)
        off += d * d
    return D

def _rot_blocks_ang(irreps, ang):
    full = RepresentationMatrix(irreps).from_eulers(*ang).squeeze(0)
    D = {}
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        D[str(ir)] = full[off:off + d * d].reshape(d, d)
        off += d * d
    return D

def _rotate(x, irreps, C, D_blocks):
    """channeled 输入 (N, D_base, C) 旋转：块内 m 维转、channel 不动。"""
    N = x.shape[0]
    out = []
    off = 0
    for mul, ir in irreps:
        d = ir.dim
        blk = x[:, off:off + mul * d, :].reshape(N, d, mul * C)
        blk = torch.einsum('nmd,lm->nld', blk, D_blocks[str(ir)])
        out.append(blk.reshape(N, mul * d, C))
        off += mul * d
    return torch.cat(out, dim=1)

def _rotate_fulltp(x, ftp, D_blocks):
    """FullTP 输出（ir_mul 合并布局，06 §1）旋转：每块 (mul, ir) 内
    (m, sub) 展平，sub 独立转。"""
    N = x.shape[0]
    C = ftp.C
    out = []
    off = 0
    for (mul, ir) in ftp.irreps_out:
        d = ir.dim
        blk = x[:, off:off + mul * d, :].reshape(N, d, mul, C)
        blk = torch.einsum('nmsc,lm->nlsc', blk, D_blocks[str(ir)])
        out.append(blk.reshape(N, mul * d, C))
        off += mul * d
    return torch.cat(out, dim=1)

def _eqt_to_e3nn(x, base, C, N):
    """equitorch (N, D_base, C) 块内 (m,i,r) → e3nn 副本段序 mul_ir (i,r,m)。"""
    out = []
    off = 0
    for mul, ir in base:
        d = ir.dim
        blk = x[:, off:off + mul * d, :]
        blk = blk.reshape(N, d, mul, C).permute(0, 2, 1, 3)
        blk = blk.permute(0, 1, 3, 2)
        out.append(blk.reshape(N, mul * C * d))
        off += mul * d
    return torch.cat(out, dim=1)

def _e3nn_to_eqt(x, base, C, N):
    out = []
    off = 0
    for mul, ir in base:
        d = ir.dim
        blk = x[:, off:off + mul * C * d].reshape(N, mul, C, d)
        blk = blk.permute(0, 3, 1, 2)
        out.append(blk.reshape(N, mul * d, C))
        off += mul * C * d
    return torch.cat(out, dim=1)

def _e3nn_to_eqt_seg(x, N, C, ir_list):
    """e3nn 段序输出（每段 (C, d)，段序 = ir_list）→ equitorch 段序 (N, d, C)。"""
    out = []
    off = 0
    for ir in ir_list:
        d = ir.dim
        blk = x[:, off:off + C * d].reshape(N, C, d).permute(0, 2, 1)
        out.append(blk)
        off += C * d
    return torch.cat(out, dim=1)

def _e3nn_ref_subset(base1, base2, base3, C, mode, base_paths):
    """e3nn TensorProduct 参考：base paths 子集展开为段级指令。

    全连接在段级下指令数爆炸（Σμ·C 段的组合）→ jit 编译超时；
    对拍聚焦"布局桥接 + 权重序 + 归一化链"，用自定义 paths 子集。

    **指令序必须与 TensorProductPlan.weight_paths 一致（全局段 (I,J,K) 字典序，
    I 最外）**——base-path 序展开会产生相同集合但不同顺序 → 权重错位。
    """
    import e3nn.o3
    # u1u 的 in2 / uu1 的 out 无 channel 维（mul=1 段，不展开）；其余端 C 展开
    expand2 = mode != 'uvu'
    expand3 = mode != 'uuw'
    s1 = '+'.join([f'{C}x{ir}e' for mul, ir in base1 for _ in range(mul)])
    s2 = '+'.join([f'{C}x{ir}e' for mul, ir in base2
                   for _ in range(mul)]) if expand2 else \
        '+'.join([f'1x{ir}e' for _, ir in base2])
    s3 = '+'.join([f'{C}x{ir}e' for mul, ir in base3
                   for _ in range(mul)]) if expand3 else \
        '+'.join([f'1x{ir}e' for _, ir in base3])
    ir1 = e3nn.o3.Irreps(s1)
    ir2 = e3nn.o3.Irreps(s2)
    ir3 = e3nn.o3.Irreps(s3)

    segs1 = _seg_list(base1)  # [(base 块索引, 副本 i), ...] 全局段序
    segs2 = _seg_list(base2) if expand2 else [(a, 0) for a in range(len(base2))]
    segs3 = _seg_list(base3) if expand3 else [(a, 0) for a in range(len(base3))]
    path_set = set(base_paths)

    instr = []
    for I, (a1, _) in enumerate(segs1):
        for J, (a2, _) in enumerate(segs2):
            for K, (a3, _) in enumerate(segs3):
                if (a1, a2, a3) in path_set:
                    instr.append((I, J, K, mode, True))
    return e3nn.o3.TensorProduct(ir1, ir2, ir3, instr,
                                 irrep_normalization="component",
                                 path_normalization="element",
                                 shared_weights=True, internal_weights=False)

def _seg_list(base):
    """base 块 → 全局段列表 [(base 块索引, 副本 i)]（副本展开序）。"""
    segs = []
    for a, (mul, ir) in enumerate(base):
        for i in range(mul):
            segs.append((a, i))
    return segs

def _block_starts(base):
    """base 块 → 副本展开的全局段起始索引。"""
    starts = []
    off = 0
    for mul, ir in base:
        starts.append(off)
        off += mul
    return starts

def _eq_weight_for(tp, base_paths):
    """equitorch 权重（(C,|P|)）→ e3nn 段指令序扁平 (|P_seg|·C,)。

    equitorch expand_paths 全局字典序与 _e3nn_ref_subset 的构造序一致。
    """
    return tp.weights.t().reshape(-1)
