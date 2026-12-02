"""共享测试工具：有限差分数值对拍（一阶 + 二阶）。"""

import torch


def finite_difference_check(
    f, x, x2=None, second_target='x', eps=3e-3, tol=0.1,
    name="", verbose=False,
):
    """一阶 + 二阶有限差分对拍。

    Args:
        f: 标量输出函数，统一双参签名 f(x, x2)。单输入场景传
            `lambda x, _: f(x)` 即可。
        x: 主输入（一阶对拍对象）。
        x2: 第二输入（可 None；None 时 f 的 x2 参数传 None）。
        second_target: 'x' 单输入二阶（需非线性）；'x2' 交叉二阶。
        eps: 中心差分步长。
        tol: 相对误差容差。

    验证：
        - 一阶: g·u ≈ [L(x+εu) − L(x−εu)]/(2ε)
        - 二阶: 见 second_target
          'x':  (Hu)·u ≈ [g(x+εu) − g(x−εu)]/(2ε)·u
          'x2': uᵀHv ≈ [g1(x2+εv) − g1(x2−εv)]/(2ε)·u
    """
    x = x.detach().requires_grad_(True)
    if x2 is not None:
        x2 = x2.detach().requires_grad_(True)

    L = f(x, x2).sum()
    g = torch.autograd.grad(L, x, create_graph=True, retain_graph=True)[0]

    u = torch.randn_like(x)
    u = u / u.norm()

    # ---- 一阶: g·u vs L 中心差分 ----
    Lp = f((x + eps * u).detach().requires_grad_(True), x2).sum().item()
    Lm = f((x - eps * u).detach().requires_grad_(True), x2).sum().item()
    fd1 = (Lp - Lm) / (2 * eps)
    gv = (g * u).sum().item()
    rel1 = abs(gv - fd1) / max(abs(fd1), 1e-10)

    # ---- 二阶 ----
    if second_target == 'x2':
        # 交叉: 固定 x，扰动 x2 方向 v，测 g1 = ∂L/∂x 的变化
        v = torch.randn_like(x2)
        v = v / v.norm()

        def g1_at(tv):
            tv = tv.detach().requires_grad_(True)
            return torch.autograd.grad(f(x, tv).sum(), x)[0]

        gp, gm = g1_at(x2 + eps * v), g1_at(x2 - eps * v)
        # 解析: uᵀHv = grad((g·u), x2)·v
        h = torch.autograd.grad((g * u).sum(), x2, retain_graph=True)[0]
        hw = (h * v).sum().item()
        fd2 = ((gp - gm) / (2 * eps) * u).sum().item()
    else:
        # 单输入: 扰动 x 方向 u，测 g 的变化
        def g1_at(tv):
            tv = tv.detach().requires_grad_(True)
            return torch.autograd.grad(f(tv, x2).sum(), tv)[0]

        gp, gm = g1_at(x + eps * u), g1_at(x - eps * u)
        h = torch.autograd.grad((g * u).sum(), x, retain_graph=True)[0]
        hw = (h * u).sum().item()
        fd2 = ((gp - gm) / (2 * eps) * u).sum().item()

    # 二阶相对断言：hw 过小时退化为绝对容差（差分误差主导）
    rel2 = abs(hw - fd2) / max(abs(hw), 1e-3)

    if verbose:
        print(f"{name}: 一阶 rel={rel1:.2e}, 二阶 rel={rel2:.2e}")

    assert rel1 < tol, f"{name}: 一阶 rel={rel1:.2e} > {tol}"
    assert rel2 < tol, f"{name}: 二阶 rel={rel2:.2e} > {tol}"
    return rel1, rel2


def sh_all(l_max, normalization='component', normalize_input=True):
    """多 l SH（2026-08-10：单次 l_max 构造，parity 固定 (-1)^l）。

    Returns:
        (callable, irreps)——fn(r) → (..., Σ(2l+1))；irreps 为 o3 块序
        （`"0e + 1o + 2e + …"`）。
    """
    from equitorch import SphericalHarmonics
    sh = SphericalHarmonics(l_max=l_max, normalization=normalization,
                            normalize_input=normalize_input)

    def fn(r):
        return sh(r)

    fn.irreps_out = sh.irreps_out
    return fn


def reorder_irreps_blocks(x, blocks_from, blocks_to):
    """按 (l, p) 语义把扁平张量的块从 `blocks_from` 序重排到 `blocks_to` 序。

    2026-08-14（equitorch 同 l 时 e<o，与 e3nn `sort()` 相反）：参考框架内部
    sort 点（nequip GraphModuleMixin / e3nn Gate `_Sortcut` / mace
    `gate.py`/`irreps_tools.py`）恒按 o<e 排序，与 equitorch 构造序（e<o）
    不同——层对拍的扁平张量边界需按各侧块序装配/重排（20 号 D2 教训的
    块序维度；仅 `TransposeIrrepsLayout` 做块内转置，不处理块序）。

    块定义支持 `(mul, ir)` 或 `(mul, ir, tag)`——**tag 区分同 (l, p)
    的子块**（如 GatedEquivariantBlock 的 0e 段内 scalars/gates 来源，
    equitorch 段序 gates 在前 vs 参考 scalars 在前，合并段内顺序相反，需子块级
    互换；重排键 = (l, p, tag)，tag 缺省 None）。

    Args:
        x: `(..., D)` 扁平张量（块 `(m, mul)` 摊平）。
        blocks_from: 源块定义（(l, p, tag) 集合须与 `blocks_to` 相同；
            equitorch `Irreps`/e3nn `Irreps` 均为 `(mul, ir)` 形式）。
        blocks_to: 目标块定义。

    Returns:
        `(..., D)` 重排后的张量（gather 语义：新位置 j ← 旧位置 idx[j]）。
    """
    def _key(ir):
        """ir 为 equitorch Irrep 或 (l, p) 元组 → ((l, p), dim)。"""
        if hasattr(ir, "l"):
            return (ir.l, ir.p), ir.dim
        return (ir[0], ir[1]), 2 * ir[0] + 1

    from_off: dict[tuple, tuple[int, int]] = {}
    from_n: dict[tuple, int] = {}
    off = 0
    for blk in blocks_from:
        mul, ir = blk[0], blk[1]
        tag = blk[2] if len(blk) > 2 else None
        (l, p), dim = _key(ir)
        key = (l, p, tag)
        n = from_n.get(key, 0)
        from_n[key] = n + 1
        size = mul * dim
        from_off[(l, p, tag, n)] = (off, size)
        off += size
    to_n: dict[tuple, int] = {}
    parts = []
    for blk in blocks_to:
        mul, ir = blk[0], blk[1]
        tag = blk[2] if len(blk) > 2 else None
        (l, p), _ = _key(ir)
        key = (l, p, tag)
        n = to_n.get(key, 0)
        to_n[key] = n + 1
        start, size = from_off[(l, p, tag, n)]
        parts.append(x[..., start:start + size])
    return torch.cat(parts, dim=-1)
