"""Shared mace sc helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from __future__ import annotations
import torch
from equitorch.core import SymmetricContraction as EqtSC
from equitorch.irreps import ChanneledIrreps, Irreps
from equitorch.tests.utils.mace import RefSymmetricContraction


def _ref_table(ref, num_elements, correlation):
    """参考权重 → equitorch 表 (E, P_total·C)：ν 主序、块内序、×√P_ν。"""
    parts = []
    n_blocks = len(ref.contractions)
    block_weights = []
    for j in range(n_blocks):
        c = ref.contractions[j]
        # 参考 weights 列表序 [ν=corr-1, ..., ν=1]；weights_max = ν=corr
        collected = [c.weights[k].detach() for k in range(correlation - 1)]
        per_nu = collected[::-1] + [c.weights_max.detach()]
        block_weights.append(per_nu)
    for nu in range(correlation):
        for j in range(n_blocks):
            w_nu = block_weights[j][nu]  # (E, P_ν, C)
            P = w_nu.shape[1]
            parts.append((w_nu * P**0.5).reshape(num_elements, -1))
    return torch.cat(parts, dim=1)


def _compare(max_ell, corr, num_elements, nf, B, elements, dtype):
    target = " + ".join(
        f"{nf}x{degree}{'e' if degree % 2 == 0 else 'o'}"
        for degree in range(max_ell + 1)
    )
    irreps_in = " + ".join(
        f"{nf}x{degree}{'e' if degree % 2 == 0 else 'o'}"
        for degree in range(max_ell + 1)
    )
    D = sum(2 * degree + 1 for degree in range(max_ell + 1))
    torch.manual_seed(0)
    x = torch.randn(B, nf, D, dtype=dtype).contiguous()
    y = torch.zeros(B, num_elements, dtype=dtype)
    y[torch.arange(B), elements] = 1.0
    ref = RefSymmetricContraction(
        irreps_in=irreps_in,
        irreps_out=target,
        correlation=corr,
        num_elements=num_elements,
        use_reduced_cg=True,
    )
    base = Irreps(
        " + ".join(
            f"1x{ell}{'e' if ell % 2 == 0 else 'o'}" for ell in range(max_ell + 1)
        )
    )
    eqt = EqtSC(
        irreps_in=ChanneledIrreps(base, nf),
        irreps_out=ChanneledIrreps(base, nf),
        correlation=corr,
        internal_weights=False,
    )
    out_ref = ref(x, y)
    table = _ref_table(ref, num_elements, corr)
    assert table.shape[1] == eqt.weight_numel
    w = table[elements].reshape(B, -1)
    out_eqt = eqt(x.transpose(1, 2).contiguous(), w)
    off_ref = 0
    off_eq = 0
    maxd = 0.0
    for degree in range(max_ell + 1):
        d = 2 * degree + 1
        ref_blk = out_ref[:, off_ref : off_ref + nf * d].reshape(B, nf, d)
        eq_blk = out_eqt[:, off_eq : off_eq + d, :].permute(0, 2, 1)
        maxd = max(
            maxd, torch.linalg.vector_norm(ref_blk - eq_blk, dim=-1).max().item()
        )
        off_ref += nf * d
        off_eq += d
    tol = 1e-8 if dtype == torch.float64 else 1e-4
    assert maxd < tol, f"max_ell={max_ell} corr={corr}: {maxd}"
