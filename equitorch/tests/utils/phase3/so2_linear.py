"""Shared support extracted from test_so2_linear.py."""

from equitorch.irreps import ChanneledIrreps, SO2RealIrreps


import torch

from equitorch import SO2Linear

MUL_M0, MULS_M, C_IN, C_OUT = 3, (4, 2, 1), 128, 128

D = MUL_M0 + 2 * sum(MULS_M)  # 17

def _build(C_in=C_IN, C_out=C_OUT, m0_bias=True, seed=0, weight_init='uniform',
           internal_weights=True, mul_m0=MUL_M0, muls_m=MULS_M):
    torch.manual_seed(seed)
    return SO2Linear(ChanneledIrreps(SO2RealIrreps([(mu, m) for m, mu in enumerate((mul_m0, *muls_m)) if mu > 0]), C_in), ChanneledIrreps(SO2RealIrreps([(mu, m) for m, mu in enumerate((mul_m0, *muls_m)) if mu > 0]), C_out), bias=m0_bias, weight_init=weight_init, internal_weights=internal_weights)

def _D_for(mul_m0, muls_m):
    return mul_m0 + 2 * sum(muls_m)

def _manual_forward(lin, x, C_in=C_IN, C_out=C_OUT):
    """手动逐 m 块对拍（含 独立标量 bias、交叉组合）。"""
    out = []
    off = off_w = 0
    for m in lin.irreps_out.ms:
        mul = lin.irreps_out.get_mul(m)
        s, e = lin.weight_offsets[m]
        w = lin.weights[s:e].reshape(*lin.weight_shapes[m])
        if m == 0:
            x0 = x[..., off:off + mul, :].reshape(
                *x.shape[:-2], mul * C_in)
            y0 = torch.matmul(x0, w.T)
            if lin.bias is not None:
                y0 = y0 + lin.bias
            out.append(y0.reshape(*x.shape[:-2], mul, C_out))
            off += mul
        else:
            xm = x[..., off:off + 2 * mul, :]
            x_c = xm[..., :mul, :].reshape(*x.shape[:-2], mul * C_in)
            x_s = xm[..., mul:, :].reshape(*x.shape[:-2], mul * C_in)
            D_half = mul * C_out
            Wu, Wv = w[:D_half], w[D_half:]
            y_c = torch.matmul(x_c, Wu.T) - torch.matmul(x_s, Wv.T)
            y_s = torch.matmul(x_c, Wv.T) + torch.matmul(x_s, Wu.T)
            y_m = torch.stack([y_c, y_s], dim=-2)
            out.append(y_m.reshape(*x.shape[:-2], 2 * mul, C_out))
            off += 2 * mul
        off_w += w.numel()
    return torch.cat(out, dim=-2)

def _m_slice(m):
    """equitorch 中 m 块的 (c, s) 行范围（mul 贡献按 l 槽序）。"""
    c_s = MUL_M0 + 2 * sum(MULS_M[:m - 1])
    return c_s, c_s + MULS_M[m - 1]
