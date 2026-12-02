"""Shared support extracted from test_c01_nontrivial.py."""


import torch

from equitorch import ChanneledIrreps, PerIrrepLinear



IR_IN = '4x0 + 2x1 + 1x2 + 1x3 + 1x4'

IR_OUT = '2x0 + 1x1 + 1x2 + 1x3 + 1x4'

C_IN = 128

C_OUT = 128

def _build(C_in=C_IN, C_out=C_OUT, bias=True, seed=0, weight_init='uniform',
           internal_weights=True):
    torch.manual_seed(seed)
    return PerIrrepLinear(ChanneledIrreps(IR_IN, C_in),
                          ChanneledIrreps(IR_OUT, C_out),
                          bias=bias, weight_init=weight_init,
                          internal_weights=internal_weights)

def _manual_forward(lin, x, C_in=C_IN, C_out=C_OUT):
    """逐块手动 matmul（channel-mixed：块内 (dim, μ·C)），含 独立标量 bias。"""
    N = x.shape[0]
    irreps_in, irreps_out = lin.irreps_in, lin.irreps_out
    out = []
    off = 0
    for mul_out, ir in irreps_out:
        mul_in = irreps_in.get_mul(ir.l, ir.p)
        d = ir.dim
        D_out, D_in = mul_out * C_out, mul_in * C_in
        w = lin.weights[off:off + D_out * D_in].reshape(D_out, D_in)
        off += D_out * D_in
        s, e = 0, 0
        for mul_i, iri in irreps_in:
            if iri == ir:
                s = e
            e += mul_i * C_in * iri.dim
        xb = x[:, s:s + mul_in * C_in * d].reshape(N, d, D_in)
        yb = torch.matmul(xb, w.T).reshape(N, d * D_out)
        if ir.l == 0 and lin.bias is not None:
            yb = yb + lin.bias
        out.append(yb)
    return torch.cat(out, dim=1)
