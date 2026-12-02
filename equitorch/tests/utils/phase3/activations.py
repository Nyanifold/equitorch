"""Shared support extracted from test_activations.py."""


import torch




def _moment_cst(act):
    """e3nn normalize2mom 系数：E[act(z)²]^(-1/2)，z~N(0,1) seed=0 1e6。"""
    gen = torch.Generator().manual_seed(0)
    with torch.no_grad():
        z = torch.randn(1_000_000, generator=gen,
                        dtype=torch.float64).to(torch.float32)
        return (act(z).pow(2).mean() ** -0.5).item()
