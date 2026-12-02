"""Shared support extracted from test_aligned_convolution.py."""


import torch


from equitorch.convert.base.verification import compare_tensor


def _compare(reference, target, axes, name, *, gradient=False):
    double = reference.dtype == torch.float64
    compare_tensor(
        reference, target, representation_axes=axes, name=name,
        atol=(1e-11 if gradient else 1e-12) if double else (1e-5 if gradient else 1e-6),
        rtol=(1e-10 if gradient else 1e-11) if double else (5e-6 if gradient else 2e-6),
    )
