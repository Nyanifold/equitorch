"""Shared low rank unification helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch.tests.utils.metrics import (
    _source,
)


def _linear(kind, degree, order, focus, rank, bias, dtype, device, *, zero=False):
    options = dict(
        lmax=degree,
        in_channels=3,
        out_channels=4,
        n_focus=focus,
        dtype=dtype,
        mlp_bias=bias,
        trainable=True,
        seed=None,
    )
    if kind == "SO2":
        options["mmax"] = order
    base = getattr(_source("so3" if kind == "SO3" else "so2"), kind + "Linear")(
        **options
    ).to(device)
    source = getattr(_source("lora"), "LoRA" + kind)(base, rank=rank, alpha=1.3).to(
        device
    )
    with torch.no_grad():
        if not zero:
            for name, p in source.named_parameters():
                if name.startswith("B"):
                    p.normal_(std=0.1)
    return source
