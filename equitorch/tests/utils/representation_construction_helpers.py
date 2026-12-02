"""Shared representation construction helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch import PerIrrepLinear
from equitorch.irreps import (
    Irreps,
    ChanneledIrreps,
    IrrepsOrderPlan,
)
from equitorch.convert.modules.linear import LinearConversionPlan
from equitorch.convert.base.session import ConversionSession


def _source_pair(dtype, device):
    from equitorch.tests.utils.allegro import default_dtype

    from e3nn import o3

    with default_dtype(dtype):
        source = o3.Linear(
            "2x0e+0x2e+4x1o+0x0e",
            "0x2e+6x1o+3x0e",
            biases=False,
        ).to(device)
        native = PerIrrepLinear(
            ChanneledIrreps(Irreps([(0, (3, -1)), (1, (0, 1)), (2, (1, -1))]), 2),
            ChanneledIrreps(Irreps("1x0e+2x1o"), 3),
            bias=False,
            channel_normalize=True,
        ).to(device)
    plan = LinearConversionPlan(source, native)
    session = ConversionSession(source, native)
    session.add(
        "weight", "weights", transform=plan, operation="actual zero/raw copy paths"
    )
    report = session.finish(
        source_constant=lambda _: "empty/fixed source",
        target_constant=lambda _: "fixed target",
    )
    ins = IrrepsOrderPlan(source.irreps_in, storage="mul_ir")
    outs = IrrepsOrderPlan(source.irreps_out, storage="mul_ir")
    ii, oi = (
        torch.tensor(ins.from_canonical, device=device),
        torch.tensor(outs.to_canonical, device=device),
    )
    return (
        source,
        native,
        report,
        lambda m, x: m(x.index_select(-1, ii)).index_select(-1, oi),
    )
