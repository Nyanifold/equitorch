"""Shared core gather execution helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch.tests.utils.metrics import _compare


def _joint(actual, expected, inputs, output_axes, input_axes, name):
    torch._dynamo.reset()
    probe = torch.randn_like(expected(*inputs))

    def loss(args, function):
        y = function(*args)
        return ((y * probe).sum() * y.new_tensor(0.01)).sin() + y.new_tensor(
            0.003
        ) * y.square().sum()

    def bundle(args, directions, function):
        gradient = torch.func.grad(
            lambda *v: loss(v, function), argnums=tuple(range(len(args)))
        )
        y, dy = torch.func.jvp(function, args, directions)
        g, h = torch.func.jvp(gradient, args, directions)
        return y, dy, g, h

    compiled = torch.compile(
        lambda args, directions: bundle(args, directions, actual),
        fullgraph=True,
        dynamic=False,
    )
    for _ in range(3):
        directions = tuple(torch.randn_like(x) for x in inputs)
        reference, observed = (
            bundle(inputs, directions, expected),
            compiled(inputs, directions),
        )
        for index in (0, 1):
            _compare(
                reference[index],
                observed[index],
                name + " primal/JVP",
                representation_axes=output_axes,
            )
        for order in (2, 3):
            for index, (a, b) in enumerate(zip(reference[order], observed[order])):
                _compare(
                    a,
                    b,
                    name + " joint gradient/HVP",
                    second=order == 3,
                    representation_axes=input_axes[index],
                )
