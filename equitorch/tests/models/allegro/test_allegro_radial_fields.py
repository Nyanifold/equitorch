"""Actual Allegro radial embeddings with explicitly named scalar output fields.

Normalized distances and radial channels are invariant scalars. Node/edge
labels are discrete; edge permutations transport outputs, input gradients and
HVPs. Parameters are invariant coordinates, compared with full Frobenius norms.
The actual source factory/forward is used without replacement.
"""
import pytest

import torch

from equitorch.convert.base.session import ConversionSession
from equitorch.convert.base.verification import parameter_gradient_check
from equitorch.nn.models.allegro.scalarembed import TwoBodyBesselScalarEmbed
from equitorch.tests.utils.metrics import _compare, _record_metrics, _METRICS  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import allegro as utils, symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.model
@pytest.mark.parity
def test_actual_custom_bessel_field_and_source_derivatives(dtype, device):
    field = "radial_codes"
    args = dict(num_bessels=3, module_output_dim=6, scalar_embed_field=field)
    with utils.default_dtype(dtype):
        source = utils.RefTwoBodyBesselScalarEmbed(
            ["H", "C"], **args, irreps_in={"norm_length": "1x0e"}
        ).to(device)
        target = TwoBodyBesselScalarEmbed(["H", "C"], **args, r_max=4.0).to(device)
    session = ConversionSession(source, target)
    with session.planning():
        session.common()
    conversion = session.finish(
        source_constant=lambda _: None, target_constant=lambda _: None
    )
    assert conversion.complete
    types = torch.tensor([0, 1, 0, 1, 1, 0], device=device)
    edges = torch.tensor(
        [[0, 1, 2, 3, 4, 5, 0, 3], [1, 2, 0, 4, 5, 3, 2, 5]], device=device
    )
    x = torch.linspace(0.1, 0.8, 8, dtype=dtype, device=device)[
        :, None
    ].requires_grad_()

    def call(module, value, key):
        return module({key: value, "atom_types": types, "edge_index": edges})[field]

    a = call(source, x, "normed_edge_lengths")
    b = call(target, x, "norm_length")
    _compare(a, b, "actual named Bessel embedding", representation_axes=())
    loss = lambda value: (0.1 * value.square()).sin().sum()  # noqa: E731
    ga, gb = [torch.autograd.grad(loss(y), x, create_graph=True)[0] for y in (a, b)]
    _compare(ga, gb, "named Bessel input gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(x)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), x, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(ha, hb, "named Bessel three-HVP", second=True, representation_axes=())
    metrics = parameter_gradient_check(
        conversion,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: loss(call(m, v, "normed_edge_lengths")),
        target_objective=lambda m, v: loss(call(m, v, "norm_length")),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=name,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for name, m in metrics.items()
    )
