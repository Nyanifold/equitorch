"""UMA combinations validate their exact coefficient domain before allocation.

Stored coefficients carry the declared SO(3) to SO(2) restriction. Copies,
channels and parameter coordinates are invariant. Rejected constructor domains
have no tensor action or gradients. Valid model numerics and physical actions
remain covered by actual UMA source comparison and geometry suites.
"""

import pytest
import torch

from equitorch.irreps import SphericalLayout
from equitorch.nn.models.fairchem import EdgeDegreeEmbedding, Edgewise, SO2_Convolution, SO2_Linear


@pytest.mark.model
@pytest.mark.parametrize("kind", ["convolution", "linear", "embedding", "edgewise"])
@pytest.mark.parametrize("mismatch", ["copies", "missing_degree", "order", "truncation"])
def test_uma_rejects_incompatible_coefficient_domains_before_rng(kind, mismatch):
    if mismatch == "copies":
        layout = SphericalLayout(2, 1, order="m_block", multiplicities=(1, 2, 1))
    elif mismatch == "missing_degree":
        layout = SphericalLayout(2, 1, order="m_block", multiplicities=(1, 0, 1))
    elif mismatch == "order":
        layout = SphericalLayout(2, 1, order="m_negative")
    else:
        layout = SphericalLayout(2, 2, order="m_block")
    state = torch.get_rng_state().clone()
    with pytest.raises(ValueError, match="coefficient layout"):
        if kind == "convolution":
            SO2_Convolution(2, 3, 2, 1, layout)
        elif kind == "linear":
            SO2_Linear(2, 3, 2, 1, layout, internal_weights=True)
        elif kind == "embedding":
            EdgeDegreeEmbedding(2, 2, 1, [3, 4], 2.0, layout, None)
        else:
            Edgewise(2, 3, 2, 1, [3, 4], layout, None)
    assert torch.equal(state, torch.get_rng_state())
