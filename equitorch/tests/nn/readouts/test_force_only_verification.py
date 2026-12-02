"""Actual MACE force-only readout follows its declared physical output schema.

Energies are invariant scalars and forces/position derivatives are Cartesian
vectors. Cell rows transform as vectors, but force-only readout needs no cell
volume division. Namespace changes have identity action. Source parameters
retain their full Frobenius coordinates in the public conversion verifier.
"""

import pytest
import torch

from equitorch.convert.models.mace import (
    _native_verification_contract,
    convert_output,
    verify_conversion,
)
from equitorch.convert.base.verification import canonical_graph_call
from equitorch.tests.utils.mace_verification_schema_helpers import _pair, _record
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.parity
@pytest.mark.parametrize("scaled", [False, True])
@pytest.mark.parametrize("mapped", [False, True])
def test_actual_force_only_public_schema_zero_volume_and_restore(
    scaled, mapped, dtype, device, record_property
):
    source, target, conversion, data = _pair(scaled, mapped, dtype, device)
    target.force_out.compute_stress = False
    body, keys, outputs = _native_verification_contract(target)
    assert body is target.force_out.func
    assert set(outputs) == {"energy", "node_energy", "forces"}
    checked = verify_conversion(source, target, data, conversion=conversion)
    assert checked.fully_verified
    _record(record_property, checked)
    sample = dict(data, pos=data["pos"].detach().requires_grad_())
    native = canonical_graph_call(target, sample, keys)
    assert "stress" not in native and "virial" not in native
    out = convert_output(native)
    assert "forces" in out and "stress" not in out and "virials" not in out
    zero = dict(data, cell=torch.zeros_like(data["cell"]))
    checked_zero = verify_conversion(source, target, zero, conversion=conversion)
    assert checked_zero.fully_verified
    target.force_out.compute_stress = True
    _, _, restored = _native_verification_contract(target)
    assert set(restored) == {"energy", "node_energy", "forces", "stress", "virials"}
