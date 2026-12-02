"""Shared support extracted from test_so2_tensor_product.py."""









from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401

from equitorch.tests.utils import symmetry

from equitorch.tests.utils.so2_tensor_product_helpers import (
    _complex_reference as _complex_reference,
)

dtype, device = symmetry.dtype, symmetry.device
