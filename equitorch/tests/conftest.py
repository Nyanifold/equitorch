"""Keep test cases independent of framework builders' global dtype changes."""

import pytest
import torch


@pytest.fixture(autouse=True)
def restore_default_dtype():
    """A case may select its dtype, but must not change the next case's dtype."""
    original = torch.get_default_dtype()
    try:
        yield
    finally:
        torch.set_default_dtype(original)
