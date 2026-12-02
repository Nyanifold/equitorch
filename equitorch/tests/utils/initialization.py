"""Shared dpa4 initialization helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import pytest
import torch


@pytest.fixture(autouse=True)
def _initialization_rng():
    """Keep numerical probes reproducible without changing adjacent test RNG."""
    with torch.random.fork_rng(devices=list(range(torch.cuda.device_count()))):
        torch.manual_seed(20261105)
        yield
