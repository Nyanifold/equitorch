"""Shared tensor product helpers.

Kept separate from test modules so callers share state without importing tests.
"""

from equitorch import Irreps, ChanneledIrreps


def _declare(actual, channels):
    """Declare the fixture's intended C, independently of its base copies."""
    actual = Irreps(actual)
    assert all(mul % channels == 0 for mul, _ in actual)
    return ChanneledIrreps(
        Irreps([(mul // channels, ir) for mul, ir in actual]), channels
    )
