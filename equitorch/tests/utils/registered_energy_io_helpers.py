"""Shared registered energy io helpers.

Kept separate from test modules so callers share state without importing tests.
"""

MAPPING = {
    "pos": "coordinates",
    "cell": "lattice",
    "batch": "membership",
    "ptr": "offsets",
    "edge_index": "neighbors",
    "unit_shifts": "images",
    "edge_cell_shift": "translations",
    "edge_vectors": "cached_vectors",
    "edge_lengths": "cached_lengths",
    "total_energy": "energy",
    "forces": "force",
    "stress": "sigma",
    "virial": "vir",
}
