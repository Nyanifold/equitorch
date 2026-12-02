"""显式图构建、离散路由、可微边几何与变长块打包。"""

from .graph import (
    ase_neighborlist,
    edge_displacements,
    edge_geometry,
    edge_periodic_shifts,
    molecular_radius_graph,
    prepare_edge_domain,
    radius_graph,
)
from .packing import (
    block_tensor_indices,
    irreps_to_spin_matrix,
    pack_block_tensor,
    pack_pair_matrix,
    pair_matrix_indices,
    spin_matrix_to_irreps,
    unpack_block_tensor,
    unpack_pair_matrix,
)
from .strain import apply_graph_strain, symmetric_strain
from .topology import (
    contiguous_batch,
    match_edge_rows,
    molecular_pairs,
    reverse_edge_rows,
    validate_edge_domain,
)

__all__ = [
    "ase_neighborlist",
    "radius_graph",
    "molecular_radius_graph",
    "edge_geometry",
    "edge_displacements",
    "edge_periodic_shifts",
    "prepare_edge_domain",
    "contiguous_batch",
    "match_edge_rows",
    "molecular_pairs",
    "reverse_edge_rows",
    "validate_edge_domain",
    "block_tensor_indices",
    "pack_block_tensor",
    "unpack_block_tensor",
    "pair_matrix_indices",
    "pack_pair_matrix",
    "unpack_pair_matrix",
    "spin_matrix_to_irreps",
    "irreps_to_spin_matrix",
    "apply_graph_strain",
    "symmetric_strain",
]
