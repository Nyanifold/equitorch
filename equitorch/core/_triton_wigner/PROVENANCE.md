# Vendored execution provenance

Source: local fairchem UMA Triton reference.
License: MIT; full text in LICENSE.txt.

Original source SHA-256:

- constants.py: 8b978ed67c08e0f3ac2190dcdfc1678a65b60febef9c7c439affa9fce2b42c97
- kernels.py: 9e64d1de476a5118ce44820f6d3e961790ce41d151feef5252c136db0129fb86
- custom_ops.py: d7e85465d02e34b8a70e6ed6625a7ec89a565fdbe57e23c0114a91a24fe5dbc7
- node_to_edge_wigner_permute.py: 653faa98dc8013e3783cf9355a96a6822fc368126742c20353e3646da3bcb7f6
- permute_wigner_inv_edge_to_node.py: 6959ed709d8ae28e71be2527c1acab305b7d37e013aac2970ac636a56c20b55b

Native changes: independent eqt_wigner operator namespace and native imports;
explicit 81-column reshape for empty edge axes; original inputs retained for
differentiable VJPs/JVPs. Native higher derivative formulas replace the source's
detached-intermediate backward when a derivative graph is recorded; compiled
reverse and forward AD use one AOT-visible Function boundary. The gather VJP
reuses native segment_sum (scatter_add) rather than index_add; current Inductor
miscompiles the latter in the tested CUDA forward-over-reverse domain.
Forward kernel mathematics and launch parameters are retained. Ordinary eager
first reverse retains the source kernel formulas; higher/compiled reverse use
the declared differentiable L2 block action.
Fairchem is never imported by this execution package.
