# Mathematical Definitions Overview

<details open markdown="1">
<summary>In-Page Index</summary>

[TOC]

</details>

The mathematical reference pages are organized by core primitives, shared network compositions, networks, representations and graph data, and conversions. Each entry explains the role of the formula, its local symbols, and its indices, and links to the corresponding API documentation. The table below lists only common notation; the exact meaning of a given letter in a specific entry is defined by that entry.

| Category | Contents |
|---|---|
| [Core Primitives](core.md) | Mathematical definitions for equivariant and group-agnostic primitives |
| [Shared Network Compositions](shared.md) | Shared network layers, attention, readouts, and parameterization compositions |
| [Network Implementations & Submodules](networks.md) | Mathematical definitions for reference networks and submodules |
| [Representations, Layouts & Graph Data](representations.md) | Irreducible representations, storage layouts, and graph indexing relations |
| [Conversion & Verification](conversion.md) | Parameter and fixed-state mappings, basis transforms, and maximum error definitions |

## Notation Conventions

| Symbol | Meaning |
|---|---|
| $N,E,B$ | Number of nodes, edges, and graphs |
| $l,m,p$ | Angular degree, magnetic component, and parity; parity is omitted for SO(3) representations |
| $a,b,c$ | Canonical copy or matrix indices; independent channels are denoted by $c$ |
| $C,L,M$ | Number of channels, maximum angular degree, and maximum retained magnetic order |
| $W,b,\gamma,\beta$ | Declared learnable matrices, biases, and affine coefficients; disabled biases are zero, and disabled scales are one |
| $s(e),t(e),b(i)$ | Source node, target node, and graph index of a node as declared by the current module; see the edge-direction documentation for each reference network's edge row order |
| $\phi,\sigma,\odot,\oplus$ | Declared activation, sigmoid, elementwise multiplication, and feature concatenation or direct sum of representations |
| $A,B$ (grid transforms) | Actually stored synthesis matrix and analysis matrix |
| $\operatorname{reduce},\operatorname{Norm}$ | Reduction and normalization declared by constructor arguments; see the corresponding primitives for exact definitions |

Matrix multiplication follows the left-multiplication or right-multiplication direction written in each formula, and matrix axes correspond to the storage conventions of the public APIs. Canonical copies, independent channels, feature groups, and leading sampling axes in the feature layout are preserved as declared by the module.

### Irrep Labels and Copy Indices {#irrep-indices}

For SO(3), the irrep label is the angular degree $l$. For O(3), the label is $(l,p)$, where different parities at the same angular degree remain distinct blocks. For SO(2), the label is the frequency $\omega\ge0$, which should not be confused with the cosine and sine components inside a positive-frequency block.

Formulas may write $x^{(l,p)}_{amc}$ for intra-block indexing, where $a$ enumerates canonical copies only within that block. They may also write $x_{amc}$ for global canonical copy indexing, in which case $\lambda(a)=(l_a,p_a)$ is declared. For example, `2x0e+1x1o+1x1e` contains four canonical copies; although the two degree-1 copies both have $l=1$, they are distinguished by their copy indices and parities. Summing over $m$ for a fixed canonical copy iterates only over the valid components of that copy. When an equation involves cross-block statistics or path coupling, the enumeration range of blocks or paths is stated explicitly.

### Spatial Angles {#angle-convention}

When used as spatial angles, $\theta$ defaults to measuring the polar angle from the physical $+Z$ axis, and $\phi$ increases from physical $+X$ toward $+Y$ in the $xy$ plane. The local frame roll is an independent transverse rotation. See [Angle Conventions for Edge Frames](../nn/edge_frames.md#angle-origins).

## Equivariance

$$
f(\rho_{\rm in}(g)x)=\rho_{\rm out}(g)f(x),\qquad s(\rho(g)x)=s(x).
$$

The left equation defines equivariance: $x$ is the input, $g$ is a group element, $\rho_{\rm in}(g)$ and $\rho_{\rm out}(g)$ are its actions on the input and output, and $f$ is an equivariant map. The right equation defines invariance: $s$ is an invariant quantity and $\rho(g)$ acts on its input. Rotations act on irrep components, while scalar gates, radial weights, and condition encodings use invariants. For the corresponding interface, see [RepresentationAction API](../primitives/rotation.md#equitorch.RepresentationAction). Permutations reorder nodes, edges, and atomic orbital memberships. Entries for condition preparation and expert parameter merging describe their indexing or parameter relationships.

Symmetry subspace selections, angular bases, normalization factors, stochastic masks, and output signs all follow the declarations of the corresponding modules.

Spherical and SO(3) grids use discrete quadrature, so bandlimit recovery after nonlinearities and equivariance errors depend on the actual grid resolution.
