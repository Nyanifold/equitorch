# O(2) Group Action and O(3)↔O(2) Alignment

This page summarizes the representation action primitives for the 2D orthogonal/rotation group $O(2)/SO(2)$, as well as the boundary remapping and rotational projection operators that align global $O(3)/SO(3)$ representations to local $O(2)/SO(2)$ representations.

## O(2) / SO(2) 2D Orthogonal Group Action {#o2-action}

For any 2D orthogonal matrix $Q\in O(2)$ (`(..., 2, 2)`, in `cos/sin` order), decompose it via $s = \det Q \in \{+1, -1\}$ and $\phi = \operatorname{atan2}(Q_{10}, Q_{00})$ as:

$$
\rho_{0e}(Q)=1,\qquad \rho_{0o}(Q)=s,\qquad
\rho_m(Q)=\begin{pmatrix}\cos(m\phi)&-s\sin(m\phi)\\\sin(m\phi)&s\cos(m\phi)\end{pmatrix}\quad(m>0).
$$

`RepresentationMatrixO2` constructs block-diagonal matrices `(..., D, D)`, and `RepresentationActionO2` directly applies $Q$ to `(..., D)` or `(..., D, C)` features; if the input uses an `SO(2)` representation and $\det Q < 0$, an error is raised immediately.

## Pure O(3)↔O(2) / SO(3)↔SO(2) Remapping {#remapping}

`O3ToO2` and `O2ToO3` (aliases `SO3ToSO2`, `SO2ToSO3`) perform index remapping between $l$-major order and local `IrrepsO2` block order.
- **$SO(2)$ mode**: pure index permutation (positive frequencies ordered as `+m` cosine first, `-m` sine second).
- **$O(2)$ mode** (when source or target is `"o2:..."` / `IrrepsO2` containing `0e`/`0o`, or when `o2=True` is passed to `O3ToO2`):
  - $m=0$ is split into `0e` ($s_0=+1$) and `0o` ($s_0=-1$) according to relative natural parity sign $s_0 = p(-1)^l \in \{+1, -1\}$;
  - For $m>0$, 2D blocks with $s_0=-1$ undergo a $J$-twist (swapping indices `(+m, -m)` and multiplying by sign mask `(-1, +1)`, i.e. $(u_c, u_s) = (-\tilde{x}_{-m}, \tilde{x}_{+m})$), unifying all $m>0$ blocks into the standard $O(2)$ representation; `O2ToO3` performs the strictly invertible inverse permutation and $J^{-1}$ restoration.

## Local Rotational Alignment, Retained Frequencies, and Inverse Lifting {#aligned}

`O3ToO2Aligned` and `O2AlignedToO3` (aliases `SO3ToSO2Aligned`, `SO2AlignedToSO3`) combine $\det R = +1$ $SO(3)$ alignment rotations $D^l(R)$ (`dense`/`packed`/`full` formats) with local frequency-truncation remapping; when `o2=True` is enabled, `0e`/`0o` splitting and $J$-twist are performed simultaneously at the remapping stage, strictly preserving global $O(3)$ equivariance.

`lift_zonal(radial, inverse, alignment)` zero-pads local zero-frequency radial coefficients `(..., Z, C)` and inversely rotates them back to global `(..., D, C)`.

## API {#api}

::: equitorch.RepresentationMatrixO2
    options:
      heading_level: 3

::: equitorch.RepresentationActionO2
    options:
      heading_level: 3

::: equitorch.core.representation_from_matrix_o2
    options:
      heading_level: 3

::: equitorch.O3ToO2Aligned
    options:
      heading_level: 3

::: equitorch.O2AlignedToO3
    options:
      heading_level: 3

::: equitorch.O3ToO2
    options:
      heading_level: 3

::: equitorch.O2ToO3
    options:
      heading_level: 3

::: equitorch.SO3ToSO2Aligned
    options:
      heading_level: 3

::: equitorch.SO2AlignedToSO3
    options:
      heading_level: 3

::: equitorch.SO3ToSO2
    options:
      heading_level: 3

::: equitorch.SO2ToSO3
    options:
      heading_level: 3

::: equitorch.nn.lift_zonal
    options:
      heading_level: 3
