"""Shared support extracted from test_spherical_grid.py."""



from equitorch import Irreps, ToSphericalGrid, FromSphericalGrid




IR = '1x0+1x1+1x2+1x3+1x4'

D = 25  # Σ (2l+1)，base μ=1，C 独立。

C = 128

def _build(C=C, precision=None):
    ir = Irreps(IR)
    return ToSphericalGrid(ir, precision), FromSphericalGrid(ir, precision)
