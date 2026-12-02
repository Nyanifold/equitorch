"""Shared support extracted from test_spherical_harmonics.py."""



from equitorch import SphericalHarmonics


def _sh_l(l, **kw):
    """单 l 视图：l_max 构造后取第 l 块（偏移 l²，长 2l+1）。"""
    sh = SphericalHarmonics(l_max=l, **kw)

    def fn(r):
        y = sh(r)
        return y[..., l * l: l * l + 2 * l + 1]

    return fn
