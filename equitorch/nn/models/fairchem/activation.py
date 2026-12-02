r"""UMA 使用integral/e3nn等角投影的共享球面非线性配置。
"""

from torch import nn
from ....irreps import Irreps
from ...grid import SphericalGridActivation


def make_grid_activation(
    lmax, mmax, *, grid_resolution=None, order="l_major", separable=False
):
    r"""构造明确系数顺序的UMA球面SiLU组合。

    $$
     y=A\operatorname{SiLU}(Sx).
    $$

    Args:
        lmax (int): 最高全局角阶L。
        mmax (int): 保留局部频率M。
        grid_resolution (int | None): 等角网格分辨率。
        order (str): l_major或m_block等共享布局名。
        separable (bool): 是否用独立SiLU标量替换零阶输出。

    Returns:
        SphericalGridActivation: integral归一化、e3nn尺度及声明截断/布局的组合。
    """
    return SphericalGridActivation(
        Irreps(lmax),
        nn.SiLU(),
        grid_options=dict(
            grid="equiangular",
            normalization="integral",
            mmax=mmax,
            grid_precision=grid_resolution,
            projection_scale="e3nn",
            order=order,
        ),
        scalar_activation=nn.SiLU() if separable else None,
        scalar_mode="replace" if separable else None,
    )
