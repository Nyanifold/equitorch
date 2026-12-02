r"""EquiformerV2 component/e3nn球面投影及独立标量分支配置。
"""

from torch import nn
from ....irreps import Irreps
from ...grid import SphericalGridActivation


def make_grid_activation(
    lmax, mmax, *, grid_scale=1, grid_resolution=None, separable=False
):
    r"""构造component/e3nn的球面SiLU及可选独立标量替换。

    $$
     y=A\operatorname{SiLU}(Sx).
    $$

    Args:
        lmax (int): 全局最高阶L。
        mmax (int): 保留局部频率M。
        grid_scale (int): 网格分辨率比例。
        grid_resolution (int | None): 显式网格分辨率。
        separable (bool): 是否以独立SiLU标量替换零阶。

    Returns:
        SphericalGridActivation: 等角采样、component归一化和e3nn尺度的组合。
    """
    operation = nn.SiLU()
    return SphericalGridActivation(
        Irreps(lmax),
        operation,
        grid_options=dict(
            grid="equiangular",
            mmax=mmax,
            grid_scale=grid_scale,
            grid_precision=grid_resolution,
            projection_scale="e3nn",
        ),
        scalar_activation=nn.SiLU() if separable else None,
        scalar_mode="replace" if separable else None,
    )
