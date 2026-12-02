r"""使用共享SphericalNorm的EquiformerV2统计预设。
"""

from ...feature_normalization import SphericalNorm, NormalizationPolicy


def get_normalization_layer(
    norm_type, lmax, num_channels, eps=1e-5, affine=True, normalization="component"
):
    r"""按来源名称构造共享球面统计配置。

    Args:
        norm_type (str): layer_norm、layer_norm_sh、rms_norm_sh分别选择degree/higher/all。
        lmax (int): 全局最高阶L。
        num_channels (int): 独立通道C。
        eps (float): 根号内稳定常数。
        affine (bool): 是否分配仿射参数。
        normalization (str): component或norm系数统计。

    Returns:
        SphericalNorm: 使用持久统计权重及声明自动混合精度策略的归一化。

    Raises:
        ValueError: 配置名未知或rms_norm_sh选择norm。
    """
    names = {"layer_norm": "degree", "layer_norm_sh": "higher", "rms_norm_sh": "all"}
    if norm_type not in names:
        raise ValueError(f"Unknown normalization {norm_type}")
    if norm_type == "rms_norm_sh" and normalization == "norm":
        raise ValueError(
            "Reference balanced RMS preset does not support norm normalization"
        )
    return SphericalNorm(
        lmax,
        num_channels,
        scope=names[norm_type],
        normalization=normalization,
        affine=affine,
        epsilon=eps,
        policy=NormalizationPolicy(disable_cpu_autocast=False),
        statistics_persistent=True,
    )
