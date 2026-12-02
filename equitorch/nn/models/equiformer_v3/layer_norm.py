r"""EquiformerV3 共享球面统计的来源预设和通道优先矩顺序。
"""

from ...feature_normalization import SphericalNorm, NormalizationPolicy


def get_normalization_layer(
    norm_type, lmax, num_channels, eps=1e-5, affine=True, normalization="component"
):
    r"""按来源预设构造共享球面统计及通道归约顺序。

    Args:
        norm_type (str): equivariant_layer_norm、sep_layer_norm、merge_layer_norm、
            merge_layer_norm_attn_rms_norm或merge_rms_norm。
        lmax (int): 最高球面角动量L。
        num_channels (int): 独立通道C。
        eps (float): 根号内稳定常数。
        affine (bool): 是否分配仿射状态。
        normalization (str): component统计或norm统计。

    Returns:
        SphericalNorm: degree/higher/all对应预设，合并统计使用通道优先矩，
            merge_rms_norm按其声明关闭零阶中心化，统计权重持久保存。
    """
    scopes = {
        "equivariant_layer_norm": "degree",
        "sep_layer_norm": "higher",
        "merge_layer_norm": "all",
        "merge_layer_norm_attn_rms_norm": "all",
        "merge_rms_norm": "all",
    }
    if norm_type not in scopes:
        raise ValueError(f"Unknown normalization {norm_type}")
    scope = scopes[norm_type]
    return SphericalNorm(
        lmax,
        num_channels,
        scope=scope,
        normalization=normalization,
        center_scalar=norm_type != "merge_rms_norm",
        epsilon=eps,
        affine=affine,
        policy=NormalizationPolicy(channels_first=scope != "degree"),
        statistics_persistent=True,
    )
