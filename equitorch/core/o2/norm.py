"""使用显式表示统计内核的 SO(2) 归一化。"""

from ...irreps import IrrepsO2
from ..normalization import _RepresentationNorm


class NormO2(_RepresentationNorm):
    r"""按 EquivariantNorm 的统计归约契约归一化实 SO(2) 块。

    数学定义为

    $$
    \begin{gathered}
    y^{(m)}_{a\rho c}=\gamma_{ac}\frac{x^{(m)}_{a\rho c}-\mu^{(m)}_\rho}{\sqrt{\operatorname{reduce}[(x^{(m)}-\mu^{(m)})^2]+\epsilon}}+\mathbf1_{m=0}\beta_{ac}
    \end{gathered}
    $$

    rho 枚举实余弦/正弦分量，统计约化保留 SO(2) 表示结构。RMS 模式取 mu=0。

    中心化的均值池内须共同施加同一群元素，才能使均值按原表示变换。
    batch 且 center=True 时，跨样本非平凡表示均值只保证这一共同群作用。
    不同图独立旋转时，可按共同作用域分池，或关闭此类跨样本中心化。
    逐位置 layer 中心化及不中心化的 batch_rms 按各自统计范围保持作用律。
    外部 scale、bias 承载平凡表示，由输入生成时也须满足相应作用下的不变性。

    Args:
        irreps_in (SO2RealIrreps | ChanneledIrreps | str | tuple): 普通表示声明
            (...,D)，ChanneledIrreps 声明 (...,D,C)。
        kind (str): layer_rms、layer、batch_rms 或 batch，采用当前调用统计量。
        aggregation (str): per_irrep、avg_blocks 或按维度加权的 global。
        affine (bool): 是否持有仿射参数。
        center (bool): 逐分量沿副本及通道中心化，RMS 模式要求关闭。
        epsilon (float): 平方根内部的稳定常数。
        pool_channels (bool | None): 是否归约通道，层模式默认开启，批模式默认关闭。
        affine_sharing (str): block 或 copy，偏置仅作用于 m=0。
        batch_axis (int): 显式前导批次轴，其余特征组轴保持独立。

    Shape: 形状
        输入输出遵循构造期布局，外部缩放与偏置采用公开的 weight_shape 和 bias_shape。
    """

    def __init__(
        self,
        irreps_in,
        *,
        kind="layer_rms",
        aggregation="per_irrep",
        affine=True,
        center=False,
        epsilon=1e-5,
        pool_channels=None,
        affine_sharing="block",
        batch_axis=0,
    ):
        super().__init__(
            irreps_in,
            group=IrrepsO2,
            kind=kind,
            aggregation=aggregation,
            affine=affine,
            center=center,
            epsilon=epsilon,
            pool_channels=pool_channels,
            affine_sharing=affine_sharing,
            batch_axis=batch_axis,
        )
        if (
            self.layout.irreps.has_parity
            and self.layout.irreps.get_mul(0, -1) > 0
            and center
        ):
            raise ValueError("NormO2 does not allow center=True when 0o irreps are present")


SO2RealNorm = NormO2
