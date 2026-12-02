"""固定 eSEN DeNS 的力条件化与输出混合组合。"""

import math
import torch
from ....core.spherical_harmonics import SphericalHarmonics
from ....core.o2_o3 import ToEuc
from ..fairchem.so3 import SO3_Linear
from .backbone import ESENBackbone
from .model import ESENModel, ESENReadout


class ESENDeNSBackbone(ESENBackbone):
    r"""将力方向球谐与模长作为初始节点条件。

    $$
     \Delta x_i=\operatorname{SO3Linear}
     [M_i\|f_i\|Y(\widehat f_i)/\sqrt3].
    $$

    掩码在逐阶线性之前作用，零阶偏置依该线性定义保留。普通模式向该线性输入零。

    字典接口

    - 读取基础主干全部字段。
    - denoising_pos_forward=True时读取forces(N,3)，可选noise_mask(N,)布尔掩码。
    - 使用基础主干的浅副本和node_embedding/几何输出策略，键名固定。

    Args:
        *args (object): ESENBackbone位置参数。
        **kwargs (object): ESENBackbone配置。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.force_harmonics = SphericalHarmonics(self.lmax, normalization="component")
        self.force_embedding = SO3_Linear(1, self.sphere_channels, self.lmax)

    def _initial_embedding(self, data, scalar):
        initial = super()._initial_embedding(data, scalar)
        if data.get("denoising_pos_forward", False):
            force = data["forces"]
            angular = self.force_harmonics(force)
            if "noise_mask" in data:
                angular = angular * data["noise_mask"].reshape(-1, 1)
            value = (
                angular[:, :, None]
                * (torch.linalg.vector_norm(force, dim=-1) / math.sqrt(3))[
                    :, None, None
                ]
            )
        else:
            value = initial.new_zeros(initial.shape[0], initial.shape[1], 1)
        return initial + self.force_embedding(value)


class ESENDeNSReadout(ESENReadout):
    r"""组合普通物理读出与独立l=1去噪向量。

    有noise_mask的去噪位置模式使用

    $$
     f_{out}=Mf_{denoise}+(1-M)f_{physical}.
    $$

    无掩码时采用全去噪向量，普通模式采用物理分支。gradient去噪位置模式的
    energy在求导前乘零，返回能量和相应物理导数遵循该计算图。

    字典接口

    - 读取基础ESENReadout字段及denoising_pos_forward、可选noise_mask。
    - 返回新字典，force输出按上述分支选择，其他输出依基础读出定义。

    Args:
        backbone (ESENDeNSBackbone): 力条件化主干。
        mode (str): 通常为gradient、direct或force，按物理分支提供forces。
        reduce (str): 图能量归约。
        denoising_pos (bool): 是否构造独立去噪头，False使用普通读出结束策略。
    """

    def __init__(self, backbone, mode="gradient", reduce="sum", denoising_pos=True):
        super().__init__(backbone, mode, reduce)
        self.denoising_pos = denoising_pos
        self.denoising_linear = (
            SO3_Linear(backbone.sphere_channels, 1, 1) if denoising_pos else None
        )
        self.denoising_cartesian = ToEuc("1x1") if denoising_pos else None

    def _energy_for_derivatives(self, energy, data):
        if self.mode == "gradient" and data.get("denoising_pos_forward", False):
            return energy * 0.0
        return energy

    def _finalize_outputs(self, output, features, data):
        if self.denoising_pos:
            coefficient = self.denoising_linear(features[:, :4])[:, 1:4, 0]
            denoising = self.denoising_cartesian(coefficient)
            force = output["forces"]
            if data.get("denoising_pos_forward", False):
                if "noise_mask" in data:
                    mask = data["noise_mask"].reshape(-1, 1)
                    force = denoising * mask + force * (~mask)
                else:
                    force = denoising + 0 * force
            else:
                force = 0 * denoising + force
            output["forces"] = force
        return output


class ESENDeNSModel(ESENDeNSReadout, ESENModel):
    r"""注册力条件化主干并连接独立去噪物理读出。

    $$
     o=\operatorname{readout}_{\rm DeNS}\!\left(
       \operatorname{backbone}_{\rm DeNS}(\mathcal G,f,M)\right).
    $$

    输入使用ESENDeNSBackbone字段，输出为ESENDeNSReadout的新物理字典。
    gradient模式通过ESENModel构造路径同步主干导数标志与随机架策略。

    Args:
        backbone (ESENDeNSBackbone): 力条件化主干。
        mode (str): gradient、direct或force物理分支。
        reduce (str): 图能量归约。
        denoising_pos (bool): 是否保留独立去噪头。
    """
