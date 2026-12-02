r"""EquFlash 和 EquFlashV2 的距离与球谐嵌入。

来源为 [edge_embedding.py](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlash/nn/edge_embedding.py) 及
[EquFlashV2 对应模块](https://github.com/SamsungDS/GGNN/blob/f57619d9f5d91bb703af573436ac71d66166d356/GGNN/model/EquFlashV2/nn/edge_embedding.py)。共享标量径向核产生基函数和包络，球谐组合
通过 cartesian_order=(2,0,1) 使用来源 e3nn 系数基。
"""

from __future__ import annotations

import math
from copy import deepcopy
from typing import Optional

import torch
import torch.nn as nn

from ....irreps.o3 import Irreps
from ....core.radial_functions import bessel, polynomial_cutoff, xplor_cutoff
from ...spherical_harmonics import SphericalHarmonicEmbedding
from ...mlp import _resolve_keys


class BesselBasis(nn.Module):
    r"""以可训练或固定频率生成直接商型 Bessel 基。

    数学定义为

    $$
     B_n(r)=\frac2{r_c}\frac{\sin(\omega_nr)}r,\qquad \omega_n^{init}=n\pi/r_c.
    $$

    Args:
        cutoff_length: 截止长度 r_c。
        bessel_basis_num: 基宽度 K。
        trainable_coeff: True 注册频率参数，False 注册持久缓冲区。

    Shape:
        距离 (...) 输入，基函数 (...,K) 输出。

    Note:
        频率以 FP32 构造，随 Module.to 迁移。r=0 使用未定义的直接商，
        物理边图须排除零长边。
    """

    def __init__(
        self,
        cutoff_length: float,
        bessel_basis_num: int = 8,
        trainable_coeff: bool = True,
    ):
        super().__init__()
        self.num_basis = bessel_basis_num
        self.cutoff_length = cutoff_length
        self.prefactor = 2.0 / cutoff_length
        coeffs = torch.FloatTensor(
            [n * math.pi / cutoff_length for n in range(1, bessel_basis_num + 1)]
        )
        if trainable_coeff:
            self.coeffs = nn.Parameter(coeffs)
        else:
            self.register_buffer("coeffs", coeffs)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return bessel(r.unsqueeze(-1), self.coeffs, amplitude=self.prefactor,
                      zero_policy='undefined')


class PolynomialCutoff(nn.Module):
    r"""求值 DimeNet 型归一化截止多项式。

    数学定义为

    $$
     \begin{aligned}
     f(r)&=1-\tfrac12(p+1)(p+2)u^p+p(p+2)u^{p+1}\\
         &\quad-\tfrac12p(p+1)u^{p+2},\qquad u=r/r_c.
     \end{aligned}
    $$

    Args:
        cutoff_length: 归一化距离尺度 r_c。
        poly_cut_p_value: 多项式指数 p。

    Shape:
        任意形状距离输入，输出形状相同。

    Note:
        保留截止之外的多项式延拓，边支持域由准备图确定。
    """

    def __init__(
        self,
        cutoff_length: float,
        poly_cut_p_value: int = 6,
    ):
        super().__init__()
        p = poly_cut_p_value
        self.r_cut = cutoff_length
        self.p = p
        self.coeff_p0 = (p + 1.0) * (p + 2.0) / 2.0
        self.coeff_p1 = p * (p + 2.0)
        self.coeff_p2 = p * (p + 1.0) / 2.0

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return polynomial_cutoff(r / self.r_cut, self.p)


class XPLORCutoff(nn.Module):
    r"""以平方距离多项式生成 XPLOR 开关。

    数学定义为

    $$
     f(r)=\begin{cases}
     1,&r<r_{on},\\
     \dfrac{(r_c^2-r^2)^2(r_c^2+2r^2-3r_{on}^2)}{(r_c^2-r_{on}^2)^3},&r\ge r_{on}.
     \end{cases}
    $$

    Args:
        cutoff_length: 外侧尺度 r_c。
        cutoff_on: 内侧尺度 r_on，须小于 r_c。

    Shape:
        任意形状距离输入，输出形状相同。

    Note:
        使用 truncate=False，保留截止之外的多项式延拓。
    """

    def __init__(
        self,
        cutoff_length: float,
        cutoff_on: float,
    ):
        super().__init__()
        self.r_on = cutoff_on
        self.r_cut = cutoff_length
        assert self.r_on < self.r_cut

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        return xplor_cutoff(r, self.r_on, self.r_cut, truncate=False)


class SphericalEncoding(nn.Module):
    r"""按参考 e3nn 系数基生成单副本球谐。

    数学定义为

    $$
     h_{lm}(r)=Y^l_m(\widehat r).
    $$

    该式对应 normalize=True，False 使用齐次球谐多项式。

    Args:
        lmax: 非负最高阶 L。
        parity: 极向量用 -1，轴向量用 +1，SO(3) 用 None。
        normalization: component、norm 或 integral。
        normalize: 是否单位化方向输入。

    Shape:
        物理 xyz 向量 (...,3) 输入，规范扁平 (...,(L+1)^2) 输出。

    Note:
        共享嵌入内部使用 (2,0,1) 坐标置换。
    """

    def __init__(
        self,
        lmax: int,
        parity: int | None = -1,
        normalization: str = "component",
        normalize: bool = True,
    ):
        super().__init__()
        if isinstance(lmax, bool) or not isinstance(lmax, int) or lmax < 0:
            raise ValueError("SH lmax must be a nonnegative integer")
        self.lmax = lmax
        self.normalization = normalization
        self.normalize = normalize
        self.parity = parity
        if parity == -1:
            self.irreps_out = Irreps.spherical(lmax)
        elif parity is None:
            self.irreps_out = Irreps(lmax)
        else:
            self.irreps_out = Irreps([(1, (degree, 1)) for degree in range(lmax + 1)])
        self.sph = SphericalHarmonicEmbedding(
            self.irreps_out, input_parity=parity, cartesian_order=(2, 0, 1),
            normalization=normalization,
            normalize_input=normalize,
        )

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        # equitorch SH = e3nn SH((y,z,x))，因此 e3nn 输入 (x,y,z) 需转 (z,x,y)
        return self.sph(r)


class EdgeEmbedding(nn.Module):
    r"""从已准备的边位移生成径向与角特征。

    数学定义为

    $$
     d_e=\|v_e\|_2,\qquad R_e=B(d_e)c(d_e),\qquad a_e=Y(v_e).
    $$

    字典接口

    - 读取 edge_vec (E,3)。
    - 写 edge_length (E,)、edge_embedding (E,K)、edge_attr (E,(L+1)^2)。
    - 更新并返回传入字典，键经过本模块 key_mapping 解析。

    Args:
        cutoff (float): 全局径向尺度。
        envelop_dct (dict): 含 cutoff_function_name=poly_cut/XPLOR 及包络参数。
        rbf_dct (dict): 含 radial_basis_name=bessel 及基函数参数。
        lmax (int): 球谐最高阶。
        use_parity (bool): True 使用自然宇称，False 使用 SO(3) 无宇称标签。
        normalize_sph (bool): 是否单位化球谐输入，独立模块缺省 False。
        key_mapping: 本模块字段名的重映射。
    """

    def __init__(
        self,
        cutoff,
        envelop_dct,
        rbf_dct,
        lmax,
        use_parity,
        normalize_sph=False,
        key_mapping: Optional[dict[str, str]] = None,
    ):
        super().__init__()
        envelop_dct = deepcopy(envelop_dct)
        rbf_dct = deepcopy(rbf_dct)
        cutoff_dct = {"cutoff_length": cutoff}
        envelop_dct.update(cutoff_dct)
        envelop_name = envelop_dct.pop("cutoff_function_name")
        if envelop_name == "poly_cut":
            env = PolynomialCutoff(**envelop_dct)
        elif envelop_name == "XPLOR":
            env = XPLORCutoff(**envelop_dct)
        else:
            raise ValueError(f"Unknown cutoff_function_name: {envelop_name}")

        parity = -1 if use_parity else None
        sph = SphericalEncoding(lmax, parity, normalize=normalize_sph)

        rbf_dct.update(cutoff_dct)
        rbf_name = rbf_dct.pop("radial_basis_name")
        if rbf_name == "bessel":
            rbf = BesselBasis(**rbf_dct)
        else:
            raise ValueError(f"Unknown radial_basis_name: {rbf_name}")

        self.basis_function = rbf
        self.cutoff_function = env
        self.spherical = sph

        # 默认 key 与参考 GGNN 一致；equitorch 规范键经 key_mapping 映射。
        self._keys = _resolve_keys(
            key_mapping,
            {
                "edge_vec": "edge_vec",
                "edge_length": "edge_length",
                "edge_embedding": "edge_embedding",
                "edge_attr": "edge_attr",
            },
        )

    def forward(self, data):
        rvec = data[self._keys["edge_vec"]]
        r = torch.linalg.norm(rvec, dim=-1)
        data[self._keys["edge_length"]] = r
        data[self._keys["edge_embedding"]] = self.basis_function(
            r) * self.cutoff_function(r).unsqueeze(-1)
        data[self._keys["edge_attr"]] = self.spherical(rvec)
        return data


__all__ = [
    "BesselBasis",
    "PolynomialCutoff",
    "XPLORCutoff",
    "SphericalEncoding",
    "EdgeEmbedding",
]
