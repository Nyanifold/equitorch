# ruff: noqa: E741 - l is the documented angular-momentum index
r"""欧氏向量上的实球谐函数。

输出包含 l=0 到 l_max，各 degree 内按 m=-l 到 +l 排列。
实基采用 y,z,x 的 l=1 分量顺序。component 归一化满足

$$
Y^0=1,\qquad \mathbf Y^1(\hat{\mathbf r})=\sqrt3\,(\hat r_y,\hat r_z,\hat r_x).
$$

norm 与 integral 使用相应固定缩放。归一化方向输入与齐次多项式输入
由 normalize_input 声明，O(3) 宇称按极向量的 degree 确定为 (-1)^l。
"""

from __future__ import annotations

import math
from typing import Literal

import torch
import torch.nn as nn

from ..irreps.o3 import Irreps
from ._sh_polynomials import _SH_POLY


def _l_scale(l: int, normalization: str) -> float:
    """normalization 三选一在 component 表上的缩放（表已含 √(4π)）。"""
    if normalization == 'component':
        return 1.0
    if normalization == 'norm':
        return 1.0 / math.sqrt(2 * l + 1)
    if normalization == 'integral':
        return 1.0 / math.sqrt(4 * math.pi)
    raise ValueError(f"Unknown normalization: {normalization}")


class SphericalHarmonics(nn.Module):
    r"""将笛卡尔向量映射到从零阶至最高阶的实球谐。

    component 归一化与原生实基满足

    $$
     Y^0_0=1,\qquad\mathbf Y^1=\sqrt3\frac{(y,z,x)}{\|\mathbf r\|},\qquad
     \mathbf Y^l(R\widehat{\mathbf r})=D^l(R)\mathbf Y^l(\widehat{\mathbf r}).
    $$

    输出按 l 升序、各阶按 m=-l,...,l 排列，每阶一个副本。极向量输入对应
    O(3) 宇称 (-1)^l。polynomial 路线在关闭单位化时生成齐次实体球谐。

    Args:
        l_max (int): 非负最高角动量，polynomial 路线支持 0 至 8。
        normalization (str): component、norm 或 integral。单位方向下，
            各阶范数分别为 sqrt(2l+1)、1 或 sqrt((2l+1)/(4*pi))。
        normalize_input (bool): 是否先按 F.normalize 规则单位化输入。
        evaluation (str): polynomial 使用笛卡尔多项式，legendre 使用角度与
            关联 Legendre 递推。后者包含极点导数奇异性，关闭单位化时以
            clip(z,-1,1) 和 atan2(y,x) 对全部输入求值，
            仅在单位球面上与方向球谐定义一致。
        phase (str): real 使用原生实基，condon_shortley 逐分量乘 (-1)**abs(m)，
            后续表示矩阵和耦合系数须采用相匹配的基。

    Attributes:
        so3_irreps (Irreps): 无宇称的 1x0+1x1+...+1xL。
        o3_irreps (Irreps): 极向量宇称的 1x0e+1x1o+1x2e+...。
        irreps_out (Irreps): 默认等于 o3_irreps。

    Shape:
        输入 (...,3)，分量顺序为 x,y,z。输出 (...,(l_max+1)**2)。

    Note:
        polynomial 路线对零向量给出正阶零值。输入和输出浮点精度一致，
        运算缓冲区需与输入位于相同设备。
    """

    def __init__(
        self,
        l_max: int,
        normalization: Literal['component', 'norm', 'integral'] = 'component',
        normalize_input: bool = True,
        *,
        evaluation: Literal['polynomial', 'legendre'] = 'polynomial',
        phase: Literal['real', 'condon_shortley'] = 'real',
    ):
        super().__init__()
        if isinstance(l_max, bool) or not isinstance(l_max, int) or l_max < 0:
            raise ValueError("l_max must be a nonnegative integer")
        if evaluation not in ('polynomial', 'legendre') or phase not in (
            'real', 'condon_shortley'
        ):
            raise ValueError('Unknown spherical-harmonic evaluation/basis phase')
        if evaluation == 'polynomial' and l_max > max(_SH_POLY):
            raise ValueError(
                f"SH polynomial table only generated up to l={max(_SH_POLY)}; "
                f"got l_max={l_max}. Regenerate via "
                f"debug/sh_gen/gen_sh_polynomials.py.")

        self.l_max = l_max
        self.normalization = normalization
        self.normalize_input = normalize_input
        self.evaluation, self.phase = evaluation, phase

        self.so3_irreps = Irreps(
            ' + '.join(f'1x{l}' for l in range(l_max + 1)))
        self.o3_irreps = Irreps(
            ' + '.join(f'1x{l}{"e" if l % 2 == 0 else "o"}'
                       for l in range(l_max + 1)))
        self.irreps_out = self.o3_irreps

        # 逐 l 归一化缩放（component 表上的固定标量）
        self.register_buffer(
            '_scales',
            torch.tensor([_l_scale(l, normalization)
                          for l in range(l_max + 1)], dtype=torch.float64),
        )
        if evaluation == 'legendre':
            factors = torch.zeros(l_max + 1, l_max + 1, dtype=torch.float64)
            for l in range(l_max + 1):
                for m in range(l + 1):
                    factors[l, m] = math.sqrt(
                        (2 * l + 1) / (4 * math.pi)
                        * math.exp(math.lgamma(l - m + 1) - math.lgamma(l + m + 1))
                    )
            self.register_buffer('legendre_norm', factors)
            self.register_buffer('sqrt_two', torch.tensor(math.sqrt(2), dtype=torch.float64))

    def _legendre(self, r):
        z = r[..., 2].clamp(-1.0, 1.0)
        phi = torch.atan2(r[..., 1], r[..., 0])
        L = self.l_max
        values = {(0, 0): torch.ones_like(z)}
        sine = torch.sqrt((1.0 - z * z).clamp_min(0.0))
        sign = -1 if self.phase == 'condon_shortley' else 1
        for m in range(1, L + 1):
            values[m, m] = sign * (2 * m - 1) * sine * values[m - 1, m - 1]
        for m in range(L):
            values[m + 1, m] = (2 * m + 1) * z * values[m, m]
        for m in range(L + 1):
            for l in range(m + 2, L + 1):
                values[l, m] = (
                    (2 * l - 1) * z * values[l - 1, m]
                    - (l + m - 1) * values[l - 2, m]
                ) / float(l - m)
        norm = self.legendre_norm.to(r.dtype)
        sqrt_two = self.sqrt_two.to(r.dtype)
        blocks = []
        for l in range(L + 1):
            base = [values[l, m] * norm[l, m] for m in range(l + 1)]
            block = torch.stack([
                sqrt_two * base[-m] * torch.sin(float(-m) * phi) if m < 0
                else sqrt_two * base[m] * torch.cos(float(m) * phi) if m > 0
                else base[0] for m in range(-l, l + 1)
            ], dim=-1)
            if self.normalization != 'integral':
                block = block * (math.sqrt(4 * math.pi) * _l_scale(l, self.normalization))
            blocks.append(block)
        return torch.cat(blocks, dim=-1)

    def forward(self, r: torch.Tensor) -> torch.Tensor:
        r"""按声明的求值策略计算球谐函数。

        Args:
            r: (...,3) 向量，分量顺序为 (x,y,z)。normalize_input 开启时内部归一化。

        Returns:
            ir_mul 扁平布局的 `(...,Σ_{l=0..l_max}(2l+1))` 张量，按 l 升序、
                各块内 m=-l..+l 排列。
        """
        if self.normalize_input:
            r = torch.nn.functional.normalize(r, dim=-1)
        if self.evaluation == 'legendre':
            return self._legendre(r)

        x, y, z = r[..., 0], r[..., 1], r[..., 2]
        l_max = self.l_max

        # 单项式幂表 x^0..x^l_max（各 l 复用）
        xp = [torch.ones_like(x)]
        yp = [torch.ones_like(y)]
        zp = [torch.ones_like(z)]
        for _ in range(l_max):
            xp.append(xp[-1] * x)
            yp.append(yp[-1] * y)
            zp.append(zp[-1] * z)

        scales = self._scales.to(dtype=r.dtype)
        blocks = []
        for l in range(l_max + 1):
            terms = _SH_POLY[l]
            scale = scales[l]
            out = []
            for m in range(-l, l + 1):
                acc = None
                for c, (a, b, cc) in terms[m]:
                    term = xp[a] * yp[b] * zp[cc] * c
                    acc = term if acc is None else acc + term
                component = acc * scale
                if self.phase == 'condon_shortley' and abs(m) % 2:
                    component = -component
                out.append(component)
            blocks.append(torch.stack(out, dim=-1))

        return torch.cat(blocks, dim=-1).to(dtype=r.dtype)

    def extra_repr(self) -> str:
        r"""返回球谐模块摘要。"""
        return (f"l_max={self.l_max}, "
                f"normalization={self.normalization}, "
                f"normalize_input={self.normalize_input}, "
                f"evaluation={self.evaluation}, phase={self.phase}")
