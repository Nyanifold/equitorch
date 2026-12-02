"""通过四元数 Cayley-Klein 路径计算 Wigner-D 矩阵。

规范依据: dev-docs/07-rotation-spec.md §1.3, §1.5.

唯一实现路径：
- l=0: 恒等 1×1
- l=1: 四元数→旋转矩阵 + yzx 基置换 + 符号（DPA-4 `_compute_l1_block`）
- l≥2: Cayley-Klein 多项式（Ra = w-iz, Rb = y-ix）+ fp64 上采样 + 复→实酉变换

输出格式（§2.0 摊平分块对角）：
- D_flat (..., Σ(2l+1)²) — 按 irrep 顺序拼接每个 (2l+1)² 块
- 每 irrep 只存一份块（mul 不复制，变换时广播）

系数表在 __init__ 时以 numpy 计算（DPA-4 同款），注册为 buffer。
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

from ..irreps.o3 import Irreps
from ..irreps.blocks import IrrepsLayout
from ._indexing import gather_axis
from .segment import segment_sum


# ---------------------------------------------------------------------------
# 系数表（__init__ 时 numpy 计算，照搬 DPA-4 `_PolyTables`）
# ---------------------------------------------------------------------------


def _factorial_table(n: int) -> np.ndarray:
    table = np.zeros(n + 1, dtype=np.float64)
    table[0] = 1.0
    for i in range(1, n + 1):
        table[i] = table[i - 1] * i
    return table


def _binomial(n: int, k: int, factorial: np.ndarray) -> float:
    if k < 0 or k > n:
        return 0.0
    return float(factorial[n] / (factorial[k] * factorial[n - k]))


class _CaseTables:
    def __init__(self, n_primary: int, max_poly_len: int) -> None:
        self.coeff = np.zeros(n_primary, dtype=np.float64)
        self.horner = np.zeros((n_primary, max_poly_len), dtype=np.float64)
        self.poly_len = np.zeros(n_primary, dtype=np.int64)
        self.ra_exp = np.zeros(n_primary, dtype=np.float64)
        self.rb_exp = np.zeros(n_primary, dtype=np.float64)
        self.sign = np.zeros(n_primary, dtype=np.float64)
        self.valid_mask: np.ndarray | None = None
        self.horner_step_mask: np.ndarray | None = None
        self.signed_coeff: np.ndarray | None = None


def _compute_case_coefficients(
    case, idx, ell, mp, m, sqrt_factor, factorial, *, is_case1
):
    if is_case1:
        rho_min = max(0, mp - m)
        rho_max = min(ell + mp, ell - m)
    else:
        rho_min = max(0, -(mp + m))
        rho_max = min(ell - m, ell - mp)

    if rho_min > rho_max:
        return

    if is_case1:
        binom1 = _binomial(ell + mp, rho_min, factorial)
        binom2 = _binomial(ell - mp, ell - m - rho_min, factorial)
    else:
        binom1 = _binomial(ell + mp, ell - m - rho_min, factorial)
        binom2 = _binomial(ell - mp, rho_min, factorial)
    case.coeff[idx] = sqrt_factor * binom1 * binom2

    poly_len = rho_max - rho_min + 1
    case.poly_len[idx] = poly_len
    for i, rho in enumerate(range(rho_max, rho_min, -1)):
        if is_case1:
            n1 = ell + mp - rho + 1
            n2 = ell - m - rho + 1
            d1 = rho
            d2 = m - mp + rho
        else:
            n1 = ell - m - rho + 1
            n2 = ell - mp - rho + 1
            d1 = rho
            d2 = mp + m + rho
        if d1 != 0 and d2 != 0:
            case.horner[idx, i] = (n1 * n2) / (d1 * d2)

    if is_case1:
        case.ra_exp[idx] = 2 * ell + mp - m - 2 * rho_min
        case.rb_exp[idx] = m - mp + 2 * rho_min
        case.sign[idx] = (-1) ** rho_min
    else:
        case.ra_exp[idx] = mp + m + 2 * rho_min
        case.rb_exp[idx] = 2 * ell - mp - m - 2 * rho_min
        case.sign[idx] = ((-1) ** (ell - m)) * ((-1) ** rho_min)


def _finalize_case_tables(case, max_poly_len):
    step_count = np.clip(case.poly_len - 1, 0, None)
    if max_poly_len > 1:
        horner_step_mask = (
            np.arange(max_poly_len - 1, dtype=np.int64)[None, :] < step_count[:, None]
        )
    else:
        horner_step_mask = np.zeros((case.poly_len.shape[0], 0), dtype=np.bool_)
    case.valid_mask = case.poly_len > 0
    case.horner_step_mask = horner_step_mask
    case.signed_coeff = case.sign * case.coeff


class _PolyTables:
    """DPA-4 `WignerPolynomialCoefficients` 的 numpy 系数表（只存一半，对称补全）。"""

    def __init__(self, lmin: int, lmax: int) -> None:
        factorial = _factorial_table(2 * lmax + 1)
        n_total = sum((2 * ell + 1) ** 2 for ell in range(lmin, lmax + 1))
        n_primary = sum(
            1
            for ell in range(lmin, lmax + 1)
            for mp in range(-ell, ell + 1)
            for m in range(-ell, ell + 1)
            if mp + m > 0 or (mp + m == 0 and mp >= 0)
        )
        n_derived = n_total - n_primary
        max_poly_len = lmax + 1
        size = (lmax + 1) ** 2 - lmin * lmin

        self.lmin = lmin
        self.lmax = lmax
        self.size = size
        self.max_poly_len = max_poly_len
        self.n_primary = n_primary
        self.n_derived = n_derived

        self.primary_row = np.zeros(n_primary, dtype=np.int64)
        self.primary_col = np.zeros(n_primary, dtype=np.int64)
        self.mp_plus_m = np.zeros(n_primary, dtype=np.float64)
        self.m_minus_mp = np.zeros(n_primary, dtype=np.float64)
        self.diagonal_mask = np.zeros(n_primary, dtype=np.bool_)
        self.anti_diagonal_mask = np.zeros(n_primary, dtype=np.bool_)
        self.special_2m = np.zeros(n_primary, dtype=np.float64)
        self.anti_diag_sign = np.zeros(n_primary, dtype=np.float64)
        self.case1 = _CaseTables(n_primary, max_poly_len)
        self.case2 = _CaseTables(n_primary, max_poly_len)
        self.derived_row = np.zeros(n_derived, dtype=np.int64)
        self.derived_col = np.zeros(n_derived, dtype=np.int64)
        self.derived_primary_idx = np.zeros(n_derived, dtype=np.int64)
        self.derived_sign = np.zeros(n_derived, dtype=np.float64)

        primary_map: dict[tuple[int, int], int] = {}
        primary_idx = 0
        block_start = 0
        for ell in range(lmin, lmax + 1):
            block_size = 2 * ell + 1
            for mp_local in range(block_size):
                mp = mp_local - ell
                for m_local in range(block_size):
                    m = m_local - ell
                    row = block_start + mp_local
                    col = block_start + m_local
                    is_primary = (mp + m > 0) or (mp + m == 0 and mp >= 0)
                    if not is_primary:
                        continue
                    primary_map[(row, col)] = primary_idx
                    self.primary_row[primary_idx] = row
                    self.primary_col[primary_idx] = col
                    self.mp_plus_m[primary_idx] = mp + m
                    self.m_minus_mp[primary_idx] = m - mp
                    self.diagonal_mask[primary_idx] = mp == m
                    self.anti_diagonal_mask[primary_idx] = mp == -m
                    self.special_2m[primary_idx] = 2 * m
                    self.anti_diag_sign[primary_idx] = (-1) ** (ell - m)
                    sqrt_factor = math.sqrt(
                        float(factorial[ell + m] * factorial[ell - m])
                        / float(factorial[ell + mp] * factorial[ell - mp])
                    )
                    _compute_case_coefficients(
                        self.case1,
                        primary_idx,
                        ell,
                        mp,
                        m,
                        sqrt_factor,
                        factorial,
                        is_case1=True,
                    )
                    _compute_case_coefficients(
                        self.case2,
                        primary_idx,
                        ell,
                        mp,
                        m,
                        sqrt_factor,
                        factorial,
                        is_case1=False,
                    )
                    primary_idx += 1
            block_start += block_size

        derived_idx = 0
        block_start = 0
        for ell in range(lmin, lmax + 1):
            block_size = 2 * ell + 1
            for mp_local in range(block_size):
                mp = mp_local - ell
                for m_local in range(block_size):
                    m = m_local - ell
                    row = block_start + mp_local
                    col = block_start + m_local
                    is_primary = (mp + m > 0) or (mp + m == 0 and mp >= 0)
                    if is_primary:
                        continue
                    self.derived_row[derived_idx] = row
                    self.derived_col[derived_idx] = col
                    self.derived_primary_idx[derived_idx] = primary_map[
                        (block_start + (-mp + ell), block_start + (-m + ell))
                    ]
                    self.derived_sign[derived_idx] = (-1) ** (mp - m)
                    derived_idx += 1
            block_start += block_size

        _finalize_case_tables(self.case1, max_poly_len)
        _finalize_case_tables(self.case2, max_poly_len)

        flat_to_src = np.full(size * size, n_primary + n_derived, dtype=np.int64)
        flat_to_src[self.primary_row * size + self.primary_col] = np.arange(
            n_primary, dtype=np.int64
        )
        flat_to_src[self.derived_row * size + self.derived_col] = n_primary + np.arange(
            n_derived, dtype=np.int64
        )
        self.flat_gather_idx = flat_to_src


def _build_complex_to_real_sh_block(ell: int) -> np.ndarray:
    """复→实基变换（SeZM 约定 m=-l..+l，含 (-1)^m 相位）。

    相位已吸收进 U：行乘 S（S[m<0]=(-1)^(|m|+1), S[0]=+1, S[m>0]=(-1)^m），
    使输出直接处于 equitorch SH 基（Wikipedia 无 CS 约定）——等价于输出后 S·D·S。
    """
    size = 2 * ell + 1
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    U = np.zeros((size, size), dtype=np.complex128)
    for m in range(-ell, ell + 1):
        row = m + ell
        # S 相位（m 分量）
        if m < 0:
            s = (-1) ** (abs(m) + 1)
        elif m == 0:
            s = 1.0
        else:
            s = (-1) ** m
        if m == 0:
            U[row, ell] = s
        elif m > 0:
            U[row, m + ell] = s * inv_sqrt2
            U[row, -m + ell] = s * ((-1) ** m) * inv_sqrt2
        else:
            U[row, -m + ell] = s * (-1j) * inv_sqrt2
            U[row, m + ell] = s * ((-1) ** m) * 1j * inv_sqrt2
    return U


# ---------------------------------------------------------------------------
# WignerDCalculator（torch 原生）
# ---------------------------------------------------------------------------


class _QuaternionPolynomial(nn.Module):
    r"""按显式项序执行固定实四元数单项式映射。
    """

    def __init__(self, exponents, coefficients):
        super().__init__()
        if (
            exponents.ndim != 2
            or exponents.shape[1] != 4
            or exponents.dtype != torch.long
            or (exponents < 0).any()
            or coefficients.ndim != 2
            or coefficients.shape[1] != exponents.shape[0]
            or not torch.isfinite(coefficients).all()
        ):
            raise ValueError("Invalid real quaternion polynomial")
        self.max_power = int(exponents.max().item())
        quartic = torch.nn.functional.one_hot(
            torch.cartesian_prod(*(torch.arange(4) for _ in range(4))), num_classes=4
        ).sum(1)
        self.quartic_tensor = torch.equal(exponents.cpu(), quartic)
        self.register_buffer("exponents", exponents.detach().clone())
        self.register_buffer("coefficients", coefficients.detach().clone())

    def forward(self, q):
        batch = q.shape[:-1]
        flat = q.reshape(-1, 4)
        if self.quartic_tensor:
            square = flat.unsqueeze(-1) * flat.unsqueeze(-2)
            fourth = square.unsqueeze(-1).unsqueeze(-1) * square.unsqueeze(
                -3
            ).unsqueeze(-3)
            return torch.einsum(
                "nabcd,oabcd->no", fourth, self.coefficients.reshape(-1, 4, 4, 4, 4)
            ).reshape(*batch, self.coefficients.shape[0])
        components = flat.T
        positive = torch.cumprod(
            components[:, None, :].expand(4, self.max_power, flat.shape[0]), dim=1
        )
        powers = torch.cat((torch.ones_like(components[:, None, :]), positive), dim=1)
        index = self.exponents.T[:, :, None].expand(
            4, self.exponents.shape[0], flat.shape[0]
        )
        terms = torch.gather(powers, 1, index).prod(0).T.contiguous()
        return (terms @ self.coefficients.T).reshape(*batch, self.coefficients.shape[0])


class WignerD(nn.Module):
    r"""由四元数计算 Wigner-D 块，采用原生 PyTorch 实现。

    在 equitorch 实球谐基中计算 $D^l(R(q))$，基采用 Wikipedia yzx 顺序，
    Condon–Shortley 相位在构造期吸收到复数至实数变换 U 中。

    - l=0 使用 1×1 单位矩阵。
    - l=1 将四元数转换为旋转矩阵，并内联 yzx 行列顺序。
    - l>=2 使用 Cayley–Klein 多项式，$R_a=w-iz$、$R_b=y-ix$，
      提升至 fp64 后应用 U 变换。

    输出为扁平块对角格式 `(...,Σ(2l+1)²)`，各阶矩阵由副本维广播共享。

    以下群表示关系适用于实际求值四元数为单位四元数的输入域。

    数学定义为

    $$
    \begin{gathered}
    \rho_l(R(q))=D^l(q),\qquad D^l(q_1q_2)=D^l(q_1)D^l(q_2)
    \end{gathered}
    $$

    Args:
        lmax: 非负整数最高角动量，布尔值无效。
        irreps: 可选输出块顺序，按 (l,p) 分块，同 l 的两种宇称分别输出。
            None 输出 l=0..lmax，显式空表示输出空块，请求阶数须不超过 lmax。
        normalization: unit 在 FP64 中计算 q/max(norm(q),1e-10)，范数低于下限时
            结果仍可能非单位。epsilon 使用带稳定常数的光滑范数，none 直接使用
            调用方输入。各路线对非单位求值点执行多项式延拓，正交性及群复合
            要求实际求值四元数为单位四元数。
        epsilon: epsilon 策略所需的有限正范数稳定常数。
        norm_powers: 0..L 各阶使用的归一化四元数平方范数非负幂，前两项必须为零。
            可显式表示将奇数阶块提升到下一齐次阶的配对多项式内核，默认无提升，
            对精确单位四元数结果相同。
        polynomial_blocks: 以阶数为键的可选固定实单项式执行表，每项包含整数
            指数 (K,4) 及系数 ((2*l+1)**2,K)。转换验证物理基并拷贝实际来源常量，
            包含拟合系数的舍入。
        polynomial_evaluation: 对缺少固定实系数表的阶数采用笛卡尔单项式或显式
            来源极坐标/Horner 求值。None 选择笛卡尔求值，保留极点横向导数；
            极坐标求值保留声明的来源极点分支自动微分行为。
        complex_dtype: 实基矩阵乘法前复数实部与虚部的可选转换精度，保留来源运算顺序。
        compute_dtype: 输入、范数和向量块的可选计算精度，None 对范数保留输入
            精度，对向量块使用 fp64。显式指定时，输入先转换且输出也采用该精度。

    Note: 说明
        默认解析常量在设备及精度迁移时按数学值重建。显式多项式表和固定复数
        精度的来源配置保留注册表状态。

    Shape: 前向返回值
        打包表示块 `D_flat (...,Σ(2l+1)²)`，副本维通过广播共享。

    Example: 示例
        ```python
        calc = WignerD(lmax=3)
        q = torch.tensor([[1., 0, 0, 0]])  # 单位四元数
        D = calc(q)  # (1,84)
        ```
    """

    def __init__(
        self,
        lmax: int,
        irreps: Irreps | None = None,
        *,
        normalization: str = "unit",
        epsilon: float = 1e-7,
        norm_powers: tuple[int, ...] | None = None,
        polynomial_blocks: dict | None = None,
        polynomial_evaluation: str | None = None,
        complex_dtype: torch.dtype | None = None,
        compute_dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if isinstance(lmax, bool) or not isinstance(lmax, int) or lmax < 0:
            raise ValueError("lmax must be a nonnegative integer")
        if irreps is not None and not isinstance(irreps, Irreps):
            irreps = Irreps(irreps)
        if irreps is not None and irreps.lmax > lmax:
            raise ValueError("Output irreps degree exceeds the declared lmax")
        self.lmax = lmax
        self.irreps = irreps
        if normalization not in ("unit", "epsilon", "none"):
            raise ValueError("Unknown quaternion normalization policy")
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("Quaternion epsilon must be positive and finite")
        self.normalization, self.epsilon = normalization, float(epsilon)
        # Cartesian monomials retain transverse derivatives at Ra/Rb=0.
        # Explicit polar execution remains available for exact source policies.
        self.polynomial_evaluation = polynomial_evaluation or "cartesian"
        if self.polynomial_evaluation not in ("polar", "cartesian"):
            raise ValueError("Unknown quaternion polynomial execution strategy")
        self.complex_dtype = complex_dtype
        self.compute_dtype = compute_dtype
        self._mathematical_values = {}
        if any(
            value is not None and not value.is_floating_point
            for value in (compute_dtype, complex_dtype)
        ):
            raise ValueError("Wigner computation dtypes must be floating")
        self.polynomial_blocks = nn.ModuleDict()
        for degree, (exponents, coefficients) in (polynomial_blocks or {}).items():
            if (
                not 2 <= degree <= self.lmax
                or coefficients.shape[0] != (2 * degree + 1) ** 2
            ):
                raise ValueError("Quaternion polynomial degree/output differs")
            self.polynomial_blocks[str(degree)] = _QuaternionPolynomial(
                exponents, coefficients
            )
        self._needs_analytic = any(
            str(degree) not in self.polynomial_blocks
            for degree in range(2, self.lmax + 1)
        )
        self.analytic_lmin = next(
            (
                degree
                for degree in range(2, self.lmax + 1)
                if str(degree) not in self.polynomial_blocks
            ),
            self.lmax + 1,
        )
        analytic_layout = IrrepsLayout(
            Irreps(
                [
                    (1, (degree, None))
                    for degree in range(self.analytic_lmin, self.lmax + 1)
                ]
            )
        )
        self.analytic_slices = {
            block.irrep.l: (block.start, block.stop) for block in analytic_layout.blocks
        }
        self.norm_powers = (
            (0,) * (self.lmax + 1) if norm_powers is None else tuple(norm_powers)
        )
        if (
            len(self.norm_powers) != self.lmax + 1
            or any(
                isinstance(p, bool) or not isinstance(p, int) or p < 0
                for p in self.norm_powers
            )
            or any(self.norm_powers[:2])
        ):
            raise ValueError(
                "norm_powers must give nonnegative integer powers with l=0,1 unlifted"
            )

        # 注：DPA-4 原 l=1 符号表 [-1,-1,1] 与 S 相位合并后为全 +1
        # （S·l1_sign·S = 1），故 l=1 块无需符号乘法。

        if self._needs_analytic:
            tables = _PolyTables(lmin=self.analytic_lmin, lmax=self.lmax)
            self._register_tables(tables)
            if self.polynomial_evaluation == "cartesian":
                self._register_cartesian_polynomial()
            # 复→实酉变换（块对角）
            real = _assemble_u_re(self.analytic_lmin, self.lmax)
            imaginary = _assemble_u_im(self.analytic_lmin, self.lmax)
            for name, values in (
                ("u_re", real),
                ("u_im", imaginary),
                ("u_re_t", real.T),
                ("u_im_t", imaginary.T),
            ):
                self.register_buffer(name, torch.tensor(values))
                if self.complex_dtype is None:
                    self._mathematical_values[name] = values.tolist()

        # 块序（输出拼接顺序）：irreps 给定 → 逐 (l,p) 块（同 l 双 parity
        # 时每个 parity 各一块 D^l，重复发射；07-rotation-spec §2.0
        # "按 irrep 顺序拼接每块"。2026-08-10 修复：旧实现 set 去重导致
        # 双 parity 同 l 时 D_flat 块数少于 _flat_offsets 期望 → 错位）。
        if irreps is not None:
            self.l_order = [ir.l for _, ir in irreps]
        else:
            self.l_order = list(range(lmax + 1))

        self._dims = [2 * degree + 1 for degree in self.l_order]
        self.dim_flat = sum(d * d for d in self._dims)

        # 相位已吸收进 U 变换与 l=1 符号表（产生矩阵元时），无需外部校正。

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        for name, values in self._mathematical_values.items():
            buffer = getattr(self, name)
            setattr(
                self,
                name,
                torch.tensor(values, dtype=buffer.dtype, device=buffer.device),
            )
        return self

    def _register_tables(self, tables: _PolyTables):
        for name in [
            "primary_row",
            "primary_col",
            "mp_plus_m",
            "m_minus_mp",
            "diagonal_mask",
            "anti_diagonal_mask",
            "special_2m",
            "anti_diag_sign",
            "derived_primary_idx",
            "derived_sign",
            "flat_gather_idx",
        ]:
            self.register_buffer(name, torch.tensor(getattr(tables, name)))
        for prefix in ["case1", "case2"]:
            case = getattr(tables, prefix)
            self.register_buffer(
                f"{prefix}_signed_coeff", torch.tensor(case.signed_coeff)
            )
            self.register_buffer(f"{prefix}_horner", torch.tensor(case.horner))
            self.register_buffer(
                f"{prefix}_horner_step_mask", torch.tensor(case.horner_step_mask)
            )
            self.register_buffer(f"{prefix}_valid_mask", torch.tensor(case.valid_mask))
            self.register_buffer(f"{prefix}_ra_exp", torch.tensor(case.ra_exp))
            self.register_buffer(f"{prefix}_rb_exp", torch.tensor(case.rb_exp))
            if self.complex_dtype is None:
                self._mathematical_values[f"{prefix}_signed_coeff"] = (
                    case.signed_coeff.tolist()
                )
                self._mathematical_values[f"{prefix}_horner"] = case.horner.tolist()

    def forward(self, q: torch.Tensor) -> torch.Tensor:
        r"""将四元数(...,4)映射为按声明角阶拼接的表示矩阵(...,sum((2l+1)^2))。
        """
        if self.compute_dtype is not None:
            q = q.to(self.compute_dtype)
        dtype = q.dtype
        device = q.device
        batch = q.shape[:-1]

        # 归一化 + fp64 上采样
        if q.shape[-1:] != (4,):
            raise ValueError("Quaternion input must have a trailing axis of size 4")
        if not self.l_order:
            return q[..., :0]
        if self.normalization == "epsilon":
            q = q / torch.sqrt(q.square().sum(-1, keepdim=True) + self.epsilon**2)
        q64 = q.to(torch.float64)
        if self.normalization == "unit":
            q64 = q64 / (q64.norm(dim=-1, keepdim=True).clamp(min=1e-10))

        # l≥2 打包一次计算（U 变换合并为一次大 matmul）
        packed = None
        if self._needs_analytic:
            packed = self._packed_blocks(q64)  # (..., size_total, size_total)

        segments = []
        for degree in self.l_order:
            if degree == 0:
                segments.append(torch.ones(*batch, 1, dtype=dtype, device=device))
            elif degree == 1:
                normalized = q64 if self.normalization == "unit" else q
                blk = self._l1_block(
                    q64
                    if self.compute_dtype is None
                    else normalized.to(self.compute_dtype)
                )
                segments.append(blk.reshape(*batch, 9).to(dtype))
            else:
                d = 2 * degree + 1
                if str(degree) in self.polynomial_blocks:
                    block = self.polynomial_blocks[str(degree)]
                    normalized = q64 if self.normalization == "unit" else q
                    blk = block(normalized.to(dtype=block.coefficients.dtype)).reshape(
                        *batch, d, d
                    )
                else:
                    first, last = self.analytic_slices[degree]
                    blk = packed[..., first:last, first:last]
                if self.norm_powers[degree]:
                    # Match source dtype for the lifted monomial norm; the
                    # analytical polynomial backend still accumulates in fp64.
                    normalized = q64.to(dtype) if self.normalization == "unit" else q
                    power = (
                        normalized.square()
                        .sum(-1, keepdim=True)
                        .pow(self.norm_powers[degree])
                    )
                    blk = blk * power.unsqueeze(-1)
                segments.append(blk.reshape(*batch, d * d).to(dtype))
        return torch.cat(segments, dim=-1)

    # -- l=1: 旋转矩阵 + yzx 置换 + 符号 --------------------------------

    def _l1_block(self, q: torch.Tensor) -> torch.Tensor:
        """l=1 块：四元数→旋转矩阵，行/列序直接按 yzx 基写（无需置换）。

        yzx 序 = 标准 (x,y,z) 序的行/列 [1,2,0] 重排，直接代入公式。
        符号恒 +1（S 相位已合并）。
        """
        w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        x2, y2, z2 = x * x, y * y, z * z
        xy, xz, yz = x * y, x * z, y * z
        wx, wy, wz = w * x, w * y, w * z
        return torch.stack(
            [
                # 行 y（原 R[1] 的列 [y,z,x]）
                torch.stack([1 - 2 * (x2 + z2), 2 * (yz - wx), 2 * (xy + wz)], dim=-1),
                # 行 z（原 R[2] 的列 [y,z,x]）
                torch.stack([2 * (yz + wx), 1 - 2 * (x2 + y2), 2 * (xz - wy)], dim=-1),
                # 行 x（原 R[0] 的列 [y,z,x]）
                torch.stack([2 * (xy - wz), 2 * (xz + wy), 1 - 2 * (y2 + z2)], dim=-1),
            ],
            dim=-2,
        )

    # -- l>=2: Cayley-Klein 多项式 --------------------------------------

    def _register_cartesian_polynomial(self):
        r"""规划齐次四元数项，避免角坐标的奇异分支。
        """
        exponents, coefficients, destinations = [], [], []
        primary = 0
        for degree in range(self.analytic_lmin, self.lmax + 1):
            for mp in range(-degree, degree + 1):
                for m in range(-degree, degree + 1):
                    if mp + m < 0 or (mp + m == 0 and mp < 0):
                        continue
                    scale = math.sqrt(
                        math.factorial(degree + m)
                        * math.factorial(degree - m)
                        / (math.factorial(degree + mp) * math.factorial(degree - mp))
                    )
                    for rho in range(max(0, mp - m), min(degree + mp, degree - m) + 1):
                        exponents.append(
                            (degree + mp - rho, degree - m - rho, m - mp + rho, rho)
                        )
                        coefficients.append(
                            scale
                            * (-1) ** rho
                            * math.comb(degree + mp, rho)
                            * math.comb(degree - mp, degree - m - rho)
                        )
                        destinations.append(primary)
                    primary += 1
        self.register_buffer(
            "cartesian_exponents",
            torch.tensor(exponents, dtype=torch.long),
            persistent=False,
        )
        self.register_buffer(
            "cartesian_coefficients",
            torch.tensor(coefficients, dtype=torch.float64),
            persistent=False,
        )
        self.register_buffer(
            "cartesian_destinations",
            torch.tensor(destinations, dtype=torch.long),
            persistent=False,
        )
        if self.complex_dtype is None:
            self._mathematical_values["cartesian_coefficients"] = tuple(coefficients)

    def _cartesian_realpair(self, ra_re, ra_im, rb_re, rb_im):
        r"""计算实部和虚部单项式，在零点具有有限导数。
        """

        def powers(real, imag):
            re, im = [torch.ones_like(real)], [torch.zeros_like(real)]
            for _ in range(2 * self.lmax):
                re.append(re[-1] * real - im[-1] * imag)
                im.append(re[-2] * imag + im[-1] * real)
            return torch.stack(re, dim=-1), torch.stack(im, dim=-1)

        ar, ai = powers(ra_re, ra_im)
        br, bi = powers(rb_re, rb_im)
        terms_re = torch.ones_like(ar[..., :1]).expand(
            *ra_re.shape, self.cartesian_exponents.shape[0]
        )
        terms_im = torch.zeros_like(terms_re)
        for position, (real, imag) in enumerate(
            ((ar, ai), (ar, -ai), (br, bi), (br, -bi))
        ):
            index = self.cartesian_exponents[:, position]
            real, imag = (
                gather_axis(real, index, dim=-1),
                gather_axis(imag, index, dim=-1),
            )
            terms_re, terms_im = (
                terms_re * real - terms_im * imag,
                terms_re * imag + terms_im * real,
            )
        result_re = segment_sum(
            (terms_re * self.cartesian_coefficients).movedim(-1, 0),
            self.cartesian_destinations,
            self.primary_row.numel(),
        ).movedim(0, -1)
        result_im = segment_sum(
            (terms_im * self.cartesian_coefficients).movedim(-1, 0),
            self.cartesian_destinations,
            self.primary_row.numel(),
        ).movedim(0, -1)
        return self._complete_polynomial_blocks(result_re, result_im)

    def _packed_blocks(self, q: torch.Tensor) -> torch.Tensor:
        """l=2..lmax 打包实 Wigner-D 块 (..., size_total, size_total)。

        一次 U·D·U^T 大 matmul（U 为块对角），避免逐 l 小矩阵 einsum。
        """
        # Cayley-Klein: Ra = w - iz, Rb = y - ix（DPA-4 SeZM 约定）
        ra_re = q[..., 0]
        ra_im = -q[..., 3]
        rb_re = q[..., 2]
        rb_im = -q[..., 1]

        if self.polynomial_evaluation == "polar":
            D_re, D_im = self._wigner_d_realpair(ra_re, ra_im, rb_re, rb_im)
        else:
            D_re, D_im = self._cartesian_realpair(ra_re, ra_im, rb_re, rb_im)

        # 复→实（打包）：U @ D @ U^T
        if self.complex_dtype is not None:
            D_re, D_im = D_re.to(self.complex_dtype), D_im.to(self.complex_dtype)
        ur, ui, urt, uit = (
            value.to(dtype=D_re.dtype)
            for value in (self.u_re, self.u_im, self.u_re_t, self.u_im_t)
        )
        temp_re = D_re @ urt + D_im @ uit
        temp_im = D_im @ urt - D_re @ uit
        out_re = ur @ temp_re - ui @ temp_im
        return out_re  # 实基下虚部应≈0

    def _wigner_d_realpair(self, ra_re, ra_im, rb_re, rb_im):
        """复 Wigner 块的实/虚部分（fp64 全程）。"""
        batch = ra_re.shape
        eps = torch.finfo(torch.float64).eps
        eps_sq = eps * eps

        ra_sq = ra_re * ra_re + ra_im * ra_im
        rb_sq = rb_re * rb_re + rb_im * rb_im
        ra_small = ra_sq <= eps_sq
        rb_small = rb_sq <= eps_sq
        ra = torch.sqrt(ra_sq.clamp(min=eps_sq))
        rb = torch.sqrt(rb_sq.clamp(min=eps_sq))
        general = ~ra_small & ~rb_small
        use_case1 = (ra >= rb) & general
        use_case2 = (ra < rb) & general

        safe_ra_re = torch.where(ra_small, torch.ones_like(ra_re), ra_re)
        safe_ra_im = torch.where(ra_small, torch.zeros_like(ra_im), ra_im)
        safe_rb_re = torch.where(rb_small, torch.ones_like(rb_re), rb_re)
        safe_rb_im = torch.where(rb_small, torch.zeros_like(rb_im), rb_im)
        phia = torch.atan2(safe_ra_im, safe_ra_re)
        phib = torch.atan2(safe_rb_im, safe_rb_re)

        n_primary = self.primary_row.shape[0]
        dev = ra_re.device
        mp_plus_m = self.mp_plus_m.to(device=dev)
        m_minus_mp = self.m_minus_mp.to(device=dev)

        phase = phia.unsqueeze(-1) * mp_plus_m + phib.unsqueeze(-1) * m_minus_mp
        exp_re = torch.cos(phase)
        exp_im = torch.sin(phase)

        safe_ra = ra.clamp(min=eps)
        safe_rb = rb.clamp(min=eps)
        log_ra = torch.log(safe_ra)
        log_rb = torch.log(safe_rb)

        result_re = torch.zeros(*batch, n_primary, dtype=torch.float64, device=dev)
        result_im = torch.zeros_like(result_re)

        # anti-diagonal (ra≈0): rb^(2m)
        special_2m = self.special_2m.to(device=dev)
        anti_diag_sign = self.anti_diag_sign.to(device=dev)
        anti_log_rb = torch.where(ra_small, log_rb, torch.zeros_like(log_rb))
        anti_phib = torch.where(ra_small, phib, torch.zeros_like(phib))
        rb_pow_mag = torch.exp(anti_log_rb.unsqueeze(-1) * special_2m)
        rb_pow_phase = anti_phib.unsqueeze(-1) * special_2m
        anti_re = anti_diag_sign * rb_pow_mag * torch.cos(rb_pow_phase)
        anti_im = anti_diag_sign * rb_pow_mag * torch.sin(rb_pow_phase)
        anti_mask = ra_small.unsqueeze(-1) & self.anti_diagonal_mask.to(device=dev)
        result_re = torch.where(anti_mask, anti_re, result_re)
        result_im = torch.where(anti_mask, anti_im, result_im)

        # diagonal (rb≈0): ra^(2m)
        diag_rows = rb_small & ~ra_small
        diag_log_ra = torch.where(diag_rows, log_ra, torch.zeros_like(log_ra))
        diag_phia = torch.where(diag_rows, phia, torch.zeros_like(phia))
        ra_pow_mag = torch.exp(diag_log_ra.unsqueeze(-1) * special_2m)
        ra_pow_phase = diag_phia.unsqueeze(-1) * special_2m
        diag_re = ra_pow_mag * torch.cos(ra_pow_phase)
        diag_im = ra_pow_mag * torch.sin(ra_pow_phase)
        diag_mask = diag_rows.unsqueeze(-1) & self.diagonal_mask.to(device=dev)
        result_re = torch.where(diag_mask, diag_re, result_re)
        result_im = torch.where(diag_mask, diag_im, result_im)

        # case1/case2 合并：concat 两个 case 的表 → 一次 Horner 循环
        case1_mask = use_case1.unsqueeze(-1) & self.case1_valid_mask.to(device=dev)
        case2_mask = use_case2.unsqueeze(-1) & self.case2_valid_mask.to(device=dev)
        case1_mask = case1_mask.to(device=dev)
        case2_mask = case2_mask.to(device=dev)

        # 按 case concat 到 (batch, 2*n_primary)：前半 case1、后半 case2
        r1 = -(rb * rb) / (safe_ra * safe_ra)
        r2 = -(ra * ra) / (safe_rb * safe_rb)
        log_ra_b = log_ra.unsqueeze(-1)
        log_rb_b = log_rb.unsqueeze(-1)
        ratio_c = torch.cat(
            [
                torch.where(
                    case1_mask, r1.unsqueeze(-1), torch.zeros_like(r1.unsqueeze(-1))
                ),
                torch.where(
                    case2_mask, r2.unsqueeze(-1), torch.zeros_like(r2.unsqueeze(-1))
                ),
            ],
            dim=-1,
        )
        n_total = 2 * self.primary_row.shape[0]
        log_ra_c = log_ra_b.expand(*batch, n_total)
        log_rb_c = log_rb_b.expand(*batch, n_total)

        # 合并 Horner 系数表
        horner_c = torch.cat([self.case1_horner, self.case2_horner], dim=0)
        step_c = torch.cat(
            [self.case1_horner_step_mask, self.case2_horner_step_mask], dim=0
        )
        signed_c = torch.cat([self.case1_signed_coeff, self.case2_signed_coeff], dim=0)
        ra_exp_c = torch.cat([self.case1_ra_exp, self.case2_ra_exp], dim=0)
        rb_exp_c = torch.cat([self.case1_rb_exp, self.case2_rb_exp], dim=0)
        horner_c = horner_c.to(device=dev)
        step_c = step_c.to(device=dev)
        signed_c = signed_c.to(device=dev)
        ra_exp_c = ra_exp_c.to(device=dev)
        rb_exp_c = rb_exp_c.to(device=dev)

        # 一次 Horner 循环（覆盖两个 case 的所有条目）
        horner_result = torch.ones(
            *batch, signed_c.shape[0], dtype=torch.float64, device=dev
        )
        if step_c.shape[1] > 0:
            for i in range(step_c.shape[1]):
                new_r = 1.0 + horner_result * (ratio_c * horner_c[:, i])
                horner_result = torch.where(step_c[:, i], new_r, horner_result)
        ra_pow = torch.exp(log_ra_c * ra_exp_c)
        rb_pow = torch.exp(log_rb_c * rb_exp_c)
        magnitude = signed_c * ra_pow * rb_pow * horner_result

        val_re = magnitude * torch.cat([exp_re, exp_re], dim=-1)
        val_im = magnitude * torch.cat([exp_im, exp_im], dim=-1)
        # 拆回两个 case 分别写入（result 是 (batch, n_primary)）
        val_re1, val_re2 = val_re.chunk(2, dim=-1)
        val_im1, val_im2 = val_im.chunk(2, dim=-1)
        result_re = torch.where(case1_mask, val_re1, result_re)
        result_re = torch.where(case2_mask, val_re2, result_re)
        result_im = torch.where(case1_mask, val_im1, result_im)
        result_im = torch.where(case2_mask, val_im2, result_im)

        return self._complete_polynomial_blocks(result_re, result_im)

    def _complete_polynomial_blocks(self, result_re, result_im):
        r"""补齐共轭对称项并组装打包表示块。
        """
        batch = result_re.shape[:-1]
        dev = result_re.device
        derived_idx = self.derived_primary_idx.to(device=dev)
        derived_sign = self.derived_sign.to(device=dev)
        prim_re = gather_axis(result_re, derived_idx, dim=-1)
        prim_im = gather_axis(result_im, derived_idx, dim=-1)
        der_re = derived_sign * prim_re
        der_im = -derived_sign * prim_im

        zero_col = torch.zeros(*batch, 1, dtype=torch.float64, device=dev)
        flat_idx = self.flat_gather_idx.to(device=dev)
        size = self._get_size()
        D_re = gather_axis(
            torch.cat([result_re, der_re, zero_col], dim=-1), flat_idx, dim=-1
        )
        D_im = gather_axis(
            torch.cat([result_im, der_im, zero_col], dim=-1), flat_idx, dim=-1
        )
        return (D_re.reshape(*batch, size, size), D_im.reshape(*batch, size, size))

    def _get_size(self) -> int:
        r"""返回l不小于analytic_lmin的打包系数维数：(lmax+1)^2-analytic_lmin^2。
        """
        return (self.lmax + 1) ** 2 - self.analytic_lmin**2

    def _case_magnitude(self, prefix, log_ra, log_rb, ratio):
        horner = getattr(self, f"{prefix}_horner")
        step_mask = getattr(self, f"{prefix}_horner_step_mask")
        signed_coeff = getattr(self, f"{prefix}_signed_coeff")
        ra_exp = getattr(self, f"{prefix}_ra_exp")
        rb_exp = getattr(self, f"{prefix}_rb_exp")
        dev = log_ra.device

        horner = horner.to(device=dev)
        step_mask = step_mask.to(device=dev)
        signed_coeff = signed_coeff.to(device=dev)
        ra_exp = ra_exp.to(device=dev)
        rb_exp = rb_exp.to(device=dev)

        result = torch.ones(
            *log_ra.shape[:-1], signed_coeff.shape[0], dtype=torch.float64, device=dev
        )
        if step_mask.shape[1] == 0:
            mag = signed_coeff * result
        else:
            ratio_b = ratio.unsqueeze(-1)
            for i in range(step_mask.shape[1]):
                new_r = 1.0 + result * (ratio_b * horner[:, i])
                result = torch.where(step_mask[:, i], new_r, result)
            mag = result
        ra_pow = torch.exp(log_ra.unsqueeze(-1) * ra_exp)
        rb_pow = torch.exp(log_rb.unsqueeze(-1) * rb_exp)
        return signed_coeff * ra_pow * rb_pow * mag


def _assemble_u_re(lmin: int, lmax: int) -> np.ndarray:
    """U 块对角的实部。"""
    size = sum(2 * ell + 1 for ell in range(lmin, lmax + 1))
    U_full = np.zeros((size, size), dtype=np.float64)
    offset = 0
    for ell in range(lmin, lmax + 1):
        U = _build_complex_to_real_sh_block(ell)
        b = 2 * ell + 1
        U_full[offset : offset + b, offset : offset + b] = U.real
        offset += b
    return U_full


def _assemble_u_im(lmin: int, lmax: int) -> np.ndarray:
    """U 块对角的虚部。"""
    size = sum(2 * ell + 1 for ell in range(lmin, lmax + 1))
    U_full = np.zeros((size, size), dtype=np.float64)
    offset = 0
    for ell in range(lmin, lmax + 1):
        U = _build_complex_to_real_sh_block(ell)
        b = 2 * ell + 1
        U_full[offset : offset + b, offset : offset + b] = U.imag
        offset += b
    return U_full
