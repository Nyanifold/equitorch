"""单块轨道算子展开基座：统一动/静权重、SO(3)/O(3)、自旋与 irreps-level masking。"""

from __future__ import annotations

import torch
from torch import nn

from ...core import IrrepsFactorize, PerIrrepLinear
from ...core._indexing import gather_axis
from ...irreps import ChanneledIrreps, Irreps, IrrepsLayout, TensorProductPlan
from ...irreps.layout import TransposeIrrepsLayout
from ...processing.packing import irreps_to_spin_matrix
from ..routing import IrrepsRoute


def _shell_metadata(
    irreps: Irreps,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """返回 canonical (m,copy) 与 copy-major (copy,m) 坐标到壳层编号的映射。"""
    canonical_to_shell = torch.empty(irreps.dim, dtype=torch.long)
    slot_to_shell = torch.empty(irreps.dim, dtype=torch.long)
    shell_starts: list[int] = []

    c_off = 0
    s_off = 0
    shell_id = 0
    for mul, ir in irreps:
        d = ir.dim
        for m in range(d):
            for u in range(mul):
                canonical_to_shell[c_off + m * mul + u] = shell_id + u
        for u in range(mul):
            shell_starts.append(s_off + u * d)
            slot_to_shell[s_off + u * d : s_off + (u + 1) * d] = shell_id + u
        c_off += d * mul
        s_off += mul * d
        shell_id += mul

    return (
        canonical_to_shell,
        slot_to_shell,
        torch.tensor(shell_starts, dtype=torch.long),
        shell_id,
    )


def _derive_irrep_shell_indices(
    to_irreps_f64: torch.Tensor,
    left_canonical_shell: torch.Tensor,
    right_canonical_shell: torch.Tensor,
    spin_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """由 FP64 CG 变换矩阵反推每个耦合输出坐标归属的左/右壳层编号并校验唯一性。"""
    d_left = left_canonical_shell.numel()
    d_right = right_canonical_shell.numel()
    col_left = (
        left_canonical_shell[:, None, None]
        .expand(d_left, d_right, spin_dim)
        .reshape(-1)
    )
    col_right = (
        right_canonical_shell[None, :, None]
        .expand(d_left, d_right, spin_dim)
        .reshape(-1)
    )

    abs_mat = to_irreps_f64.abs()
    pivots = abs_mat.argmax(dim=-1)
    irrep_left = col_left[pivots]
    irrep_right = col_right[pivots]

    nonzero = abs_mat > 1e-12
    consistent = (col_left[None, :] == irrep_left[:, None]) & (
        col_right[None, :] == irrep_right[:, None]
    )
    if not bool((~nonzero | consistent).all()):
        raise RuntimeError(
            "IrrepsFactorize coupled basis unexpectedly mixed distinct orbital shell pairs"
        )
    return irrep_left, irrep_right


def _derive_irrep_transpose(
    to_irreps_f64: torch.Tensor,
    orbital_dim: int,
    spin_dim: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """由 FP64 CG 变换矩阵导出方阵转置在耦合 irreps 空间中的带符号置换 `(perm, sign)`。"""
    swap_cols = (
        torch.arange(orbital_dim * orbital_dim * spin_dim)
        .reshape(orbital_dim, orbital_dim, spin_dim)
        .transpose(0, 1)
        .reshape(-1)
    )
    sim = to_irreps_f64[:, swap_cols] @ to_irreps_f64.T
    abs_sim = sim.abs()
    perm = abs_sim.argmax(dim=-1)
    rows = torch.arange(sim.shape[0])
    diag_vals = sim[rows, perm]
    if not bool(
        ((abs_sim > 1e-12).sum(dim=-1) == 1).all()
        and ((diag_vals.abs() - 1.0).abs() < 1e-10).all()
    ):
        raise RuntimeError(
            "Orbital transpose in coupled irreps space is unexpectedly not a signed permutation"
        )
    return perm, diag_vals.sign()


class OrbitalExpansion(nn.Module):
    r"""统一的纯代数单块轨道算子展开层。

    在同一基座中正交支持 $SO(3)/O(3)$、动态/静态权重、无自旋（Rank-2）/有自旋
    （Rank-3 + Pauli 收缩）以及**耦合 irreps 空间掩码（irreps-level masking）**。
    本模块不耦合多元素表、图截断、`pair_reverse` 对称化或全图稠密拼接。

    数学定义为：

    $$
    \begin{aligned}
    z^{L,\alpha}_M &= \left(\sum_c W^{L}_{\alpha c} x^{L,c}_M + \mathbf{1}_{L=0,\,p\ne -1} b_\alpha\right) M^{\mathrm{irrep}}_{L,\alpha}, \\
    H_{\mu\nu} &= \sum_{L,M,\alpha} C^{LM\alpha}_{\mu\nu}\, z^{L,\alpha}_M \qquad (\text{无自旋}), \\
    T_{\mu\nu q} &= \sum_{L,M,\alpha} C^{LM\alpha}_{\mu\nu q}\,(z_{\mathrm{re}}^{L,\alpha}{}_M + i\,z_{\mathrm{im}}^{L,\alpha}{}_M),
    \quad H_{\mu s,\nu s'} = \sum_{q=0}^3 T_{\mu\nu q}\,(\sigma_q)_{ss'} \qquad (\text{有自旋}).
    \end{aligned}
    $$

    其中无自旋因子为 $(\mathcal O_L, \mathcal O_R)$，有自旋因子为
    $(\mathcal O_L, \mathcal O_R, \mathcal S)$（$SO(3)$ 下 $\mathcal S=1\times 0\oplus 1\times 1$，
    $O(3)$ 下 $\mathcal S=1\times 0e\oplus 1\times 1e$，Pauli 基为
    $(I, \sigma_y, \sigma_z, \sigma_x)$）。

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 输入表示，须与轨道表示同群。
        orbitals_left (Irreps | str): 行轨道表示 $\mathcal O_L$（$SO(3)$ 或 $O(3)$）。
        orbitals_right (Irreps | str | None): 列轨道表示 $\mathcal O_R$，缺省等于 `orbitals_left`。
        spinful (bool): False 为无自旋 Rank-2 实矩阵块，True 为有自旋 Rank-3 复矩阵块。
        internal_weights (bool): True 使用内部静态 `PerIrrepLinear` 权重；False 消费外部动态权重。
        bias (bool): 仅在 `internal_weights=True` 时有效，为真标量耦合通道分配内部偏置。
        factorize (bool): True（默认）展开为轨道矩阵块；False 不保留 `IrrepsFactorize` 矩阵，
            前向直接输出已施加 irreps-level masking 的耦合 irreps 系数。
        dtype (torch.dtype | None): 构造精度，None 遵循当前默认浮点精度。

    Shape:
        - Input: `(..., flat_dim_in)`
        - Output（`factorize=True` 且未设置 `return_irreps=True`）: 无自旋 `(..., D_left, D_right)` 实张量；
          有自旋 `(..., 2*D_left, 2*D_right)` 复张量（每轨道连续 `↑, ↓`）。
        - Output（`factorize=False` 或 `return_irreps=True`）: 无自旋 `(..., D_coupled)`；
          有自旋 `((..., D_coupled), (..., D_coupled))` 实/虚二元组。
        - 输出轨道轴按壳层副本优先 `(copy, m)` 排列。
    """

    def __init__(
        self,
        irreps_in,
        orbitals_left,
        orbitals_right=None,
        *,
        spinful: bool = False,
        internal_weights: bool = False,
        bias: bool = False,
        factorize: bool = True,
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if not isinstance(spinful, bool):
            raise ValueError("spinful must be boolean")
        if not isinstance(internal_weights, bool):
            raise ValueError("internal_weights must be boolean")
        if not isinstance(bias, bool):
            raise ValueError("bias must be boolean")
        if not isinstance(factorize, bool):
            raise ValueError("factorize must be boolean")
        if bias and not internal_weights:
            raise ValueError(
                "Static bias requires internal_weights=True; pass bias_weights externally instead"
            )

        left = Irreps(orbitals_left)
        right = left if orbitals_right is None else Irreps(orbitals_right)
        if left.dim == 0 or right.dim == 0:
            raise ValueError("Orbital representations must be nonempty")
        if left.has_parity != right.has_parity:
            raise ValueError(
                "orbitals_left and orbitals_right must use the same group (SO(3) or O(3))"
            )

        self.input_layout = IrrepsLayout(irreps_in)
        if self.input_layout.irreps.has_parity != left.has_parity:
            raise ValueError(
                "irreps_in must use the same group (SO(3) or O(3)) as orbital representations"
            )

        self.has_parity = left.has_parity
        self.spinful = spinful
        self.internal_weights = internal_weights
        self.has_bias = bias
        self.factorize_output = factorize
        self.orbitals_left = left
        self.orbitals_right = right

        spin_irreps = Irreps("1x0e+1x1e") if self.has_parity else Irreps("1x0+1x1")
        self.factors = (left, right, spin_irreps) if spinful else (left, right)

        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        factorize_f64 = IrrepsFactorize(*self.factors, dtype=torch.float64)
        self.coupled_irreps = factorize_f64.irreps_out

        left_canon, left_slot, left_starts, num_left_shells = _shell_metadata(left)
        right_canon, right_slot, right_starts, num_right_shells = _shell_metadata(right)
        irrep_left, irrep_right = _derive_irrep_shell_indices(
            factorize_f64.to_irreps,
            left_canon,
            right_canon,
            4 if spinful else 1,
        )
        self.num_left_shells = num_left_shells
        self.num_right_shells = num_right_shells
        self.register_buffer("_left_shell_starts", left_starts, persistent=False)
        self.register_buffer("_right_shell_starts", right_starts, persistent=False)
        self.register_buffer("_left_slot_to_shell", left_slot, persistent=False)
        self.register_buffer("_right_slot_to_shell", right_slot, persistent=False)
        self.register_buffer("_irrep_left_shell", irrep_left, persistent=False)
        self.register_buffer("_irrep_right_shell", irrep_right, persistent=False)

        if left == right:
            perm, sign = _derive_irrep_transpose(
                factorize_f64.to_irreps, left.dim, 4 if spinful else 1
            )
            self.register_buffer("_transpose_index", perm, persistent=False)
            self.register_buffer(
                "_transpose_sign", sign.to(dtype=target_dtype), persistent=False
            )
        else:
            self.register_buffer("_transpose_index", None, persistent=False)
            self.register_buffer("_transpose_sign", None, persistent=False)

        self.factorize = factorize_f64.to(dtype=target_dtype) if factorize else None
        self.product_plan = TensorProductPlan(left, right) if not spinful else None

        coupled_channeled = ChanneledIrreps(self.coupled_irreps, 1)
        self.linear = PerIrrepLinear(
            irreps_in,
            coupled_channeled,
            bias=bias and internal_weights,
            internal_weights=internal_weights,
        ).to(dtype=target_dtype)
        self.linear_imag = (
            PerIrrepLinear(
                irreps_in,
                coupled_channeled,
                bias=bias and internal_weights,
                internal_weights=internal_weights,
            ).to(dtype=target_dtype)
            if spinful
            else None
        )

        self.num_path_weight = self.linear.weight_numel
        scalar_parity = 1 if self.has_parity else None
        self.num_bias = self.coupled_irreps.get_mul(0, scalar_parity)
        self.num_weights = self.num_path_weight + self.num_bias

        if not internal_weights and not spinful:
            self.weights = nn.Parameter(
                torch.rand(self.num_weights, dtype=target_dtype)
            )
        else:
            self.register_parameter("weights", None)

        self.bias_route = (
            IrrepsRoute(
                Irreps([(self.num_bias, (0, scalar_parity))]), self.coupled_irreps
            )
            if (not internal_weights and self.num_bias)
            else None
        )
        self.orders = nn.ModuleList(
            [TransposeIrrepsLayout(left), TransposeIrrepsLayout(right)]
        )

    def _apply(self, fn, recurse=True):
        previous_dtype = (
            self.factorize.to_irreps.dtype if self.factorize is not None else None
        )
        super()._apply(fn, recurse=recurse)
        if self.factorize is not None:
            target = self.factorize.to_irreps
            if target.dtype != previous_dtype:
                # 精度迁移时以 FP64 重新构造数学 CG，避免先经 FP32 舍入限制 FP64 精度。
                self.factorize = IrrepsFactorize(*self.factors, dtype=torch.float64).to(
                    device=target.device, dtype=target.dtype
                )
        return self

    def _normalize_side_mask(
        self, mask: torch.Tensor | None, side: int
    ) -> torch.Tensor | None:
        if mask is None:
            return None
        if mask.dtype != torch.bool:
            raise ValueError("Orbital masks must be boolean tensors")
        num_shells = self.num_left_shells if side == 0 else self.num_right_shells
        factor = self.orbitals_left if side == 0 else self.orbitals_right
        width = mask.shape[-1]
        if width == num_shells:
            return mask
        if width == factor.dim:
            starts = self._left_shell_starts if side == 0 else self._right_shell_starts
            slot_to_shell = (
                self._left_slot_to_shell if side == 0 else self._right_slot_to_shell
            )
            shell_mask = mask.index_select(-1, starts)
            if not torch.compiler.is_compiling():
                expanded = shell_mask.index_select(-1, slot_to_shell)
                if not torch.equal(expanded, mask):
                    raise ValueError(
                        "Orbital slot mask must be constant within each angular shell "
                        "to preserve equivariance"
                    )
            return shell_mask
        raise ValueError(
            f"Expected orbital mask last dim {num_shells} (shells) or {factor.dim} (slots), "
            f"got {width}"
        )

    def irrep_mask(
        self,
        mask_left: torch.Tensor | None = None,
        mask_right: torch.Tensor | None = None,
    ) -> torch.Tensor | None:
        r"""将左/右轨道壳层掩码（或壳层优先槽位掩码）映射为耦合 irreps 空间掩码。

        Args:
            mask_left (torch.Tensor | None): 左轨道布尔掩码，末维为壳层数 $S_L$ 或槽位数 $D_L$。
            mask_right (torch.Tensor | None): 右轨道布尔掩码，末维为壳层数 $S_R$ 或槽位数 $D_R$。

        Returns:
            torch.Tensor | None: 布尔张量 `(..., D_coupled)`；两侧均为 None 时返回 None。
        """
        left = self._normalize_side_mask(mask_left, 0)
        right = self._normalize_side_mask(mask_right, 1)
        if left is None and right is None:
            return None
        m_left = (
            left.index_select(-1, self._irrep_left_shell) if left is not None else None
        )
        m_right = (
            right.index_select(-1, self._irrep_right_shell)
            if right is not None
            else None
        )
        if m_left is not None and m_right is not None:
            return m_left & m_right
        return m_left if m_left is not None else m_right

    def _apply_external_bias(
        self, value: torch.Tensor, bias_weights: torch.Tensor | None
    ) -> torch.Tensor:
        if bias_weights is None:
            return value
        if self.bias_route is None:
            if bias_weights.shape[-1] != 0:
                raise ValueError(
                    "Expansion without a trivial scalar requires empty bias coordinates"
                )
            return value
        return value + self.bias_route(bias_weights)

    def project(
        self,
        x: torch.Tensor,
        weights: torch.Tensor | None = None,
        bias_weights: torch.Tensor | None = None,
        *,
        imag_weights: torch.Tensor | None = None,
        imag_bias_weights: torch.Tensor | None = None,
        mask_left: torch.Tensor | None = None,
        mask_right: torch.Tensor | None = None,
        irrep_mask: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        r"""执行线性投影、真标量偏置与耦合 irreps 空间掩码（不展开矩阵）。

        Args:
            x (torch.Tensor): 规范扁平输入特征 `(..., flat_dim_in)`。
            weights (torch.Tensor | None): 动态模式下实部外部权重。
            bias_weights (torch.Tensor | None): 动态模式下实部真标量外部偏置。
            imag_weights (torch.Tensor | None): 自旋动态模式下虚部外部权重。
            imag_bias_weights (torch.Tensor | None): 自旋动态模式下虚部真标量外部偏置。
            mask_left (torch.Tensor | None): 左轨道掩码（壳层级或槽位级）。
            mask_right (torch.Tensor | None): 右轨道掩码（壳层级或槽位级）。
            irrep_mask (torch.Tensor | None): 预计算的耦合 irreps 布尔掩码 `(..., D_coupled)`，
                与 `mask_left`/`mask_right` 互斥。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 无自旋返回 `(..., D_coupled)`；
            有自旋返回 `(real_coupled, imag_coupled)`。
        """
        if not self.spinful and (
            imag_weights is not None or imag_bias_weights is not None
        ):
            raise ValueError(
                "imag_weights and imag_bias_weights are only valid when spinful=True"
            )
        if irrep_mask is not None and (mask_left is not None or mask_right is not None):
            raise ValueError(
                "Pass either irrep_mask or mask_left/mask_right, not both"
            )

        if self.internal_weights:
            if any(
                arg is not None
                for arg in (weights, bias_weights, imag_weights, imag_bias_weights)
            ):
                raise ValueError(
                    "External weights/bias cannot be supplied when internal_weights=True"
                )
            real = self.linear(x)
            imag = self.linear_imag(x) if self.spinful else None
        else:
            if self.spinful:
                if weights is None or imag_weights is None:
                    raise ValueError(
                        "Spinful OrbitalExpansion with internal_weights=False requires "
                        "both weights and imag_weights"
                    )
                real = self._apply_external_bias(
                    self.linear(x, weights), bias_weights
                )
                imag = self._apply_external_bias(
                    self.linear_imag(x, imag_weights), imag_bias_weights
                )
            else:
                weight = (
                    self.weights[: self.num_path_weight]
                    if weights is None
                    else weights
                )
                real = self._apply_external_bias(self.linear(x, weight), bias_weights)
                imag = None

        mask = (
            irrep_mask
            if irrep_mask is not None
            else self.irrep_mask(mask_left, mask_right)
        )
        if mask is not None:
            if mask.dtype != torch.bool or mask.shape[-1] != self.coupled_irreps.dim:
                raise ValueError(
                    f"Expected boolean irrep_mask with last dim {self.coupled_irreps.dim}, "
                    f"got dtype={mask.dtype}, shape={tuple(mask.shape)}"
                )
            zero = real.new_zeros(())
            real = torch.where(mask, real, zero)
            if imag is not None:
                imag = torch.where(mask, imag, zero)

        return (real, imag) if self.spinful else real

    def transpose_irreps(
        self,
        coupled: torch.Tensor,
        coupled_imag: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        r"""在耦合 irreps 空间执行与矩阵转置（无自旋）/共轭转置（有自旋）严格等价的带符号置换。

        仅当 `orbitals_left == orbitals_right` 时有效。因四个 Pauli 算子均为厄米阵，
        有自旋共轭转置只需对虚部额外取负号。
        """
        if self._transpose_index is None or self._transpose_sign is None:
            raise ValueError("transpose_irreps requires orbitals_left == orbitals_right")
        sign = self._transpose_sign.to(dtype=coupled.dtype)
        re_t = coupled.index_select(-1, self._transpose_index) * sign
        if not self.spinful:
            if coupled_imag is not None:
                raise ValueError("coupled_imag is only valid when spinful=True")
            return re_t
        if coupled_imag is None:
            raise ValueError(
                "Spinful OrbitalExpansion.transpose_irreps requires coupled_imag"
            )
        im_t = -coupled_imag.index_select(-1, self._transpose_index) * sign
        return re_t, im_t

    def expand(
        self,
        coupled: torch.Tensor,
        coupled_imag: torch.Tensor | None = None,
    ) -> torch.Tensor:
        r"""将耦合 irreps 坐标经逆 CG 展开并重排为壳层优先轨道块（有自旋时含 Pauli 收缩）。

        Args:
            coupled (torch.Tensor): 实部耦合坐标 `(..., D_coupled)`。
            coupled_imag (torch.Tensor | None): 自旋模式下的虚部耦合坐标 `(..., D_coupled)`。

        Returns:
            torch.Tensor: 无自旋 `(..., D_left, D_right)` 实矩阵；
            有自旋 `(..., 2*D_left, 2*D_right)` 复矩阵。
        """
        if self.factorize is None:
            raise RuntimeError(
                "OrbitalExpansion was constructed with factorize=False; expand() requires factorize=True"
            )
        if not self.spinful:
            if coupled_imag is not None:
                raise ValueError("coupled_imag is only valid when spinful=True")
            matrix = self.factorize(coupled).unflatten(
                -1, (self.orbitals_left.dim, self.orbitals_right.dim)
            )
            matrix = gather_axis(matrix, self.orders[0].to_source_index, dim=-2)
            return gather_axis(matrix, self.orders[1].to_source_index, dim=-1)

        if coupled_imag is None:
            raise ValueError("Spinful OrbitalExpansion.expand requires coupled_imag")
        shape = (self.orbitals_left.dim, self.orbitals_right.dim, 4)
        real = self.factorize(coupled).unflatten(-1, shape)
        imag = self.factorize(coupled_imag).unflatten(-1, shape)
        real = gather_axis(
            gather_axis(real, self.orders[0].to_source_index, dim=-3),
            self.orders[1].to_source_index,
            dim=-2,
        )
        imag = gather_axis(
            gather_axis(imag, self.orders[0].to_source_index, dim=-3),
            self.orders[1].to_source_index,
            dim=-2,
        )
        return irreps_to_spin_matrix(real, imag)

    def forward(
        self,
        x: torch.Tensor,
        weights: torch.Tensor | None = None,
        bias_weights: torch.Tensor | None = None,
        *,
        imag_weights: torch.Tensor | None = None,
        imag_bias_weights: torch.Tensor | None = None,
        mask_left: torch.Tensor | None = None,
        mask_right: torch.Tensor | None = None,
        irrep_mask: torch.Tensor | None = None,
        return_irreps: bool | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        r"""投影、耦合 irreps 空间掩码并按 `factorize` 决定输出轨道矩阵块或耦合 irreps。

        Args:
            x (torch.Tensor): 规范扁平输入特征 `(..., flat_dim_in)`。
            weights (torch.Tensor | None): 动态模式下实部外部权重。
            bias_weights (torch.Tensor | None): 动态模式下实部真标量外部偏置。
            imag_weights (torch.Tensor | None): 自旋动态模式下虚部外部权重。
            imag_bias_weights (torch.Tensor | None): 自旋动态模式下虚部真标量外部偏置。
            mask_left (torch.Tensor | None): 左轨道掩码（壳层级或槽位级）。
            mask_right (torch.Tensor | None): 右轨道掩码（壳层级或槽位级）。
            irrep_mask (torch.Tensor | None): 预计算的耦合 irreps 掩码，与 `mask_left`/`mask_right` 互斥。
            return_irreps (bool | None): None 遵循构造期 `factorize` 开关；True 强制返回耦合 irreps；
                False 要求 `factorize=True` 并返回展开矩阵块。

        Returns:
            torch.Tensor | tuple[torch.Tensor, torch.Tensor]: 轨道矩阵块，或耦合 irreps 系数。
        """
        if return_irreps is False and not self.factorize_output:
            raise ValueError(
                "Cannot return factorized matrix when OrbitalExpansion is constructed with factorize=False"
            )
        projected = self.project(
            x,
            weights=weights,
            bias_weights=bias_weights,
            imag_weights=imag_weights,
            imag_bias_weights=imag_bias_weights,
            mask_left=mask_left,
            mask_right=mask_right,
            irrep_mask=irrep_mask,
        )
        keep_irreps = (not self.factorize_output) if return_irreps is None else return_irreps
        if keep_irreps:
            return projected
        if self.spinful:
            return self.expand(*projected)
        return self.expand(projected)
