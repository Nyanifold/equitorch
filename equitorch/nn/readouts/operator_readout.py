"""基于双路 OrbitalExpansion 的图级轨道算符块读出（支持 SO(3)/O(3)、动/静权重与自旋）。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal

import torch
from torch import nn

from ...core._indexing import gather_axis
from ...irreps import Irreps
from .hamiltonian import OrbitalExpansion


class OperatorBlockReadout(nn.Module):
    r"""组合双路 `OrbitalExpansion` 与图级物理契约的统一轨道算符块读出（如 Hamiltonian、Overlap、Fock、密度矩阵等）。

    底层投影、动/静权重、无自旋（Rank-2）/有自旋（Rank-3 + Pauli）展开以及
    **耦合 irreps 空间掩码（irreps-level masking）** 全部委托给内部的 `onsite` 和
    `offsite` 两个 `OrbitalExpansion`。本模块仅负责图级物理外壳：

    1. 多元素 `orbitals` 表到公共填充表示（按 `(l, p)` 分别取最大 multiplicity）与掩码查表，
       亦支持单一公共 `Irreps` 无掩码模式；
    2. 编排节点（`onsite`）与有向 pair（`offsite`）两路展开及动态权重透传；
    3. 施加图级 Hermitian 对称化（`"mean"`、`"sum"` 或 `None`）；
    4. 透传标准图字典元数据（`pair_index`、可选 `pair_shifts` 与多元素模式下的 `orbital_mask`）。

    数学定义为：

    $$
    \begin{aligned}
    \widetilde H_{ii} &= \operatorname{Expand}_{\mathrm{onsite}}\!\left(h_i;\, M^{\mathrm{irrep}}_{Z_i, Z_i}\right), &
    \widetilde H_{e} &= \operatorname{Expand}_{\mathrm{offsite}}\!\left(p_e;\, M^{\mathrm{irrep}}_{Z_{\mathrm{dst}(e)}, Z_{\mathrm{src}(e)}}\right), \\
    H_{ii} &= s\,(\widetilde H_{ii} + \widetilde H_{ii}^\dagger), &
    H_{e} &= s\,(\widetilde H_{e} + \widetilde H_{\mathrm{rev}(e)}^\dagger),
    \end{aligned}
    $$

    其中 `symmetrize="mean"` 取 $s = \tfrac{1}{2}$，`"sum"` 取 $s = 1$，`None` 不做对称化。
    因为 `pair_reverse` 互换两端原子序数，irreps 空间掩码在 Hermitian 对称化下自动闭合，
    无需在展开后的矩阵上执行二次掩码。

    字典接口

    - 必需读取 `data["pair_index"]`；多元素字典 `orbitals` 模式另读取 `data["atomic_numbers"]`；
      `symmetrize != None` 时读取 `data["pair_reverse"]`；`data["pair_shifts"]` 为可选透传字段。
    - 写入与输出 由 `onsite_key`（默认 `onsite_blocks`）、`offsite_key`（默认 `offsite_blocks`）、
      `pair_index` 组成；多元素模式另写入 `mask_key`（默认 `orbital_mask`）；
      输入含 `pair_shifts` 时透传 `pair_shifts`。
    - 返回与副作用 返回仅含所列输出的新字典，pair 元数据与输入共享张量。
    - 字段命名 物理块与掩码输出键名由 `onsite_key`、`offsite_key`、`mask_key` 声明，其余为固定键名。

    Args:
        node_irreps (Irreps | ChanneledIrreps | str | tuple): 全局节点表示（$SO(3)$ 或 $O(3)$）。
        pair_irreps (Irreps | ChanneledIrreps | str | tuple): 全局 pair 表示（须与节点及轨道同群）。
        orbitals (Mapping[int, Irreps | str] | Irreps | str): 元素原子序数到轨道 `Irreps` 的映射，
            或全元素共享的单一公共轨道 `Irreps`。
        spinful (bool): 是否耦合自旋算子空间（$SO(3)$ 下 `1x0+1x1`，$O(3)$ 下 `1x0e+1x1e`）。
        internal_weights (bool): True 使用内部静态权重；False 消费外部动态权重与可选真标量偏置。
        bias (bool): 仅在 `internal_weights=True` 时有效，为真标量耦合通道分配内部偏置。
        symmetrize (Literal["mean", "sum", None]): 图级 Hermitian 对称化策略。`factorize=False` 时
            通过耦合 irreps 空间带符号置换精确完成等价对称化。
        factorize (bool): True（默认）展开为轨道矩阵块；False 保持耦合 irreps 输出（不保留大块
            `IrrepsFactorize` 矩阵），元素掩码与 Hermitian 对称化均在耦合 irreps 空间照常施加。
        onsite_key (str): 输出字典中节点对角块的写入键名，默认 `"onsite_blocks"`。
        offsite_key (str): 输出字典中 pair 非对角块的写入键名，默认 `"offsite_blocks"`。
        mask_key (str): 多元素模式下输出字典中轨道掩码的写入键名，默认 `"orbital_mask"`。
        dtype (torch.dtype | None): 构造精度，None 遵循当前默认浮点精度。

    Shape:
        - `factorize=True`：节点 `(N, flat_dim_node)` 与 pair `(P, flat_dim_pair)` 生成
          `out[onsite_key] (N, W, W)` 与 `out[offsite_key] (P, W, W)`，其中无自旋 $W=O$、
          有自旋 $W=2O$（每轨道连续 `↑, ↓`）。
        - `factorize=False`：无自旋返回 `out[onsite_key] (N, D_coupled)` 与
          `out[offsite_key] (P, D_coupled)`；有自旋返回 `(real, imag)` 实/虚二元组。
        - 行归属于 `dst = pair_index[1]`，列归属于 `src = pair_index[0]`。
    """

    def __init__(
        self,
        node_irreps,
        pair_irreps,
        orbitals: Mapping[int, Irreps | str] | Irreps | str,
        *,
        spinful: bool = False,
        internal_weights: bool = True,
        bias: bool = False,
        symmetrize: Literal["mean", "sum", None] = "mean",
        factorize: bool = True,
        onsite_key: str = "onsite_blocks",
        offsite_key: str = "offsite_blocks",
        mask_key: str = "orbital_mask",
        dtype: torch.dtype | None = None,
    ):
        super().__init__()
        if not isinstance(spinful, bool):
            raise ValueError("spinful must be boolean")
        if not isinstance(factorize, bool):
            raise ValueError("factorize must be boolean")
        if symmetrize not in ("mean", "sum", None):
            raise ValueError("symmetrize must be 'mean', 'sum', or None")
        for name, value in (
            ("onsite_key", onsite_key),
            ("offsite_key", offsite_key),
            ("mask_key", mask_key),
        ):
            if not isinstance(value, str) or not value:
                raise ValueError(f"{name} must be a nonempty string")
        reserved = {"pair_index", "pair_shifts"}
        active_keys = [onsite_key, offsite_key]
        if isinstance(orbitals, Mapping):
            active_keys.append(mask_key)
        if len(set(active_keys)) != len(active_keys):
            raise ValueError("Output keys must be distinct")
        if any(key in reserved for key in active_keys):
            raise ValueError(f"Output keys cannot collide with reserved metadata keys {sorted(reserved)}")

        self.spinful = spinful
        self.internal_weights = internal_weights
        self.symmetrize = symmetrize
        self.factorize_output = factorize
        self.onsite_key = onsite_key
        self.offsite_key = offsite_key
        self.mask_key = mask_key

        if isinstance(orbitals, Mapping):
            parsed = {int(z): Irreps(value) for z, value in orbitals.items()}
            if not parsed or min(parsed) < 1:
                raise ValueError("At least one positive atomic number is required")
            if any(ir.dim == 0 for ir in parsed.values()):
                raise ValueError("Hamiltonian orbitals must be nonempty representations")
            parities = {ir.has_parity for ir in parsed.values()}
            if len(parities) != 1:
                raise ValueError(
                    "All element orbitals must use the same group (SO(3) or O(3))"
                )
            has_parity = next(iter(parities))
            lmax = max(ir.lmax for ir in parsed.values())
            parity_order = (1, -1) if has_parity else (None,)
            blocks = []
            for degree in range(lmax + 1):
                for parity in parity_order:
                    mu = max(ir.get_mul(degree, parity) for ir in parsed.values())
                    if mu:
                        blocks.append((mu, (degree, parity)))
            self.orbitals: dict[int, Irreps] | None = parsed
            self.orbital_irreps = Irreps(blocks)

            max_z = max(parsed)
            num_shells = sum(mul for mul, _ in self.orbital_irreps)
            slot_mask = torch.zeros(max_z + 1, self.orbital_irreps.dim, dtype=torch.bool)
            shell_mask = torch.zeros(max_z + 1, num_shells, dtype=torch.bool)
            for z, irreps in parsed.items():
                slot_off = 0
                shell_off = 0
                for total, ir in self.orbital_irreps:
                    count = irreps.get_mul(ir.l, ir.p)
                    slot_mask[z, slot_off : slot_off + count * ir.dim] = True
                    shell_mask[z, shell_off : shell_off + count] = True
                    slot_off += total * ir.dim
                    shell_off += total
            self.register_buffer("type_orbital_mask", slot_mask)
            self.register_buffer("type_shell_mask", shell_mask, persistent=False)
        else:
            common = Irreps(orbitals)
            if common.dim == 0:
                raise ValueError("Hamiltonian orbitals must be nonempty representations")
            self.orbitals = None
            self.orbital_irreps = common
            self.register_buffer("type_orbital_mask", None)
            self.register_buffer("type_shell_mask", None, persistent=False)

        self.onsite = OrbitalExpansion(
            node_irreps,
            self.orbital_irreps,
            self.orbital_irreps,
            spinful=spinful,
            internal_weights=internal_weights,
            bias=bias,
            factorize=factorize,
            dtype=dtype,
        )
        self.offsite = OrbitalExpansion(
            pair_irreps,
            self.orbital_irreps,
            self.orbital_irreps,
            spinful=spinful,
            internal_weights=internal_weights,
            bias=bias,
            factorize=factorize,
            dtype=dtype,
        )

    def forward(
        self,
        nodes: torch.Tensor,
        pairs: torch.Tensor,
        data: Mapping[str, torch.Tensor],
        *,
        onsite_weights: torch.Tensor | None = None,
        offsite_weights: torch.Tensor | None = None,
        onsite_bias: torch.Tensor | None = None,
        offsite_bias: torch.Tensor | None = None,
        onsite_imag_weights: torch.Tensor | None = None,
        offsite_imag_weights: torch.Tensor | None = None,
        onsite_imag_bias: torch.Tensor | None = None,
        offsite_imag_bias: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        r"""在耦合 irreps 空间施加元素掩码、展开轨道块并执行图级 Hermitian 对称化。

        Args:
            nodes (torch.Tensor): 全局节点扁平系数 `(N, flat_dim_node)`。
            pairs (torch.Tensor): 按 `pair_index` 同序的全局 pair 系数 `(P, flat_dim_pair)`。
            data (Mapping[str, torch.Tensor]): 含 `pair_index (2, P)`、可选
                `atomic_numbers (N,)`、`pair_reverse (P,)`、`pair_shifts (P, 3)` 的图字典。
            onsite_weights (torch.Tensor | None): 动态模式下节点实部权重。
            offsite_weights (torch.Tensor | None): 动态模式下 pair 实部权重。
            onsite_bias (torch.Tensor | None): 动态模式下节点实部真标量偏置。
            offsite_bias (torch.Tensor | None): 动态模式下 pair 实部真标量偏置。
            onsite_imag_weights (torch.Tensor | None): 自旋动态模式下节点虚部权重。
            offsite_imag_weights (torch.Tensor | None): 自旋动态模式下 pair 虚部权重。
            onsite_imag_bias (torch.Tensor | None): 自旋动态模式下节点虚部真标量偏置。
            offsite_imag_bias (torch.Tensor | None): 自旋动态模式下 pair 虚部真标量偏置。

        Returns:
            dict[str, torch.Tensor]: 含 `onsite_blocks`、`offsite_blocks`、`pair_index`，
            以及可选 `orbital_mask`、`pair_shifts` 的新字典。
        """
        index = data["pair_index"]
        if self.type_shell_mask is not None:
            atomic = data["atomic_numbers"]
            shells = self.type_shell_mask[atomic]
            onsite_mask_l = shells
            onsite_mask_r = shells
            offsite_mask_l = shells[index[1]]
            offsite_mask_r = shells[index[0]]
        else:
            onsite_mask_l = onsite_mask_r = None
            offsite_mask_l = offsite_mask_r = None

        onsite = self.onsite(
            nodes,
            onsite_weights,
            onsite_bias,
            imag_weights=onsite_imag_weights,
            imag_bias_weights=onsite_imag_bias,
            mask_left=onsite_mask_l,
            mask_right=onsite_mask_r,
        )
        offsite = self.offsite(
            pairs,
            offsite_weights,
            offsite_bias,
            imag_weights=offsite_imag_weights,
            imag_bias_weights=offsite_imag_bias,
            mask_left=offsite_mask_l,
            mask_right=offsite_mask_r,
        )

        if self.symmetrize in ("mean", "sum"):
            scale = 0.5 if self.symmetrize == "mean" else 1.0
            rev = data["pair_reverse"]
            if self.factorize_output:
                onsite = (onsite + onsite.mH) * scale
                offsite = (offsite + gather_axis(offsite, rev, dim=0).mH) * scale
            elif not self.spinful:
                onsite = (onsite + self.onsite.transpose_irreps(onsite)) * scale
                offsite_rev = gather_axis(offsite, rev, dim=0)
                offsite = (
                    offsite + self.offsite.transpose_irreps(offsite_rev)
                ) * scale
            else:
                on_re, on_im = onsite
                on_re_t, on_im_t = self.onsite.transpose_irreps(on_re, on_im)
                onsite = ((on_re + on_re_t) * scale, (on_im + on_im_t) * scale)
                off_re, off_im = offsite
                off_re_rev = gather_axis(off_re, rev, dim=0)
                off_im_rev = gather_axis(off_im, rev, dim=0)
                off_re_t, off_im_t = self.offsite.transpose_irreps(
                    off_re_rev, off_im_rev
                )
                offsite = (
                    (off_re + off_re_t) * scale,
                    (off_im + off_im_t) * scale,
                )

        out: dict[str, object] = {
            self.onsite_key: onsite,
            self.offsite_key: offsite,
            "pair_index": index,
        }
        if self.type_orbital_mask is not None:
            orbital_mask = self.type_orbital_mask[data["atomic_numbers"]]
            if self.spinful:
                orbital_mask = orbital_mask.repeat_interleave(2, dim=-1)
            out[self.mask_key] = orbital_mask
        if "pair_shifts" in data:
            out["pair_shifts"] = data["pair_shifts"]
        return out
