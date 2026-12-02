"""使用显式系数基的固定对称二阶张量重建。"""

import torch
from torch import nn
from ...irreps import Irrep, Irreps
from ...core.irreps_product import IrrepsFactorize
from ...core.rotation import representation_from_matrix
from ...core._indexing import gather_axis


def _cyclic_coefficient_basis():
    reps = Irreps(2)
    rotation = torch.tensor(
        [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
        dtype=torch.float64,
        device="cpu",
    )
    packed = representation_from_matrix(reps, rotation[None])[0]
    blocks = []
    offset = 0
    for _, ir in reps:
        blocks.append(packed[offset : offset + ir.dim**2].reshape(ir.dim, ir.dim))
        offset += ir.dim**2
    return torch.block_diag(*blocks)


class SymmetricTensorReadout(nn.Module):
    r"""由标量与四极矩块恢复笛卡尔对称张量。

    数学定义为

    $$
    \begin{gathered}
    T_{ij}=\frac{s}{\sqrt3}\delta_{ij}+\sum_{m=-2}^2 C^{(2m)}_{ij}q_m
    \end{gathered}
    $$

    输入按 l=0/1/2 排列，l=1 系数被结构性屏蔽。笛卡尔轴及 native/cyclic 系数基由构造参数确定。

    Args:
        coefficient_basis (str): native 球面系数或原始 EquiformerV3 输出头的 cyclic 系数基。
        execution (str): factorized 应用 IrrepsFactorize 与固定笛卡尔索引计划，
            matrix 在构造时合并这些固定映射。
        dtype (torch.dtype | None): 固定恢复精度，默认采用当前构造精度。

    Shape: 形状
        按 l=0/1/2 排列的 (...,9) 系数生成扁平笛卡尔 (...,9)，l=1 输入结构性
        忽略。标量系数为 trace/sqrt(3)，恢复映射为固定常量。
    """

    def __init__(
        self, *, coefficient_basis="native", execution="factorized", dtype=None
    ):
        super().__init__()
        if coefficient_basis not in ("native", "cyclic") or execution not in (
            "matrix",
            "factorized",
        ):
            raise ValueError("Declare tensor coefficient basis and execution")
        self.coefficient_basis, self.execution = coefficient_basis, execution
        dtype = torch.get_default_dtype() if dtype is None else dtype
        self.register_buffer(
            "cartesian_index",
            torch.tensor([i * 3 + j for i in (2, 0, 1) for j in (2, 0, 1)]),
            persistent=False,
        )
        self.register_buffer(
            "symmetric_mask",
            torch.tensor([1, 0, 0, 0, 1, 1, 1, 1, 1], dtype=dtype),
            persistent=False,
        )
        basis = _cyclic_coefficient_basis()
        self.register_buffer("cyclic_basis", basis, persistent=False)
        if execution == "factorized":
            self.factorize = IrrepsFactorize(
                Irrep(1, 1), Irrep(1, 1), symmetry="sym", dtype=dtype
            )
            self.register_buffer("matrix", None)
        else:
            # Generate with true fp64 coefficients before rounding once into
            # the requested constructor precision, never a global-dtype switch.
            factor = IrrepsFactorize(
                Irrep(1, 1), Irrep(1, 1), symmetry="sym", dtype=torch.float64
            )
            matrix = factor(torch.eye(9, dtype=torch.float64)).index_select(
                -1, self.cartesian_index
            )
            if coefficient_basis == "cyclic":
                matrix = basis @ matrix
            matrix[1:4] = 0
            matrix = torch.where(matrix.abs() < 1e-12, 0.0, matrix)
            self.register_buffer("matrix", matrix.to(dtype))
            self.factorize = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # This basis is mathematical metadata, unlike actual checkpoint CG
        # tables. Keep a true fp64 plan through fp32 -> fp64 module moves.
        self.cyclic_basis = _cyclic_coefficient_basis().to(self.cyclic_basis.device)
        return self

    @property
    def compute_dtype(self):
        r"""返回实际恢复精度，显式模块迁移时同步维护。"""
        return (
            self.matrix.dtype
            if self.matrix is not None
            else self.factorize.to_irreps.dtype
        )

    def forward(self, coefficients):
        r"""将固定映射应用于声明的系数基。

        Args:
            coefficients (torch.Tensor): (...,9) 张量，矩阵执行要求固定矩阵精度，
                分解执行采用 compute_dtype。

        Returns:
            torch.Tensor: 扁平对称笛卡尔张量 (...,9)。
        """
        if coefficients.shape[-1] != 9:
            raise ValueError(
                "Rank-two reconstruction requires full l=0/1/2 storage (...,9)"
            )
        if self.execution == "matrix":
            return coefficients @ self.matrix
        value = coefficients.to(self.compute_dtype) * self.symmetric_mask
        if self.coefficient_basis == "cyclic":
            value = value @ self.cyclic_basis.to(value)
        return gather_axis(self.factorize(value), self.cartesian_index, dim=-1)

    def parts(self, scalar, quadrupole):
        r"""按固定计算精度恢复标量与四极矩部分。

        Args:
            scalar (torch.Tensor): (...,1) 标量系数，等于 trace/sqrt(3)。
            quadrupole (torch.Tensor): (...,5) 无迹对称系数。

        Returns:
            torch.Tensor: 扁平笛卡尔张量 (...,9)。
        """
        if (
            scalar.shape[:-1] != quadrupole.shape[:-1]
            or scalar.shape[-1] != 1
            or quadrupole.shape[-1] != 5
        ):
            raise ValueError("Scalar/quadrupole batch axes must match")
        value = torch.cat(
            (scalar, scalar.new_zeros(*scalar.shape[:-1], 3), quadrupole), -1
        )
        return self(value.to(self.compute_dtype))


class Rank2TensorReadout(nn.Module):
    r"""通用二阶张量块读出：逐表示线性投影 + 逆 CG 直积展开 + 轴重排与对称化。

    统一覆盖笛卡尔二阶张量（极化率、介电张量、应力、Born 有效电荷、原子对 Hessian）
    以及单块轨道矩阵展开。

    Args:
        irreps_in (Irreps | ChanneledIrreps | str | tuple): 输入表示。
        irreps_left (Irreps | str): 行轴表示 $V_A$。
        irreps_right (Irreps | str | None): 列轴表示 $V_B$，缺省等于 `irreps_left`。
        symmetry (str | None): `None`、`"sym"`（对称）或 `"alt"`（反对称）。
        axis_order (str): `"native"`、`"copy_major"` 或 `"cartesian"`（仅 3D 向量轴）。
        internal_weights (bool): 是否持有内部线性权重。
        bias (bool): 内部权重模式下是否启用标量偏置。
        dtype (torch.dtype | None): 构造精度。

    Shape:
        - Input: `(..., flat_dim_in)`
        - Output: `(..., D_left, D_right)`
    """

    def __init__(
        self,
        irreps_in,
        irreps_left,
        irreps_right=None,
        *,
        symmetry: str | None = None,
        axis_order: str = "native",
        internal_weights: bool = True,
        bias: bool = False,
        dtype=None,
    ):
        super().__init__()
        from ...irreps import ChanneledIrreps
        from ...irreps.layout import TransposeIrrepsLayout
        from ...core import PerIrrepLinear

        if symmetry not in (None, "sym", "alt"):
            raise ValueError("symmetry must be None, 'sym', or 'alt'")
        if axis_order not in ("native", "copy_major", "cartesian"):
            raise ValueError("axis_order must be 'native', 'copy_major', or 'cartesian'")

        left = (
            Irreps([(1, irreps_left)])
            if isinstance(irreps_left, Irrep)
            else Irreps(irreps_left)
        )
        right = (
            left
            if irreps_right is None
            else (
                Irreps([(1, irreps_right)])
                if isinstance(irreps_right, Irrep)
                else Irreps(irreps_right)
            )
        )
        if symmetry is not None and left != right:
            raise ValueError("Symmetric/antisymmetric rank-2 readout requires left == right")
        if axis_order == "cartesian" and (left.dim != 3 or right.dim != 3):
            raise ValueError("axis_order='cartesian' requires 3D vector irreps")

        self.factors = (left, right)
        self.symmetry = symmetry
        self.axis_order = axis_order
        target_dtype = torch.get_default_dtype() if dtype is None else dtype
        self.factorize = IrrepsFactorize(left, right, dtype=torch.float64).to(
            dtype=target_dtype
        )
        self.linear = PerIrrepLinear(
            irreps_in,
            ChanneledIrreps(self.factorize.irreps_out, 1),
            bias=bias and internal_weights,
            internal_weights=internal_weights,
        ).to(dtype=target_dtype)
        if axis_order == "copy_major":
            self._orders = nn.ModuleList(
                TransposeIrrepsLayout(factor) for factor in self.factors
            )
            self.register_buffer("_row_index", self._orders[0].to_source_index)
            self.register_buffer("_col_index", self._orders[1].to_source_index)
        elif axis_order == "cartesian":
            # equitorch native 1o order is (y, z, x) -> cartesian (x, y, z) is [2, 0, 1]
            idx = torch.tensor([2, 0, 1], dtype=torch.long)
            self.register_buffer("_row_index", idx)
            self.register_buffer("_col_index", idx.clone())
        else:
            self.register_buffer("_row_index", None)
            self.register_buffer("_col_index", None)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if hasattr(self, "linear") and self.linear.weights is not None:
            ref = self.linear.weights
            self.factorize = IrrepsFactorize(*self.factors, dtype=torch.float64).to(
                device=ref.device, dtype=ref.dtype
            )
        return self

    def forward(self, x: torch.Tensor, weight: torch.Tensor | None = None) -> torch.Tensor:
        """投影到耦合表示并展开为 `(..., D_left, D_right)` 二阶张量。"""
        y = self.linear(x, weight=weight)
        matrix = self.factorize(y).unflatten(-1, (self.factors[0].dim, self.factors[1].dim))
        if self._row_index is not None:
            matrix = matrix.index_select(-2, self._row_index)
        if self._col_index is not None:
            matrix = matrix.index_select(-1, self._col_index)
        if self.symmetry == "sym":
            matrix = 0.5 * (matrix + matrix.transpose(-1, -2))
        elif self.symmetry == "alt":
            matrix = 0.5 * (matrix - matrix.transpose(-1, -2))
        return matrix


class PairMatrixReadout(nn.Module):
    r"""图上节点对角块 `(N, d, d)` 与有向边块 `(E, d, d)` 的通用二阶矩阵读出。

    可选按 `pair_reverse` 执行实对称或 Hermitian 对称化、按原子类型屏蔽有效槽位，
    以及在非周期场景下直接组装同型稠密矩阵 `(N, N, d, d)`。

    Args:
        onsite (Rank2TensorReadout): 节点对角块读出模块。
        offsite (Rank2TensorReadout): 有向边/pair 块读出模块。
        pair_symmetry (str | None): `None`、`"symmetric"` 或 `"hermitian"`。
        type_slot_mask (torch.Tensor | None): 可选 `bool[max_z + 1, d]` 节点槽位掩码。
        assemble_dense (bool): 是否同时组装同型 `(N, N, d, d)` 矩阵。
    """

    def __init__(
        self,
        onsite: Rank2TensorReadout,
        offsite: Rank2TensorReadout,
        *,
        pair_symmetry: str | None = None,
        type_slot_mask: torch.Tensor | None = None,
        assemble_dense: bool = False,
    ):
        super().__init__()
        if pair_symmetry not in (None, "symmetric", "hermitian"):
            raise ValueError("pair_symmetry must be None, 'symmetric', or 'hermitian'")
        if onsite.factors != offsite.factors or onsite.factors[0].dim != onsite.factors[1].dim:
            raise ValueError("PairMatrixReadout requires matching square onsite/offsite factors")
        self.onsite = onsite
        self.offsite = offsite
        self.pair_symmetry = pair_symmetry
        self.assemble_dense = assemble_dense
        if type_slot_mask is not None:
            mask = torch.as_tensor(type_slot_mask, dtype=torch.bool)
            if mask.ndim != 2 or mask.shape[1] != onsite.factors[0].dim:
                raise ValueError("type_slot_mask must have shape (max_z+1, d)")
            self.register_buffer("type_slot_mask", mask)
        else:
            self.register_buffer("type_slot_mask", None)

    def forward(
        self,
        nodes: torch.Tensor,
        pairs: torch.Tensor,
        data: dict[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """计算对角块与非对角块，按声明执行配对对称化、掩码与稠密组装。"""
        onsite = self.onsite(nodes)
        offsite = self.offsite(pairs)

        if self.pair_symmetry == "symmetric":
            onsite = 0.5 * (onsite + onsite.transpose(-1, -2))
            offsite = 0.5 * (offsite + offsite[data["pair_reverse"]].transpose(-1, -2))
        elif self.pair_symmetry == "hermitian":
            onsite = 0.5 * (onsite + onsite.mH)
            offsite = 0.5 * (offsite + offsite[data["pair_reverse"]].mH)

        index = data["pair_index"]
        if self.type_slot_mask is not None:
            mask = self.type_slot_mask[data["atomic_numbers"]]
            onsite = onsite * (mask[:, :, None] & mask[:, None, :])
            offsite = offsite * (mask[index[1], :, None] & mask[index[0], None, :])

        out: dict[str, torch.Tensor] = {
            "onsite_blocks": onsite,
            "offsite_blocks": offsite,
            "pair_index": index,
        }
        if "pair_shifts" in data:
            out["pair_shifts"] = data["pair_shifts"]
        if self.assemble_dense:
            n = onsite.shape[0]
            d = onsite.shape[1]
            dense = onsite.new_zeros((n, n, d, d))
            diag = torch.arange(n, device=onsite.device)
            dense[diag, diag] = onsite
            dense[index[1], index[0]] = offsite
            out["dense_matrix"] = dense
        return out
