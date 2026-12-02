r"""不可约表示直积的固定 CG 基变换与置换对称投影。

输入乘积坐标按因子顺序展平，各因子采用规范 (m,copy) 存储。构造时将
CG 变换、来源坐标置换及指定投影合为单一矩阵，前向通过一次矩阵乘法求值。
IrrepsFactorize 使用该固定矩阵的转置，将完整耦合坐标映射回乘积坐标。
"""

from __future__ import annotations

import itertools
import math

import torch
import torch.nn as nn

from ..irreps.o3 import Irrep, Irreps
from ..irreps.order import IrrepsOrderPlan


def _to_e3nn_irreps(irreps: Irreps):
    from e3nn import o3

    parts = []
    for mul, ir in irreps:
        if ir.p is None or ir.p == 1:
            suffix = "e"
        elif ir.p == -1:
            suffix = "o"
        else:
            raise ValueError(f"Bad parity {ir.p}")
        parts.append(f"{mul}x{ir.l}{suffix}")
    return o3.Irreps(" + ".join(parts))


def _one_hot_pairwise_matrix(tp, d1: int, d2: int, *, dtype=None) -> torch.Tensor:
    """用一热输入求 e3nn FullTensorProduct 的线性矩阵 C: (D_out, D1*D2)。"""
    dout = tp.irreps_out.dim
    if dtype is not None:
        # FullTP's generated buffers follow the process default at its own
        # construction. Casting them afterward cannot recover fp64 CG values.
        # Use the actual public path plan with explicitly typed Wigner-3j data.
        from e3nn import o3

        result = torch.zeros(dout, d1 * d2, dtype=dtype)
        first = tp.irreps_in1.slices()
        second = tp.irreps_in2.slices()
        output = tp.irreps_out.slices()
        for inst in tp.instructions:
            if inst.connection_mode != "uvuv" or inst.has_weight:
                raise ValueError(
                    "Explicit product basis expects unweighted FullTP uvuv paths"
                )
            mu1, ir1 = tp.irreps_in1[inst.i_in1]
            mu2, ir2 = tp.irreps_in2[inst.i_in2]
            _, ir3 = tp.irreps_out[inst.i_out]
            cg = o3.wigner_3j(ir1.l, ir2.l, ir3.l, dtype=dtype) * inst.path_weight
            for u in range(mu1):
                for v in range(mu2):
                    for i in range(ir1.dim):
                        for j in range(ir2.dim):
                            col = (
                                (first[inst.i_in1].start + u * ir1.dim + i) * d2
                                + second[inst.i_in2].start
                                + v * ir2.dim
                                + j
                            )
                            start = output[inst.i_out].start + (u * mu2 + v) * ir3.dim
                            result[start : start + ir3.dim, col] = cg[i, j]
        return result.to(torch.float64)
    cols = []
    with torch.no_grad():
        for i in range(d1):
            for j in range(d2):
                a = torch.zeros(d1, dtype=dtype)
                b = torch.zeros(d2, dtype=dtype)
                a[i] = 1.0
                b[j] = 1.0
                cols.append(tp(a, b))
    C = torch.stack(cols, dim=1).to(torch.float64)  # [Dout, D1*D2]
    # CG 基应为正交矩阵；fp64 下断言
    identity = torch.eye(d1 * d2, dtype=torch.float64)
    assert torch.allclose(C.T @ C, identity, atol=1e-4), "pairwise CG matrix not orthogonal"
    return C


def _normalize_symmetry(symmetry: str):
    """解析 sym / alt / [2,1]。"""
    if symmetry is None:
        return None
    if isinstance(symmetry, str):
        s = symmetry.strip().lower()
        if s in ("sym", "symmetric", "s"):
            return "sym"
        if s in ("alt", "antisymmetric", "a", "anti"):
            return "alt"
    if isinstance(symmetry, (list, tuple)) and list(symmetry) == [2, 1]:
        return [2, 1]
    raise ValueError(f"unsupported symmetry: {symmetry}")


def _permutation_matrices(k: int, d: int) -> list[torch.Tensor]:
    """构造 k 个 d 维因子的 lexicographic product basis 上的置换矩阵。"""
    D = d**k
    idx = torch.arange(D)
    # 每个基向量对应的多指标 (m1, ..., mk)，mi ∈ [0,d)
    multi = torch.stack([(idx // (d ** (k - 1 - t))) % d for t in range(k)], dim=1)
    mats = []
    for sigma in itertools.permutations(range(k)):
        P = torch.zeros(D, D)
        # 新指标 = 旧指标按 sigma 重排：new[t] = old[sigma[t]]
        new_idx = torch.zeros(D, dtype=torch.long)
        pow = torch.tensor([d ** (k - 1 - t) for t in range(k)], dtype=torch.long)
        for t in range(k):
            new_idx += multi[:, sigma[t]] * pow[t]
        P[new_idx, idx] = 1.0
        mats.append((sigma, P))
    return mats


def _symmetry_characters(k: int, symmetry):
    """返回 {sigma: character} 与 permutation irrep 维数。"""
    if symmetry == "sym":
        return {
            sigma: 1.0
            for sigma, _ in [(p, None) for p in itertools.permutations(range(k))]
        }, 1
    if symmetry == "alt":

        def sign(sigma):
            s = 1
            for i in range(k):
                for j in range(i + 1, k):
                    if sigma[i] > sigma[j]:
                        s *= -1
            return s

        return {
            sigma: float(sign(sigma)) for sigma in itertools.permutations(range(k))
        }, 1
    if symmetry == [2, 1]:
        assert k == 3

        def cycle_type(sigma):
            # 简化：对 k=3 分类
            if sigma == (0, 1, 2):
                return (1, 1, 1)
            if sigma in [(0, 2, 1), (1, 0, 2), (2, 1, 0)]:
                return (2, 1)
            return (3,)

        chi = {(1, 1, 1): 2.0, (2, 1): 0.0, (3,): -1.0}
        return {
            sigma: chi[cycle_type(sigma)] for sigma in itertools.permutations(range(k))
        }, 2
    raise ValueError


class IrrepsProduct(nn.Module):
    r"""多个 Irreps（或 Irrep）的直积分解与正交基变换。

    每个因子是一个 `Irreps`（或 `Irrep`）。若因子是 `Irreps`，其
    语义是该因子自身的直和；`IrrepsProduct(A, B)` 计算
    `(⊕_i A_i) ⊗ (⊕_j B_j)`。

    `symmetry` 仅当所有因子为同一单个 Irrep 时有效：
    `"sym"`（对称）、`"alt"`（反对称）、`[2,1]`（S3 标准二维
    表示，仅 3 因子）。

    完整CG矩阵$C$映射两个正交基，满足$C^{\mathsf T}C=CC^{\mathsf T}=I$。
    对称子空间的列基$Q$满足$Q^{\mathsf T}Q=I$，因此$P=QQ^{\mathsf T}$为
    正交投影，$P^{\mathsf T}=P^2=P$。构造时将$C$与$P$合成为固定矩阵。
    前向以一次矩阵乘法将完整 product 坐标映射为完整 irreps 坐标。

    数学定义为

    $$
    \begin{gathered}
    M=CQQ^{\mathsf T},\qquad y=Mx
    \end{gathered}
    $$

    完整空间取P=I和M=C，前向一次矩阵乘。

    Args:
        *factors (Irrep | Irreps | typing.Sequence[Irrep | Irreps]): 按顺序耦合的 Irrep 或 Irreps 因子。每个因子使用 规范
            (m,基础副本) 存储；product 轴按因子顺序作 字典序 展平。
        symmetry (str | list[int] | tuple[int, ...] | None): 对称类型；None 表示完整直积空间。
        channeled: 布尔存储声明。True 保留独立末尾通道轴，宽度 C 可变；
            False 的最后一轴固定为 product/coupled 分量轴，不依据输入 rank 推断。
        dtype (torch.dtype | None): 显式 CG 构造精度。None 保留实际默认精度 FullTP 的求值结果；
            float64 直接构造双精度系数，避免先 fp32 舍入再提升。

    Attributes:
        irreps_out: 完整输出存储空间的不可约分解。对称投影后仍保留完整
            耦合基坐标；同一 irrep 的多个副本之间可能相关。
        active_irreps: 对称子空间的抽象不可约分解，不是输出切片布局。
        to_irreps: `(D_ir, D_prod)` 固定矩阵，包含 CG 基变换与对称投影。
        from_irreps: to_irreps 的转置视图，将完整耦合坐标映射回直积坐标。
        symmetry_dim: symmetry 子空间维数（无 symmetry 时 = D_prod）。
        factor_order_plans: 每个因子的实际 FullTP 副本优先 来源块序计划。
        output_order_plan: FullTP 实际输出块序到 规范 耦合基的共享计划。
        product_input_order: 因子 Kronecker 空间的固定 规范 分量索引。
        product_dim: 固定 product 分量长度，forward 禁止 长度为一的 广播。
    """

    def __init__(self, *factors, symmetry=None, channeled: bool = False, dtype=None):
        super().__init__()
        if not isinstance(channeled, bool):
            raise TypeError("channeled must declare a boolean storage mode")
        symmetry = _normalize_symmetry(symmetry)
        self.symmetry = symmetry
        self.channeled = channeled
        target_dtype = torch.get_default_dtype() if dtype is None else dtype

        if len(factors) == 1 and isinstance(factors[0], (list, tuple)):
            factors = tuple(factors[0])
        if len(factors) == 0:
            raise ValueError("need at least one factor")

        normalized = []
        for fac in factors:
            if isinstance(fac, Irrep):
                normalized.append(Irreps([(1, fac)]))
            elif isinstance(fac, Irreps):
                normalized.append(fac)
            else:
                raise TypeError(f"unsupported factor type: {type(fac)}")
        self.factors = tuple(normalized)
        if any(fac.has_parity != self.factors[0].has_parity for fac in self.factors):
            raise ValueError("Cannot mix SO(3) and O(3) factors")

        from e3nn import o3

        cur_e3 = o3.Irreps("1x0e")
        U_full = torch.eye(1, dtype=torch.float64)
        for fac in self.factors:
            fac_e3 = _to_e3nn_irreps(fac)
            tp = o3.FullTensorProduct(cur_e3, fac_e3)
            if dtype is not None:
                tp = tp.to(dtype=dtype)
            d_cur = cur_e3.dim
            d_fac = fac_e3.dim
            C = _one_hot_pairwise_matrix(tp, d_cur, d_fac, dtype=dtype)
            U_full = C @ torch.kron(U_full, torch.eye(d_fac))
            cur_e3 = tp.irreps_out

        self.factor_order_plans = tuple(
            IrrepsOrderPlan(factor, storage="mul_ir") for factor in self.factors
        )
        self.output_order_plan = IrrepsOrderPlan(
            [(mul, Irrep(ir.l, ir.p if self.factors[0].has_parity else None))
             for mul, ir in cur_e3],
            storage="mul_ir",
        )
        irreps_full = self.output_order_plan.canonical_irreps
        self.product_dim = math.prod(factor.dim for factor in self.factors)
        product_order = torch.arange(self.product_dim).reshape(
            *(factor.dim for factor in self.factors)
        )
        for axis, plan in enumerate(self.factor_order_plans):
            product_order = product_order.index_select(
                axis, torch.tensor(plan.to_canonical, dtype=torch.long)
            )
        self.product_input_order = tuple(product_order.flatten().tolist())
        # Both fixed permutations are absorbed once: inputs are canonical
        # (m,copy), while FullTP's factor/output coordinates are (copy,m).
        U_full = U_full[list(self.output_order_plan.to_canonical)]
        U_full = U_full[:, list(self.product_input_order)]

        if symmetry is None:
            self.symmetry_dim = self.product_dim
            U64 = U_full
            transform = U_full
        else:
            embedding = self._build_symmetry_embedding(symmetry)
            self.symmetry_dim = embedding.shape[1]
            U64 = U_full @ embedding
            transform = U64 @ embedding.T
        self.register_buffer("to_irreps", transform.to(target_dtype))

        # 由子空间基各块秩推导 active_irreps，保留 fp64 构造精度。
        U = U64
        parts = []
        off = 0
        for mul, ir in irreps_full:
            d = ir.dim
            blk = U[off : off + mul * d, :].to(torch.float64)
            off += mul * d
            rank = int((torch.linalg.svdvals(blk) > 0.5).sum().item())
            if rank == 0:
                continue
            if rank % d != 0:
                raise RuntimeError(f"bad block rank {rank} for irrep {ir}")
            parts.append((rank // d, ir))
        # forward returns D_ir rows in the complete coupled basis. Reporting
        # only the active rank as its type made irreps_out.dim disagree with
        # the actual tensor, especially for sym/alt/[2,1] projections.
        self.irreps_out = irreps_full
        self.active_irreps = Irreps(parts)

    def _build_symmetry_embedding(self, symmetry):
        blocks = []
        for fac in self.factors:
            if len(list(fac)) != 1:
                raise ValueError("symmetry requires each factor be a single Irrep")
            mul, ir = list(fac)[0]
            if mul != 1:
                raise ValueError("symmetry requires each factor mul=1")
            blocks.append(ir)
        if len(set(str(ir) for ir in blocks)) != 1:
            raise ValueError("symmetry requires all factors identical")
        k = len(blocks)
        d = blocks[0].dim
        if symmetry == [2, 1] and k != 3:
            raise ValueError("[2,1] symmetry requires exactly 3 factors")

        D = d**k
        mats = _permutation_matrices(k, d)
        chars, dim_rep = _symmetry_characters(k, symmetry)

        # 投影算子、SVD 均在 fp64 空间计算；结果再回默认 dtype 注册。
        dtype64 = torch.float64
        P = torch.zeros(D, D, dtype=dtype64)
        for sigma, M in mats:
            P += chars[sigma] * M.to(dtype64)
        P *= dim_rep / math.factorial(k)

        S = torch.linalg.svdvals(P)
        rank = int((S > 0.5).sum().item())
        U_s, _, _ = torch.linalg.svd(P)
        return U_s[:, :rank]  # [D, D_sym]，fp64

    def forward(self, x_product: torch.Tensor) -> torch.Tensor:
        r"""以一次矩阵乘法将直积基映射到完整不可约表示基。

        Args:
            x_product: 直积坐标，形状为 (...,D_prod) 或 (...,D_prod,C)。

        Returns:
            完整耦合坐标，形状为 (...,D_ir) 或 (...,D_ir,C)。
            指定的对称投影已吸收入固定矩阵。
        """
        self._validate_shape(x_product, self.product_dim, "product")
        if self.channeled:
            return torch.matmul(self.to_irreps, x_product)
        return torch.matmul(x_product, self.from_irreps)

    @property
    def from_irreps(self) -> torch.Tensor:
        """返回完整耦合基到直积基的固定转置视图。"""
        return self.to_irreps.T

    def _validate_shape(self, value, dimension, name):
        axis = -2 if self.channeled else -1
        if value.ndim < -axis or value.shape[axis] != dimension:
            suffix = f"({dimension},C)" if self.channeled else f"({dimension},)"
            raise ValueError(f"{name} input must have declared trailing shape {suffix}")

    def extra_repr(self) -> str:
        return (
            f"factors={[str(f) for f in self.factors]} -> "
            f"{self.irreps_out}, symmetry={self.symmetry}"
        )


class IrrepsFactorize(IrrepsProduct):
    r"""`IrrepsProduct` 固定变换的转置映射。

    构造同样接收 `symmetry`，将对称子空间投影吸收入固定矩阵，
    前向以一次矩阵乘法将完整 irreps 坐标映射回 product 坐标。

    $C$为完整正交CG矩阵，$Q$为所选子空间的正交列基。由
    $C^{\mathsf T}C=I$和$Q^{\mathsf T}Q=I$定义$M=CQQ^{\mathsf T}$，再取转置作用

    $$
    \begin{gathered}
    x=M^{\mathsf T}y,\qquad M=CQQ^{\mathsf T}
    \end{gathered}
    $$

    M与IrrepsProduct保存的矩阵对应。两个往返分别为
    $M^{\mathsf T}M=QQ^{\mathsf T}$和$MM^{\mathsf T}=CQQ^{\mathsf T}C^{\mathsf T}$，
    即所选子空间在乘积坐标与耦合坐标中的正交投影。

    Args:
        *factors (Irrep | Irreps): 按顺序声明的 Irrep 或 Irreps 因子。
        symmetry (str | list[int] | tuple[int, ...] | None): None、sym、alt 或 [2,1]，含义与 IrrepsProduct 相同。
        channeled: True 为 (...,D,C) 存储，False 为 (...,D) 存储。
        dtype (torch.dtype | None): 固定 CG 系数与投影矩阵的构造精度。

    Shape:
        (...,D_ir) 映射为 (...,D_prod)，或保留独立末尾通道轴 C。
        完整空间中的往返为恒等映射，指定子空间时往返为对应投影。
    """

    def __init__(self, *factors, symmetry=None, channeled: bool = False, dtype=None):
        super().__init__(*factors, symmetry=symmetry, channeled=channeled, dtype=dtype)

    def forward(self, x_irreps: torch.Tensor) -> torch.Tensor:
        r"""以一次矩阵乘法将完整不可约表示基映射回直积基。

        Args:
            x_irreps: 完整耦合坐标，形状为 (...,D_ir) 或 (...,D_ir,C)。

        Returns:
            直积坐标，形状为 (...,D_prod) 或 (...,D_prod,C)。
            指定的对称投影已吸收入固定矩阵。
        """
        self._validate_shape(x_irreps, self.irreps_out.dim, "irreps")
        if self.channeled:
            return torch.matmul(self.from_irreps, x_irreps)
        return torch.matmul(x_irreps, self.to_irreps)
