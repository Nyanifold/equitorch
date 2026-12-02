r"""对称多项式耦合基与显式次数、输出副本和权重段元数据。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
import torch

from .o3 import Irrep, Irreps
from .blocks import IrrepsLayout


@lru_cache(maxsize=64)
def _recursive_paths(inputs, degree, natural_intermediates=False):
    r"""按确定的不可约表示次序生成未约简、左结合的分量CG路径。
    """
    from e3nn import o3
    from .tensor_product import cg_couplings

    D = sum(2 * label[0] + 1 for label in inputs)
    if degree == 1:
        identity = torch.eye(D, dtype=torch.float64)
        result = []
        offset = 0
        for label in inputs:
            ir = Irrep(*label)
            result.append((label, identity[offset : offset + ir.dim]))
            offset += ir.dim
        return tuple(result)
    result = []
    for left_label, left in _recursive_paths(inputs, degree - 1, natural_intermediates):
        left_ir = Irrep(*left_label)
        offset = 0
        for right_label in inputs:
            right_ir = Irrep(*right_label)
            for output in cg_couplings(left_ir, right_ir):
                if natural_intermediates and (
                    output.l >= 12 or output.p != (-1) ** output.l
                ):
                    continue
                cg = o3.wigner_3j(
                    output.l, left_ir.l, right_ir.l, dtype=torch.float64
                ) * math.sqrt(output.dim)
                block = torch.einsum("jk,ijl->ikl", left.flatten(1), cg).reshape(
                    output.dim, *([D] * (degree - 1)), right_ir.dim
                )
                value = torch.zeros(output.dim, *([D] * degree), dtype=torch.float64)
                value[..., offset : offset + right_ir.dim] = block
                result.append(((output.l, output.p), value))
            offset += right_ir.dim
    result.sort(
        key=lambda item: (item[0][0], item[0][1] if item[0][1] is not None else 0)
    )
    return tuple(result)


@lru_cache(maxsize=128)
def _recursive_basis(inputs, degree, output):
    selected = [
        value
        for label, value in _recursive_paths(inputs, degree, degree == 4)
        if label == output
    ]
    D = sum(2 * label[0] + 1 for label in inputs)
    dim = 2 * output[0] + 1
    value = (
        torch.stack(selected, dim=-1).movedim(0, -2).numpy()
        if selected
        else np.zeros((*([D] * degree), dim, 1), dtype=np.float64)
    )
    value.setflags(write=False)
    return value


@lru_cache(maxsize=128)
def _coupling_basis(inputs, degree, output, keep):
    r"""缓存与执行dtype无关的float64耦合数学数据，不缓存执行模块。
    """
    import cuequivariance as cue

    family = "SO3" if inputs[0][1] is None else "O3"
    group = cue.SO3 if family == "SO3" else cue.O3
    src = cue.Irreps(
        group,
        [
            (1, group(degree_label) if p is None else group(degree_label, p))
            for degree_label, p in inputs
        ],
    )
    ir = group(output[0]) if output[1] is None else group(*output)
    if degree == 0:
        value = np.zeros((ir.dim, 1), dtype=np.float64)
        if output[0] == 0 and output[1] in (1, None):
            value[0, 0] = 1.0
    else:
        selection = (
            ir
            if keep is None
            else [
                group(degree_label) if p is None else group(degree_label, p)
                for degree_label, p in keep
            ]
        )
        try:
            basis = cue.reduced_symmetric_tensor_product_basis(
                src, degree, keep_ir=selection, layout=cue.ir_mul
            )
        except ValueError as error:
            if str(error) != "Expected at least one input":
                raise
            # The optimized current backend concatenates an empty selection for
            # some unreachable outputs. Ask its general symmetry solver instead:
            # obtain an actual empty representation, never infer zeros from an
            # arbitrary construction error. Errors from that solver propagate.
            basis = cue.reduced_symmetric_tensor_product_basis(
                src,
                degree,
                keep_ir=selection,
                layout=cue.ir_mul,
                _use_optimized_implementation=False,
            )
        pieces = basis.filter(keep=ir).segments
        value = (
            np.array(pieces[0], dtype=np.float64, copy=True)
            if pieces and pieces[0].shape[-1]
            else np.zeros(
                (*([src.dim] * degree), ir.dim, 0 if keep is not None else 1),
                dtype=np.float64,
            )
        )
    value.setflags(write=False)
    return value


@dataclass(frozen=True)
class ContractionSegment:
    r"""一个次数、输出副本的基及逻辑扁平权重坐标。

    数学定义为

    $$
    \begin{gathered}
    y_{kmc}^{(\nu)}=\sum_\alpha w_{k\nu\alpha c}\!\sum_{a_1\ldots a_\nu}U^{km,\nu\alpha}_{a_1\ldots a_\nu}\prod_{q=1}^\nu x_{a_qc}
    \end{gathered}
    $$

    Attributes:
        key: 检查点参数使用的次数与输出副本段名。
        degree: 多项式次数。
        output_irrep: 与通道独立的输出表示标签。
        output_copy: 输出块内副本索引。
        num_paths: 声明参数路径数，包含冗余递归路径。
        start: 逻辑扁平权重起始位置。
        stop: 逻辑权重半开区间终点。
        active: 原始耦合基是否包含非零系数。
        polynomial_active: 相同输入轴对称化后的基是否非零。
        normalization: 将原始基缩放到执行基的归一化系数。
    """

    key: str
    degree: int
    output_irrep: Irrep
    output_copy: int
    num_paths: int
    start: int
    stop: int
    active: bool
    polynomial_active: bool
    normalization: float


def symmetrize_coupling_basis(basis: torch.Tensor, degree: int) -> torch.Tensor:
    r"""将耦合系数投影到相同可交换输入的对称子空间。

    $$
     U_{\rm sym}=\frac{1}{\nu!}\sum_{\pi\in S_\nu}\operatorname{Permute}_{\pi}(U).
    $$

    Args:
        basis (torch.Tensor): nu 个等长输入轴，随后为输出分量与路径轴。
        degree (int): 输入因子数 nu，范围为 0 至 8。

    Returns:
        torch.Tensor: 同形状、同设备、同精度的系数，使用逐阶插入平均求全置换平均。
    """
    if isinstance(degree, bool) or not isinstance(degree, int) or not 0 <= degree <= 8:
        raise ValueError("Coupling degree must be an integer in 0..8")
    if basis.ndim != degree + 2 or len(set(basis.shape[:degree])) > 1:
        raise ValueError(
            "Coupling basis requires equal input axes then output/path axes"
        )
    value = basis
    # Successive insertion averages use k cosets of S_(k-1) in S_k, avoiding
    # enumeration of degree! permutations of a potentially large coefficient array.
    for size in range(2, degree + 1):
        symmetric = torch.zeros_like(value)
        for position in range(size):
            axes = list(range(value.ndim))
            axes.insert(position, axes.pop(size - 1))
            symmetric = symmetric + value.permute(axes)
        value = symmetric / size
    return value


def _polynomial_active(basis, degree):
    r"""对相同多项式输入轴作对称化后检查可达性。
    """
    raw = torch.from_numpy(basis.copy())
    symmetric = symmetrize_coupling_basis(raw, degree)
    return bool(symmetric.norm() > 1e-12 * raw.norm())


class ContractionPlan:
    r"""构建对称基与不可变的次数、输出副本权重切片。

    数学定义为

    $$
    \begin{gathered}
    y_{kmc}=\sum_{\nu\in\mathcal C_k}\sum_\alpha w_{k\nu\alpha c}\,U^{km,\nu\alpha}:x_c^{\otimes\nu}
    \end{gathered}
    $$

    Args:
        irreps_in (Irreps | str | typing.Iterable): 与通道独立的规范基础副本。
        irreps_out (Irreps | str | typing.Iterable): 包括不可达表示的完整输出存储。
        correlation (int | dict): 最大次数或逐输出标签次数字典，零选择对应输出的常数算子。
        channels (int): 独立通道数 C。
        basis_order (typing.Sequence[tuple[int, int | None]] | None): 定义耦合基顺序的输入块标签。
        basis_mode (str): per_irrep、joint 约简分量 CG 基或 recursive 未约简基。

    Attributes:
        segments: 次数优先、输出块及副本优先的坐标规范。
        weight_numel: 逻辑坐标数，包含冻结零基填充。
        active_irreps: 实际可达输出子空间，irreps_out 保留完整存储。
        input_permutation: 规范 (m,copy) 到基底顺序 (copy,m) 的索引。
        output_permutation: 后端 (copy,m) 到规范 (m,copy) 的索引。

    Note: 说明
        不可达段为非活跃段。正次数的逐表示与递归基保留一个零列，
        联合约简基省略零列。零次非平凡输出在全部模式均保留一个零列。
        内部非活跃坐标默认作为固定状态，来源参数的可训练性可通过权重表单独声明。
        四次 recursive 基在每次耦合及最终输出筛选 l<12 和 p=(-1)**l，
        SO(3) 无宇称四次段因而为零，一至三次段按各自规则生成。
    """

    def __init__(
        self,
        irreps_in,
        irreps_out,
        correlation,
        *,
        channels=1,
        basis_order=None,
        basis_mode="per_irrep",
    ):
        self.irreps_in, self.irreps_out = Irreps(irreps_in), Irreps(irreps_out)
        if not self.irreps_in or not self.irreps_out:
            raise ValueError("Contraction representations must be nonempty")
        if (
            len(
                {
                    ir.p is None
                    for _, ir in (*tuple(self.irreps_in), *tuple(self.irreps_out))
                }
            )
            != 1
        ):
            raise ValueError("Cannot mix SO(3) and O(3) labels in contraction")
        if self.irreps_in.has_parity != self.irreps_out.has_parity:
            raise ValueError("Contraction representation groups differ")
        if isinstance(channels, bool) or not isinstance(channels, int) or channels < 1:
            raise ValueError("channels must be positive integer")
        if basis_mode not in ("per_irrep", "joint", "recursive"):
            raise ValueError("Unknown coupling basis mode")
        self.channels, self.basis_mode = channels, basis_mode
        labels = tuple((ir.l, ir.p) for _, ir in self.irreps_in)
        self.basis_input_order = (
            labels
            if basis_order is None
            else tuple(tuple(label) for label in basis_order)
        )
        if len(set(self.basis_input_order)) != len(labels) or set(
            self.basis_input_order
        ) != set(labels):
            raise ValueError("basis_order must be a permutation of input blocks")
        out_labels = {str(ir): ir for _, ir in self.irreps_out}
        degrees = (
            {str(key): value for key, value in correlation.items()}
            if isinstance(correlation, dict)
            else {key: correlation for key in out_labels}
        )
        if set(degrees) != set(out_labels) or any(
            isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 8
            for value in degrees.values()
        ):
            raise ValueError("correlation must give every output a degree in 0..8")
        self.correlation = {out_labels[key]: value for key, value in degrees.items()}
        self.degrees = tuple(
            sorted(
                {
                    degree
                    for maximum in degrees.values()
                    for degree in ((0,) if maximum == 0 else range(1, maximum + 1))
                }
            )
        )
        input_layout = IrrepsLayout(self.irreps_in)
        lookup = {
            (block.irrep.l, block.irrep.p): block for block in input_layout.blocks
        }
        inputs = []
        permutation = []
        for label in self.basis_input_order:
            block = lookup[label]
            for copy in range(block.multiplicity):
                inputs.append(label)
                permutation.extend(
                    block.start + m * block.multiplicity + copy
                    for m in range(block.irrep.dim)
                )
        self.input_permutation = tuple(permutation)
        self.basis_inputs = tuple(inputs)
        self._bases = {}
        segments = []
        offset = 0
        reachable = set()
        keep = (
            tuple((ir.l, ir.p) for _, ir in self.irreps_out)
            if basis_mode == "joint"
            else None
        )
        for degree in self.degrees:
            for mu, ir in self.irreps_out:
                maximum = self.correlation[ir]
                if (degree == 0) != (maximum == 0) or degree > maximum:
                    continue
                basis = (
                    _recursive_basis(self.basis_inputs, degree, (ir.l, ir.p))
                    if basis_mode == "recursive" and degree > 0
                    else _coupling_basis(self.basis_inputs, degree, (ir.l, ir.p), keep)
                )
                paths = basis.shape[-1]
                active = bool(np.any(basis))
                polynomial_active = active and (
                    basis_mode != "recursive" or _polynomial_active(basis, degree)
                )
                if polynomial_active:
                    reachable.add(ir)
                for copy in range(mu):
                    key = f"d{degree}_{ir}_c{copy}"
                    segment = ContractionSegment(
                        key,
                        degree,
                        ir,
                        copy,
                        paths,
                        offset,
                        offset + paths * channels,
                        active,
                        polynomial_active,
                        1 / math.sqrt(float(np.square(basis).sum()) / ir.dim)
                        if active
                        else 1.0,
                    )
                    segments.append(segment)
                    offset = segment.stop
                    self._bases[key] = basis
        self.segments = tuple(segments)
        self.weight_numel = offset
        self.num_paths = offset // channels
        self.active_irreps = Irreps(
            [(mu, ir) for mu, ir in self.irreps_out if ir in reachable]
        )
        gather = []
        base = 0
        for mu, ir in self.irreps_out:
            for m in range(ir.dim):
                for copy in range(mu):
                    gather.append(base + copy * ir.dim + m)
            base += mu * ir.dim
        self.output_permutation = tuple(gather)
        self.trainable_indices = tuple(
            index
            for segment in segments
            if segment.active
            for index in range(segment.start, segment.stop)
        )
        self.frozen_indices = tuple(
            index
            for segment in segments
            if not segment.active
            for index in range(segment.start, segment.stop)
        )

    def basis(
        self, segment: ContractionSegment | str, *, normalized=False
    ) -> torch.Tensor:
        r"""返回新的 CPU float64 基底副本，保护缓存数学数据。"""
        key = segment if isinstance(segment, str) else segment.key
        value = torch.from_numpy(self._bases[key].copy())
        if normalized:
            record = next(item for item in self.segments if item.key == key)
            value = value * record.normalization
        return value

    def build_polynomial(self):
        r"""根据同一存储基底规范一次性构建全部执行描述符。"""
        import cuequivariance as cue

        C = self.channels
        D = self.irreps_in.dim
        operand = cue.SegmentedOperand(ndim=1, segments=[(C,)] * D)
        polys = []
        for degree in self.degrees:
            letters = "abcdefgh"[:degree]
            descriptor = cue.SegmentedTensorProduct.from_subscripts(
                "_".join(["w", *letters, "i"]) + "+" + letters + "iw"
            )
            for index in range(1, degree + 1):
                descriptor.add_segment(index, (D,))
            by_output = {
                (record.output_irrep, record.output_copy): record
                for record in self.segments
                if record.degree == degree
            }
            for mu, ir in self.irreps_out:
                for copy in range(mu):
                    record = by_output.get((ir, copy))
                    if record is None or record.num_paths == 0:
                        descriptor.add_segment(degree + 1, (ir.dim,))
                    else:
                        descriptor.add_path(
                            None, *(0,) * degree, None, c=self._bases[record.key]
                        )
            descriptor = descriptor.normalize_paths_for_operand(
                degree + 1
            ).flatten_coefficient_modes()
            descriptor = descriptor.append_modes_to_all_operands("u", {"u": C})
            poly = cue.SegmentedPolynomial(
                [descriptor.operands[0], operand],
                [descriptor.operands[-1]],
                [(cue.Operation([0] + [1] * degree + [2]), descriptor)],
            )
            polys.append(poly)
        result = (
            polys[0]
            if len(polys) == 1
            else cue.SegmentedPolynomial.stack(polys, [True, False, False])
        )
        if result.inputs[0].size != self.weight_numel:
            raise ValueError("Coupling schema and backend weight layout differ")
        return result
