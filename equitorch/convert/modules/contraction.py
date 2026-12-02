r"""按输入坐标、交换对称性和参数零空间转换多项式耦合基。
"""

from __future__ import annotations

from collections import Counter
import torch
from ...irreps.contraction import symmetrize_coupling_basis
from ...core._indexing import gather_axis


def _symmetric_matrix(basis, degree):
    r"""对同一可交换输入的系数轴做对称平均，再展平为系数矩阵。
    """
    return symmetrize_coupling_basis(basis, degree).flatten(0, -2)


class CouplingBasisTransform:
    r"""求解同维实多项式耦合基之间的可逆参数映射。

    先对前degree个相同输入轴对称平均，再展平其余系数轴得到B_s、B_t。
    实际求解包括可观测部分和两端右数值零空间，伪逆及数值零空间均按共同奇异值阈值截断

    $$
     A=B_t^+B_s+V_{t,0}V_{s,0}^{\mathsf T},\qquad B_tA=B_s.
    $$

    构造在CPU FP64以分离系数快照执行SVD。路径数和多项式数值秩分别核对，
    完整映射需满足系数残差，且其最小奇异值大于max(atol,rtol*最大奇异值)。

    Args:
        source_basis (torch.Tensor): 实来源系数，degree个等长输入轴后为输出分量及来源路径轴。
        target_basis (torch.Tensor): 相同形状的目标系数，末轴为目标路径。
        degree (int): 同一输入因子数，0至8。
        atol (float): 系数残差与数值秩的绝对预算。
        rtol (float): 相对残差与奇异值阈值。

    Attributes:
        matrix: CPU FP64的(P,P)实际权重映射。
        rank: 两端共同的数值多项式秩。
        residual_l2: B_t@matrix-B_s的Frobenius范数。
        condition_number: 完整参数映射的最大/最小奇异值比。

    Note:
        输入/输出分量轴为正长度，路径P可为零。空路径使用空映射、rank=0、
        residual_l2=0和condition_number=1。系数基的AD在构造时分离，权重求值保留AD。
    """

    def __init__(self, source_basis, target_basis, *, degree, atol=1e-11, rtol=1e-10):
        if (
            isinstance(degree, bool)
            or not isinstance(degree, int)
            or not 0 <= degree <= 8
        ):
            raise ValueError("Coupling degree must be an integer in 0..8")
        if source_basis.ndim != degree + 2 or target_basis.ndim != degree + 2:
            raise ValueError("Coupling basis must declare input/output/path axes")
        if source_basis.shape != target_basis.shape or any(
            size < 1 for size in source_basis.shape[:-1]
        ):
            raise ValueError("Coupling basis coefficient/parameter dimensions differ")
        if (
            not torch.isfinite(source_basis).all()
            or not torch.isfinite(target_basis).all()
        ):
            raise ValueError("Coupling basis must be finite")
        source = _symmetric_matrix(source_basis.detach().cpu().double(), degree)
        target = _symmetric_matrix(target_basis.detach().cpu().double(), degree)
        if source.shape != target.shape:
            raise ValueError("Coupling basis coefficient/parameter dimensions differ")
        if source.shape[-1] == 0:
            self.matrix = source.new_empty(0, 0)
            self.rank = 0
            self.residual_l2 = 0.0
            self.condition_number = 1.0
            return
        us, ss, vs = torch.linalg.svd(
            source, full_matrices=source.shape[0] < source.shape[1]
        )
        ut, st, vt = torch.linalg.svd(
            target, full_matrices=target.shape[0] < target.shape[1]
        )
        cutoff = max(atol, rtol * max(ss.max().item(), st.max().item()))
        rank_source = int((ss > cutoff).sum())
        rank_target = int((st > cutoff).sum())
        if rank_source != rank_target:
            raise ValueError("Coupling polynomial ranks differ")
        rank = rank_target
        P = source.shape[-1]
        matrix = (
            (vt[:rank].T / st[:rank]) @ ut[:, :rank].T @ source
            if rank
            else source.new_zeros(P, P)
        )
        if rank < P:
            # SVD's right nullspace coordinates carry the declared unobservable
            # source parameters, retaining a bijection on all P coordinates.
            matrix = matrix + vt[rank:].T @ vs[rank:]
        error = torch.linalg.vector_norm(target @ matrix - source)
        scale = torch.linalg.vector_norm(source)
        if not torch.isfinite(error) or error > atol + rtol * scale:
            raise ValueError("Source basis is outside target polynomial coupling space")
        singular = torch.linalg.svdvals(matrix)
        if singular[-1] <= max(atol, rtol * singular[0]):
            raise ValueError("Coupling parameter map is not invertible")
        self.matrix = matrix
        self.rank = rank
        self.residual_l2 = error.item()
        self.condition_number = (singular[0] / singular[-1]).item()

    def __call__(self, weights):
        r"""沿显式路径轴应用构造时确定的矩阵。

        Args:
            weights (torch.Tensor): 形状(...,P,C)的来源权重，前导轴独立保留。

        Returns:
            torch.Tensor: 相同形状的目标权重，矩阵按其dtype/device转换后求值。
        """
        if weights.ndim < 2 or weights.shape[-2] != self.matrix.shape[-1]:
            raise ValueError("Coupling parameter path dimension mismatch")
        return torch.einsum("qp,...pc->...qc", self.matrix.to(weights), weights)


class MaceContractionConversionPlan(CouplingBasisTransform):
    r"""读取实际MACE U系数与输入坐标后求解一个目标段的基变换。

    来源coupling_irreps按原始term展开(l,p,copy,m)，目标plan.basis_inputs确定
    相同坐标集合的目标序。每个输入系数轴按该排列重排，输出m轴放到路径轴前，
    再与目标normalized=True的实际段基比较。

    Args:
        contraction (nn.Module): 具有实际U_tensors与coupling_irreps的来源MACE Contraction。
        target (nn.Module): 提供plan的目标SymmetricContraction。
        segment (ContractionSegment): 本次数、输出标签及副本的目标段。

    Note:
        来源U的dtype为FP64时预算为atol=1e-11、rtol=1e-10，其他精度为1e-6、1e-5。
        权重调用遵循CouplingBasisTransform的(...,P,C)形状。
    """

    def __init__(self, contraction, target, segment):
        degree = segment.degree
        original = contraction.U_tensors(degree)
        out = segment.output_irrep
        source_coordinates = []
        counts = Counter()
        for mul, ir in contraction.coupling_irreps:
            label = (ir.l, ir.p)
            for copy in range(mul):
                source_coordinates.extend(
                    (*label, counts[label] + copy, m) for m in range(-ir.l, ir.l + 1)
                )
            counts[label] += mul
        dimension = len(source_coordinates)
        source = (
            original.reshape(*([dimension] * degree), 1, original.shape[-1])
            if out.l == 0
            else original.reshape(
                out.dim, *([dimension] * degree), original.shape[-1]
            ).movedim(0, -2)
        )
        target_coordinates = []
        copies = Counter()
        for degree_label, parity in target.plan.basis_inputs:
            label = (degree_label, parity)
            copy = copies[label]
            copies[label] += 1
            target_coordinates.extend(
                (*label, copy, m) for m in range(-degree_label, degree_label + 1)
            )
        if set(source_coordinates) != set(target_coordinates):
            raise ValueError("Source/target coupling input coordinates differ")
        lookup = {label: index for index, label in enumerate(source_coordinates)}
        permutation = torch.tensor(
            [lookup[label] for label in target_coordinates], device=source.device
        )
        for axis in range(degree):
            source = source.index_select(axis, permutation)
        super().__init__(
            source,
            target.plan.basis(segment, normalized=True),
            degree=degree,
            atol=1e-11 if original.dtype == torch.float64 else 1e-6,
            rtol=1e-10 if original.dtype == torch.float64 else 1e-5,
        )


def _source_polynomial_columns(source, target, source_blocks):
    r"""按目标输入坐标读取实际联合多项式的次数/输出/路径系数列。
    """
    import numpy as np
    import cuequivariance as cue

    C = target.C
    if source.weight.shape[-1] != C:
        raise ValueError("Source/target polynomial channel counts differ")
    inputs = source.etp.inputs[1]
    outputs = source.etp.outputs[0]
    if inputs.layout != cue.ir_mul or outputs.layout != cue.ir_mul:
        raise ValueError(
            "Joint source polynomial must declare coefficient/channel layout"
        )

    def coordinates(irreps):
        result = []
        copies = Counter()
        for mul, ir in source_blocks(irreps):
            if mul != C:
                raise ValueError("Joint source has nonuniform actual multiplicities")
            label = (ir.l, ir.p)
            result.extend((*label, copies[label], m) for m in range(ir.dim))
            copies[label] += 1
        return result

    in_coordinates = coordinates(inputs.irreps)
    out_coordinates = coordinates(outputs.irreps)
    target_outputs = [
        (ir.l, ir.p, copy, m)
        for mul, ir in target.irreps_out
        for copy in range(mul)
        for m in range(ir.dim)
    ]
    if (
        len(set(in_coordinates)) != len(in_coordinates)
        or len(set(out_coordinates)) != len(out_coordinates)
        or set(out_coordinates) != set(target_outputs)
        or len(out_coordinates) != len(target_outputs)
    ):
        raise ValueError("Source/target complete polynomial coordinate storage differs")
    target_coordinates = []
    counts = Counter()
    for degree, parity in target.plan.basis_inputs:
        target_coordinates.extend(
            (degree, parity, counts[(degree, parity)], m) for m in range(2 * degree + 1)
        )
        counts[(degree, parity)] += 1
    if set(in_coordinates) != set(target_coordinates):
        raise ValueError("Joint coupling input representations differ")
    lookup = {value: index for index, value in enumerate(in_coordinates)}
    permutation = [lookup[value] for value in target_coordinates]
    D = len(in_coordinates)
    columns = {}
    for operation, descriptor in source.etp.polynomial.operations:
        degree = len(operation.buffers) - 2
        if operation.buffers != (0, *([1] * degree), 2):
            raise ValueError("Joint source polynomial has unexpected input roles")
        descriptor = descriptor.flatten_coefficient_modes()
        modes = [modes for _, modes in descriptor.operands_and_subscripts]
        valid_channels = all(mode == "u" for mode in modes) and all(
            shape == (C,)
            for operand in descriptor.operands
            for shape in operand.segments
        )
        unit_channels = (
            C == 1
            and all(mode == "" for mode in modes)
            and all(
                shape == ()
                for operand in descriptor.operands
                for shape in operand.segments
            )
        )
        if not (valid_channels or unit_channels):
            raise ValueError("Joint source polynomial has unexpected channel sharing")
        if descriptor.operands[1].num_segments != D or descriptor.operands[
            -1
        ].num_segments != len(out_coordinates):
            raise ValueError(
                "Joint source polynomial coefficient storage differs from metadata"
            )
        for path in descriptor.paths:
            weight_column = path.indices[0]
            output = out_coordinates[path.indices[-1]]
            key = (degree, output[:2], output[2])
            records = columns.setdefault(key, {})
            tensor = records.setdefault(
                weight_column,
                np.zeros((*([D] * degree), 2 * output[0] + 1), dtype=np.float64),
            )
            tensor[(*path.indices[1:-1], output[3])] += float(path.coefficients)
    return columns, permutation, D


class JointContractionConversionPlan:
    r"""将单元素cuEq联合多项式的实际系数映射为joint缩并坐标。

    来源projection为None，输入/输出采用ir_mul，每个原始term的实际multiplicity
    为独立通道C。实际操作的权重、重复输入和输出角色及通道模式经构造期核对。
    每个次数/输出副本段重排输入坐标，求CouplingBasisTransform后按目标顺序连接。

    Args:
        source (nn.Module): 提供etp、weight、projection及num_elements的实际cuEq缩并。
        target (nn.Module): basis_mode=joint并持有内部活跃weights的SymmetricContraction。
        source_blocks (Callable): 保留块序和副本数的来源表示标签映射。

    Shape:
        来源权重(1,P,C)映射为目标活跃参数的一维坐标。

    Note:
        完整来源参数列须恰好分配一次，两端参数总数一致。C=1时允许来源
        全部单位通道模式消去，原始重复term仍按独立基础副本计入坐标。
    """

    def __init__(self, source, target, *, source_blocks=list):
        import numpy as np

        if (
            source.projection is not None
            or source.num_elements != 1
            or target.plan.basis_mode != "joint"
        ):
            raise ValueError(
                "Requires a single-element original_mace=False joint contraction"
            )
        columns, permutation, D = _source_polynomial_columns(
            source, target, source_blocks
        )
        self.parts = []
        used = []
        for segment in target.plan.segments:
            key = (
                segment.degree,
                (segment.output_irrep.l, segment.output_irrep.p),
                segment.output_copy,
            )
            records = columns.get(key, {})
            indices = tuple(sorted(records))
            if not indices:
                if segment.num_paths:
                    raise ValueError("Source is missing target joint coupling paths")
                continue
            basis = torch.tensor(
                np.stack([records[index] for index in indices], axis=-1),
                dtype=torch.float64,
            )
            for axis in range(segment.degree):
                basis = basis.index_select(axis, torch.tensor(permutation))
            mapping = CouplingBasisTransform(
                basis,
                target.plan.basis(segment, normalized=True),
                degree=segment.degree,
            )
            self.parts.append((indices, mapping))
            used.extend(indices)
        if (
            sorted(used) != list(range(source.weight.shape[1]))
            or target.weights is None
            or target.weights.numel() != source.weight.numel()
        ):
            raise ValueError(
                "Joint source/target parameter coordinates are not a bijection"
            )
        self.source_shape = tuple(source.weight.shape)

    def __call__(self, weight):
        r"""按记录的来源列顺序逐段转换并展平活跃参数。

        Args:
            weight (torch.Tensor): 与构造时相同形状的来源(1,P,C)权重。

        Returns:
            torch.Tensor: 目标内部活跃权重向量。
        """
        if tuple(weight.shape) != self.source_shape:
            raise ValueError("Joint source weight shape changed")
        return torch.cat(
            [
                mapping(
                    gather_axis(
                        weight[0], torch.tensor(indices, device=weight.device), dim=0
                    )
                ).flatten()
                for indices, mapping in self.parts
            ]
        )


class ProjectedContractionConversionPlan:
    r"""保留单元素固定投影多项式的完整参数坐标。

    来源固定实数投影Pi与实际联合系数共同定义原始权重行的多项式

    $$
     B^{raw}_{s,p}=\sum_qB^{joint}_{s,q}\Pi_{pq}.
    $$

    目标采用外部权重recursive坐标。非零来源行归属其次数/输出分组，零投影行
    分配到剩余参数坐标，逐段可逆映射保留一般相关系数的零空间。

    Args:
        source (nn.Module): 具有实际projection的单元素cuEq缩并模块。
        target (nn.Module): basis_mode=recursive、internal_weights=False的SymmetricContraction。
        source_blocks (Callable): 保留块序和副本数的来源表示标签映射。

    Attributes:
        source_shape: 实际来源权重(1,P,C)形状。
        projection_shape: 实际(P,Q)固定投影形状。
        projection_snapshot: 构造时固定投影的CPU FP64独立快照。

    Note:
        来源投影须requires_grad=False且为有限实数，完整原始行与目标活跃坐标数
        对应。apply读取当前投影状态并核对快照，投影变化对应新的数学计划。
    """

    def __init__(self, source, target, *, source_blocks=list):
        import numpy as np

        if (
            source.projection is None
            or source.num_elements != 1
            or target.plan.basis_mode != "recursive"
            or target.internal_weights
            or source.projection.requires_grad
            or not source.projection.is_floating_point()
        ):
            raise ValueError(
                "Projected contraction requires a fixed real projection and external recursive coordinates"
            )
        columns, permutation, D = _source_polynomial_columns(
            source, target, source_blocks
        )
        projection = source.projection.detach().cpu().double()
        P, C = source.weight.shape[1:]
        if (
            projection.ndim != 2
            or projection.shape[0] != P
            or projection.shape[1] * C != source.etp.inputs[0].dim
            or len(target.plan.trainable_indices) != source.weight.numel()
            or not torch.isfinite(projection).all()
        ):
            raise ValueError(
                "Projected source/target coordinate counts or coefficients differ"
            )
        zero_rows = torch.where(~projection.ne(0).any(dim=1))[0].tolist()
        used = []
        self.parts = []
        for segment in target.plan.segments:
            if not segment.active:
                continue
            records = columns.get(
                (
                    segment.degree,
                    (segment.output_irrep.l, segment.output_irrep.p),
                    segment.output_copy,
                ),
                {},
            )
            joint_indices = tuple(sorted(records))
            rows = torch.where(projection[:, joint_indices].ne(0).any(dim=1))[
                0
            ].tolist()
            missing = segment.num_paths - len(rows)
            if missing < 0 or missing > len(zero_rows):
                raise ValueError("Projected degree/output coordinate counts differ")
            rows += zero_rows[:missing]
            del zero_rows[:missing]
            if not rows:
                continue
            if joint_indices:
                joint = torch.tensor(
                    np.stack([records[i] for i in joint_indices], axis=-1),
                    dtype=torch.float64,
                )
                for axis in range(segment.degree):
                    joint = joint.index_select(axis, torch.tensor(permutation))
                basis = torch.einsum(
                    "...p,sp->...s", joint, projection[rows][:, joint_indices]
                )
            else:
                basis = torch.zeros(
                    *([D] * segment.degree),
                    segment.output_irrep.dim,
                    len(rows),
                    dtype=torch.float64,
                )
            mapping = CouplingBasisTransform(
                basis,
                target.plan.basis(segment, normalized=True),
                degree=segment.degree,
            )
            self.parts.append((tuple(rows), mapping))
            used.extend(rows)
        if sorted(used) != list(range(P)):
            raise ValueError(
                "Projected source coordinates are not a degree/output bijection"
            )
        self.source_shape = tuple(source.weight.shape)
        self.projection_shape = tuple(projection.shape)
        self.projection_snapshot = projection.clone()

    def __call__(self, weights):
        r"""按构造时的投影快照将来源权重映射为活跃递归参数。

        Args:
            weights (torch.Tensor): 与记录形状一致的(1,P,C)来源权重。

        Returns:
            torch.Tensor: 扁平活跃递归坐标。原始耦合基为零的非活跃段由外层补结构性零，
                同输入对称化产生的参数零空间保持独立坐标。
        """
        if tuple(weights.shape) != self.source_shape:
            raise ValueError("Projected source weight shape changed")
        return torch.cat(
            [
                mapping(
                    gather_axis(
                        weights[0], torch.tensor(rows, device=weights.device), dim=0
                    )
                ).flatten()
                for rows, mapping in self.parts
            ]
        )

    def apply(self, weights, projection):
        r"""核对当前固定投影并应用权重映射。

        Args:
            weights (torch.Tensor): 实际来源(1,P,C)权重。
            projection (torch.Tensor): 报告读取的实际固定实数投影状态。

        Returns:
            torch.Tensor: 目标递归活跃权重向量。

        Raises:
            ValueError: 投影形状、requires_grad或数值与快照不符。
                编译中对数值一致性使用异步断言。
        """
        message = "Source projection changed; rebuild the contraction conversion plan"
        if projection.requires_grad or projection.shape != self.projection_shape:
            raise ValueError(message)
        if torch.compiler.is_compiling():
            torch._assert_async(
                (
                    projection.double()
                    == self.projection_snapshot.to(projection.device)
                ).all(),
                message,
            )
        elif not torch.equal(
            projection.detach().cpu().double(), self.projection_snapshot
        ):
            raise ValueError(message)
        return self(weights)


def map_symmetric_polynomial(session, source, target, *, source_blocks=list):
    r"""将来源cuEq包装的实际缩并登记到现有转换会话。

    joint分支映射来源weight到目标contraction.weights，投影分支以weight和
    projection为显式来源，映射到目标SymmetricPolynomial.weights。

    Args:
        session (ConversionSession): 持有两端注册树与报告的现有会话。
        source (nn.Module): 含实际sym_contraction的来源包装。
        target (SymmetricPolynomial): 明确joint或recursive参数基的目标组合。
        source_blocks (Callable): 保留块序和副本数的来源表示标签映射。
    """
    from ..base.report import ConversionError

    original = source.sym_contraction
    try:
        if original.projection is None:
            plan = JointContractionConversionPlan(
                original, target.contraction, source_blocks=source_blocks
            )
            destination = session.target_name(target.contraction, "weights")
            inputs = session.source_name(original, "weight")
            transform = plan
        else:
            plan = ProjectedContractionConversionPlan(
                original, target.contraction, source_blocks=source_blocks
            )
            destination = session.target_name(target, "weights")
            inputs = (
                session.source_name(original, "weight"),
                session.source_name(original, "projection"),
            )
            transform = plan.apply
    except ValueError as error:
        session.report.unsupported.append(str(error))
        raise ConversionError(str(error), session.report) from error
    session.add(
        inputs,
        destination,
        operation="actual polynomial coefficients/projection and bijective nullspace map",
        transform=transform,
    )


def convert_symmetric_polynomial(source, target):
    r"""规划并提交单元素cuEq联合或投影对称多项式的完整状态。

    Args:
        source (nn.Module): 含实际sym_contraction的来源包装。
        target (SymmetricPolynomial): 按相应参数基构造的目标组合。

    Returns:
        ConversionReport: 覆盖可训练/冻结参数和固定状态的转换报告。
    """
    from ..base.session import ConversionSession

    session = ConversionSession(source, target)
    with session.planning():
        map_symmetric_polynomial(session, source, target)
    return session.finish(
        source_constant=lambda name: (
            "Actual projection absorbed into the weight map; fixed polynomial coefficients verified"
            if name.startswith("sym_contraction.")
            else None
        ),
        target_constant=lambda name: (
            "Fixed execution coefficients rebuilt from the declared contraction plan"
            if name.startswith("contraction.execution.")
            else None
        ),
    )
