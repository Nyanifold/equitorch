r"""框架转换的输出schema、表示L2与来源坐标导数验证。

成功的比较生成指标及范围报告，声明输出或导数失败时抛出 VerificationError。
物理输入、坐标映射和求导图通过各模型的显式回调连接。
"""

from __future__ import annotations

import copy
import math
from numbers import Integral, Real
from dataclasses import dataclass, field
from collections.abc import Callable, Mapping, Sequence

import torch
from torch import nn


class VerificationError(AssertionError):
    r"""表示输出schema、数值或已声明导数检查失败的断言异常。
    """


def _tolerances(atol, rtol):
    if any(
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or value < 0
        for value in (atol, rtol)
    ):
        raise ValueError(
            "Comparison tolerances must be finite nonnegative real numbers"
        )


def _representation_axes(axes, ndim, name):
    if any(
        isinstance(axis, bool)
        or not isinstance(axis, Integral)
        or not -ndim <= axis < ndim
        for axis in axes
    ):
        raise ValueError(f"{name}: invalid representation axes {axes}")
    resolved = tuple(int(axis) % ndim for axis in axes)
    if len(set(resolved)) != len(resolved):
        raise ValueError(f"{name}: duplicate representation axes {axes}")
    return resolved


def _inner(left, right):
    return (left.conj() * right).real.sum()


def _probe(value, start, end):
    real = torch.linspace(
        start, end, value.numel(), dtype=value.real.dtype, device=value.device
    ).reshape_as(value)
    if value.is_complex():
        imaginary = torch.linspace(
            end / 2,
            -start / 3,
            value.numel(),
            dtype=value.real.dtype,
            device=value.device,
        ).reshape_as(value)
        return torch.complex(real, imaginary)
    return real


def _scalar_objective(value, name):
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or value.numel() != 1
        or not torch.isfinite(value).all()
    ):
        raise VerificationError(
            f"{name}: objective must be one finite real floating scalar"
        )
    return value


def _l2(value):
    r"""按缩放后的末轴二范数求值欧氏L2并控制平方累积范围。
    """
    scale = torch.linalg.vector_norm(value, ord=float("inf"), dim=-1, keepdim=True)
    denominator = torch.where(scale > 0, scale, torch.ones_like(scale))
    return torch.linalg.vector_norm(value / denominator, ord=2, dim=-1) * scale.squeeze(
        -1
    )


@dataclass(frozen=True)
class TensorComparison:
    r"""保存一次已通过张量比较的表示二范数指标。

    Attributes:
        mean_l2: 非表示采样/通道轴平均差向量后的L2。
        worst_l2: 所有样本/通道表示向量的最大L2误差。
        relative_l2: 每向量误差除以 max(1,参考L2) 后的最大值。
        reference_norm: 最大参考表示向量L2。
        shape: 两端相同的张量形状。
        atol: 每表示向量的绝对预算。
        rtol: 相应参考向量L2上的相对预算。
    """

    mean_l2: float
    worst_l2: float
    relative_l2: float
    reference_norm: float
    shape: tuple[int, ...]
    atol: float
    rtol: float


@dataclass
class VerificationReport:
    r"""记录实际完成的数值比较、范围及待检查原因。

    comparisons 保存具名 TensorComparison，scope 标记成功完成的导数类别。
    参数回调覆盖全部可训练来源坐标，缺少的参数/混合检查进入 not_checked。

    Args:
        comparisons: 具名比较指标。
        scope: 实际检查范围名称集合。
        not_checked: 已识别但未执行的检查及原因。
        derivative_objective: 输入求导标量目标说明。
        parameter_objective: 来源坐标参数求导目标说明。
    """

    comparisons: dict[str, TensorComparison] = field(default_factory=dict)
    scope: set[str] = field(default_factory=set)
    not_checked: dict[str, str] = field(default_factory=dict)
    derivative_objective: str | None = None
    parameter_objective: str | None = None

    @property
    def passed(self) -> bool:
        r"""检查报告中是否存在成功比较。

        Returns:
            bool: comparisons 非空时为 True。
        """
        return bool(self.comparisons)

    @property
    def fully_verified(self) -> bool:
        r"""核对前向、输入及参数的一阶/混合/输入二阶范围。

        Returns:
            bool: passed 为 True，scope 包含 forward、input_gradients、input_hvp、
                parameter_gradients、input_parameter_mixed，且 not_checked 为空。
        """
        required = {
            "forward",
            "input_gradients",
            "input_hvp",
            "parameter_gradients",
            "input_parameter_mixed",
        }
        return self.passed and required <= self.scope and not self.not_checked


def compare_tensor(
    reference: torch.Tensor,
    target: torch.Tensor,
    *,
    representation_axes: Sequence[int] = (),
    atol: float,
    rtol: float,
    name: str = "tensor",
) -> TensorComparison:
    r"""比较同形同dtype张量的逐向量最大L2及均值诊断。

    将表示轴展平成向量，其他轴为样本/通道。每个向量满足

    $$
     \|y_j^{target}-y_j^{reference}\|_2\le atol+rtol\|y_j^{reference}\|_2.
    $$

    另比较平均差向量的L2，相对预算使用平均参考向量范数。
    诊断在FP64/complex128累积，整数及布尔值要求精确相等。

    Args:
        reference: 来源期望张量。
        target: 形状及dtype相同的目标张量，比较时搬到来源设备。
        representation_axes: 群作用的表示轴，空元组表示各元素为独立标量。
        atol: 有限非负绝对预算。
        rtol: 有限非负相对预算。
        name: 诊断名称。

    Returns:
        TensorComparison: 全部逐向量及均值检查通过后的指标。

    Raises:
        VerificationError: 非张量、形状/dtype不一致、空必需输出、非有限值或误差超预算。
    """
    _tolerances(atol, rtol)
    if not isinstance(reference, torch.Tensor) or not isinstance(target, torch.Tensor):
        raise VerificationError(f"{name}: both outputs must be tensors")
    if reference.shape != target.shape:
        raise VerificationError(
            f"{name}: shape mismatch {reference.shape} != {target.shape}"
        )
    if reference.dtype != target.dtype:
        raise VerificationError(
            f"{name}: dtype mismatch {reference.dtype} != {target.dtype}"
        )
    if not reference.numel():
        raise VerificationError(f"{name}: empty required tensor")
    if not torch.isfinite(reference).all() or not torch.isfinite(target).all():
        raise VerificationError(f"{name}: nonfinite required values")
    axes = _representation_axes(tuple(representation_axes), reference.ndim, name)
    if not reference.is_floating_point() and not reference.is_complex():
        if not torch.equal(reference, target.to(reference.device)):
            raise VerificationError(
                f"{name}: integer/boolean outputs must match exactly"
            )
    batch_axes = tuple(axis for axis in range(reference.ndim) if axis not in axes)
    # Accumulate diagnostic differences in double; never use abs(diff) on
    # representation components. Scalar/integer outputs use the same L2 rule.
    accumulation_dtype = torch.complex128 if reference.is_complex() else torch.float64
    expected = reference.detach().to(dtype=accumulation_dtype)
    actual = target.detach().to(device=reference.device, dtype=accumulation_dtype)
    permutation = batch_axes + axes
    ref_vectors = expected.permute(permutation) if permutation else expected
    diff = actual - expected
    vectors = diff.permute(permutation) if permutation else diff
    rep_dim = 1
    for axis in axes:
        rep_dim *= reference.shape[axis]
    ref_vectors = ref_vectors.reshape(-1, rep_dim)
    vectors = vectors.reshape(-1, rep_dim)
    errors = _l2(vectors)
    scales = _l2(ref_vectors)
    mean_error = _l2((vectors / vectors.shape[0]).sum(0))
    if (
        not torch.isfinite(errors).all()
        or not torch.isfinite(scales).all()
        or not torch.isfinite(mean_error)
    ):
        raise VerificationError(
            f"{name}: nonfinite L2 diagnostic outside accumulation range"
        )
    # A zero net force must not erase the relative error budget of large
    # individual vectors. Jensen's bound uses mean(norm(reference)), while
    # the measured error remains norm(mean(diff)). Every vector is also checked.
    mean_scale = (scales / scales.numel()).sum()
    if (
        not torch.all(errors <= atol + rtol * scales)
        or mean_error > atol + rtol * mean_scale
    ):
        raise VerificationError(
            f"{name}: L2 mismatch (mean={mean_error.item():.3e}, "
            f"worst={errors.max().item():.3e}, atol={atol:g}, rtol={rtol:g})"
        )
    return TensorComparison(
        float(mean_error),
        float(errors.max()),
        float((errors / scales.clamp_min(1)).max()),
        float(scales.max()),
        tuple(reference.shape),
        atol,
        rtol,
    )


def compare_outputs(
    reference: Mapping,
    target: Mapping,
    outputs: Mapping[str, Sequence[int]],
    *,
    atol: float,
    rtol: float,
) -> VerificationReport:
    r"""按显式schema比较全部必需输出。

    Args:
        reference: 来源输出映射。
        target: 目标输出映射。
        outputs: 非空的输出名称到表示轴序列映射。
        atol: 有限非负逐向量绝对预算。
        rtol: 有限非负相对预算。

    Returns:
        VerificationReport: scope 含 forward 的成功比较报告。

    Raises:
        VerificationError: schema为空、输出映射/键缺失或任一必需张量比较失败。
    """
    if not isinstance(reference, Mapping) or not isinstance(target, Mapping):
        raise VerificationError("Required outputs must be returned as mappings")
    if not isinstance(outputs, Mapping) or not outputs:
        raise VerificationError("At least one required output must be declared")
    report = VerificationReport(scope={"forward"})
    for name, axes in outputs.items():
        if name not in reference or name not in target:
            raise VerificationError(f"{name}: missing required output")
        report.comparisons[name] = compare_tensor(
            reference[name],
            target[name],
            representation_axes=axes,
            atol=atol,
            rtol=rtol,
            name=name,
        )
    return report


def clone_data(value):
    r"""递归复制验证输入并分离张量计算图。

    Tensor 使用 detach().clone()。字典先 copy.copy 后递归更新值，list/tuple
    以其类型构造递归结果，其余对象使用 deepcopy。

    Args:
        value (object): 张量、输入容器或其他可复制对象。

    Returns:
        object: 具有独立张量存储及已分离张量图的复制结果。
    """
    if isinstance(value, torch.Tensor):
        return value.detach().clone()
    if isinstance(value, dict):
        result = copy.copy(value)
        result.update({key: clone_data(item) for key, item in value.items()})
        return result
    if isinstance(value, (list, tuple)):
        return type(value)(clone_data(item) for item in value)
    return copy.deepcopy(value)


def position_geometry(data, pos):
    r"""在复制的数据字典中用传入位置重建规范边几何。

    数学定义为

    $$
     v_e=r_{edge[1,e]}-r_{edge[0,e]}+shift_e,\qquad d_e=\|v_e\|_2.
    $$

    字典接口

    - 读取 edge_index，unit_shifts 与 cell 同时存在时按晶格坐标位移计算，批晶胞还读 batch。
    - 其他情况消费可选笛卡尔 edge_cell_shift。
    - 将独立参数 pos 写入结果，更新 edge_vectors (E,3) 和 edge_lengths (E,1)。
    - 先经 clone_data 复制其余数据，位置梯度沿实际传入变量连接，键名固定。

    Args:
        data (dict): 规范图拓扑及可选周期数据。
        pos (torch.Tensor): 实际可微笛卡尔位置 (N,3)。

    Returns:
        dict: 含传入位置和重算几何的新字典。
    """
    from ...processing import edge_displacements

    result = clone_data(data)
    result["pos"] = pos
    if "unit_shifts" in result and "cell" in result:
        cell = result["cell"]
        vectors = edge_displacements(
            pos,
            result["edge_index"],
            unit_shifts=result["unit_shifts"],
            cell=cell,
            batch=None if cell.ndim == 2 else result["batch"],
            matrix_execution="matmul" if cell.ndim == 2 else "einsum",
        )
    else:
        vectors = edge_displacements(
            pos, result["edge_index"], cartesian_shifts=result.get("edge_cell_shift")
        )
    result["edge_vectors"] = vectors
    result["edge_lengths"] = vectors.norm(dim=-1, keepdim=True)
    return result


def _parameter_comparisons(metrics, reference, target):
    r"""核对来源坐标参数指标、完整组覆盖及实际导数scope。
    """
    if not isinstance(metrics, Mapping) or not metrics:
        raise VerificationError("Parameter check returned no comparison mapping")
    for name, value in metrics.items():
        if not isinstance(name, str) or not isinstance(value, TensorComparison):
            raise VerificationError(
                "Parameter checks must return named TensorComparison metrics"
            )
        numbers = (
            value.mean_l2,
            value.worst_l2,
            value.relative_l2,
            value.reference_norm,
        )
        if any(
            isinstance(number, bool)
            or not isinstance(number, Real)
            or not math.isfinite(number)
            or number < 0
            for number in numbers
        ):
            raise VerificationError(f"{name}: invalid derivative comparison metrics")
        if not isinstance(value.shape, (tuple, list, torch.Size)) or any(
            isinstance(size, bool) or not isinstance(size, Integral) or size < 0
            for size in value.shape
        ):
            raise VerificationError(f"{name}: invalid derivative comparison shape")
        _tolerances(value.atol, value.rtol)
        budget = value.atol + value.rtol * value.reference_norm
        if value.mean_l2 > budget or value.worst_l2 > budget:
            raise VerificationError(
                f"{name}: derivative comparison did not pass its budget"
            )
    source = {
        name: value
        for name, value in reference.named_parameters()
        if value.requires_grad
    }
    destination = {
        name: value for name, value in target.named_parameters() if value.requires_grad
    }
    if sum(
        value.numel() * (2 if value.is_complex() else 1) for value in source.values()
    ) != sum(
        value.numel() * (2 if value.is_complex() else 1)
        for value in destination.values()
    ):
        raise VerificationError("Source/target trainable parameter dimensions differ")
    if not source:
        sentinel = "parameter_gradient/no_trainable_parameters"
        if (
            set(metrics) != {sentinel}
            or tuple(metrics[sentinel].shape) != (1,)
            or any(
                getattr(metrics[sentinel], name) != 0
                for name in ("mean_l2", "worst_l2", "relative_l2", "reference_norm")
            )
        ):
            raise VerificationError(
                "An empty parameter space requires its explicit zero comparison"
            )
        return dict(metrics), {"parameter_gradients", "input_parameter_mixed"}, {}
    required = {"parameter_gradient/" + name for name in source}
    mixed = {"input_parameter_mixed/" + name for name in source}
    hvps = {}
    known = required | mixed
    for name in metrics:
        if name in known:
            continue
        parts = name.split("/", 2)
        if (
            len(parts) != 3
            or parts[0] != "parameter_hvp"
            or not parts[1].isascii()
            or not parts[1].isdigit()
            or str(int(parts[1])) != parts[1]
            or parts[2] not in source
        ):
            raise VerificationError(f"Unknown source-parameter comparison {name}")
        hvps.setdefault(int(parts[1]), set()).add(parts[2])
    if not required <= set(metrics):
        raise VerificationError(
            "Parameter gradients must cover every trainable source parameter"
        )
    if any(name in metrics for name in mixed) and not mixed <= set(metrics):
        raise VerificationError(
            "Mixed derivatives must cover every trainable source parameter"
        )
    if hvps and (
        set(hvps) != set(range(len(hvps)))
        or any(names != set(source) for names in hvps.values())
    ):
        raise VerificationError(
            "Parameter HVP projections require complete source-parameter coverage"
        )
    for name, metric in metrics.items():
        parameter = (
            name.split("/", 2)[-1]
            if name.startswith("parameter_hvp/")
            else name.split("/", 1)[1]
        )
        if tuple(metric.shape) != tuple(source[parameter].shape):
            raise VerificationError(
                f"{name}: parameter comparison shape differs from its source coordinate"
            )
    scope = {"parameter_gradients"}
    missing = {}
    if mixed <= set(metrics):
        scope.add("input_parameter_mixed")
    else:
        missing["input_parameter_mixed"] = (
            "Parameter callback did not check input/parameter mixed derivatives"
        )
    if hvps:
        scope.add("parameter_hvp")
    return dict(metrics), scope, missing


def verify_pair(
    reference: nn.Module,
    target: nn.Module,
    *,
    reference_call: Callable[[torch.Tensor], Mapping],
    target_call: Callable[[torch.Tensor], Mapping],
    variable: torch.Tensor,
    outputs: Mapping[str, Sequence[int]],
    loss_key: str,
    reference_energy: Callable | None = None,
    target_energy: Callable | None = None,
    energy_is_scalar: bool = True,
    input_axes: Sequence[int] = (-1,),
    seed: int = 0,
    parameter_check: Callable[[], Mapping[str, TensorComparison]] | None = None,
    atol: float | None = None,
    rtol: float | None = None,
) -> VerificationReport:
    r"""按显式回调比较输出、输入梯度及单方向输入HVP。

    输入导数目标为求和(loss_key)或共基协向量投影。求导回调可重建能量图，
    其loss_key先与原前向输出核对。独立变量采用detach/clone，各子模块临时eval，
    结束时恢复原training标志。前向与求导重建回调在CPU及输入CUDA的fork_rng中
    设同一种子，parameter_check按其自身RNG策略执行。

    Args:
        reference: 实际来源模块。
        target: 对应目标模块。
        reference_call: 接收独立变量并返回声明输出映射的来源回调。
        target_call: 相同schema的目标回调。
        variable: 浮点或复数独立输入，输入轴由input_axes声明。
        outputs: 必需输出名到表示轴序列的非空映射。
        loss_key: 必需输出中用于输入求导的键。
        reference_energy: 可选来源求导图回调，返回包含同一loss_key张量的Mapping。
        target_energy: 对应目标求导图回调，同样返回含loss_key的Mapping。
        energy_is_scalar: True对目标求和，False使用固定共基协向量投影。
        input_axes: 输入梯度及HVP的表示轴。
        seed: CPU及输入CUDA设备的局部随机种子。
        parameter_check: 可选无实参来源坐标参数检查回调。
        atol: 前向、目标重建及输入梯度绝对预算，None按variable精度选取。
        rtol: 对应相对预算。输入HVP采用独立固定的高阶预算。

    Returns:
        VerificationReport: 实际通过的输出及导数范围，缺少参数映射时记录not_checked。

    Raises:
        VerificationError: 输出、目标连接、输入导数或参数回调覆盖/指标失败。
    """
    is_double = variable.dtype in (torch.float64, torch.complex128)
    atol = (1e-10 if is_double else 1e-5) if atol is None else atol
    rtol = (1e-8 if is_double else 1e-4) if rtol is None else rtol
    states = {
        module: module.training
        for model in (reference, target)
        for module in model.modules()
    }
    devices = (
        [
            variable.device.index
            if variable.device.index is not None
            else torch.cuda.current_device()
        ]
        if variable.is_cuda
        else []
    )

    def seeded(call, x):
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            return call(x)

    def objective(result):
        value = result[loss_key]
        if energy_is_scalar:
            return value.sum()
        # Common-basis covector projection, not an invariant norm that a
        # normalization layer may make constant by construction.
        return _inner(_probe(value, 0.13, 1.17), value)

    try:
        reference.eval()
        target.eval()
        with torch.enable_grad():
            x_ref = variable.detach().clone().requires_grad_(True)
            x_target = variable.detach().clone().requires_grad_(True)
            ref_out = seeded(reference_call, x_ref)
            target_out = seeded(target_call, x_target)
            report = compare_outputs(ref_out, target_out, outputs, atol=atol, rtol=rtol)
            if loss_key not in outputs:
                raise VerificationError(
                    "Derivative objective must be a required output"
                )
            first = []
            second = []
            tangent = _probe(variable, -0.7, 0.9)
            for call, x in (
                (reference_energy or reference_call, x_ref),
                (target_energy or target_call, x_target),
            ):
                rebuilt = seeded(call, x)
                baseline = ref_out if x is x_ref else target_out
                side = "reference" if x is x_ref else "target"
                if not isinstance(rebuilt, Mapping) or loss_key not in rebuilt:
                    raise VerificationError(
                        f"{side}: missing derivative objective {loss_key}"
                    )
                report.comparisons[f"{side}_objective/{loss_key}"] = compare_tensor(
                    baseline[loss_key],
                    rebuilt[loss_key],
                    representation_axes=outputs[loss_key],
                    atol=atol,
                    rtol=rtol,
                    name=f"{side}_objective/{loss_key}",
                )
                value = _scalar_objective(
                    objective(rebuilt), f"{side} input derivative"
                )
                if not value.requires_grad:
                    raise VerificationError(
                        f"{loss_key}: objective has no differentiable input graph"
                    )
                gradient = torch.autograd.grad(
                    value, x, create_graph=True, allow_unused=True
                )[0]
                if gradient is None:
                    raise VerificationError(
                        f"{loss_key}: objective is disconnected from the declared input"
                    )
                if gradient.requires_grad:
                    hvp = torch.autograd.grad(
                        _inner(tangent, gradient), x, allow_unused=True
                    )[0]
                    hvp = torch.zeros_like(x) if hvp is None else hvp
                else:
                    hvp = torch.zeros_like(x)
                first.append(gradient)
                second.append(hvp)
            report.comparisons["input_gradient"] = compare_tensor(
                *first,
                representation_axes=input_axes,
                atol=atol,
                rtol=rtol,
                name="input_gradient",
            )
            report.comparisons["input_hvp"] = compare_tensor(
                *second,
                representation_axes=input_axes,
                atol=1e-8 if is_double else 1e-4,
                rtol=1e-6 if is_double else 1e-3,
                name="input_hvp",
            )
            report.scope.update({"input_gradients", "input_hvp"})
            report.derivative_objective = (
                f"sum({loss_key})" if energy_is_scalar else f"covector({loss_key})"
            )
            if parameter_check is not None:
                metrics, parameter_scope, not_checked = _parameter_comparisons(
                    parameter_check(), reference, target
                )
                report.parameter_objective = getattr(
                    parameter_check,
                    "objective_description",
                    "Explicit parameter-check callback",
                )
                if set(metrics) & set(report.comparisons):
                    raise VerificationError(
                        "Parameter checks must not overwrite output/input comparisons"
                    )
                report.comparisons.update(metrics)
                report.scope.update(parameter_scope)
                report.not_checked.update(not_checked)
            else:
                report.not_checked["parameter_gradients"] = (
                    "Explicit source-to-target chain-rule map required"
                )
            return report
    finally:
        for module, training in states.items():
            module.training = training


@torch.enable_grad()
def finite_difference_jvp(
    function: Callable,
    inputs: tuple[torch.Tensor, ...],
    directions: tuple[torch.Tensor, ...],
    *,
    step: float = 0.004,
    atol: float = 1e-8,
    rtol: float = 1e-6,
    seed: int = 0,
    max_refinements: int = 4,
) -> torch.Tensor:
    r"""沿联合输入方向使用收敛的六阶差分观测JVP。

    对所有输入采用同一位移，计算模板

    $$
     D_hf=\frac{45[f(h)-f(-h)]-9[f(2h)-f(-2h)]+f(3h)-f(-3h)}{60h}.
    $$

    初始step按最大输入方向L2超过一的部分缩放，再以逐次减半的相邻结果核对收敛。

    Args:
        function: 接收全部声明输入、返回有限非空浮点张量的可观测函数。
        inputs: 同设备的非空元组，各输入为有限FP32/FP64张量。
        directions: 数量、形状、dtype和设备与输入对应的方向元组。
        step: 有限正初始位移。
        atol: 完整输出Frobenius收敛绝对预算。
        rtol: 完整输出Frobenius收敛相对预算。
        seed: 每次函数求值的相同局部随机种子。
        max_refinements: 正步长减半检查次数。

    Returns:
        torch.Tensor: 与观测输出形状/dtype/device一致、已分离计算图的数值JVP。
            采样叶张量保留原输入requires_grad标志，采样域由调用方的光滑观测定义确定。

    Raises:
        ValueError: 输入、方向或数值设置无效。
        VerificationError: 观测形状/dtype/device变化、数值非有限或差分未收敛。
    """
    _tolerances(atol, rtol)
    if (
        not isinstance(inputs, tuple)
        or not inputs
        or not isinstance(directions, tuple)
        or len(inputs) != len(directions)
        or any(not isinstance(value, torch.Tensor) for value in (*inputs, *directions))
    ):
        raise ValueError("JVP FD requires matching nonempty input/direction tuples")
    device = inputs[0].device
    for value, direction in zip(inputs, directions):
        if (
            value.dtype not in (torch.float32, torch.float64)
            or value.device != device
            or direction.shape != value.shape
            or direction.dtype != value.dtype
            or direction.device != device
            or not torch.isfinite(value).all()
            or not torch.isfinite(direction).all()
        ):
            raise ValueError("JVP FD directions must match finite real input storage")
    if (
        isinstance(step, bool)
        or not isinstance(step, Real)
        or not math.isfinite(step)
        or step <= 0
    ):
        raise ValueError("JVP FD step must be finite and positive")
    if (
        isinstance(max_refinements, bool)
        or not isinstance(max_refinements, int)
        or max_refinements < 1
    ):
        raise ValueError("JVP FD requires a positive refinement count")
    step /= max(1.0, *(float(torch.linalg.vector_norm(d).item()) for d in directions))
    devices = [device.index or 0] if device.type == "cuda" else []
    samples = {}

    def sample(distance):
        if distance not in samples:
            points = tuple(
                (value.detach() + distance * direction.detach()).requires_grad_(
                    value.requires_grad
                )
                for value, direction in zip(inputs, directions)
            )
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                observed = function(*points)
            if (
                not isinstance(observed, torch.Tensor)
                or not observed.is_floating_point()
                or not observed.numel()
                or not torch.isfinite(observed).all()
            ):
                raise VerificationError(
                    "JVP FD observable must be a finite nonempty floating tensor"
                )
            if samples:
                first = next(iter(samples.values()))
                if (
                    observed.shape != first.shape
                    or observed.dtype != first.dtype
                    or observed.device != first.device
                ):
                    raise VerificationError(
                        "JVP FD observable storage changed between samples"
                    )
            samples[distance] = observed.detach()
        return samples[distance]

    def stencil(h):
        return (
            45 * (sample(h) - sample(-h))
            - 9 * (sample(2 * h) - sample(-2 * h))
            + sample(3 * h)
            - sample(-3 * h)
        ) / (60 * h)

    coarse = stencil(step)
    failures = []
    for _ in range(max_refinements):
        step /= 2
        fine = stencil(step)
        try:
            compare_tensor(
                coarse,
                fine,
                representation_axes=tuple(range(fine.ndim)),
                atol=atol,
                rtol=rtol,
                name="source FD JVP convergence",
            )
        except VerificationError as error:
            failures.append(f"step={step:.3e}: {error}")
            coarse = fine
        else:
            return fine
    raise VerificationError("Source FD JVP did not converge. " + "; ".join(failures))


@torch.enable_grad()
def finite_difference_hessian(
    force_function: Callable,
    positions: torch.Tensor,
    *,
    step: float = 0.004,
    atol: float = 1e-8,
    rtol: float = 1e-6,
    seed: int = 0,
    max_refinements: int = 4,
) -> torch.Tensor:
    r"""从单图实际力样本构造负Jacobian并核对六阶差分收敛。

    数学定义为

    $$
     \mathsf H_{ab}=-\partial F_a/\partial x_b,\qquad
     F=-\nabla E\Rightarrow\mathsf H=\nabla^2E.
    $$

    每个笛卡尔坐标采用六阶中心模板。选定力样本的计算图保持连接，
    输出列直接由收敛差分构造。

    Args:
        force_function: 接收单图位置(N,3)、返回同形同dtype/device有限力的函数。
            需要参数损失导数时，力样本保留相应有效的一阶参数图。
        positions: 单图非空有限FP32/FP64位置(N,3)。
        step: 有限正笛卡尔初始位移。
        atol: 完整矩阵Frobenius收敛绝对预算。
        rtol: 完整矩阵Frobenius收敛相对预算。
        seed: 每次力求值的相同局部随机种子。
        max_refinements: 正步长减半检查次数。

    Returns:
        torch.Tensor: (1,3N,3N)矩阵，保留选定力观测图以供后续导数。

    Raises:
        ValueError: 位置或数值设置无效。
        VerificationError: 力存储声明、有限值或差分收敛检查失败。
    """
    _tolerances(atol, rtol)
    if (
        not isinstance(positions, torch.Tensor)
        or positions.ndim != 2
        or positions.shape[-1] != 3
        or not positions.numel()
        or positions.dtype not in (torch.float32, torch.float64)
        or not torch.isfinite(positions).all()
    ):
        raise ValueError("Hessian FD positions require real nonempty (N,3) storage")
    if (
        isinstance(step, bool)
        or not isinstance(step, Real)
        or not math.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Hessian FD step must be finite and positive")
    if (
        isinstance(max_refinements, bool)
        or not isinstance(max_refinements, int)
        or max_refinements < 1
    ):
        raise ValueError("Hessian FD requires a positive refinement count")
    devices = [positions.device.index or 0] if positions.is_cuda else []
    basis = torch.eye(
        positions.numel(), dtype=positions.dtype, device=positions.device
    ).reshape(-1, *positions.shape)
    samples = {}

    def sample(coordinate, distance):
        key = (coordinate, distance)
        if key not in samples:
            point = (positions + distance * basis[coordinate]).requires_grad_(True)
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                value = force_function(point)
            if (
                not isinstance(value, torch.Tensor)
                or value.shape != positions.shape
                or value.dtype != positions.dtype
                or value.device != positions.device
                or not torch.isfinite(value).all()
            ):
                raise VerificationError(
                    "Hessian FD source forces must match finite position storage"
                )
            samples[key] = value
        return samples[key]

    def stencil(h):
        columns = []
        for coordinate in range(positions.numel()):
            plus = [sample(coordinate, k * h) for k in (1, 2, 3)]
            minus = [sample(coordinate, -k * h) for k in (1, 2, 3)]
            column = -(
                45 * (plus[0] - minus[0])
                - 9 * (plus[1] - minus[1])
                + plus[2]
                - minus[2]
            ) / (60 * h)
            columns.append(column.reshape(-1))
        return torch.stack(columns, dim=-1).unsqueeze(0)

    coarse = stencil(step)
    failures = []
    for _ in range(max_refinements):
        step /= 2
        fine = stencil(step)
        try:
            compare_tensor(
                coarse,
                fine,
                representation_axes=(-2, -1),
                atol=atol,
                rtol=rtol,
                name="source force-FD Hessian convergence",
            )
        except VerificationError as error:
            failures.append(f"step={step:.3e}: {error}")
            coarse = fine
        else:
            return fine
    raise VerificationError(
        "Source force-FD Hessian did not converge: " + "; ".join(failures)
    )


def parameter_gradient_check(
    conversion,
    reference: nn.Module,
    target: nn.Module,
    *,
    reference_objective: Callable,
    target_objective: Callable,
    variable: torch.Tensor,
    seed: int = 0,
    objective_description: str = "Explicit scalar parameter objective",
    parameter_hvp_projections: int = 0,
    reference_second_order: str = "autograd",
    reference_fd_dtype: torch.dtype | None = None,
    reference_dtype: torch.dtype | None = None,
) -> Callable:
    r"""构造来源参数坐标下的梯度、混合与可选参数HVP检查回调。

    目标参数由当前来源参数经conversion实际映射产生，functional_call绑定共享别名，
    自动微分应用坐标变换的Jacobian。来源与目标标量回调均接收(module,variable)。

    Args:
        conversion (ConversionReport): 完整且可执行的来源到目标参数映射。
        reference: 实际来源模块。
        target: 与映射结构及训练标志一致的目标模块。
        reference_objective: 来源(module,variable)到有限实标量的回调。
        target_objective: 对应目标实标量回调。
        variable: 独立浮点或复数输入，控制混合导数方向。
        seed: 求值与参数方向的局部随机种子。
        objective_description: 写入验证来源信息的目标说明。
        parameter_hvp_projections: 非负参数Hessian方向数。
        reference_second_order: autograd或finite_difference。
            后者对实际来源一阶参数梯度取收敛六阶差分，目标使用解析AD。
        reference_fd_dtype: 差分来源求值的可选FP32/FP64，保留实际状态值及别名。
        reference_dtype: 来源标量目标及一阶导数的可选FP32/FP64，功能替换保留活跃参数连接。

    Returns:
        Callable: 调用时生成具名TensorComparison字典的无实参回调，
            objective_description属性声明目标、来源差分方式及求值精度。

    Note:
        参数梯度用变量精度对应的一阶预算，混合/参数HVP使用独立高阶预算。
        差分模式要求实FP32/FP64输入及可训练来源参数，光滑采样域由目标定义声明。
    """
    from torch.func import functional_call

    if (
        isinstance(parameter_hvp_projections, bool)
        or not isinstance(parameter_hvp_projections, int)
        or parameter_hvp_projections < 0
    ):
        raise ValueError("Parameter HVP projection count must be nonnegative integer")
    if reference_second_order not in ("autograd", "finite_difference"):
        raise ValueError("Unknown source second-order verification method")
    if reference_dtype is not None and reference_dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("Source objective precision requires fp32/fp64")
    if reference_fd_dtype is not None and (
        reference_second_order != "finite_difference"
        or reference_fd_dtype not in (torch.float32, torch.float64)
    ):
        raise ValueError("Source FD evaluation dtype requires fp32/fp64 FD mode")
    if reference_second_order == "finite_difference" and variable.dtype not in (
        torch.float32,
        torch.float64,
    ):
        raise ValueError("Source finite differences declare real fp32/fp64 inputs")

    conversion.require_complete()
    conversion.validate_modules(reference, target)

    class Objective(nn.Module):
        def __init__(self, model, call):
            super().__init__()
            self.model = model
            self.call = call

        def forward(self, x):
            return self.call(self.model, x)

    @torch.enable_grad()
    def check():
        is_double = variable.dtype in (torch.float64, torch.complex128)
        atol, rtol = (1e-10, 1e-8) if is_double else (1e-5, 1e-4)
        conversion.validate_modules(reference, target)
        source_all = dict(reference.named_parameters(remove_duplicate=False))
        source_all.update(dict(reference.named_buffers(remove_duplicate=False)))
        active = {
            name: value
            for name, value in reference.named_parameters()
            if value.requires_grad
        }
        if reference_second_order == "finite_difference" and any(
            p.dtype not in (torch.float32, torch.float64) for p in active.values()
        ):
            raise VerificationError(
                "Source FD parameters require real fp32/fp64 storage"
            )
        mapped = conversion.mapped_parameters(source_all, target=target)
        expected_targets = {
            name for name, _ in target.named_parameters(remove_duplicate=False)
        }
        if set(mapped) != expected_targets:
            raise VerificationError(
                "Executable parameter map must cover every target parameter"
            )
        if not active:
            zero = variable.new_zeros(1)
            return {
                "parameter_gradient/no_trainable_parameters": compare_tensor(
                    zero, zero, atol=0, rtol=0
                )
            }
        replacements = {"model." + name: value for name, value in mapped.items()}
        source_wrapper = Objective(reference, reference_objective)
        target_wrapper = Objective(target, target_objective)
        x_ref = variable.detach().clone().requires_grad_(True)
        x_target = variable.detach().clone().requires_grad_(True)
        devices = [variable.device.index or 0] if variable.is_cuda else []
        losses = []
        source_replacements = None
        if reference_dtype is not None:
            owners = {}
            source_replacements = {}
            parameter_owners = {id(p) for p in active.values()}
            for name, state in source_all.items():
                if id(state) not in owners:
                    value = state if id(state) in parameter_owners else state.detach()
                    owners[id(state)] = value.to(
                        dtype=reference_dtype
                        if value.is_floating_point()
                        else value.dtype
                    ).clone()
                source_replacements["model." + name] = owners[id(state)]
        for wrapper, x, parameters in (
            (source_wrapper, x_ref.to(dtype=reference_dtype), source_replacements),
            (target_wrapper, x_target, replacements),
        ):
            with torch.random.fork_rng(devices=devices):
                torch.random.default_generator.manual_seed(seed)
                for index in devices:
                    torch.cuda.default_generators[index].manual_seed(seed)
                losses.append(
                    _scalar_objective(
                        wrapper(x)
                        if parameters is None
                        # Mapped aliases share one Tensor object, preserving the
                        # target's actual shared coordinate during functional AD.
                        else functional_call(
                            wrapper, parameters, (x,), tie_weights=True
                        ),
                        "parameter derivative",
                    )
                )
        first = []
        mixed = []
        parameters = tuple(active.values())
        tangent = _probe(variable, -0.4, 0.8)
        for side, (loss, x) in enumerate(zip(losses, (x_ref, x_target))):
            if not loss.requires_grad:
                raise VerificationError(
                    "Parameter objective has no differentiable graph"
                )
            gradients = torch.autograd.grad(
                loss, (x, *parameters), create_graph=True, allow_unused=True
            )
            first.append(gradients[1:])
            if side == 0 and reference_second_order == "finite_difference":
                mixed.append(None)
            elif gradients[0] is None or not gradients[0].requires_grad:
                mixed.append((None,) * len(parameters))
            else:
                mixed.append(
                    torch.autograd.grad(
                        _inner(tangent, gradients[0]),
                        parameters,
                        allow_unused=True,
                        retain_graph=bool(parameter_hvp_projections),
                    )
                )
        if reference_second_order == "finite_difference":

            def source_parameter_gradients(input_delta, parameter_deltas):
                point = (
                    x_ref.detach().to(dtype=reference_fd_dtype)
                    + input_delta.to(dtype=reference_fd_dtype)
                ).requires_grad_()
                shifted = tuple(
                    (
                        parameter.detach().to(dtype=reference_fd_dtype)
                        + delta.to(dtype=reference_fd_dtype)
                    ).requires_grad_()
                    for parameter, delta in zip(parameters, parameter_deltas)
                )
                owners = {id(p): value for p, value in zip(parameters, shifted)}
                updates = {}
                for name, state in source_all.items():
                    if id(state) not in owners:
                        owners[id(state)] = (
                            state.detach()
                            .to(
                                dtype=reference_fd_dtype
                                if state.is_floating_point()
                                else state.dtype
                            )
                            .clone()
                        )
                    updates["model." + name] = owners[id(state)]
                with torch.random.fork_rng(devices=devices):
                    torch.random.default_generator.manual_seed(seed)
                    for index in devices:
                        torch.cuda.default_generators[index].manual_seed(seed)
                    value = _scalar_objective(
                        functional_call(
                            source_wrapper, updates, (point,), tie_weights=True
                        ),
                        "finite-difference source derivative",
                    )
                gradients = torch.autograd.grad(value, shifted, allow_unused=True)
                return tuple(
                    torch.zeros_like(parameter) if grad is None else grad.detach()
                    for parameter, grad in zip(parameters, gradients)
                )

            def finite_difference(input_direction, parameter_directions):
                # Bound each scalar parameter displacement; unrelated/unused
                # parameter coordinates must not shrink the FD step to noise.
                # The geometric input direction keeps an invariant L2 bound.
                norm = max(
                    float(torch.linalg.vector_norm(input_direction).item()),
                    *(
                        float(
                            torch.linalg.vector_norm(
                                d.flatten(), ord=float("inf")
                            ).item()
                        )
                        if d.numel()
                        else 0.0
                        for d in parameter_directions
                    ),
                )
                fd_double = (reference_fd_dtype or variable.dtype) == torch.float64
                step = (0.004 if fd_double else 0.04) / max(1.0, norm)
                cache = {}

                def sample(distance):
                    if distance not in cache:
                        cache[distance] = source_parameter_gradients(
                            distance * input_direction,
                            tuple(distance * d for d in parameter_directions),
                        )
                    return cache[distance]

                def stencil(h):
                    plus = [sample(k * h) for k in (1, 2, 3)]
                    minus = [sample(-k * h) for k in (1, 2, 3)]
                    return tuple(
                        (45 * (a - d) - 9 * (b - e) + (c - f)) / (60 * h)
                        for a, b, c, d, e, f in zip(*plus, *minus)
                    )

                coarse = stencil(step)
                failures = []
                for _ in range(4):
                    step /= 2
                    fine = stencil(step)
                    try:
                        for name, a, b in zip(active, coarse, fine):
                            if a.numel():
                                compare_tensor(
                                    a,
                                    b,
                                    representation_axes=tuple(range(a.ndim)),
                                    atol=1e-8 if is_double else 1e-4,
                                    rtol=1e-6 if is_double else 1e-3,
                                    name="source FD convergence/" + name,
                                )
                    except VerificationError as error:
                        failures.append(f"step={step:.3e}: {error}")
                        coarse = fine
                    else:
                        return tuple(g.to(p.dtype) for g, p in zip(fine, parameters))
                raise VerificationError(
                    "Source finite differences did not converge: " + "; ".join(failures)
                )

            mixed[0] = finite_difference(
                tangent, tuple(torch.zeros_like(p) for p in parameters)
            )
        comparisons = {}
        groups_to_compare = [
            ("parameter_gradient", first, atol, rtol),
            (
                "input_parameter_mixed",
                mixed,
                1e-8 if is_double else 1e-4,
                1e-6 if is_double else 1e-3,
            ),
        ]
        for projection in range(parameter_hvp_projections):
            generators = {}
            directions = []
            for parameter in parameters:
                key = str(parameter.device)
                if key not in generators:
                    generators[key] = torch.Generator(
                        device=parameter.device
                    ).manual_seed(seed + 641 + projection)
                directions.append(
                    torch.randn(
                        parameter.shape,
                        device=parameter.device,
                        dtype=parameter.dtype,
                        generator=generators[key],
                    )
                )
            projected = []
            for side, gradients in enumerate(first):
                if side == 0 and reference_second_order == "finite_difference":
                    projected.append(
                        finite_difference(torch.zeros_like(x_ref), directions)
                    )
                    continue
                terms = [
                    _inner(direction, gradient)
                    for gradient, direction in zip(gradients, directions)
                    if gradient is not None and gradient.requires_grad
                ]
                projected.append(
                    torch.autograd.grad(
                        sum(terms), parameters, allow_unused=True, retain_graph=True
                    )
                    if terms
                    else (None,) * len(parameters)
                )
            groups_to_compare.append(
                (
                    f"parameter_hvp/{projection}",
                    projected,
                    1e-8 if is_double else 1e-4,
                    1e-6 if is_double else 1e-3,
                )
            )
        for prefix, groups, absolute, relative in groups_to_compare:
            for index, (name, parameter) in enumerate(active.items()):
                left, right = (group[index] for group in groups)
                left = torch.zeros_like(parameter) if left is None else left
                right = torch.zeros_like(parameter) if right is None else right
                if parameter.numel() == 0:
                    # A declared zero-dimensional parameter has an empty tangent
                    # space, whose L2 is zero. Required model outputs still reject
                    # empty tensors; no numerical output is fabricated here.
                    comparisons[prefix + "/" + name] = TensorComparison(
                        0.0, 0.0, 0.0, 0.0, tuple(parameter.shape), absolute, relative
                    )
                    continue
                # A parameter is one invariant vector, not a batch of scalar
                # observations. Keep every coordinate in its Frobenius/L2 norm.
                comparisons[prefix + "/" + name] = compare_tensor(
                    left,
                    right,
                    representation_axes=tuple(range(left.ndim)),
                    atol=absolute,
                    rtol=relative,
                    name=prefix + "/" + name,
                )
        return comparisons

    check.objective_description = objective_description + (
        "; source mixed/HVP from converged sixth-order finite differences"
        + (f" at {reference_fd_dtype}" if reference_fd_dtype is not None else "")
        if reference_second_order == "finite_difference"
        else ""
    )
    if reference_dtype is not None:
        check.objective_description += f"; source objective at {reference_dtype}"
    return check


def canonical_graph_call(model, values, keys):
    r"""按声明字段映射执行模型并恢复规范输出名称。

    keys=None时直接使用传入values。提供映射时新建输入字典、共享值引用，
    Mapping输出经反向名称映射生成新字典，模型自身的字段副作用遵循其接口。

    Args:
        model (Callable): 实际模型，可为编译包装。
        values (Mapping): 规范输入字段。
        keys (Mapping[str,str] | None): 字面规范名到模型实际字段名映射。

    Returns:
        object: 恢复名称后的Mapping或模型实际返回的其他对象。

    Raises:
        ValueError: 字段映射目标重复或输入别名冲突。
    """
    if keys is None:
        return model(values)
    if len(set(keys.values())) != len(keys):
        raise ValueError("Native graph namespace maps distinct fields to the same key")
    mapped = {keys.get(name, name): value for name, value in values.items()}
    if len(mapped) != len(values):
        raise ValueError("Canonical graph fields collide in the native namespace")
    result = model(mapped)
    if not isinstance(result, Mapping):
        return result
    inverse = {actual: canonical for canonical, actual in keys.items()}
    return {inverse.get(name, name): value for name, value in result.items()}


def required_output_objective(predictions, outputs):
    r"""将全部声明输出投影为公共系数基中的实标量参数目标。

    数学定义为

    $$
     L=\sum_{k\in outputs}\operatorname{Re}\langle A_k,y_k\rangle.
    $$

    固定协向量由各输出形状、dtype和设备生成，各独立头进入同一参数目标。

    Args:
        predictions (Mapping[str,torch.Tensor]): 模型输出映射。
        outputs (Mapping | Sequence[str]): 声明输出名，函数按名称枚举。

    Returns:
        torch.Tensor: 全部输出共基协向量投影之和。

    Raises:
        VerificationError: 声明输出缺失、非张量、为空或输出名集合为空。
    """
    total = None
    for name in outputs:
        if name not in predictions or not isinstance(predictions[name], torch.Tensor):
            raise VerificationError(f"Missing parameter objective output {name}")
        value = predictions[name]
        if not value.numel():
            raise VerificationError(f"Empty parameter objective output {name}")
        if not value.is_floating_point() and not value.is_complex():
            value = value.to(dtype=torch.float64)
        term = _inner(_probe(value, 0.17, 1.13), value)
        total = term if total is None else total + term
    if total is None:
        raise VerificationError("Parameter objective requires declared outputs")
    return total


def verify_module_conversion(
    reference,
    target,
    variable,
    *,
    reference_forward,
    target_forward,
    outputs,
    loss_key,
    conversion=None,
    parameter_check=None,
    reference_energy=None,
    target_energy=None,
    energy_is_scalar=True,
    input_axes=(-1,),
    reference_parameter_objective=None,
    target_parameter_objective=None,
    parameter_objective_description=None,
    parameter_hvp_projections=3,
    seed=0,
    atol=None,
    rtol=None,
):
    r"""以显式模型回调和统一输出schema检查完整转换。

    输入导数使用loss_key。给出conversion时，自动参数目标由全部声明输出的
    协向量投影构成，也可同时提供两端自定义标量目标及说明。

    Args:
        reference (nn.Module): 实际来源模块。
        target (nn.Module): 转换后的目标模块。
        variable (torch.Tensor): 来源实际可微端点上的独立变量。
        reference_forward (Callable): 来源(module,variable)到声明输出的回调。
        target_forward (Callable): 对应目标回调。
        outputs (Mapping[str,Sequence[int]]): 必需输出名及表示轴。
        loss_key (str): 输入导数采用的必需输出。
        conversion (ConversionReport | None): 自动来源坐标参数映射。
        parameter_check (Callable | None): 显式参数检查回调，与conversion分支分别配置。
        reference_energy (Callable | None): 重建来源求导图、返回含同一loss_key张量的Mapping回调。
        target_energy (Callable | None): 对应目标求导图回调，同样返回含loss_key的Mapping。
        energy_is_scalar (bool): 对loss_key求和或采用共基协向量投影。
        input_axes (Sequence[int]): 输入梯度及HVP表示轴。
        reference_parameter_objective (Callable | None): 来源(module,variable)到实标量的自定义目标。
        target_parameter_objective (Callable | None): 对应目标标量函数。
        parameter_objective_description (str | None): 自定义参数目标的必需说明。
        parameter_hvp_projections (int): 自动参数检查的非负Hessian方向数。
        seed (int): CPU及输入CUDA设备的局部随机种子。
        atol (float | None): 前向和输入梯度绝对预算，None使用变量精度默认值。
        rtol (float | None): 对应相对预算。

    Returns:
        VerificationReport: 全部必需输出和实际来源坐标导数的成功检查范围，
            缺少参数或混合检查进入not_checked。

    Raises:
        ValueError: 回调不可调用、参数策略冲突或自定义标量目标配置不完整。
        VerificationError: schema、必需输出或已声明导数检查失败。
    """
    if not isinstance(outputs, Mapping) or not outputs:
        raise VerificationError("At least one required output must be declared")
    if loss_key not in outputs:
        raise VerificationError("Derivative objective must be a required output")
    if not callable(reference_forward) or not callable(target_forward):
        raise ValueError("Source and target forward callbacks must be callable")
    for callback in (
        reference_energy,
        target_energy,
        reference_parameter_objective,
        target_parameter_objective,
        parameter_check,
    ):
        if callback is not None and not callable(callback):
            raise ValueError("Declared verification callbacks must be callable")
    if conversion is not None and parameter_check is not None:
        raise ValueError("Declare conversion or parameter_check, not both")
    custom = (
        reference_parameter_objective is not None
        or target_parameter_objective is not None
    )
    if custom and (
        reference_parameter_objective is None
        or target_parameter_objective is None
        or not parameter_objective_description
    ):
        raise ValueError(
            "Custom parameter objectives require both callbacks and a description"
        )
    if custom and (conversion is None or parameter_check is not None):
        raise ValueError(
            "Custom parameter objectives require an automatic conversion check"
        )
    if conversion is not None:
        source_objective = (
            reference_parameter_objective
            if reference_parameter_objective is not None
            else (
                lambda module, value: required_output_objective(
                    reference_forward(module, value), outputs
                )
            )
        )
        native_objective = (
            target_parameter_objective
            if target_parameter_objective is not None
            else (
                lambda module, value: required_output_objective(
                    target_forward(module, value), outputs
                )
            )
        )
        parameter_check = parameter_gradient_check(
            conversion,
            reference,
            target,
            variable=variable,
            reference_objective=source_objective,
            target_objective=native_objective,
            seed=seed,
            parameter_hvp_projections=parameter_hvp_projections,
            objective_description=parameter_objective_description
            or "covector(" + ",".join(outputs) + ")",
        )
    return verify_pair(
        reference,
        target,
        variable=variable,
        outputs=outputs,
        loss_key=loss_key,
        reference_call=lambda value: reference_forward(reference, value),
        target_call=lambda value: target_forward(target, value),
        reference_energy=(lambda value: reference_energy(reference, value))
        if reference_energy is not None
        else None,
        target_energy=(lambda value: target_energy(target, value))
        if target_energy is not None
        else None,
        parameter_check=parameter_check,
        energy_is_scalar=energy_is_scalar,
        input_axes=input_axes,
        seed=seed,
        atol=atol,
        rtol=rtol,
    )
