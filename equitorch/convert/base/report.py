r"""转换状态、可执行映射与参数覆盖报告。

报告记录实际注册路径、固定/学习状态、共享对象及数学映射。
数值等价性由 equitorch.convert.base.verification 的独立验证报告描述。
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from collections.abc import Callable, Mapping
import torch
from torch import nn


@dataclass(frozen=True)
class StateEntry:
    r"""记录一个 state_dict 张量及其 Parameter 注册身份。

    Args:
        shape: 张量形状。
        dtype: 捕获时的数据类型字符串。
        device: 捕获时的设备字符串。
        trainable: 可训练参数为 True，冻结参数为 False，缓冲区为 None。
        aliases: 同一 Parameter 对象的全部注册路径，缓冲区为空元组。
    """

    shape: tuple[int, ...]
    dtype: str
    device: str
    trainable: bool | None
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class StateTransform:
    r"""描述从显式来源张量到一个完整目标张量的映射。

    Args:
        sources: 所有来源 state_dict 键的有序元组。
        target: 单个目标 state_dict 键。
        operation: 可审阅的数学坐标操作说明。
        source_shapes: 各来源张量形状，与 sources 顺序一致。
        target_shape: 目标完整张量形状。
        apply: 接收所有来源张量并返回完整目标张量的函数。
    """

    sources: tuple[str, ...]
    target: str
    operation: str
    source_shapes: tuple[tuple[int, ...], ...]
    target_shape: tuple[int, ...]
    apply: Callable = field(repr=False, compare=False)


@dataclass(frozen=True)
class ConstantTransform:
    r"""记录涉及非持久状态的固定缓冲区数值转移。

    两端均为已注册、requires_grad=False 的缓冲区，参数切向量使用独立的
    StateTransform 路径。持久性、形状及数值精度是该固定状态的元数据。

    Args:
        source: 来源注册路径。
        target: 目标注册路径。
        operation: 数学操作说明。
        source_shape: 来源形状。
        target_shape: 目标形状。
        source_persistent: 来源是否进入 state_dict。
        target_persistent: 目标是否进入 state_dict。
        source_dtype: 来源数据类型字符串。
        target_dtype: 目标数据类型字符串。
        source_device: 来源设备字符串。
        target_device: 目标设备字符串。
        apply: 作用于来源缓冲区张量的实际函数。
    """

    source: str
    target: str
    operation: str
    source_shape: tuple[int, ...]
    target_shape: tuple[int, ...]
    source_persistent: bool
    target_persistent: bool
    source_dtype: str
    target_dtype: str
    source_device: str
    target_device: str
    apply: Callable = field(repr=False, compare=False)


@dataclass(frozen=True)
class CacheStateTransform:
    r"""记录可选来源缓冲区到目标布尔缓存状态的提交计划。

    Args:
        source: 已注册可选来源缓冲区的路径。
        target: 目标模块中普通布尔属性的路径。
        ready: 规划时来源缓冲区值是否为非 None。
    """

    source: str
    target: str
    ready: bool


class ConversionError(ValueError):
    r"""携带转换报告的失败异常。

    首次错误消息进入 report.failures。修正来源、配置或映射后，新的转换
    通过独立 ConversionSession 组织。

    Args:
        message (str): 错误说明。
        report (ConversionReport): 保留实际状态、映射和首次失败的报告。
    """

    def __init__(self, message, report):
        super().__init__(message)
        self.report = report
        if not report.failures:
            report.failures.append(str(message))


def state_entries(model: nn.Module) -> dict[str, StateEntry]:
    r"""枚举 state_dict 张量和实际 Parameter 对象的共享别名。

    Args:
        model: 待记录的来源或目标模块。

    Returns:
        dict[str,StateEntry]: 各持久状态的形状、dtype、device、训练标志和别名。
            冻结参数参加枚举，同一参数的不同注册路径分别保存。
    """
    parameters = dict(model.named_parameters(remove_duplicate=False))
    groups = {}
    for name, value in parameters.items():
        groups.setdefault(id(value), []).append(name)
    return {
        name: StateEntry(
            tuple(value.shape),
            str(value.dtype),
            str(value.device),
            parameters[name].requires_grad if name in parameters else None,
            tuple(groups[id(parameters[name])]) if name in parameters else (),
        )
        for name, value in model.state_dict().items()
    }


@dataclass
class ConversionReport:
    r"""保存状态覆盖、共享关系及可执行参数映射。

    每条 StateTransform 产生一个完整目标张量，其他固定状态由生成分类或常量计划
    覆盖。冻结与可训练参数均参加覆盖、训练标志和
    独立实坐标维数检查。固定缓冲区的忽略/重建具有明确原因。
    complete 根据当前登记内容计算，映射求值和提交由 ConversionSession.finish 执行。

    Args:
        source: 来源 state_dict 元数据。
        target: 目标 state_dict 元数据。
        transforms: 单目标完整映射列表。
        ignored_source: 按具体理由分类的固定来源状态。
        generated_target: 由声明数学计划重建的固定目标状态。
        unsupported: 架构、表示或配置规划原因。
        constant_transforms: 固定缓冲区的显式数值映射。
        cache_states: 可选来源缓冲区到目标布尔属性的提交计划。
        failures: 首次转换异常消息列表。

    Note:
        网络输出、输入梯度和来源坐标参数导数的数值范围由 VerificationReport
        单独记录。映射函数保留在本报告对象中。
    """

    source: dict[str, StateEntry]
    target: dict[str, StateEntry]
    transforms: list[StateTransform] = field(default_factory=list)
    ignored_source: dict[str, str] = field(default_factory=dict)
    generated_target: dict[str, str] = field(default_factory=dict)
    unsupported: list[str] = field(default_factory=list)
    constant_transforms: list[ConstantTransform] = field(default_factory=list)
    cache_states: list[CacheStateTransform] = field(default_factory=list)
    failures: list[str] = field(default_factory=list)

    @classmethod
    def for_modules(cls, source: nn.Module, target: nn.Module) -> ConversionReport:
        r"""在转换前捕获两端状态形状、训练标志和共享别名。

        Args:
            source: 实际来源模块。
            target: 对应目标模块。

        Returns:
            ConversionReport: 具有两端元数据的新报告。
        """
        return cls(state_entries(source), state_entries(target))

    def record(
        self, sources, target: str, operation: str, transform: Callable | None = None
    ):
        r"""为一个目标状态登记完整可执行映射。

        来源和目标名须存在，每个目标只登记一次。transform=None 表示单来源、
        同形状恒等映射。来源与目标 dtype 不同会记入 operation 的转换说明。

        Args:
            sources (str | Sequence[str]): 全部来源键，顺序对应函数实参。
            target: 目标键。
            operation: 坐标操作说明。
            transform: 作用于所有来源张量的函数，None 使用恒等映射。
        """
        sources = (sources,) if isinstance(sources, str) else tuple(sources)
        if (
            not sources
            or target not in self.target
            or any(name not in self.source for name in sources)
        ):
            raise ConversionError(
                f"Unknown transform states: {sources} -> {target}", self
            )
        if any(item.target == target for item in self.transforms):
            raise ConversionError(
                "Declare one complete transform per target state, with all sources",
                self,
            )
        if transform is None:
            if (
                len(sources) != 1
                or self.source[sources[0]].shape != self.target[target].shape
            ):
                raise ConversionError(
                    "A nonidentity parameter transform requires an executable map", self
                )

            def transform(value):
                return value

        if {self.source[name].dtype for name in sources} != {self.target[target].dtype}:
            operation += f"; cast to {self.target[target].dtype}"
        self.transforms.append(
            StateTransform(
                sources,
                target,
                operation,
                tuple(self.source[name].shape for name in sources),
                self.target[target].shape,
                transform,
            )
        )

    def ignore(self, name: str, reason: str):
        r"""按明确理由登记一个固定来源状态。

        Args:
            name: 已知非参数状态名。
            reason: 非空分类原因。
        """
        if (
            not reason
            or name not in self.source
            or self.source[name].trainable is not None
        ):
            raise ConversionError(
                f"Cannot ignore parameter or unknown state: {name}", self
            )
        self.ignored_source[name] = reason

    def generate(self, name: str, reason: str):
        r"""登记由目标数学计划生成的固定状态。

        Args:
            name: 已知非参数目标状态名。
            reason: 非空重建原因。
        """
        if (
            not reason
            or name not in self.target
            or self.target[name].trainable is not None
        ):
            raise ConversionError(f"Cannot generate a missing parameter: {name}", self)
        self.generated_target[name] = reason

    @property
    def missing_source(self) -> tuple[str, ...]:
        r"""返回待映射或待分类的来源状态名。

        已消费 Parameter 的全部注册别名共同覆盖该独立坐标。

        Returns:
            tuple[str,...]: 排序后的来源缺项。
        """
        covered = {name for item in self.transforms for name in item.sources} | set(
            self.ignored_source
        )
        # Multiple registered module paths can name the very same Parameter.
        # A map consumes that independent coordinate once; its other names
        # remain aliases in StateEntry, not ignored learned/frozen state.
        for name in tuple(covered):
            entry = self.source.get(name)
            if entry is not None and entry.trainable is not None:
                covered.update(entry.aliases)
        return tuple(sorted(set(self.source) - covered))

    @property
    def missing_target(self) -> tuple[str, ...]:
        r"""返回待填充或待明确生成的目标状态名。

        Returns:
            tuple[str,...]: 排序后的目标缺项。
        """
        covered = {item.target for item in self.transforms} | set(self.generated_target)
        return tuple(sorted(set(self.target) - covered))

    @property
    def complete(self) -> bool:
        r"""检查登记覆盖、训练标志、别名、维数及失败原因。

        Returns:
            bool: 所有状态覆盖与结构检查满足、unsupported 和 failures 为空时为 True。
        """
        return not (
            self.missing_source
            or self.missing_target
            or self.unsupported
            or self.failures
            or self.parameter_issues()
        )

    def parameter_issues(self) -> list[str]:
        r"""列出训练标志、参数共享和独立实维数的不匹配。

        每个目标的参数来源须具有一致训练角色。来源共享对象与目标共享对象
        分别核对，复参数每个元素按两个实坐标计数。

        Returns:
            list[str]: 当前登记内容中的参数结构问题。
        """
        issues = []
        by_target = {item.target: item.sources for item in self.transforms}
        by_source = {}
        for item in self.transforms:
            for name in item.sources:
                by_source.setdefault(name, []).append(item.target)
            source_flags = {self.source[name].trainable for name in item.sources}
            target_flag = self.target[item.target].trainable
            learned = {flag for flag in source_flags if flag is not None}
            if (learned and (len(learned) != 1 or target_flag not in learned)) or (
                not learned and target_flag is not None
            ):
                issues.append(f"Trainability mismatch: {item.sources} -> {item.target}")
        for name, state in self.source.items():
            if len(state.aliases) > 1:
                destinations = {
                    target
                    for alias in state.aliases
                    for target in by_source.get(alias, ())
                }
                groups = {self.target[target].aliases for target in destinations}
                if len(groups) > 1:
                    issues.append(f"Source sharing was split: {state.aliases}")
        for name, state in self.target.items():
            if len(state.aliases) > 1:
                sources = {
                    source
                    for alias in state.aliases
                    for source in by_target.get(alias, ())
                }
                groups = {
                    self.source[source].aliases
                    for source in sources
                    if self.source[source].trainable is not None
                }
                if len(groups) > 1:
                    issues.append(
                        f"Target sharing merged distinct parameters: {state.aliases}"
                    )

        def dimensions(states):
            unique = {}
            for name, state in states.items():
                if state.trainable is not None:
                    key = state.aliases or (name,)
                    unique[key] = (
                        state.trainable,
                        math.prod(state.shape)
                        * (2 if state.dtype.startswith("torch.complex") else 1),
                    )
            return {
                flag: sum(size for active, size in unique.values() if active == flag)
                for flag in (False, True)
            }

        if dimensions(self.source) != dimensions(self.target):
            issues.append("Independent frozen/trainable parameter dimensions differ")
        return issues

    def validate_modules(self, source: nn.Module, target: nn.Module):
        r"""核对当前模块与报告捕获的结构及参数角色。

        比较状态名、形状、训练标志和别名，以及显式常量的形状、持久性和
        requires_grad。dtype/device 由当前映射求值读取。

        Args:
            source: 当前来源模块。
            target: 当前目标模块。
        """
        for label, before, model in (
            ("source", self.source, source),
            ("target", self.target, target),
        ):
            current = state_entries(model)
            if set(current) != set(before):
                raise ConversionError(f"Converted {label} state names changed", self)
            for name, entry in before.items():
                actual = current[name]
                if (actual.shape, actual.trainable, actual.aliases) != (
                    entry.shape,
                    entry.trainable,
                    entry.aliases,
                ):
                    raise ConversionError(
                        f"Converted {label} structure/trainability changed at {name}",
                        self,
                    )

        for item in self.constant_transforms:
            for label, model, name, shape, persistent in (
                (
                    "source",
                    source,
                    item.source,
                    item.source_shape,
                    item.source_persistent,
                ),
                (
                    "target",
                    target,
                    item.target,
                    item.target_shape,
                    item.target_persistent,
                ),
            ):
                try:
                    value = model.get_buffer(name)
                except AttributeError as error:
                    raise ConversionError(
                        f"Converted {label} constant buffer changed at {name}", self
                    ) from error
                if (
                    tuple(value.shape) != shape
                    or value.requires_grad
                    or (name in model.state_dict()) != persistent
                ):
                    raise ConversionError(
                        f"Converted {label} constant buffer contract changed at {name}",
                        self,
                    )

    def mapped_parameters(
        self,
        source_parameters: Mapping[str, torch.Tensor],
        *,
        target: nn.Module | None = None,
    ) -> dict[str, torch.Tensor]:
        r"""用当前来源张量求值参数映射并统一目标别名。

        只生成目标 Parameter 项，计算保留函数产生的 AD 连接。传入字典需含
        每条参数映射的全部来源键，包括该映射读取的固定缓冲区。

        Args:
            source_parameters: 当前来源参数及所需状态张量。
            target: 用于读取当前 dtype/device 的目标模块，None 使用捕获元数据。

        Returns:
            dict[str,torch.Tensor]: 目标参数坐标，合法别名绑定为同一 Tensor 对象。
        """
        self.require_complete()
        result = {}
        target_entries = self.target if target is None else state_entries(target)
        for item in self.transforms:
            if self.target[item.target].trainable is None:
                continue
            try:
                value = item.apply(*(source_parameters[name] for name in item.sources))
            except KeyError as error:
                raise ConversionError(
                    f"Parameter map lacks source state {error}", self
                ) from error
            if tuple(value.shape) != item.target_shape:
                raise ConversionError(
                    f"Parameter transform shape mismatch for {item.target}", self
                )
            target_state = target_entries[item.target]
            result[item.target] = value.to(
                dtype=getattr(torch, target_state.dtype.split(".")[-1]),
                device=target_state.device,
            )
        return self.resolve_parameter_aliases(result)

    def resolve_parameter_aliases(self, values):
        r"""将相等的目标参数别名值绑定到同一张量对象。

        Args:
            values (Mapping[str,torch.Tensor]): 完整目标参数映射值，也可包含缓冲区。

        Returns:
            dict[str,torch.Tensor]: 新映射，每个共享参数的全部名字使用同一张量。

        Raises:
            ConversionError: 缺少目标别名或同一共享坐标的映射值不相等。
        """
        result = dict(values)
        seen = set()
        for entry in self.target.values():
            aliases = entry.aliases
            if len(aliases) < 2 or aliases in seen:
                continue
            seen.add(aliases)
            if any(name not in result for name in aliases):
                raise ConversionError(
                    f"Missing target parameter alias maps: {aliases}", self
                )
            first = result[aliases[0]]
            if any(not torch.equal(first, result[name]) for name in aliases[1:]):
                raise ConversionError(
                    f"Conflicting target parameter alias values: {aliases}", self
                )
            for name in aliases:
                result[name] = first
        return result

    def to_dict(self) -> dict:
        r"""导出可检查的状态元数据和映射可执行标志。

        Returns:
            dict: 来源/目标状态、转换/常量映射元数据、分类原因、缺项、失败及完整性。
                apply 函数以 executable 布尔值表示，实际函数由报告对象持有。
        """
        from dataclasses import asdict

        return {
            "source": {key: asdict(value) for key, value in self.source.items()},
            "target": {key: asdict(value) for key, value in self.target.items()},
            "transforms": [
                {
                    "sources": item.sources,
                    "target": item.target,
                    "source_shapes": item.source_shapes,
                    "target_shape": item.target_shape,
                    "operation": item.operation,
                    "executable": callable(item.apply),
                }
                for item in self.transforms
            ],
            "constant_transforms": [
                {key: value for key, value in vars(item).items() if key != "apply"}
                | {"executable": callable(item.apply)}
                for item in self.constant_transforms
            ],
            "ignored_source": dict(self.ignored_source),
            "generated_target": dict(self.generated_target),
            "missing_source": self.missing_source,
            "missing_target": self.missing_target,
            "unsupported": list(self.unsupported),
            "failures": list(self.failures),
            "parameter_issues": self.parameter_issues(),
            "complete": self.complete,
        }

    def require_complete(self):
        r"""核对报告完整性并返回该报告。

        Returns:
            ConversionReport: 满足状态覆盖及参数结构检查的当前对象。

        Raises:
            ConversionError: 状态缺项、参数结构问题或已登记失败/不支持原因。
        """
        if not self.complete:
            raise ConversionError(
                f"Incomplete conversion: source={self.missing_source}, target={self.missing_target}, "
                f"unsupported={self.unsupported}, failures={self.failures}, issues={self.parameter_issues()}",
                self,
            )
        return self
