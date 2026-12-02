r"""以显式可执行映射规划并提交模块状态。
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import contextmanager

import torch
from torch import nn

from ...core._indexing import gather_axis
from .report import (
    ConversionError,
    ConversionReport,
    ConstantTransform,
    CacheStateTransform,
)


class _PlanningExecutionError(ConversionError):
    r"""在嵌套规划中保留张量执行失败及原异常链。
    """


class ConversionSession:
    r"""组织完整状态映射、数值校验和标准模块加载。

    每条 StateTransform 对应的目标张量由完整函数生成

    $$
     s'_j=C_j(s_{i_1},\ldots,s_{i_k}).
    $$

    会话记录构造时两端 state_dict 及形状、训练标志和参数别名。
    common 建立同名同形状候选，数学映射显式登记，固定缓冲区按实际角色分类。
    finish 在全部映射及数值校验后调用目标 strict state_dict 加载。

    Args:
        reference: 具有实际表示、状态和参数所有权的来源模块。
        target: 按相应数学配置构造的目标模块。

    Note:
        会话持有 state_dict 张量引用，用于结构和参数角色固定的规划与提交。
        可训练和冻结参数参加相同覆盖检查，固定状态通过相应常量计划登记。
    """

    def __init__(self, reference: nn.Module, target: nn.Module):
        if not isinstance(reference, nn.Module) or not isinstance(target, nn.Module):
            raise TypeError("Conversion requires source and target modules")
        self.reference = reference
        self.target = target
        self.source_state = reference.state_dict()
        self.target_state = target.state_dict()
        self.report = ConversionReport.for_modules(reference, target)
        self._maps = {}
        self._constant_maps = {}
        self._cache_states = []
        self._source_modules = {
            id(module): name
            for name, module in reversed(
                list(reference.named_modules(remove_duplicate=False))
            )
        }
        self._target_modules = {
            id(module): name
            for name, module in reversed(
                list(target.named_modules(remove_duplicate=False))
            )
        }

    @contextmanager
    def planning(self):
        r"""为架构、元数据及规划执行错误附加当前报告。

        表示/形状/配置元数据错误记录到 unsupported，张量 RuntimeError 记录为
        规划执行失败。嵌套规划沿用最外层报告并保留首次错误。
        映射的最终数值求值和提交在该上下文之后执行。

        Yields:
            ConversionSession: 用于登记映射的当前会话。

        Raises:
            ConversionError: 规划失败，携带实际报告和原异常链。
        """
        if self.report.failures:
            raise ConversionError(
                "A failed conversion requires a new transaction", self.report
            )
        try:
            yield self
        except _PlanningExecutionError as error:
            if error.report is self.report:
                raise
            raise _PlanningExecutionError(str(error), self.report) from error
        except ConversionError as error:
            if error.report is self.report:
                reason = str(error)
                if reason not in self.report.unsupported:
                    self.report.unsupported.append(reason)
                raise
            reason = str(error)
            if reason not in self.report.unsupported:
                self.report.unsupported.append(reason)
            raise ConversionError(reason, self.report) from error
        except (
            ValueError,
            TypeError,
            KeyError,
            IndexError,
            AttributeError,
            ArithmeticError,
        ) as error:
            reason = str(error) or type(error).__name__
            if reason not in self.report.unsupported:
                self.report.unsupported.append(reason)
            raise ConversionError(reason, self.report) from error
        except RuntimeError as error:
            raise _PlanningExecutionError(str(error), self.report) from error

    def source_name(self, module: nn.Module, member: str = "") -> str:
        r"""解析实际注册来源模块的成员路径。

        Args:
            module: 属于来源注册树的模块对象。
            member: 成员名，空字符串表示模块路径本身。

        Returns:
            str: 来源根下的注册路径，根模块本身的路径为空字符串。
        """
        prefix = self._source_modules[id(module)]
        return ".".join(part for part in (prefix, member) if part)

    def target_name(self, module: nn.Module, member: str = "") -> str:
        r"""解析实际注册目标模块的成员路径。

        Args:
            module: 属于目标注册树的模块对象。
            member: 成员名，空字符串表示模块路径本身。

        Returns:
            str: 目标根下的注册路径。
        """
        prefix = self._target_modules[id(module)]
        return ".".join(part for part in (prefix, member) if part)

    def has_mapping(self, target: str) -> bool:
        r"""查询目标状态是否已有参数或常量映射。

        Args:
            target: 目标完整状态名。

        Returns:
            bool: 已登记对应完整映射时为 True。
        """
        return target in self._maps or target in self._constant_maps

    def target_parameter(self, parameter: nn.Parameter) -> str:
        r"""从目标 Parameter 对象定位实际注册名。

        Args:
            parameter: 目标模块树中的参数对象，包含冻结参数。

        Returns:
            str: 该对象的第一个注册路径。

        Raises:
            ConversionError: 参数对象属于目标注册树之外。
        """
        for name, value in self.target.named_parameters(remove_duplicate=False):
            if value is parameter:
                return name
        raise ConversionError("Target parameter is not registered", self.report)

    def add(
        self,
        sources,
        target: str,
        *,
        operation="identity",
        transform: Callable | None = None,
    ):
        r"""登记从全部来源到单个完整目标张量的函数。

        同一目标的相同恒等候选可重复登记，其他重复目标映射产生错误。

        Args:
            sources (str | Sequence[str]): 全部来源状态名。
            target (str): 完整目标状态名。
            operation (str): 数学操作说明。
            transform: 函数接收有序来源张量，None 使用单来源同形状恒等。
        """
        sources = (sources,) if isinstance(sources, str) else tuple(sources)
        if target in self._maps:
            existing = self._maps[target]
            if (
                existing.sources == sources
                and existing.operation.split(";")[0] == operation == "identity"
            ):
                return
            raise ConversionError(f"Duplicate target conversion {target}", self.report)
        self.report.record(sources, target, operation, transform=transform)
        self._maps[target] = self.report.transforms[-1]

    def replace_identity(self, sources, target, *, operation, transform):
        r"""将同名恒等候选改为显式数学坐标映射。

        Args:
            sources (str | Sequence[str]): 完整来源名集合。
            target (str): 已有恒等候选或待登记的目标名。
            operation (str): 实际数学操作说明。
            transform (Callable): 从全部来源产生目标张量的函数。

        Raises:
            ConversionError: 目标已有显式非恒等映射。
        """
        if target in self._maps:
            if self._maps[target].operation.split(";")[0] != "identity":
                raise ConversionError(
                    f"Cannot overwrite an existing explicit map at {target}",
                    self.report,
                )
            self._maps.pop(target)
            self.report.transforms = [
                item for item in self.report.transforms if item.target != target
            ]
        self.add(sources, target, operation=operation, transform=transform)

    def compose(self, target, *, operation, transform):
        r"""在已有完整映射外组合另一个数学函数。

        最终函数按 transform(previous.apply(*sources)) 求值，并保留原来源列表。

        Args:
            target (str): 已有完整映射的目标名。
            operation (str): 外层坐标操作说明。
            transform (Callable): 作用于已有映射张量的函数。

        Raises:
            ConversionError: 原映射缺少或 transform 不可调用。
        """
        if target not in self._maps or not callable(transform):
            raise ConversionError(
                "Composition requires an existing map and callable transform",
                self.report,
            )
        previous = self._maps.pop(target)
        self.report.transforms = [
            item for item in self.report.transforms if item.target != target
        ]
        self.add(
            previous.sources,
            target,
            operation=f"{operation} after ({previous.operation})",
            transform=lambda *values: transform(previous.apply(*values)),
        )

    def common(self, source: nn.Module | None = None, target: nn.Module | None = None):
        r"""登记同名同形状候选并核对已识别模块的数学配置。

        参数与指定固定缓冲区按相对注册路径匹配。标量网络、球面/标量归一化、
        径向、物种嵌入和球谐等识别分支进一步核对配置或登记显式尺度映射。

        Args:
            source: 来源注册子树，None 使用会话根。
            target: 对应目标注册子树，None 使用会话根。
        """
        source = self.reference if source is None else source
        target = self.target if target is None else target
        prefix_s = self.source_name(source)
        prefix_t = self.target_name(target)
        for relative in target.state_dict():
            src = ".".join(part for part in (prefix_s, relative) if part)
            dst = ".".join(part for part in (prefix_t, relative) if part)
            if dst in self._maps or src not in self.report.source:
                continue
            entry = self.report.target[dst]
            identity_buffer = relative.rsplit(".", 1)[-1] in (
                "balance_degree_weight",
                "offset",
                "running_mean",
                "running_var",
                "num_batches_tracked",
                "bessel_weights",
                "_rmax_recip",
                "lower",
                "upper",
            )
            if (entry.trainable is not None or identity_buffer) and self.report.source[
                src
            ].shape == entry.shape:
                self.add(src, dst)

        from ...nn.feature_normalization import SphericalNorm, ScalarNorm
        from ...nn.scalar_network import (
            ScaledScalarLinear,
            DeepLinearProduct,
            ScalarFeedForward,
            ScalarGatedProduct,
            ScalarAffine,
        )
        from ...nn.mlp import ScalarMLPFunction
        from ...nn.models.fairchem.radial import RadialMLP
        from ...nn.models.allegro.edgeembed import ProductTypeEmbedding
        from ...nn.models.allegro.scalarembed import TwoBodySplineScalarEmbed
        from ...nn.models.allegro.spline import PerClassSpline
        from ...nn.models.allegro.tensorembed import TwoBodySphericalHarmonicTensorEmbed
        from ...nn.models.nequip.embedding import SphericalHarmonicEdgeAttrs
        from ...nn.models.nequip.pair_potential import ZBL
        from ..modules.pair_potential import map_zbl
        from ...nn.spherical_harmonics import SphericalHarmonicEmbedding
        from ..modules.spherical_harmonics import (
            check_spherical_embedding,
            map_tensor_embedding_order,
        )
        from ..models.allegro import check_invariant_embedding
        from ..modules.scalar_network import map_scalar_layer, check_scalar_mlp
        from ..modules.regularization import (
            _check_torch_scalar_branch,
            check_scalar_feed_forward,
            check_scalar_gated_product,
        )

        for relative, module in target.named_modules():
            if isinstance(module, RadialMLP):
                _check_torch_scalar_branch(
                    self,
                    source.get_submodule(relative).net,
                    module.net,
                    slot=relative or "UMA_radial",
                )
            elif isinstance(module, ZBL):
                map_zbl(self, source.get_submodule(relative), module)
            elif isinstance(module, PerClassSpline):
                original = source.get_submodule(relative)
                fields = ("num_classes", "num_channels", "num_splines", "spline_span")
                frequency = (
                    original.frequency
                    if isinstance(original, PerClassSpline)
                    else original._const
                )
                if (
                    any(
                        getattr(original, name) != getattr(module, name)
                        for name in fields
                    )
                    or frequency != module.frequency
                ):
                    raise ConversionError(
                        "Spline basis definition differs", self.report
                    )
            elif isinstance(module, TwoBodySplineScalarEmbed):
                original = source.get_submodule(relative)
                output_dtype = (
                    original.output_dtype
                    if isinstance(original, TwoBodySplineScalarEmbed)
                    else original._output_dtype
                )
                if output_dtype != module.output_dtype:
                    raise ConversionError(
                        "Spline output dtype policy differs", self.report
                    )
            elif isinstance(
                module, (ProductTypeEmbedding, TwoBodySphericalHarmonicTensorEmbed)
            ):
                check_invariant_embedding(self, source.get_submodule(relative), module)
                if isinstance(module, TwoBodySphericalHarmonicTensorEmbed):
                    map_tensor_embedding_order(
                        self, source.get_submodule(relative), module
                    )
            elif isinstance(module, SphericalHarmonicEdgeAttrs):
                original = source.get_submodule(relative)
                if original._output_dtype != module._output_dtype:
                    raise ConversionError("SH output dtype policy differs", self.report)
            elif isinstance(module, SphericalHarmonicEmbedding):
                check_spherical_embedding(self, source.get_submodule(relative), module)
            elif isinstance(module, ScalarGatedProduct):
                check_scalar_gated_product(
                    self,
                    source.get_submodule(relative),
                    module,
                    slot=relative or "scalar_product",
                )
            elif isinstance(module, ScalarFeedForward):
                check_scalar_feed_forward(
                    self,
                    source.get_submodule(relative),
                    module,
                    slot=relative or "scalar_readout",
                )
            elif isinstance(module, ScalarAffine):
                original = source.get_submodule(relative)
                if (
                    isinstance(original, ScalarAffine)
                    and original.matrix_execution != module.matrix_execution
                ):
                    raise ConversionError(
                        "Native scalar affine matrix execution differs", self.report
                    )
            elif isinstance(module, ScalarMLPFunction):
                check_scalar_mlp(self, source.get_submodule(relative), module)
            elif isinstance(module, (ScaledScalarLinear, DeepLinearProduct)):
                map_scalar_layer(self, source.get_submodule(relative), module)
            elif isinstance(module, SphericalNorm):
                self.spherical_norm(source.get_submodule(relative), module)
            elif isinstance(module, ScalarNorm):
                self.scalar_norm(source.get_submodule(relative), module)

    def constant_buffer(
        self,
        source,
        source_member,
        target,
        target_member,
        *,
        operation="fixed buffer identity",
        transform=None,
        replace=False,
    ):
        r"""规划已注册固定缓冲区的实际数值转移。

        两端缓冲区须 requires_grad=False。两端均持久时采用普通状态映射，
        含非持久状态时记录 ConstantTransform，来源值在规划时取独立快照。

        Args:
            source (nn.Module): 来源注册模块。
            source_member (str): 来源直接缓冲区名。
            target (nn.Module): 目标注册模块。
            target_member (str): 目标直接缓冲区名。
            operation (str): 数学操作说明。
            transform (Callable | None): 作用于来源张量的函数，None 使用恒等。
            replace (bool): 非持久目标在提交时赋新张量存储，保留旧前向快照引用。
        """
        if not isinstance(replace, bool):
            raise ConversionError("Buffer replacement policy must be bool", self.report)
        original = dict(source.named_buffers(recurse=False)).get(source_member)
        destination = dict(target.named_buffers(recurse=False)).get(target_member)
        if (
            original is None
            or destination is None
            or original.requires_grad
            or destination.requires_grad
        ):
            raise ConversionError(
                "Constant maps require registered non-differentiable buffers",
                self.report,
            )
        src = self.source_name(source, source_member)
        dst = self.target_name(target, target_member)
        if replace:
            if dst in self.target_state:
                raise ConversionError(
                    "Snapshot replacement requires a nonpersistent target buffer",
                    self.report,
                )
            operation += "; replace snapshot buffer storage"
        apply = (lambda value: value) if transform is None else transform
        if src in self.source_state and dst in self.target_state:
            if tuple(original.shape) == tuple(destination.shape) and transform is None:
                self.add(src, dst)
            else:
                self.add(src, dst, operation=operation, transform=apply)
            return
        if self.has_mapping(dst):
            raise ConversionError(f"Duplicate constant map at {dst}", self.report)
        item = ConstantTransform(
            src,
            dst,
            operation,
            tuple(original.shape),
            tuple(destination.shape),
            src in self.source_state,
            dst in self.target_state,
            str(original.dtype),
            str(destination.dtype),
            str(original.device),
            str(destination.device),
            apply,
        )
        self.report.constant_transforms.append(item)
        self._constant_maps[dst] = (
            item,
            original.detach().clone(),
            destination,
            (target, target_member) if replace else None,
        )
        if src in self.source_state:
            self.report.ignore(
                src, "Actual fixed buffer transferred with constant metadata"
            )
        if dst in self.target_state:
            self.report.generate(
                dst,
                "Actual nonpersistent source buffer preserved by an executed constant map",
            )

    def scalar_norm(self, source: nn.Module, target: nn.Module):
        r"""核对标量 RMS 的执行配置并登记仿射状态。

        检查通道/特征组共享、epsilon、统计精度、仿射前后的dtype恢复及参数形状。
        SeZM 的实际 epsilon 张量经固定缓冲区计划迁移，EV3 按其标量 RMS 配置匹配。

        Args:
            source: 实际 SeZM 标量/特征组 RMS 或 EV3 RMSNorm。
            target: 具有相应算术和共享配置的 ScalarNorm。
        """
        if hasattr(source, "adam_scale"):
            focus = getattr(source, "n_focus", None)
            focus_shape = () if focus is None else (focus,)
            shared_single_focus = focus == 1 and not target.affine_batch_shape
            dtype = (
                target.weight.dtype
                if target.compute_dtype == "parameter"
                else target.compute_dtype
            )
            valid = (
                source.channels == target.num_channels
                and (target.affine_batch_shape == focus_shape or shared_single_focus)
                and target.epsilon == source.eps
                and dtype == source.dtype
                and not target.cast_before_affine
                and target.restore_input_dtype
                and target.epsilon_value is not None
            )
            member = "adam_scale"
        else:
            # EV3's scalar RMS computes in fp32, restores x before affine,
            # then follows parameter promotion. This differs from SeZM.
            valid = (
                type(source).__name__ == "RMSNorm"
                and source.num_channels == target.num_channels
                and not target.affine_batch_shape
                and target.epsilon == source.eps
                and target.compute_dtype == torch.float32
                and target.cast_before_affine
                and not target.restore_input_dtype
                and target.epsilon_value is None
            )
            shared_single_focus = False
            member = "weight"
        if not valid:
            self.report.unsupported.append(
                "Scalar normalization execution policy/sharing differs"
            )
            raise ConversionError(self.report.unsupported[-1], self.report)
        if member == "adam_scale":
            if source.eps_tensor.ndim != 0 or bool((source.eps_tensor < 0).any()):
                raise ConversionError(
                    "Source scalar epsilon must be a nonnegative scalar", self.report
                )
            self.constant_buffer(
                source,
                "eps_tensor",
                target,
                "epsilon_value",
                operation="actual source scalar epsilon, including constructor rounding",
            )
        self.add(
            self.source_name(source, member),
            self.target_name(target, "weight"),
            operation="single shared focus scale to scalar channels"
            if shared_single_focus
            else "identity",
            transform=(lambda value: value.squeeze(0)) if shared_single_focus else None,
        )

    def spherical_norm(self, source: nn.Module, target: nn.Module):
        r"""核对球面统计、存储与精度策略并映射仿射状态。

        来源配置确定 degree/higher/all scope、标量中心化、degree平衡、系数次序、
        特征组轴及仿射存储。实际 epsilon 和统计权重分别按对应固定状态迁移。
        目标提供统计权重时要求其进入检查点状态。

        Args:
            source: 已识别来源球面归一化模块。
            target: 相应 SphericalNorm。
        """
        if (
            target.statistic_weights is not None
            and self.target_name(target, "statistic_weights") not in self.target_state
        ):
            self.report.unsupported.append(
                "Converted normalization statistics require checkpoint persistence"
            )
            raise ConversionError(self.report.unsupported[-1], self.report)
        if hasattr(source, "adam_scale"):
            if (
                source.lmax != target.lmax
                or source.channels != target.num_channels
                or target.affine_batch_shape != (source.n_focus,)
            ):
                raise ConversionError(
                    "Source/target focus norm configuration differs", self.report
                )
            reduced = hasattr(source, "degree_index_m")
            if target.layout.mmax != (source.mmax if reduced else source.lmax):
                self.report.unsupported.append(
                    "Focus normalization coefficient layout differs"
                )
                raise ConversionError(self.report.unsupported[-1], self.report)
            indices = source.degree_index_m if reduced else source.expand_index
            degrees = tuple(int(value) for value in indices.tolist())
            if degrees != tuple(label[0] for label in target.layout.components):
                self.report.unsupported.append(
                    "Normalization coefficient degree labels differ"
                )
                raise ConversionError(
                    "Normalization coefficient degree labels differ", self.report
                )
            if not (
                target.scope == "all"
                and target.normalization == "component"
                and target.center_scalar
                and target.balance_degrees
                and target.policy.fused_channels
                and target.policy.affine_order == "sequential"
                and target.policy.inverse == "rsqrt"
                and target.policy.epsilon_tensor
                and target.policy.restore_input_dtype
                and not target.policy.disable_cpu_autocast
                and not target.policy.channels_first
                and target.epsilon == source.eps
                and target.compute_dtype == source.dtype
            ):
                self.report.unsupported.append(
                    "Focus normalization requires its declared fused statistic/affine policy"
                )
                raise ConversionError(self.report.unsupported[-1], self.report)
            if source.eps_tensor.ndim != 0 or bool((source.eps_tensor < 0).any()):
                raise ConversionError(
                    "Source spherical epsilon must be a nonnegative scalar", self.report
                )
            self.constant_buffer(
                source,
                "eps_tensor",
                target,
                "epsilon_value",
                operation="actual source spherical epsilon, including constructor rounding",
            )
            self.add(
                self.source_name(source, "adam_scale"),
                self.target_name(target, "weight"),
                operation="focus/degree affine storage",
                transform=(lambda value: value if reduced else value.transpose(0, 1)),
            )
            self.add(
                self.source_name(source, "bias0" if reduced else "bias"),
                self.target_name(target, "bias"),
            )
            self.add(
                self.source_name(source, "balance_weight"),
                self.target_name(target, "statistic_weights"),
                operation="fused coefficient/channel weights to column",
                transform=lambda value: value.reshape(-1, 1),
            )
            self.report.ignore(
                self.source_name(
                    source, "degree_index_m" if reduced else "expand_index"
                ),
                "Exact source coefficient/degree order verified against the target layout",
            )
            return
        if source.lmax != target.lmax or source.num_channels != target.num_channels:
            raise ConversionError(
                "Source/target normalization degree/channel configuration differs",
                self.report,
            )
        from ...nn.feature_normalization import NormalizationPolicy

        profiles = {
            "EquivariantLayerNormArray": "degree",
            "EquivariantLayerNormArraySphericalHarmonics": "higher",
            "EquivariantRMSNormArraySphericalHarmonics": "all",
            "EquivariantRMSNormArraySphericalHarmonicsV2": "all",
            "EquivariantLayerNorm": "degree",
            "EquivariantSeparableLayerNorm": "higher",
            "EquivariantMergeLayerNorm": "all",
        }
        source_class = type(source).__name__
        if source_class not in profiles:
            self.report.unsupported.append(
                "Unknown spherical normalization source profile"
            )
            raise ConversionError(self.report.unsupported[-1], self.report)
        expected_scope = profiles[source_class]
        expected_center = getattr(source, "centering", expected_scope != "all")
        if (
            target.scope != expected_scope
            or target.normalization != source.normalization
            or target.center_scalar != expected_center
            or (
                source.normalization == "component"
                and expected_scope != "degree"
                and target.balance_degrees
                != getattr(source, "std_balance_degrees", False)
            )
            or target.epsilon != float(source.eps)
        ):
            self.report.unsupported.append(
                "Source/target normalization statistic/centering/epsilon configuration differs"
            )
            raise ConversionError(self.report.unsupported[-1], self.report)
        expected_policy = NormalizationPolicy(
            channels_first=source_class
            in ("EquivariantSeparableLayerNorm", "EquivariantMergeLayerNorm"),
            disable_cpu_autocast=type(source).__module__.endswith(".uma.nn.layer_norm"),
        )
        if (
            target.policy != expected_policy
            or target.layout.mmax != source.lmax
            or target.layout.order != "l_major"
            or target.affine_batch_shape
        ):
            self.report.unsupported.append(
                "Spherical normalization execution policy/layout differs"
            )
            raise ConversionError(self.report.unsupported[-1], self.report)
        if target.weight is not None:
            self.add(
                self.source_name(source, "affine_weight"),
                self.target_name(target, "weight"),
            )
        if target.bias is not None:
            self.add(
                self.source_name(source, "affine_bias"),
                self.target_name(target, "bias"),
            )
        if target.scalar_norm is not None:
            self.common(source.norm_l0, target.scalar_norm)
        source_value = getattr(source, "balance_degree_weight", None)
        if source_value is not None and target.statistic_weights is not None:
            self.constant_buffer(
                source,
                "balance_degree_weight",
                target,
                "statistic_weights",
                operation="coefficient statistic weights to canonical column",
                transform=lambda value: value.reshape(-1, 1),
            )
        elif source_value is not None:
            source_key = self.source_name(source, "balance_degree_weight")
            if source_key in self.source_state:
                self.report.ignore(
                    source_key,
                    "Coefficient weights unused by the declared norm-sum/degree preset",
                )
        elif target.statistic_weights is not None:
            target_key = self.target_name(target, "statistic_weights")
            if target_key in self.target_state:
                self.report.generate(
                    target_key,
                    "Declared fixed coefficient weights reconstructed by the normalization plan",
                )

    def so3_linear(self, source: nn.Module, target: nn.Module):
        r"""把实际来源角阶矩阵行映射到目标块线性权重。

        核对最高阶、输入/输出通道及偏置。来源 expand_index 对每个表示块须选择
        一个独立矩阵行，合法的行排列经 gather 吸收到扁平目标权重。

        Args:
            source: 具有 weight、expand_index 等实际元数据的来源逐阶线性。
            target: 具有规范 PerIrrepLinear 的目标 SO3_Linear 包装。
        """
        shape = (target.lmax + 1, target.out_features, target.in_features)
        if (
            any(
                getattr(source, name) != getattr(target, name)
                for name in ("lmax", "in_features", "out_features")
            )
            or tuple(source.weight.shape) != shape
            or (source.bias is None) != (target.linear.bias is None)
        ):
            raise ConversionError(
                "SO3 degree/channel/bias declarations differ", self.report
            )
        layout = target.linear.input_layout
        index = source.expand_index
        if index.shape != (layout.dim,) or index.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ConversionError(
                "SO3 source degree expansion shape/dtype differs", self.report
            )
        indices = index.detach().cpu().tolist()
        rows = tuple(indices[block.start] for block in layout.blocks)
        if tuple(sorted(rows)) != tuple(range(shape[0])) or any(
            any(value != row for value in indices[block.start : block.stop])
            for block, row in zip(layout.blocks, rows)
        ):
            raise ConversionError(
                "SO3 source expansion must select one distinct matrix per irrep",
                self.report,
            )
        self.add(
            self.source_name(source, "weight"),
            self.target_name(target.linear, "weights"),
            operation="source degree-row gather and canonical matrix flatten",
            transform=lambda value: gather_axis(
                value,
                torch.tensor(rows, dtype=torch.long, device=value.device),
                dim=0,
            ).reshape(-1),
        )
        if target.linear.bias is not None:
            src = self.source_name(source, "bias")
            dst = self.target_name(target.linear, "bias")
            if self.report.source[src].shape == self.report.target[dst].shape:
                self.add(src, dst)
            else:
                self.add(
                    src,
                    dst,
                    operation="independent scalar bias flatten",
                    transform=lambda value: value.reshape(-1),
                )

    def cache_state(self, source, source_member, target, target_member):
        r"""记录来源可选缓冲区的存在性到目标布尔状态。

        在规划时读取 source._buffers[source_member]，其为非 None 张量时 ready=True，
        None 时为 False。目标标志须为其实例字典中的普通 bool，提交时更新。

        Args:
            source (nn.Module): 具有已注册可选缓存缓冲区的来源模块。
            source_member (str): 该来源缓冲区的直接名字。
            target (nn.Module): 持有普通布尔标志的注册目标模块。
            target_member (str): 目标实例字典中的既有布尔属性名。
        """
        if (
            source_member not in source._buffers
            or type(target.__dict__.get(target_member)) is not bool
        ):
            raise ConversionError(
                "Cache state requires an optional source buffer and native boolean flag",
                self.report,
            )
        value = source._buffers[source_member]
        if value is not None and (
            not isinstance(value, torch.Tensor) or value.requires_grad
        ):
            raise ConversionError(
                "Cache must be a non-differentiable buffer", self.report
            )
        item = CacheStateTransform(
            self.source_name(source, source_member),
            self.target_name(target, target_member),
            value is not None,
        )
        if any(old.target == item.target for old in self.report.cache_states):
            raise ConversionError("Duplicate cache state conversion", self.report)
        self.report.cache_states.append(item)
        self._cache_states.append(
            (target, target_member, target.__dict__[target_member], item.ready)
        )

    def so2_blocks(self, source_blocks, primitive: nn.Module):
        r"""按目标频率顺序拼接来源实/虚复线性矩阵。

        目标使用显式输入/输出通道、相同基础频率表示、complex mixing及无偏置。
        逐块核对频率、通道和矩阵形状，快照来源使用其独立转换计划。

        Args:
            source_blocks (Sequence[nn.Module]): 按目标频率顺序排列的来源块。
            primitive: 目标 SO2Linear 原语。
        """
        source_blocks = list(source_blocks)
        if any(type(block).__name__ == "SO2_m_Conv_Block" for block in source_blocks):
            raise ConversionError(
                "Detached cached SO2 source requires snapshot conversion", self.report
            )
        if len(source_blocks) != len(primitive.weight_shapes):
            raise ConversionError("SO2 frequency block count differs", self.report)
        if (
            primitive.mixing != "complex"
            or not primitive.input_layout.channeled
            or not primitive.output_layout.channeled
            or primitive.irreps_in != primitive.irreps_out
            or primitive.bias is not None
        ):
            raise ConversionError(
                "SO2 complete input/output storage differs", self.report
            )
        for block, (m, shape) in zip(source_blocks, primitive.weight_shapes.items()):
            if block.m != m:
                raise ConversionError(
                    f"SO2 source frequency differs at m={m}", self.report
                )
            names = (
                ("num_in_channels", "num_out_channels")
                if type(block).__name__ == "SO2MLinear"
                else ("sphere_channels", "m_output_channels")
            )
            if (
                tuple(getattr(block, name) for name in names)
                != (primitive.C_in, primitive.C_out)
                or block.fc.bias is not None
            ):
                raise ConversionError(
                    f"SO2 source channel/bias declaration differs at m={m}", self.report
                )
            if tuple(block.fc.weight.shape) != shape:
                raise ConversionError(f"SO2 block shape differs at m={m}", self.report)
        if source_blocks:
            self.add(
                tuple(self.source_name(block.fc, "weight") for block in source_blocks),
                self.target_name(primitive, "weights"),
                operation="m-ascending real/imag matrix concatenation",
                transform=lambda *values: torch.cat(
                    [value.reshape(-1) for value in values]
                ),
            )

    def _convert_tensor(self, item, values, expected, *, constant=False):
        r"""求值完整映射并检查目标形状、转换前后有限值及dtype/device。
        """
        try:
            value = item.apply(*values)
        except ConversionError:
            raise
        except (ValueError, TypeError, RuntimeError, IndexError, KeyError) as error:
            raise ConversionError(
                f"State transform failed at {item.target}: {error}", self.report
            ) from error
        label = "constant buffer" if constant else "converted state"
        if not isinstance(value, torch.Tensor):
            raise ConversionError(f"Non-tensor {label} at {item.target}", self.report)
        if tuple(value.shape) != item.target_shape:
            description = "Constant buffer" if constant else "Converted"
            raise ConversionError(
                f"{description} shape mismatch at {item.target}", self.report
            )
        if (value.is_floating_point() or value.is_complex()) and not torch.isfinite(
            value
        ).all():
            raise ConversionError(f"Nonfinite {label} at {item.target}", self.report)
        converted = value.detach().to(dtype=expected.dtype, device=expected.device)
        if (
            converted.is_floating_point() or converted.is_complex()
        ) and not torch.isfinite(converted).all():
            raise ConversionError(
                f"Nonfinite {label} after dtype cast at {item.target}", self.report
            )
        return converted

    def finish(
        self,
        *,
        source_constant: Callable[[str], str | None],
        target_constant: Callable[[str], str | None],
    ) -> ConversionReport:
        r"""求值所有完整映射并按标准模块加载语义提交。

        先分类固定状态并检查覆盖/参数结构，再检查全部映射张量的形状和有限值，
        按目标dtype/device转换并复查。共享参数值一致后，strict加载持久状态，
        随后提交非持久缓冲区与缓存标志。加载阶段调用目标的state_dict接口及其钩子。

        Args:
            source_constant: 从未消费固定来源键得到非空分类原因或 None 的函数。
            target_constant: 从待生成固定目标键得到非空重建原因或 None 的函数。

        Returns:
            ConversionReport: 记录完整状态、映射及分类结果的报告。
        """
        used = {key for item in self.report.transforms for key in item.sources}
        for key, entry in self.report.source.items():
            if key not in used and entry.trainable is None:
                reason = (
                    "Empty structural state for a disabled operation"
                    if self.source_state[key].numel() == 0
                    else source_constant(key)
                )
                if reason:
                    self.report.ignore(key, reason)
        for key, entry in self.report.target.items():
            if not self.has_mapping(key) and entry.trainable is None:
                reason = (
                    "Empty target structural state"
                    if self.target_state[key].numel() == 0
                    else target_constant(key)
                )
                if reason:
                    self.report.generate(key, reason)
        self.report.require_complete()
        result = dict(self.target_state)
        with torch.no_grad():
            for item in self.report.transforms:
                result[item.target] = self._convert_tensor(
                    item,
                    tuple(self.source_state[name] for name in item.sources),
                    self.target_state[item.target],
                )
            constant_updates = []
            for name, (
                item,
                original,
                destination,
                replacement,
            ) in self._constant_maps.items():
                value = self._convert_tensor(
                    item, (original,), destination, constant=True
                )
                if item.target_persistent:
                    result[name] = value
                else:
                    constant_updates.append((destination, value, replacement))
        for module, member, previous, _ in self._cache_states:
            if module.__dict__.get(member) is not previous:
                raise ConversionError(
                    "Native cache state changed during conversion planning", self.report
                )
        # All validation precedes the first copy into a target parameter/buffer.
        result = self.report.resolve_parameter_aliases(result)
        self.target.load_state_dict(result, strict=True)
        with torch.no_grad():
            for destination, value, replacement in constant_updates:
                if replacement is None:
                    destination.copy_(value)
                else:
                    module, member = replacement
                    setattr(module, member, value)
        for module, member, _, ready in self._cache_states:
            module.__dict__[member] = ready
        return self.report
