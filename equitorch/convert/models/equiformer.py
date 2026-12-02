r"""共享球面矩阵、局部注意力、前馈及物理模型的状态转换。

架构类别2和3分别使用其实际来源元数据。独立模块与完整模型复用同一会话，
连接学习参数、固定网格/统计量及局部坐标边界。完整模型由调用方按数学配置
先行构造，转换报告保存参数坐标映射及状态覆盖，数值验证另行声明求导目标。
"""

import inspect
import torch

from ..base.session import ConversionSession
from ..base.report import ConversionError
from ..modules.grid import map_spherical_grid
from ..modules.regularization import (
    check_regularization,
    check_scalar_dropout,
    check_scalar_feed_forward,
    check_ev3_activation_policy,
    check_ev3_attention_stochastic,
    check_ev2_activation_policy,
    _check_torch_scalar_branch,
)


def angular_constant(name):
    r"""按已知状态路径声明固定角向、网格和布局元数据的角色。

    Args:
        name (str): 来源或目标状态字典中的完整路径。

    Returns:
        str | None: 已识别的固定状态角色说明，未识别路径返回None。
            会话使用该结果分类未由学习参数映射消费的固定数值状态。
    """
    if name == "force_out._empty":
        return "Declared structural empty stress output marker"
    if any(
        part in name
        for part in (
            "SO3_rotation.",
            "SO3_grid.",
            "so3_rotation.",
            "so3_grid_",
            ".so3_grid.",
            "mappingReduced.",
            "mapping.",
            "align.",
            "align_inv.",
            "wigner_calc.",
            ".to_grid.",
            ".from_grid.",
            ".to_s2.",
            ".from_s2.",
        )
    ):
        return "Fixed angular representation/grid plan rebuilt in the target basis"
    if name.endswith(("to_grid_mat", "from_grid_mat", "points", "quadrature_weights")):
        return "Declared fixed grid matrices and quadrature"
    if name.endswith(
        (
            "expand_index",
            "perm",
            "inv_perm",
            "offset",
            "degree_index",
            "statistic_weights",
        )
    ):
        return "Fixed coefficient expansion/permutation or radial center grid"
    return None


class _EquiformerMaps:
    r"""在同一会话中组织球面矩阵、复合块和物理头的映射。

    Args:
        session (ConversionSession): 尚在规划阶段的转换会话。
        generation (int): 来源数学架构类别2或3。
    """

    def __init__(self, session, generation):
        self.session, self.generation = session, generation

    def so2(self, source, destination):
        if self.generation == 2:
            from .equiformer_so2 import map_ev2_so2

            map_ev2_so2(self.session, source, destination)
            return
        if self.generation == 3 and any(
            getattr(source, name) != getattr(destination, name)
            for name in (
                "lmax", "mmax", "num_in_channels", "num_out_channels",
                "extra_m0_out_channels",
            )
        ):
            raise ConversionError("SO2 coefficient/output declaration differs", self.session.report)
        name = "so2_m_conv" if self.generation == 2 else "so2_m_linear"
        self.session.so2_blocks(getattr(source, name), getattr(destination, name))

    def so2_m(self, source, destination):
        if self.generation != 3 or type(source).__name__ != "SO2MLinear" or any(
            getattr(source, name) != getattr(destination, name)
            for name in ("m", "lmax", "num_in_channels", "num_out_channels")
        ):
            raise ConversionError("Single SO2 frequency/copy declaration differs", self.session.report)
        self.session.so2_blocks((source,), destination.linear)

    def so3(self, source, destination):
        self.session.so3_linear(source, destination)

    def attention(self, source, destination):
        if self.generation == 3:
            if source.activation != destination.activation:
                raise ConversionError(
                    "Attention activation policy differs", self.session.report
                )
            check_ev3_attention_stochastic(self.session, source, destination)
            check_ev3_activation_policy(
                self.session, source.act, destination.act, slot=source.activation
            )
        else:
            check_ev2_activation_policy(
                self.session, source, destination, kind="attention"
            )
            check_scalar_dropout(
                self.session,
                source.alpha_dropout,
                destination.alpha_dropout,
                slot="alpha_after_softmax",
            )
        names = (
            ("so2_conv_1", "so2_conv_2")
            if self.generation == 2
            else ("so2_linear_1", "so2_linear_2")
        )
        for name in names:
            self.so2(getattr(source, name), getattr(destination, name))
        self.session.so3_linear(source.proj, destination.proj)
        self.activation_grid(source, destination)

    def activation_grid(self, source, destination):
        if self.generation == 2:
            if hasattr(destination, "s2_act"):
                projection = destination.s2_act.projection
                map_spherical_grid(
                    self.session,
                    source.SO3_grid[projection.lmax][projection.mmax],
                    projection,
                    storage="coefficient_last",
                    normalization="component",
                )
        elif hasattr(destination.act, "projection"):
            map_spherical_grid(
                self.session,
                source.act.so3_grid,
                destination.act.projection,
                storage="flattened",
                normalization="component",
            )

    def ffn(self, source, destination):
        if self.generation == 2:
            check_ev2_activation_policy(self.session, source, destination, kind="ffn")
        else:
            if (
                source.activation == "sep_s2"
                and not source.use_grid_mlp
                and source.num_hidden_channels != 1
            ):
                reason = (
                    "Original EV3 sep_s2 FFN reshapes (N,1,C) scalars as (N,1,1); "
                    "its non-grid branch requires hidden channels C=1"
                )
                self.session.report.unsupported.append(reason)
                raise ConversionError(reason, self.session.report)
            source_activation = (
                source.activation.removesuffix("_mem")
                if source.use_grid_mlp
                else source.activation
            )
            target_activation = (
                destination.activation.removesuffix("_mem")
                if destination.use_grid_mlp
                else destination.activation
            )
            if (source_activation, source.use_grid_mlp) != (
                target_activation,
                destination.use_grid_mlp,
            ):
                raise ConversionError(
                    "FFN activation/grid policy differs", self.session.report
                )
            if destination.use_grid_mlp:
                _check_torch_scalar_branch(
                    self.session,
                    source.scalar_mlp,
                    destination.scalar_mlp,
                    slot="ffn_scalar",
                )
                _check_torch_scalar_branch(
                    self.session, source.grid_mlp, destination.grid_mlp, slot="ffn_grid"
                )
            else:
                check_ev3_activation_policy(
                    self.session, source.act, destination.act, slot=source.activation
                )
        for name in ("so3_linear_1", "so3_linear_2"):
            self.session.so3_linear(getattr(source, name), getattr(destination, name))
        if destination.use_grid_mlp:
            projection = destination.grid_projection
            grid = (
                source.SO3_grid[projection.lmax][projection.mmax]
                if self.generation == 2
                else source.so3_grid
            )
            map_spherical_grid(
                self.session,
                grid,
                projection,
                storage="coefficient_last" if self.generation == 2 else "flattened",
                normalization="component",
            )
        else:
            self.activation_grid(source, destination)

    def transformer(self, source, destination):
        for name, native in (
            ("drop_path", destination.drop_path),
            ("proj_drop", destination.proj_drop),
            ("proj_drop", destination.ffn_proj_drop),
        ):
            check_regularization(
                self.session,
                getattr(source, name),
                native,
                kind="path"
                if name == "drop_path"
                else ("all" if self.generation == 2 else "degree"),
            )
        self.attention(source.ga, destination.ga)
        self.ffn(source.ffn, destination.ffn)
        if (source.ffn_shortcut is None) != (destination.ffn_shortcut is None):
            raise ConversionError(
                "Residual shortcut configuration differs", self.session.report
            )
        if source.ffn_shortcut is not None:
            self.session.so3_linear(source.ffn_shortcut, destination.ffn_shortcut)

    def stress(self, source, destination):
        if hasattr(destination, "so2_linear_1"):
            # 原始 output_block 将尾部参数按位置传入
            # to a newer attention constructor. Inspect actual runtime values.
            if (
                source.eps != destination.eps
                or source.attn_softmax.exp_dropout
                != destination.attn_softmax.exp_dropout
                or source.softcap != destination.softcap
                or type(source.alpha_act).__name__
                != type(destination.alpha_act).__name__
                or getattr(source.alpha_dropout, "p", 0.0)
                != getattr(destination.alpha_dropout, "p", 0.0)
                or getattr(source.attn_weights_dropout, "p", 0.0)
                != getattr(destination.attn_weights_dropout, "p", 0.0)
            ):
                raise ConversionError(
                    "Actual source/target stress attention epsilon or dropout differs",
                    self.session.report,
                )
            self.attention(source, destination)
        else:
            self.ffn(source, destination)
        readout = destination.tensor_readout
        if readout.coefficient_basis == "cyclic":
            self.session.constant_buffer(
                source, "zero_padded_change_matrix", readout, "matrix"
            )
        else:
            basis = readout.cyclic_basis.detach().clone().double()
            self.session.constant_buffer(
                source,
                "zero_padded_change_matrix",
                readout,
                "matrix",
                operation="native coefficients to actual cyclic-source rank-two table",
                transform=lambda value: basis.to(value.device).T @ value.double(),
            )


def convert_equiformer_stress(reference, target):
    r"""转换来源应力头及其实际固定张量重建表。

    Args:
        reference (torch.nn.Module): EquiformerV3的注意力或FFN应力头，
            包含zero_padded_change_matrix。
        target (torch.nn.Module): 匹配的原生应力头，声明native或cyclic系数基。

    Returns:
        ConversionReport: 完成覆盖检查和目标状态加载的参数转换报告。
            cyclic目标保存来源实际重建表，native目标将固定换基矩阵作用于该表。

    Note:
        输入沿各头的球面及图归约契约，输出为图级(B,9)对称笛卡尔张量。
        原始应力注意力构造的实际epsilon、激活及dropout值参与核对。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        session.common()
        _EquiformerMaps(session, 3).stress(reference, target)
    return session.finish(
        source_constant=angular_constant, target_constant=angular_constant
    )


def _check_ev3_source(session):
    broken = {
        "S2Activation_SwiGLU_MemoryEfficient",
        "SeparableS2Activation_SwiGLU_MemoryEfficient",
    }
    reference = session.reference
    for path, module in reference.named_modules():
        if type(module).__name__ in broken:
            parent = (
                reference.get_submodule(path.rsplit(".", 1)[0])
                if "." in path
                else reference
            )
            if not getattr(parent, "use_grid_mlp", False):
                reason = (
                    "Original EV3 memory grid kernel passes coefficient inputs "
                    "to from_grid instead of computed grid values"
                )
                session.report.unsupported.append(reason)
                raise ConversionError(reason, session.report)


def convert_equiformer_module(reference, target, *, generation, kind):
    r"""按架构类别和模块作用转换独立球面组合。

    Args:
        reference (torch.nn.Module): 具有实际表示、矩阵及激活元数据的来源模块。
        target (torch.nn.Module): 与来源数学作用、通道和随机配置匹配的原生模块。
        generation (int): 来源架构类别2或3。
        kind (str): so3、so2、so2_m、attention、ffn或transformer。
            单正频so2_m使用类别3，其他类型按对应类别的模块结构核对。

    Returns:
        ConversionReport: 在同一会话中规划并加载状态后的报告，含可微参数坐标映射。

    Raises:
        ValueError: generation或kind标识无效。
        ConversionError: 来源与目标的表示、有效配置或状态覆盖不匹配。

    Note:
        SO(3)与SO(2)独立线性可由各架构convert_weights按目标类型分派。
        注意力、FFN与Transformer还核对激活/网格、标量分支和随机消费位置，
        其前向输入及来源包装由调用方按模块契约准备。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        if generation not in (2, 3) or kind not in ("attention", "ffn", "transformer", "so2", "so2_m", "so3"):
            raise ValueError("Declare supported Equiformer generation and module kind")
        if generation == 3:
            _check_ev3_source(session)
        session.common()
        getattr(_EquiformerMaps(session, generation), kind)(reference, target)
    return session.finish(
        source_constant=angular_constant, target_constant=angular_constant
    )


def convert_equiformer(reference, target, *, generation):
    r"""转换匹配构造的完整球面物理模型。

    Args:
        reference (torch.nn.Module): 实际EquiformerV2或V3完整来源模型。
        target (torch.nn.Module): 相应原生能量/直接输出模型，或V3梯度模型封装。
        generation (int): 来源架构类别2或3。

    Returns:
        ConversionReport: 覆盖模型、物理头及固定状态的完整转换报告。

    Raises:
        ValueError: generation标识无效。
        ConversionError: 层数、归一化、径向定义、输出头、几何或导数声明不匹配。

    Note:
        类别2读取实际平均节点数、初始degree缩放及固定Gaussian定义。
        类别3梯度模型沿force_out.func映射能量链，并核对其导数读出配置。
        来源局部frame的副本次序和逆因子在完整类别3会话中吸收入相应参数边界。
        图与输出格式准备及数值验证由架构对应入口接续。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        if generation not in (2, 3):
            raise ValueError("Declare supported Equiformer generation")
        if generation == 3:
            _check_ev3_source(session)
            from ...nn.models.equiformer_v3.model import EquiformerV3GradientModel, EquiformerV3EnergyModel

            if isinstance(target, EquiformerV3GradientModel):
                if isinstance(reference, EquiformerV3GradientModel):
                    reference = reference.force_out.func
                elif reference.direct_prediction or not reference.regress_forces:
                    raise ConversionError("Source must declare gradient force prediction", session.report)
                elif (
                    not target.force_out.do_derivatives
                    or target.force_out.compute_stress != reference.regress_stress
                    or target.force_out.stress_limit is not None
                    or target.force_out.allow_unused
                ):
                    raise ConversionError("EV3 derivative readout declaration differs", session.report)
                target = target.force_out.func
            if hasattr(reference, "direct_prediction") and not isinstance(reference, EquiformerV3EnergyModel):
                expected_frame = "random_detached" if reference.direct_prediction else "random_masked"
                if (
                    target.frame_policy != expected_frame
                    or target.lattice_dtype != torch.float32
                    or reference.avg_num_nodes != target.avg_num_nodes
                    or reference.edge_degree_embedding.rescale_factor != target.edge_degree_embedding.rescale_factor
                ):
                    raise ConversionError("EV3 frame/lattice/normalization declaration differs", session.report)
        if generation == 2:
            source_average = getattr(reference, "avg_num_nodes", None)
            if source_average is None:
                source_average = inspect.unwrap(type(reference).forward).__globals__.get("_AVG_NUM_NODES")
            if (
                source_average is None
                or source_average != target.avg_num_nodes
                or reference.edge_degree_embedding.rescale_factor != target.edge_degree_embedding.rescale_factor
            ):
                raise ConversionError("EV2 energy/degree normalization differs", session.report)
            source_radial, target_radial = reference.distance_expansion, target.distance_expansion
            if hasattr(source_radial, "coeff") and (
                not hasattr(target_radial, "coeff")
                or source_radial.coeff != target_radial.coeff
                or source_radial.num_output != target_radial.num_output
            ):
                raise ConversionError("EV2 fixed Gaussian definition differs", session.report)
        session.common(reference, target)
        if len(reference.blocks) != len(target.blocks):
            raise ConversionError(
                "Reference/target layer counts differ", session.report
            )

        maps = _EquiformerMaps(session, generation)

        if generation == 2:
            maps.ffn(reference.energy_block, target.energy_block)
        else:
            check_scalar_feed_forward(
                session,
                reference.energy_block,
                target.energy_block,
                slot="energy_readout",
            )
        source_force = getattr(reference, "force_block", None)
        target_force = getattr(target, "force_block", None)
        if (source_force is None) != (target_force is None):
            raise ConversionError(
                "Reference/target force-head configurations differ", session.report
            )
        if source_force is not None:
            maps.attention(source_force, target_force)
        source_stress = getattr(reference, "stress_block", None)
        target_stress = getattr(target, "stress_block", None)
        if (source_stress is None) != (target_stress is None):
            raise ConversionError(
                "Reference/target stress-head configurations differ", session.report
            )
        if source_stress is not None:
            maps.stress(source_stress, target_stress)
        for source, destination in zip(reference.blocks, target.blocks):
            maps.transformer(source, destination)
        if generation == 3:
            from .equiformer_so2 import map_ev3_frame_coordinates

            map_ev3_frame_coordinates(session, reference, target)
    return session.finish(
        source_constant=angular_constant, target_constant=angular_constant
    )
