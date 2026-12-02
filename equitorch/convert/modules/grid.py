r"""在转换会话中迁移实际网格合成/分析矩阵与多项式网络参数。
"""

from ..base.session import ConversionSession
from ..base.report import ConversionError
from ...irreps.grid import SO3FrameLayout


def map_spherical_grid(session, source, target, *, storage, normalization, basis=None):
    r"""登记Equiformer/UMA实际网格矩阵的存储与固定基映射。

    合成S和分析A采用目标(G,D)、(D,G)形状。给定规范到来源的固定正交基B时

    $$
     S_{native}=S_{source}B,\qquad A_{native}=B^{\mathsf T}A_{source}.
    $$

    核对L/M、目标normalization、projection_scale、单函数副本及截断回升缩放。
    来源矩阵由constant_buffer转移，构造/保存精度随其实际数值保留。

    Args:
        session (ConversionSession): 持有两端注册树的现有会话。
        source (nn.Module): 实际来源网格或UMA预排序激活模块。
        target (GridProjection): 具有声明系数基的共享球面投影。
        storage (str): flattened、coefficient_last或uma_preordered。
        normalization (str): 来源模型族声明的实际归一化策略。
        basis (torch.Tensor | None): 规范系数到来源系数的固定正交基矩阵。
    """
    if (source.lmax, source.mmax) != (target.lmax, target.mmax):
        raise ConversionError("Grid L/M configuration differs", session.report)
    if target.normalization != normalization or target.projection_scale != "e3nn":
        raise ConversionError("Grid normalization differs", session.report)
    if target.mmax < target.lmax and not target.rescale_truncated:
        raise ConversionError(
            "Reference truncated grid scaling differs", session.report
        )
    if target.layout.num_functions != 1:
        raise ConversionError(
            "Reference grid requires one function copy", session.report
        )
    if storage == "flattened":
        expected_order = "m_block" if source.use_m_primary else "l_major"
        if target.layout.order != expected_order:
            raise ConversionError("Grid coefficient ordering differs", session.report)

        def synth(value):
            return value

        def analysis(value):
            return value

        names = ("to_grid_mat", "from_grid_mat")
    elif storage == "coefficient_last":
        if target.layout.order != "l_major":
            raise ConversionError("Grid coefficient ordering differs", session.report)

        def synth(value):
            return value.flatten(0, 1)

        def analysis(value):
            return value.flatten(0, 1).T

        names = ("to_grid_mat", "from_grid_mat")
    elif storage == "uma_preordered":
        if target.layout.order != "m_block":
            raise ConversionError(
                "UMA preordered grid requires m_block", session.report
            )

        def synth(value):
            return value.flatten(1).T

        def analysis(value):
            return value.flatten(0, 1).T

        names = ("to_grid_mat_m", "from_grid_mat_m")
    else:
        raise ValueError("Unknown reference grid storage")
    if storage != "uma_preordered" and (
        source.lat_resolution,
        source.long_resolution,
    ) != (target.lat_resolution, target.long_resolution):
        raise ConversionError("Grid sampling differs", session.report)
    if basis is not None:
        base_synth, base_analysis = synth, analysis

        def synth(value):
            return base_synth(value) @ basis.to(value)

        def analysis(value):
            return basis.to(value).T @ base_analysis(value)

    for source_name, target_name, transform in zip(
        names, ("to_grid_mat", "from_grid_mat"), (synth, analysis)
    ):
        session.constant_buffer(
            source,
            source_name,
            target,
            target_name,
            operation=f"actual grid {storage}; fixed basis={basis is not None}",
            transform=transform,
        )


def convert_grid_projection(reference, target):
    r"""核对SeZM系数/坐标架及采样空间后提交实际投影矩阵。

    Args:
        reference (nn.Module): 实际S2GridProjector或SO3GridProjector。
        target (GridProjection): 按匹配布局、实基及采样配置构造的共享投影。

    Returns:
        ConversionReport: 实际固定合成/分析矩阵及目标采样计划的完整状态报告。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_sezm_grid(session, reference, target)
    return session.finish(
        source_constant=lambda _: None, target_constant=_grid_constant
    )


def _grid_constant(name):
    return (
        "Declared sampling geometry/quadrature"
        if name.rsplit(".", 1)[-1]
        in (
            "points",
            "quadrature_weights",
            "sample_quaternions",
            "haar_weights",
            "frame_support",
        )
        else None
    )


def map_sezm_grid(session, reference, target):
    r"""在已有会话中核对并登记SeZM实际网格缓冲区。

    匹配L/M、coefficient_layout、n_frames及S2/SO3空间。S2核对采样和归一化，
    SO3核对frame_set、sezm实基、Lebedev精度及第三角数；两端矩阵形状须一致。

    Args:
        session (ConversionSession): 当前模型会话。
        reference (nn.Module): 实际SeZM S2或SO3 projector。
        target (GridProjection): 对应球面或坐标架投影。
    """
    if hasattr(reference, "frame_set") != isinstance(target.layout, SO3FrameLayout):
        raise ConversionError(
            "S2 and SO3 frame projection spaces differ", session.report
        )
    order = "l_major" if reference.coefficient_layout == "packed" else "m_negative"
    frames = getattr(target.layout, "num_frames", 1)
    if (reference.lmax, reference.mmax, reference.n_frames, order) != (
        target.layout.lmax,
        target.layout.mmax,
        frames,
        target.layout.order,
    ):
        session.report.unsupported.append(
            "Source/target grid coefficient/frame layout differs"
        )
    if hasattr(reference, "frame_set"):
        if (
            tuple(reference.frame_set) != target.layout.frame_set
            or getattr(target, "basis", None) != "sezm"
        ):
            session.report.unsupported.append("Source/target real frame basis differs")
        if (reference.lebedev_precision, reference.n_gamma) != (
            target.precision,
            target.gamma_samples,
        ):
            session.report.unsupported.append("Source/target SO3 sampling differs")
    else:
        expected_grid = "equiangular" if reference.grid_method == "e3nn" else "lebedev"
        sampling_matches = (
            (reference.theta_resolution, reference.phi_resolution)
            == (target.lat_resolution, target.long_resolution)
            if reference.grid_method == "e3nn"
            else reference.lebedev_precision == target.grid_precision
        )
        if (
            target.grid != expected_grid
            or not sampling_matches
            or target.normalization != "component"
            or target.projection_scale != "e3nn"
            or (target.mmax < target.lmax and not target.rescale_truncated)
        ):
            session.report.unsupported.append(
                "Source/target S2 sampling or normalization differs"
            )
    if (
        reference.to_grid_mat.shape != target.to_grid_mat.shape
        or reference.from_grid_mat.shape != target.from_grid_mat.shape
    ):
        session.report.unsupported.append(
            "Source/target grid sampling dimensions differ"
        )
    if session.report.unsupported:
        raise ConversionError(session.report.unsupported[-1], session.report)
    session.constant_buffer(
        reference,
        "to_grid_mat",
        target,
        "to_grid_mat",
        operation="actual fixed source synthesis",
    )
    session.constant_buffer(
        reference,
        "from_grid_mat",
        target,
        "from_grid_mat",
        operation="actual fixed source Haar/quadrature analysis",
    )


def convert_polynomial_grid(reference, target):
    r"""转换实际SeZM网格网络的参数及固定投影状态。

    Args:
        reference (nn.Module): 实际S2GridNet或SO3GridNet。
        target (PolynomialGridNetwork): 采用匹配mode、operation、通道和特征组配置的组合。

    Returns:
        ConversionReport: 参数与实际固定投影矩阵的完整转换报告。

    Note:
        以K=n_frames、F=num_focus计，目标self输入(N,D,F,2*K*C)，普通cross
        两端各(N,D,F,K*C)，展开坐标架的cross两端各(N,D,F,C)。将相应输入宽度
        记为W，来源ndfc直接使用，nfdc的(N,F,D,W)经transpose(1,2)，cross的
        flat输入(N,D,F*W)经reshape(N,D,F,W)。输出按其实际W_out逆向恢复。
        K*C按来源frame_set的(k,c)次序展平，self末轴为左右两个完整K*C区块。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        map_polynomial_grid(session, reference, target)
    return session.finish(
        source_constant=lambda _: None, target_constant=_grid_constant
    )


def map_polynomial_grid(session, reference, target):
    r"""登记网格组合的投影、门、通道映射与残差尺度。

    来源glu/mlp/branch对应product/mlp/branch。标量门矩阵由(2C,FC)排列为
    (F,C,2C)，逐阶坐标架矩阵和通道矩阵转置，偏置及残差参数分别登记。

    Args:
        session (ConversionSession): 已有完整模型会话。
        reference (nn.Module): 实际SeZM多项式网格网络。
        target (PolynomialGridNetwork): 配置匹配的共享组合。
    """
    operation = {"glu": "product", "mlp": "mlp", "branch": "branch"}[reference.op_type]
    if (
        reference.mode,
        operation,
        reference.channels,
        reference.n_focus,
        reference.frame_expand is not None,
        reference.mlp_bias,
    ) != (
        target.mode,
        target.operation,
        target.channels,
        target.num_focus,
        target.frame_expand is not None,
        target.scalar_gate.bias is not None,
    ):
        raise ConversionError("Polynomial grid configuration differs", session.report)
    if operation == "branch" and reference.grid_op.n_branches != target.branches:
        raise ConversionError("Grid branch count differs", session.report)
    map_sezm_grid(session, reference.projector, target.projection.projection)
    session.add(
        session.source_name(reference.scalar_gate, "weight"),
        session.target_name(target.scalar_gate, "weight"),
        operation="source (input,focus*output) -> (focus,output,input)",
        transform=lambda value: value.reshape(
            2 * target.channels, target.num_focus, target.channels
        ).permute(1, 2, 0),
    )
    if reference.scalar_gate.bias is not None:
        session.add(
            session.source_name(reference.scalar_gate, "bias"),
            session.target_name(target.scalar_gate, "bias"),
            operation="explicit focus scalar bias",
            transform=lambda value: value.reshape(target.num_focus, target.channels),
        )
    for name in ("frame_expand", "frame_contract"):
        source, destination = getattr(reference, name), getattr(target, name)
        if source is not None:
            session.add(
                session.source_name(source, "weight"),
                session.target_name(destination, "weight"),
                operation="degree input/output transpose",
                transform=lambda value: value.transpose(-1, -2),
            )
    if operation != "product":
        for name in (
            "left_proj",
            "right_proj",
            "out_proj",
            *(("router",) if operation == "branch" else ()),
        ):
            session.add(
                session.source_name(getattr(reference.grid_op, name), "weight"),
                session.target_name(getattr(target, name), "weight"),
                operation="channel input/output transpose",
                transform=lambda value: value.T,
            )
    if (reference.residual_scale is None) != (target.residual_scale is None):
        raise ConversionError("Residual scale parameterization differs", session.report)
    if reference.residual_scale is not None:
        session.add(
            session.source_name(reference, "residual_scale"),
            session.target_name(target, "residual_scale"),
        )
