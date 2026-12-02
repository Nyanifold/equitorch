r"""按来源实际副本次序和局部frame常数规划SO(2)参数坐标。

固定坐标差异分别作用于局部矩阵的输入列、输出行和径向生产者行，
规划结果由外围ConversionSession提交。
"""

import math
import torch

from ...core._indexing import gather_axis
from ..base.report import ConversionError
from ..modules.regularization import _check_torch_scalar_branch


def _select(value, indices, dim):
    return gather_axis(
        value, torch.tensor(indices, dtype=torch.long, device=value.device), dim=dim
    )


def _matrix(value, rows, columns):
    return _select(_select(value, rows, 0), columns, 1)


def _ev3_frame_coordinates(rotation, dtype):
    r"""读取来源保留分量、成对副本序及相对逆向缩放。

    Args:
        rotation: 来源SO3Rotation，含wigner_index_to_m_array和wigner_inv_rescale。
        dtype (torch.dtype): 用于构造原生逆因子参照的精度。

    Returns:
        tuple: 逐频率的副本排列及来源/原生逆因子比。
            两个固定缓冲区按实际数值读取，频率对的缩放须相同、有限且非零。

    Raises:
        ValueError: 元数据可训练、维数不符、保留选择或余弦/正弦配对无效。
    """
    from ...irreps import SphericalLayout

    layout = SphericalLayout(rotation.lmax, rotation.mmax, order="m_block")
    matrix = rotation.wigner_index_to_m_array
    inverse = rotation.wigner_inv_rescale
    if matrix.requires_grad or inverse.requires_grad:
        raise ValueError("EV3 frame coordinate metadata must be constant")
    matrix, inverse = matrix.detach().cpu(), inverse.detach().cpu()
    if matrix.shape != (layout.dim, layout.full_dim) or inverse.shape != (
        1,
        layout.full_dim,
        layout.dim,
    ):
        raise ValueError("EV3 frame coordinate dimensions differ")
    indices = matrix.argmax(-1)
    if sorted(indices.tolist()) != sorted(layout.full_indices) or not torch.equal(
        matrix, torch.nn.functional.one_hot(indices, layout.full_dim).to(matrix)
    ):
        raise ValueError(
            "EV3 frame coordinates must select each retained component once"
        )
    labels = dict(zip(layout.full_indices, layout.components))
    raw = tuple(labels[index] for index in indices.tolist())
    orders, scales = [], []
    start = 0
    for m, count in enumerate(layout.order_multiplicities):
        positive = raw[start : start + count]
        expected = tuple(label for label in layout.components if label[2] == m)
        if set(positive) != set(expected) or (
            m
            and raw[start + count : start + 2 * count]
            != tuple((degree, copy, -m) for degree, copy, _ in positive)
        ):
            raise ValueError("EV3 frame frequency-pair copy order differs")
        order = tuple(positive.index(label) for label in expected)
        factors = []
        for native_copy, raw_copy in enumerate(order):
            degree = expected[native_copy][0]
            block = inverse[0, degree**2 : (degree + 1) ** 2, start + raw_copy]
            if (
                not torch.isfinite(block).all()
                or block[0] == 0
                or not torch.equal(block, block[0].expand_as(block))
                or m
                and not torch.equal(
                    block,
                    inverse[0, degree**2 : (degree + 1) ** 2, start + count + raw_copy],
                )
            ):
                raise ValueError(
                    "EV3 inverse factors must be nonzero and shared within each pair"
                )
            native_factor = (
                math.sqrt((2 * degree + 1) / (2 * layout.mmax + 1))
                if degree > layout.mmax
                else 1.0
            )
            native_factor = float(torch.tensor(native_factor, dtype=dtype))
            factors.append(float(block[0]) / native_factor)
        orders.append(order)
        scales.append(tuple(factors))
        start += count * (1 if m == 0 else 2)
    return tuple(orders), tuple(scales)


def _channel_order(order, channels):
    return tuple(
        copy * channels + channel for copy in order for channel in range(channels)
    )


def _map_ev3_boundary(session, linear, orders, scales, *, incoming):
    r"""将来源坐标架边界吸收入已规划的局部矩阵。
    """
    order = orders[0]
    if incoming:
        if order != tuple(range(len(order))):
            columns = _channel_order(order, linear.num_in_channels)
            session.compose(
                session.target_name(linear.fc_m0, "weight"),
                operation="source local m0 input-copy order",
                transform=lambda value, columns=columns: _select(value, columns, 1),
            )
    elif order != tuple(range(len(order))) or any(factor != 1 for factor in scales[0]):
        extra = linear.extra_m0_out_channels or 0
        rows = tuple(range(extra)) + tuple(
            extra + index for index in _channel_order(order, linear.num_out_channels)
        )
        factors = (1.0,) * extra + tuple(
            factor for factor in scales[0] for _ in range(linear.num_out_channels)
        )
        session.compose(
            session.target_name(linear.fc_m0, "weight"),
            operation="source local m0 output-copy order and inverse factors",
            transform=lambda value, rows=rows, factors=factors: (
                _select(value, rows, 0) * value.new_tensor(factors)[:, None]
            ),
        )
        session.compose(
            session.target_name(linear.fc_m0, "bias"),
            operation="source local m0 bias order and inverse factors",
            transform=lambda value, rows=rows, factors=factors: (
                _select(value, rows, 0) * value.new_tensor(factors)
            ),
        )
    primitive = linear.so2_m_linear
    plans = []
    for m, shape in primitive.weight_shapes.items():
        order = orders[m]
        factors = (1.0,) * len(order) if incoming else scales[m]
        if order == tuple(range(len(order))) and all(factor == 1 for factor in factors):
            plans.append((primitive.weight_offsets[m], shape, None, None))
            continue
        indices = _channel_order(
            order, linear.num_in_channels if incoming else linear.num_out_channels
        )
        if not incoming:
            indices += tuple(index + shape[0] // 2 for index in indices)
        factor_rows = (
            tuple(factor for factor in factors for _ in range(linear.num_out_channels))
            * 2
        )
        plans.append((primitive.weight_offsets[m], shape, indices, factor_rows))
    if not any(indices is not None for _, _, indices, _ in plans):
        return

    def transform(value):
        pieces = []
        for (first, last), shape, indices, factors in plans:
            matrix = value[first:last].reshape(shape)
            if indices is not None:
                matrix = _select(matrix, indices, 1 if incoming else 0)
                if not incoming:
                    matrix = matrix * value.new_tensor(factors)[:, None]
            pieces.append(matrix.flatten())
        return torch.cat(pieces)

    session.compose(
        session.target_name(primitive, "weights"),
        operation="source local complex copy order and inverse factors",
        transform=transform,
    )


def map_ev3_frame_coordinates(session, source, target):
    r"""将实际来源frame坐标吸收入已规划的完整模型参数映射。

    Args:
        session (ConversionSession): 尚未提交的外围模型转换会话。
        source (torch.nn.Module): 含实际局部旋转缓冲区的完整V3来源模型。
        target (torch.nn.Module): 匹配的原生能量主干，使用规范局部存储。

    Note:
        按每个来源旋转对象读取保留副本序和逆因子。初始零频径向输出、
        第一局部矩阵的输入列、第二局部矩阵的输出行及偏置共同接入该坐标关系。
        按非degree参数化的径向门也同步其生产者行序。
        该函数compose现有映射，提交由外围会话负责。
    """
    from ...nn.models.equiformer_v3.transformer_block import EquivariantGraphAttention

    coordinates = {}

    def read(rotation):
        if id(rotation) not in coordinates:
            coordinates[id(rotation)] = _ev3_frame_coordinates(
                rotation, target.sphere_embedding.weight.dtype
            )
        return coordinates[id(rotation)]

    original, native = source.edge_degree_embedding, target.edge_degree_embedding
    orders, scales = read(original.so3_rotation)
    if orders[0] != tuple(range(len(orders[0]))) or any(
        factor != 1 for factor in scales[0]
    ):
        rows = _channel_order(orders[0], native.num_channels)
        factors = tuple(
            factor for factor in scales[0] for _ in range(native.num_channels)
        )
        layer = native.rad_func.net[-1]
        session.compose(
            session.target_name(layer, "weight"),
            operation="source zonal copy order and inverse factors",
            transform=lambda value, rows=rows, factors=factors: (
                _select(value, rows, 0) * value.new_tensor(factors)[:, None]
            ),
        )
        session.compose(
            session.target_name(layer, "bias"),
            operation="source zonal bias order and inverse factors",
            transform=lambda value, rows=rows, factors=factors: (
                _select(value, rows, 0) * value.new_tensor(factors)
            ),
        )
    for path, native in target.named_modules():
        if not isinstance(native, EquivariantGraphAttention):
            continue
        original = source.get_submodule(path)
        orders, scales = read(original.so3_rotation)
        _map_ev3_boundary(session, native.so2_linear_1, orders, scales, incoming=True)
        _map_ev3_boundary(session, native.so2_linear_2, orders, scales, incoming=False)
        if not native.use_rad_l_parametrization:
            ordered = []
            offset = 0
            for order in orders:
                channels = native.radial_gate.layout.channels
                ordered.extend(
                    offset + index for index in _channel_order(order, channels)
                )
                offset += len(order) * channels
            rows = tuple(ordered)
            if rows != tuple(range(len(rows))):
                layer = native.rad_func.net[-1]
                session.compose(
                    session.target_name(layer, "weight"),
                    operation="source local radial-copy order",
                    transform=lambda value, rows=rows: _select(value, rows, 0),
                )
                session.compose(
                    session.target_name(layer, "bias"),
                    operation="source local radial bias order",
                    transform=lambda value, rows=rows: _select(value, rows, 0),
                )


def map_ev2_so2(session, source, target):
    r"""映射来源多分辨率SO(2)矩阵和径向输出的副本坐标。

    Args:
        session (ConversionSession): 尚未提交的外围转换会话。
        source (torch.nn.Module): 实际SO2_Convolution或SO2_Linear来源，
            含mappingReduced及分辨率声明。
        target (torch.nn.Module): 分辨率、通道、频率和额外零频输出均匹配的原生组合。

    Raises:
        ConversionError: 声明、完整置换、频率配对、矩阵或径向网络策略不匹配。

    Note:
        正频副本与独立通道按copy*C+channel排列。余弦/正弦的副本序成对匹配，
        零频额外输出行保留其槽位。矩阵输入列、输出行与径向末层输出行在
        同一会话中规划，状态提交由外围入口完成。
    """
    complex_mode = hasattr(target, "so2_m_conv")
    if (
        type(source).__name__ != ("SO2_Convolution" if complex_mode else "SO2_Linear")
        or any(
            getattr(source, name) != getattr(target, name)
            for name in (
                "sphere_channels",
                "m_output_channels",
                "lmax_list",
                "mmax_list",
                "internal_weights",
            )
        )
        or getattr(source, "extra_m0_output_channels", None)
        != getattr(target, "extra_m0_output_channels", None)
    ):
        raise ConversionError(
            "EV2 SO2 resolution/channel/output declarations differ", session.report
        )
    layout = target.coefficient_layout
    from ...irreps import SphericalLayout

    declared = SphericalLayout.from_resolutions(target.lmax_list, target.mmax_list)
    mapping = source.mappingReduced
    matrix = mapping.to_m.detach().cpu()
    sizes = tuple(int(value) for value in mapping.m_size.detach().cpu().tolist())
    if matrix.shape != (layout.dim, layout.dim) or sizes != layout.order_multiplicities:
        raise ConversionError(
            "EV2 source coefficient mapping dimensions differ", session.report
        )
    indices = matrix.argmax(-1)
    if len(set(indices.tolist())) != layout.dim or not torch.equal(
        matrix, torch.nn.functional.one_hot(indices, layout.dim).to(matrix)
    ):
        raise ConversionError(
            "EV2 source coefficient map must be a permutation", session.report
        )
    source_components = tuple(
        declared.resolution_components[index] for index in indices.tolist()
    )
    copy_orders = []
    start = 0
    for m, count in enumerate(sizes):
        positive = source_components[start : start + count]
        expected = tuple(label for label in layout.components if label[2] == m)
        if (
            set(positive) != set(expected)
            or m
            and source_components[start + count : start + 2 * count]
            != tuple((degree, copy, -m) for degree, copy, _ in positive)
        ):
            raise ConversionError(
                "EV2 source frequency-pair copy order differs", session.report
            )
        copy_orders.append(tuple(positive.index(label) for label in expected))
        start += count * (1 if m == 0 else 2)

    input_orders = tuple(
        tuple(
            copy * target.sphere_channels + channel
            for copy in order
            for channel in range(target.sphere_channels)
        )
        for order in copy_orders
    )
    output_orders = tuple(
        tuple(
            copy * target.m_output_channels + channel
            for copy in order
            for channel in range(target.m_output_channels)
        )
        for order in copy_orders
    )
    extra = getattr(target, "extra_m0_output_channels", None) or 0
    rows = tuple(range(extra)) + tuple(extra + index for index in output_orders[0])
    session.replace_identity(
        session.source_name(source.fc_m0, "weight"),
        session.target_name(target.fc_m0, "weight"),
        operation="resolution-copy m0 matrix coordinates",
        transform=lambda value: _matrix(value, rows, input_orders[0]),
    )
    session.replace_identity(
        session.source_name(source.fc_m0, "bias"),
        session.target_name(target.fc_m0, "bias"),
        operation="resolution-copy m0 bias coordinates",
        transform=lambda value: _select(value, rows, 0),
    )
    primitive = target.so2_m_conv if complex_mode else target.so2_m_fc
    blocks = list(source.so2_m_conv if complex_mode else source.so2_m_fc)
    if len(blocks) != len(primitive.weight_shapes):
        raise ConversionError("EV2 SO2 frequency block count differs", session.report)
    names, plans = [], []
    for block, (m, shape) in zip(blocks, primitive.weight_shapes.items()):
        layer = block.fc if complex_mode else block
        if (
            complex_mode
            and block.m != m
            or tuple(layer.weight.shape) != shape
            or layer.bias is not None
        ):
            raise ConversionError(
                "EV2 SO2 frequency/matrix declaration differs", session.report
            )
        order = output_orders[m]
        if complex_mode:
            order += tuple(index + shape[0] // 2 for index in order)
        names.append(session.source_name(layer, "weight"))
        plans.append((order, input_orders[m]))
    if names:
        session.add(
            tuple(names),
            session.target_name(primitive, "weights"),
            operation="resolution-copy real/complex SO2 matrix coordinates",
            transform=lambda *values: torch.cat(
                [
                    _matrix(value, rows, columns).flatten()
                    for value, (rows, columns) in zip(values, plans)
                ]
            ),
        )
    if (source.rad_func is None) != (target.rad_func is None):
        raise ConversionError("EV2 radial gate policy differs", session.report)
    if source.rad_func is not None:
        _check_torch_scalar_branch(
            session, source.rad_func.net, target.rad_func.net, slot="SO2_radial"
        )
        gate_order, offset = [], 0
        for order in input_orders:
            gate_order.extend(offset + index for index in order)
            offset += len(order)
        gate_order = tuple(gate_order)
        first, last = source.rad_func.net[-1], target.rad_func.net[-1]
        for member in ("weight", "bias"):
            session.replace_identity(
                session.source_name(first, member),
                session.target_name(last, member),
                operation="resolution-copy radial gate coordinates",
                transform=lambda value: _select(value, gate_order, 0),
            )
