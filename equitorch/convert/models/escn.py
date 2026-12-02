"""Fairchem 977a803 的 eSCN 状态、显式图和数值对照。"""

from __future__ import annotations

import torch
from torch import nn

from ...nn.models.escn import ESCN, ESCNBackbone, ESCNEnergyHead, ESCNForceHead, ESCNHydra
from ..base.report import ConversionError, ConversionReport
from ..base.session import ConversionSession
from ..base.verification import VerificationReport, parameter_gradient_check, verify_pair

_SOURCE = "fairchem.core.models.escn.escn"


def _source_model(reference):
    original = getattr(reference, "backbone", reference)
    if (type(original).__module__, type(original).__name__) not in (
        (_SOURCE, "eSCN"),
        (_SOURCE, "eSCNBackbone"),
    ):
        raise TypeError("Expected the original Fairchem eSCN or its Hydra backbone")
    return original


def _native_backbone(target):
    return target if isinstance(target, ESCNBackbone) else target.backbone


def _grid_resolution(source):
    grid = source.SO3_grid[0][0]
    observed = (grid.lat_resolution, grid.long_resolution)
    if observed == (2, 3):
        return None
    if observed[0] == observed[1]:
        return observed[0]
    raise ValueError("Source eSCN uses an undeclared sphere grid resolution")


def _head_for_source(source, channels):
    if type(source).__name__ == "eSCNEnergyHead":
        return ESCNEnergyHead(channels, reduce=source.reduce)
    if type(source).__name__ == "eSCNForceHead":
        return ESCNForceHead(channels)
    raise TypeError(f"Unsupported eSCN head {type(source).__name__}")


def _copy_readout(session, source, target):
    for i, member in enumerate(("fc1", "fc2", "fc3")):
        session.common(getattr(source, member), target.point_mlp[2 * i])


def _frequency_orders(layout, channels):
    """将来源分辨率优先的频率副本映射到规范阶及副本顺序。"""
    orders = []
    for m in range(layout.mmax + 1):
        raw = [pair for *pair, signed in layout.resolution_components if signed == m]
        canonical = [pair for *pair, signed in layout.components if signed == m]
        copies = {tuple(pair): index for index, pair in enumerate(raw)}
        if len(copies) != len(canonical):
            raise ValueError("eSCN frequency copy counts differ")
        orders.append(
            tuple(
                copies[tuple(pair)] * channels + c
                for pair in canonical
                for c in range(channels)
            )
        )
    return tuple(orders)


def _map_endpoint(session, source, target, orders):
    if len(source.so2_conv) + 1 != len(target.frequencies):
        raise ValueError("eSCN positive-frequency count differs")
    for m, (block, copy_order) in enumerate(
        zip(target.frequencies, orders, strict=True)
    ):
        if m == 0:
            radial, first, second = source.fc1_dist0, (source.fc1_m0,), (source.fc2_m0,)
        else:
            part = source.so2_conv[m - 1]
            if part.m != m:
                raise ValueError("eSCN positive-frequency order differs")
            radial = part.fc1_dist
            first, second = (part.fc1_r, part.fc1_i), (part.fc2_r, part.fc2_i)
        session.common(radial, block.radial)
        for matrices, layers, axis in (
            (first, block.encoders, 1),
            (second, block.decoders, 0),
        ):

            def reorder(value, order=copy_order, axis=axis):
                index = torch.tensor(order, dtype=torch.long, device=value.device)
                return value.index_select(axis, index).flatten()

            for original, native in zip(matrices, layers, strict=True):
                session.add(
                    session.source_name(original, "weight"),
                    session.target_name(native, "weights"),
                    operation="eSCN frequency resolution-copy permutation",
                    transform=reorder,
                )


def _map_backbone(session, source, target):
    config = (
        "sphere_channels",
        "hidden_channels",
        "edge_channels",
        "num_sphere_samples",
        "distance_function",
        "cutoff",
        "distance_resolution",
        "basis_width_scalar",
    )
    if any(getattr(source, name) != getattr(target, name) for name in config) or (
        tuple(source.lmax_list) != target.lmax_list
        or tuple(source.mmax_list) != target.mmax_list
        or len(source.layer_blocks) != len(target.layers)
        or source.max_num_elements != target.sphere_embedding.num_embeddings
        or _grid_resolution(source) != target.resolution
    ):
        raise ValueError("Source and destination eSCN configurations differ")
    if getattr(source.distance_expansion, "coeff", None) != getattr(
        target.distance_expansion, "coeff", None
    ):
        raise ValueError("Source and destination eSCN radial coefficients differ")
    session.common(source.sphere_embedding, target.sphere_embedding)
    if source.distance_function == "silu":
        session.common(source.distance_expansion.fc1, target.distance_expansion.linear)
    else:
        session.add(
            session.source_name(source.distance_expansion, "offset"),
            session.target_name(target.distance_expansion, "offset"),
        )
    session.add(
        session.source_name(source, "sphere_points"),
        session.target_name(target, "sphere_points"),
    )
    session.add(
        tuple(
            session.source_name(source, f"sphharm_weights.{i}")
            for i in range(len(target.lmax_list))
        ),
        session.target_name(target, "sphharm_weights"),
        operation="pack fixed spherical harmonic sampling matrices in resolution order",
        transform=lambda *matrices: torch.cat(matrices, dim=-1),
    )
    orders = _frequency_orders(target.local_layout, target.sphere_channels)
    for original, native in zip(source.layer_blocks, target.layers, strict=True):
        message = original.message_block
        edge = message.edge_block
        for old, new in (
            (edge.fc1_dist, native.distance_linear),
            (edge.source_embedding, native.source_embedding),
            (edge.target_embedding, native.target_embedding),
            (edge.fc1_edge_attr, native.edge_linear),
        ):
            session.common(old, new)
        _map_endpoint(session, message.so2_block_source, native.source, orders)
        _map_endpoint(session, message.so2_block_target, native.target, orders)
        for i, name in enumerate(("fc1_sphere", "fc2_sphere", "fc3_sphere")):
            session.common(getattr(original, name), native.sphere_mlp[2 * i])


def _map_internal_heads(session, source, target):
    for name in ("energy_block", "force_block"):
        original, native = getattr(source, name, None), getattr(target, name, None)
        if (original is None) != (native is None):
            raise ValueError("eSCN backbone-internal readout state differs")
        if native is not None:
            _copy_readout(session, original, native)


def _plan(reference, target):
    session = ConversionSession(reference, target)
    with session.planning():
        original = _source_model(reference)
        backbone = _native_backbone(target)
        _map_backbone(session, original, backbone)
        if isinstance(target, ESCN):
            if reference is not original or type(reference).__name__ != "eSCN":
                raise ValueError("Expected an original standalone eSCN")
            if (getattr(reference, "force_block", None) is None) != (
                target.force_head is None
            ):
                raise ValueError("eSCN direct-force policy differs")
            _copy_readout(session, reference.energy_block, target.energy_head)
            if target.force_head is not None:
                _copy_readout(session, reference.force_block, target.force_head)
        elif isinstance(target, ESCNHydra):
            if (
                tuple(reference.output_heads) != tuple(target.output_heads)
                or reference.pass_through_head_outputs
                != target.pass_through_head_outputs
            ):
                raise ValueError("eSCN Hydra output schema differs")
            for name, head in target.output_heads.items():
                source = reference.output_heads[name]
                if isinstance(head, ESCNEnergyHead):
                    if head.reduce != source.reduce:
                        raise ValueError("eSCN Hydra energy reduction differs")
                    _copy_readout(session, source.energy_block, head)
                else:
                    _copy_readout(session, source.force_block, head)
            _map_internal_heads(session, original, backbone)
        else:
            if reference is not original or type(original).__name__ != "eSCNBackbone":
                raise ValueError("Expected an original bare eSCN backbone")
            _map_internal_heads(session, original, backbone)
    return session


def convert_weights(reference: nn.Module, target: nn.Module) -> ConversionReport:
    r"""按来源参数坐标规划并提交完整 eSCN 状态。

    Args:
        reference: Fairchem 原版 eSCN、主干或 Hydra 组合。
        target: 对应构造的 equitorch 模块。

    Returns:
        完整状态转换报告，保留逐频率的实、虚分支及全部来源参数坐标。
    """
    session = _plan(reference, target)
    wigner_prefix = session.target_name(_native_backbone(target).wigner) + "."

    def target_constant(name):
        if name.startswith(wigner_prefix):
            return "Shared analytic Wigner-D coefficients"
        if ".grids." in "." + name and name.endswith(("to_grid_mat", "from_grid_mat")):
            return (
                "eSCN integral S2 synthesis/analysis from declared grid and resolution"
            )
        return None

    return session.finish(
        source_constant=lambda name: (
            "Shared fixed distance centers are mapped from their canonical registration"
            if name.endswith(".distance_expansion.offset")
            else None
        ),
        target_constant=target_constant,
    )


def _attach_internal_readouts(source, backbone):
    channels = backbone.sphere_channels_all
    if getattr(source, "energy_block", None) is not None:
        backbone.energy_block = ESCNEnergyHead(channels)
    if getattr(source, "force_block", None) is not None:
        backbone.force_block = ESCNForceHead(channels)


def from_reference(reference: nn.Module) -> tuple[nn.Module, ConversionReport]:
    r"""从已构造的 Fairchem eSCN 构建原生模型并加载来源状态。

    Args:
        reference: 原版 eSCN、eSCNBackbone 或采用 eSCN 主干的 HydraModel。

    Returns:
        原生模块及完整转换报告。
    """
    original = _source_model(reference)
    names = (
        "num_layers",
        "lmax_list",
        "mmax_list",
        "sphere_channels",
        "hidden_channels",
        "edge_channels",
        "max_num_elements",
        "cutoff",
        "distance_function",
        "basis_width_scalar",
        "distance_resolution",
        "num_sphere_samples",
        "activation_checkpoint",
    )
    parameter = original.sphere_embedding.weight
    previous = torch.get_default_dtype()
    torch.set_default_dtype(parameter.dtype)
    try:
        backbone = ESCNBackbone(
            **{name: getattr(original, name) for name in names},
            resolution=_grid_resolution(original),
        )
        if reference is not original:
            _attach_internal_readouts(original, backbone)
            target = ESCNHydra(
                backbone,
                {
                    name: _head_for_source(head, backbone.sphere_channels_all)
                    for name, head in reference.output_heads.items()
                },
                pass_through_head_outputs=reference.pass_through_head_outputs,
            )
        elif type(original).__name__ == "eSCN":
            target = ESCN(backbone, regress_forces=original.regress_forces)
        else:
            _attach_internal_readouts(original, backbone)
            target = backbone
    finally:
        torch.set_default_dtype(previous)
    if hasattr(original.distance_expansion, "coeff"):
        backbone.distance_expansion.coeff = original.distance_expansion.coeff
    target = target.to(device=parameter.device)
    planned = _plan(reference, target)
    for transform in planned.report.transforms:
        if planned.report.target[transform.target].trainable is None:
            continue
        flags = {
            planned.report.source[source].trainable for source in transform.sources
        }
        if len(flags) != 1 or None in flags:
            raise ConversionError(
                "eSCN parameter conversion requires matching trainability",
                planned.report,
            )
        target.get_parameter(transform.target).requires_grad_(flags.pop())
    report = convert_weights(reference, target)
    target.train(reference.training)
    backbone.train(original.training)
    if isinstance(target, ESCNHydra):
        for name, head in target.output_heads.items():
            head.train(reference.output_heads[name].training)
    return target, report


def convert_atomic_data(data, *, reference: nn.Module) -> dict[str, torch.Tensor]:
    r"""用实际来源构图器准备原生 eSCN 显式图。

    Args:
        data (Data | Batch): 原版 eSCN 消费的 PyG 图。
        reference: 决定使用周期边、邻居上限和现算图策略的来源模型。

    Returns:
        含原子、图计数、边表、规范方向边位移、边长和位置的字典。
    """
    source = _source_model(reference)
    graph = source.generate_graph(data)
    return {
        "pos": data.pos,
        "atomic_numbers": data.atomic_numbers.reshape(-1),
        "batch": data.batch,
        "natoms": data.natoms,
        "edge_index": graph.edge_index,
        "edge_vectors": -graph.edge_distance_vec,
        "edge_lengths": graph.edge_distance,
    }


def _physical_outputs(output):
    return {
        key if isinstance(value, torch.Tensor) else f"{key}.{name}": tensor
        for key, value in output.items()
        for name, tensor in (
            value.items() if isinstance(value, dict) else ((key, value),)
        )
    }


def verify_conversion(
    reference: nn.Module,
    target: nn.Module,
    data,
    *,
    conversion: ConversionReport | None = None,
    seed: int = 29,
) -> VerificationReport:
    r"""比较原版与原生整网输出、位置梯度、位置 HVP 和来源参数梯度。

    Args:
        reference: Fairchem 原版 eSCN 或 eSCN Hydra 模型。
        target: 已转换的 equitorch 模型。
        data (Data | Batch): 两端共用的来源图，位置精度与来源模型一致。
        conversion: 可执行参数转换报告，给定时比较来源坐标下的参数及混合导数。
        seed: 两端共用的随机边坐标架种子。

    Returns:
        数值等价验证报告。

    Note:
        位置和参数方向检查使用显式自动微分，求值时临时关闭来源整网的重入检查点。
    """
    if isinstance(target, ESCNBackbone):
        raise TypeError("Physical verification requires an eSCN readout model")

    def source(module, pos):
        batch = data.clone()
        batch.pos = pos
        if type(module).__name__ != "eSCN" or not module.activation_checkpoint:
            return _physical_outputs(module(batch))
        # 来源在 eval 使用重入 checkpoint，与显式 autograd.grad 不兼容。
        checkpoint = module.activation_checkpoint
        module.activation_checkpoint = False
        try:
            return _physical_outputs(module(batch))
        finally:
            module.activation_checkpoint = checkpoint

    def native(module, pos):
        batch = data.clone()
        batch.pos = pos
        return _physical_outputs(
            module(convert_atomic_data(batch, reference=reference))
        )

    if isinstance(target, ESCN):
        outputs = {"energy": ()}
        if target.force_head is not None:
            outputs["forces"] = (-1,)
    else:
        outputs = {}
        for name, head in target.output_heads.items():
            key, axes = (
                ("energy", ())
                if isinstance(head, ESCNEnergyHead)
                else ("forces", (-1,))
            )
            outputs[key if target.pass_through_head_outputs else f"{name}.{key}"] = axes
    loss_key = next(
        (key for key in outputs if key.endswith("energy")), next(iter(outputs))
    )
    check = None
    if conversion is not None:

        def objective(run, module, pos):
            return sum(value.square().sum() for value in run(module, pos).values())

        check = parameter_gradient_check(
            conversion,
            reference,
            target,
            reference_objective=lambda module, pos: objective(source, module, pos),
            target_objective=lambda module, pos: objective(native, module, pos),
            variable=data.pos,
            seed=seed,
            objective_description="Squared norms of energy and direct forces",
            parameter_hvp_projections=1,
        )
    return verify_pair(
        reference,
        target,
        reference_call=lambda pos: source(reference, pos),
        target_call=lambda pos: native(target, pos),
        variable=data.pos,
        outputs=outputs,
        loss_key=loss_key,
        energy_is_scalar=not outputs[loss_key],
        seed=seed,
        parameter_check=check,
    )
