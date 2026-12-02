r"""EquFlashV2 实际polynomial路径、非线性副本、统计和固定投影转换。
"""

from __future__ import annotations
from collections import Counter
from ...irreps import IrrepsOrderPlan
from ...core._indexing import gather_axis
import torch
from torch import nn
from ..base.session import ConversionSession
from ..modules.linear import LinearConversionPlan
from ..modules.tensor_product import PolynomialTPConversionPlan
from ..modules.contraction import map_symmetric_polynomial
from ...nn.models.ggnn.linear import Linear
from ...nn.feature_normalization import IrrepsRMSNorm
from ...nn.gating import IrrepsGatedActivation
from ...nn.polynomial import BilinearGatedProduct, SymmetricPolynomial
from ...nn.routing import IrrepsRoute


def _coordinates(blocks):
    return list(IrrepsOrderPlan(blocks, storage="ir_mul").source_coordinates)


def _feature_order(blocks, target_irreps, channels=1):
    source = _coordinates(blocks)
    lookup = {value: index for index, value in enumerate(source)}
    target = _coordinates([(mul * channels, ir) for mul, ir in target_irreps])
    if set(source) != set(target) or len(source) != len(target):
        raise ValueError("Source/target representation coordinates differ")
    return tuple(lookup[value] for value in target)


def _index(value, indices, axis=-1):
    return gather_axis(value, torch.tensor(indices, device=value.device), dim=axis)


def _norm(session, source, target, *, source_blocks=list):
    if not (
        source.normalization == "component"
        and source.std_balance_degrees
        and source.centering == target.center_scalar
        and source.eps == target.epsilon
    ):
        raise ValueError("Source/target RMS statistical contracts differ")
    if source.centering and not hasattr(source, "affine_bias_idx"):
        raise ValueError(
            "Original non-affine centered RMS has no valid scalar index plan"
        )
    feature_order = _feature_order(
        source_blocks(source.irreps), target.layout.irreps, target.layout.channels
    )
    source_copies = []
    counts = Counter()
    for mul, ir in source_blocks(source.irreps):
        label = (ir.l, ir.p)
        source_copies.extend((*label, counts[label] + i) for i in range(mul))
        counts[label] += mul
    lookup = {value: index for index, value in enumerate(source_copies)}
    copy_order = [
        lookup[(ir.l, ir.p, i)]
        for mul, ir in target.layout.irreps
        for i in range(mul * target.layout.channels)
    ]
    if (source.affine_weight is None) != (target.weight is None):
        raise ValueError("RMS affine parameterization differs")
    if target.weight is not None:
        session.add(
            session.source_name(source, "affine_weight"),
            session.target_name(target, "weight"),
            operation="actual irrep-copy affine reorder",
            transform=lambda value: _index(value, copy_order).reshape(
                target.weight.shape
            ),
        )
    if target.bias is not None:
        session.add(
            session.source_name(source, "affine_bias"),
            session.target_name(target, "bias"),
            operation="scalar copy/channel affine shape",
            transform=lambda value: value.reshape(target.bias.shape),
        )
    session.constant_buffer(
        source,
        "balance_degree_weight",
        target,
        "coefficient_weights",
        operation="actual fixed coefficient statistics in canonical order",
        transform=lambda value: _index(value, feature_order).reshape(
            target.coefficient_weights.shape
        ),
    )


def _nonlinear(source, target, *, source_blocks=list):
    r"""返回组合层输入和输出从原生坐标到来源坐标的副本置换。
    """
    inputs, outputs = {}, {}
    scalar_key = "0e" if target.irreps_out.has_parity else "0"
    expected = {
        IrrepsGatedActivation: "Gate",
        BilinearGatedProduct: "BiLinearGate",
        SymmetricPolynomial: "SymmetricContraction",
    }[type(target)]
    if type(source).__name__ != expected:
        raise ValueError("Source/target nonlinear mathematical combinations differ")
    if isinstance(target, IrrepsGatedActivation):
        actual = [
            *source.irreps_scalars_odd,
            *source.irreps_scalars_even,
            *source.irreps_gated,
        ]
        if list(source.irreps_out) != actual:
            raise ValueError(
                "Original V2 gate output metadata differs from actual odd/even concatenation"
            )
        even = source.irreps_scalars_even.dim
        offsets = {}
        cursor = even
        for mul, ir in source_blocks(source.irreps_gated):
            offsets.setdefault(str(ir), []).extend(range(cursor, cursor + mul))
            cursor += mul
        order = list(range(even))
        for mul, ir in target.irreps_out:
            if ir.l > 0:
                order.extend(offsets[str(ir)])
        if order:
            inputs[scalar_key] = tuple(order)
    elif isinstance(target, BilinearGatedProduct) and target.product is not None:
        plan = PolynomialTPConversionPlan(
            source.d.polynomial,
            source.d.inputs[1].irreps,
            source.d.inputs[2].irreps,
            source.d.outputs[0].irreps,
            target.product,
            source_blocks=source_blocks,
        )
        if any(abs(scale - 1) > 1e-10 for scale in plan.weight_scales):
            raise ValueError(
                "Nonunit source bilinear CG scale must be represented after gate activation"
            )
        inputs[scalar_key] = (
            *plan.weight_indices,
            *range(target.num_gates, target.num_gates + target.scalar_dim),
        )
        outputs = dict(plan.output_copy_order)
        outputs[scalar_key] = (
            *range(target.scalar_dim),
            *(target.scalar_dim + i for i in outputs.get(scalar_key, ())),
        )
        # 将来源张量积的实际存储与外层元数据进行核对。
        actual = [*source.irreps_target[:1], *source.d.outputs[0].irreps]
        actual_labels = [(ir.l, ir.p) for _, ir in actual]
        declared_labels = [(ir.l, ir.p) for _, ir in source.irreps_out]
        if list(dict.fromkeys(actual_labels)) != declared_labels:
            raise ValueError(
                "Original bilinear product output labels differ from its consumer metadata"
            )
    outputs = {
        key: order
        for key, order in outputs.items()
        if tuple(order) != tuple(range(len(order)))
    }
    return inputs, outputs


def convert_weights(reference, target):
    r"""核对V2架构及真实参数/固定状态后一次提交整网转换。

    检查径向/包络/球谐、交互与FFN结构、源polynomial和非线性生产者/消费者，
    线性及RMS仿射/固定统计按实际副本排列，SkipId按完整表示成分核对，
    物种行作用于节点输入及能量仿射。

    Args:
        reference (nn.Module): 具有真实描述符及ff_blocks的来源EquFlashV2。
        target (nn.Module): 架构、图语义及物理读出对应的equitorch EquFlashV2。

    Returns:
        ConversionReport: 完整可执行参数与固定缓冲区映射报告。
    """
    session = ConversionSession(reference, target)
    input_orders = {}
    output_orders = {}
    with session.planning():
        if not hasattr(reference, "ff_blocks"):
            raise ValueError("Expected an actual EquFlash V2 reference model")
        from .ggnn import (
            _check_edge_readout,
            _source_representation_map,
            species_row_order,
        )

        _check_edge_readout(reference, target, symmetrize=True)
        source_blocks = _source_representation_map(reference, target)
        scalar_key = "0e" if target.irreps_manual[0].has_parity else "0"
        species_order = species_row_order(
            reference.node_embedding, target.node_embedding
        )
        input_orders["node_embedding.input_linear"] = {scalar_key: species_order}
        radial_source, radial_target = (
            reference.edge_embedding.basis_function,
            target.edge_embedding.basis_function,
        )
        if any(
            getattr(radial_source, name) != getattr(radial_target, name)
            for name in ("cutoff_length", "num_basis", "prefactor")
        ):
            raise ValueError("Source/target radial mathematical configuration differs")
        envelope_source, envelope_target = (
            reference.edge_embedding.cutoff_function,
            target.edge_embedding.cutoff_function,
        )
        names = (
            ("r_cut", "r_on") if hasattr(envelope_source, "r_on") else ("r_cut", "p")
        )
        if type(envelope_source).__name__ != type(envelope_target).__name__ or any(
            getattr(envelope_source, name) != getattr(envelope_target, name)
            for name in names
        ):
            raise ValueError("Source/target cutoff mathematical configuration differs")
        if (
            reference.edge_embedding.spherical.sph.normalize
            != target.edge_embedding.spherical.normalize
            or reference.edge_embedding.spherical.normalization
            != target.edge_embedding.spherical.normalization
        ):
            raise ValueError("Source/target spherical normalization differs")
        if len(reference.interaction_blocks) != len(target.interaction_blocks) or len(
            reference.ff_blocks
        ) != len(target.ff_blocks):
            raise ValueError("V2 interaction/feed-forward counts differ")
        for index, (original, native) in enumerate(
            zip(reference.interaction_blocks, target.interaction_blocks)
        ):
            if hasattr(original, "norm1") != (native.architecture == "equflash"):
                raise ValueError("Source/target interaction architectures differ")
            conv, native_conv = original.conv, native.conv
            plan = PolynomialTPConversionPlan(
                conv.convolution._polynomial_orig,
                conv.irreps_in,
                conv.irreps_filter,
                conv.irreps_out,
                native_conv.messages,
                source_blocks=source_blocks,
            )
            input_orders[f"interaction_blocks.{index}.self_interaction_2"] = (
                plan.output_copy_order
            )
            session.common(conv.weight_nn, native_conv.weight_nn)
            keys = [
                key for key in conv.weight_nn.state_dict() if key.endswith(".weight")
            ]
            final = max(keys, key=lambda name: int(name.split(".")[0][5:]))
            session.replace_identity(
                session.source_name(conv.weight_nn, final),
                session.target_name(native_conv.weight_nn, final),
                operation="actual source polynomial path/gate columns and component scales",
                transform=plan,
            )
            session.add(
                session.source_name(conv, "denominator"),
                session.target_name(native_conv, "denominator"),
            )
        for path, module in target.named_modules():
            if isinstance(
                module,
                (IrrepsGatedActivation, BilinearGatedProduct, SymmetricPolynomial),
            ):
                original = reference.get_submodule(path)
                parent = path.rsplit(".", 1)[0]
                consumer = (
                    ".linear_1"
                    if parent.startswith("ff_blocks.")
                    else ".self_interaction_2"
                )
                producer = (
                    ".linear_2"
                    if parent.startswith("ff_blocks.")
                    else ".self_interaction_3"
                )
                incoming = reference.get_submodule(parent + consumer)
                if _coordinates(incoming.irreps_out) != _coordinates(
                    original.irreps_in
                ):
                    raise ValueError(
                        "Original nonlinear producer storage differs from raw input coordinates"
                    )
                if isinstance(module, SymmetricPolynomial):
                    map_symmetric_polynomial(
                        session, original, module, source_blocks=source_blocks
                    )
                before, after = _nonlinear(original, module, source_blocks=source_blocks)
                if before:
                    output_orders[parent + consumer] = before
                    if (
                        getattr(target.get_submodule(parent), "architecture", None)
                        == "nequip"
                    ):
                        output_orders[parent + ".skip_con"] = before
                if after:
                    if hasattr(target.get_submodule(parent), producer[1:]):
                        input_orders[parent + producer] = after
                    else:
                        raise ValueError(
                            "Noncanonical nonlinear output requires an actual consuming linear"
                        )
        for path, module in target.named_modules():
            if isinstance(module, Linear):
                source = reference.get_submodule(path)
                if module.linear is None:
                    raise ValueError(
                        "Source no-path linear needs explicit empty-parameter coordinates"
                    )
                if hasattr(source, "weights") and isinstance(
                    source.weights, nn.ParameterList
                ):
                    source_keys = [
                        session.source_name(source, f"weights.{i}")
                        for i in range(len(source.weights))
                    ]
                    actual_numel = sum(value.numel() for value in source.weights)
                    plan = LinearConversionPlan(
                        source,
                        module.linear,
                        source_numel=actual_numel,
                        input_copy_order=input_orders.get(path),
                        output_copy_order=output_orders.get(path),
                        source_blocks=source_blocks,
                    )
                    session.add(
                        source_keys,
                        session.target_name(module.linear, "weights"),
                        operation="actual instruction matrices concatenated, transposed and copy-mapped",
                        transform=lambda *values, plan=plan: plan(
                            torch.cat([value.flatten() for value in values])
                        ),
                    )
                else:
                    plan = LinearConversionPlan(
                        source,
                        module.linear,
                        input_copy_order=input_orders.get(path),
                        output_copy_order=output_orders.get(path),
                        source_blocks=source_blocks,
                    )
                    session.add(
                        session.source_name(source, "weight"),
                        session.target_name(module.linear, "weights"),
                        operation="actual e3nn linear path normalization/copies",
                        transform=plan,
                    )
            elif isinstance(module, IrrepsRMSNorm):
                _norm(
                    session, reference.get_submodule(path), module, source_blocks=source_blocks
                )
            elif isinstance(module, IrrepsRoute) and path.endswith(
                (".skip_con", ".skip")
            ):
                _skip(
                    reference.get_submodule(path), module, source_blocks=source_blocks
                )
        session.add(
            session.source_name(radial_source, "coeffs"),
            session.target_name(radial_target, "coeffs"),
        )
        session.common(
            reference.atomic_reduce.rescale_atomic_energy,
            target.atomic_reduce.rescale_atomic_energy,
        )
        if species_order != tuple(range(len(species_order))):
            for name in ("shift", "scale"):
                session.replace_identity(
                    session.source_name(
                        reference.atomic_reduce.rescale_atomic_energy, name
                    ),
                    session.target_name(
                        target.atomic_reduce.rescale_atomic_energy, name
                    ),
                    operation="actual global species row permutation",
                    transform=lambda value: _index(value, species_order, axis=0),
                )
    return session.finish(
        source_constant=_source_constant, target_constant=_target_constant
    )


def _skip(source, target, *, source_blocks=list):
    r"""将实际来源的固定投影与目标路由映射逐项核对。
    """
    if not hasattr(source, "proj"):
        raise ValueError("Expected an actual source SkipId projection")
    original = source.proj
    inputs, outputs = source.irreps_in, source.irreps_out
    source_coordinates = _coordinates(source_blocks(inputs))
    output_coordinates = _coordinates(source_blocks(outputs))
    if isinstance(original, nn.Identity):
        if list(inputs) != list(outputs):
            raise ValueError(
                "Original SkipId equates different equal-dimensional representations"
            )
        pairs = list(zip(source_coordinates, output_coordinates))
    else:
        if original.idx.ndim != 1 or original.idx.dtype not in (
            torch.int32,
            torch.int64,
        ):
            raise ValueError(
                "Original projection requires one-dimensional integer indices"
            )
        indices = original.idx.tolist()
        if inputs.dim < outputs.dim:
            if (
                len(indices) != inputs.dim
                or len(set(indices)) != len(indices)
                or any(index < 0 or index >= outputs.dim for index in indices)
            ):
                raise ValueError("Original ProjectUp has invalid component indices")
            pairs = [
                (value, output_coordinates[index])
                for value, index in zip(source_coordinates, indices)
            ]
        else:
            if len(indices) != outputs.dim or any(
                index < 0 or index >= inputs.dim for index in indices
            ):
                raise ValueError("Original ProjectDown has invalid component indices")
            pairs = [
                (source_coordinates[index], value)
                for index, value in zip(indices, output_coordinates)
            ]
    copy_components = {}
    for left, right in pairs:
        if left[:3] != right[:3]:
            raise ValueError(
                "Original projection indices do not preserve irrep/copy components"
            )
        key = (left[:2], left[3], right[3])
        copy_components.setdefault(key, []).append(left[2])
    for (label, _, _), components in copy_components.items():
        if sorted(components) != list(range(2 * label[0] + 1)):
            raise ValueError("Original projection indices split a representation copy")
    canonical_in = _coordinates(list(target.irreps_in))
    canonical_out = _coordinates(list(target.irreps_out))
    if set(canonical_in) != set(source_coordinates) or set(canonical_out) != set(
        output_coordinates
    ):
        raise ValueError("Source/target skip representation storage differs")
    in_lookup = {coord: i for i, coord in enumerate(canonical_in)}
    out_lookup = {coord: i for i, coord in enumerate(canonical_out)}
    expected = {(in_lookup[left], out_lookup[right]): 1.0 for left, right in pairs}
    actual = {}
    for i, j, scale in zip(
        target.plan.source_indices, target.plan.destination_indices, target.plan.scales
    ):
        actual[i, j] = actual.get((i, j), 0.0) + scale
    actual = {key: value for key, value in actual.items() if value != 0}
    if actual != expected:
        raise ValueError("Source/target fixed skip routing differs")


def _source_constant(name):
    if name.endswith("output_mask"):
        return "Original fixed linear reachability mask"
    if name.endswith("affine_bias_idx"):
        return "Actual even scalar positions checked by canonical layout"
    if any(token in name for token in (".convolution.", ".tp.", ".sym_contraction.")):
        return "Actual fixed CG polynomial; coefficients checked by conversion plan"
    return None


def _target_constant(name):
    if name.endswith("._c") or name.endswith("sph.harmonics._scales"):
        return "Declared scalar/SH normalization reconstructed from its mathematical definition"
    if any(
        token in name
        for token in (
            ".tensor_product.backend.",
            ".product.backend.",
            ".contraction.execution.",
        )
    ):
        return "Fixed target CG polynomial built from the public mathematical plan"
    return None
