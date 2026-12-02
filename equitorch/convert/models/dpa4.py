r"""SeZM描述符、标量拟合与物理模型的来源转换。

来源为 [DeepMD-kit PyTorch 源码](https://github.com/deepmodeling/deepmd-kit/tree/dbdc9a3eaadf4f2242b5cb6fb8f64ca84ddc4f01/deepmd/pt) 下的SeZM实现。公开工作流见
conversion/conditioned_models；数学组合和图域约定见networks/dpa4。
输入准备生成新字典；状态映射在ConversionSession内登记并统一提交。
"""

import torch
import sys
from torch import nn

from ..base.session import ConversionSession
from ..base.report import ConversionError
from ..base.verification import verify_module_conversion, VerificationReport
from ...data.conditions import ConditionSpec, prepare_conditions
from ..modules.grid import map_polynomial_grid, _grid_constant
from ...irreps import SphericalLayout, ChanneledIrreps
from ...nn.linears import DegreeChannelLinear
from ...nn.ffn import FocusSphericalGate, EquivariantFeedForward
from ...nn.scalars import TanhLimitedSiLU
from ...nn.so2 import FocusSO2Linear, RadialDegreeMixing
from ...nn.attention import FocusEdgeAttention, FocusCompetition, DepthAttentionResidual
from ...nn.spherical_message import SphericalMessagePassing
from ...nn.interaction import SphericalInteraction
from ...nn.scalar_network import ScalarAffine
from ...nn.radial import RadialFeatures
from ...nn.initial_embedding import GeometricSeed, EnvironmentSeed, ChargeSpinCondition
from ...core.radials import RadialBasis, C3Cutoff
from ...core.radials import InnerClamp, BridgingSwitch
from ...core.wigner_d import WignerD
from ...nn.models.dpa4 import SeZMDescriptor
from ...nn.attention import SourceFreezeGate
from ...nn.feature_normalization import ScalarNorm, SphericalNorm, NormalizationPolicy
from ...nn.grid_network import PolynomialGridNetwork
from ...core.spherical_grid import ToSphericalGrid
from ...core.so3_grid import SO3GridProjection
from ...irreps import Irreps
from ..modules.attention import map_depth_attention
from ..modules.low_rank import (
    attach_source_low_rank,
    map_source_low_rank,
    original_parameter_member,
)
from ..modules.fitting import build_fitting, map_fitting
from ...nn.readouts.fitting import (
    ScalarGatedLayer,
    ScalarFiLM,
    ScalarFittingNetwork,
    ScalarPropertyFitting,
)
from ...nn.models.dpa4 import SeZMModel
from ...nn.readouts.physical_readout import ScreenedPairEnergy
from .dpa4_model import build_model, map_model, build_pair, map_pair
from ..modules.denoising import (
    build_denoising, map_denoising,
    to_reference_denoising_inputs, from_reference_denoising_outputs,  # noqa: F401
)
from .dpa4_inputs import convert_denoising_inputs  # noqa: F401 - public input converter
from ...nn.readouts.denoising import ForceEmbedding, SphericalVectorHead, DenoisingFitting


def verify_conversion(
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
) -> VerificationReport:
    r"""按显式来源调用验证模块、描述符或完整SeZM模型。

    Args:
        reference (torch.nn.Module): 实际来源模块。
        target (torch.nn.Module): 对应原生模块。
        variable (torch.Tensor): 实际可微端点，如特征、位置或连续条件。
            来源已detach的位置不因在此指定而重新连接。
        reference_forward (typing.Callable): (module,variable)到规范输出字典的来源调用。
        target_forward (typing.Callable): 同物理基和同形状的目标调用。
        outputs (dict): 所需输出名到完整表示轴的映射。
        loss_key (str): 输入梯度及HVP使用的输出。
        conversion (ConversionReport | None): 可执行的完整状态映射。
        parameter_check (typing.Callable | None): 显式参数导数检查回调，与conversion方式择一。
        reference_energy (typing.Callable | None): 与来源前向值一致、保留导数图的独立调用。
        target_energy (typing.Callable | None): 对应目标导数调用。
        energy_is_scalar (bool): True对loss_key求和；False使用共同固定协向量。
        input_axes (tuple): 输入及其导数的表示轴；不变条件使用空元组。
        reference_parameter_objective (typing.Callable | None): 自定义来源标量参数目标。
        target_parameter_objective (typing.Callable | None): 对应目标，须与来源目标同时提供。
        parameter_objective_description (str | None): 自定义参数目标的范围说明。
        parameter_hvp_projections (int): 来源参数HVP方向数，默认3。
        seed (int): 共同随机种子。
        atol (float | None): 绝对误差预算。
        rtol (float | None): 相对误差预算。

    Returns:
        VerificationReport: 前向、输入与来源参数导数的逐项结果。
            默认参数目标投影outputs中全部字段；自定义能量目标仅保证其声明的范围。
            完整保守模型的eval力输出不保留参数图时，可显式使用sum(total_energy)。
    """
    return verify_module_conversion(
        reference,
        target,
        variable,
        reference_forward=reference_forward,
        target_forward=target_forward,
        outputs=outputs,
        loss_key=loss_key,
        conversion=conversion,
        parameter_check=parameter_check,
        reference_energy=reference_energy,
        target_energy=target_energy,
        energy_is_scalar=energy_is_scalar,
        input_axes=input_axes,
        reference_parameter_objective=reference_parameter_objective,
        target_parameter_objective=target_parameter_objective,
        parameter_objective_description=parameter_objective_description,
        parameter_hvp_projections=parameter_hvp_projections,
        seed=seed,
        atol=atol,
        rtol=rtol,
    )


def _charge_spin_specs(embedding):
    r"""为规范条件准备声明实际电荷/自旋表的坐标。
    """
    return tuple(
        ConditionSpec(
            name, "categorical", "graph", table.adam_type_embedding.shape[1],
            num_classes=table.adam_type_embedding.shape[0], offset=offset,
            category_cast="truncate_first",
        )
        for name, table, offset in (
            ("charge", embedding.charge_embedding, 100),
            ("spin", embedding.spin_embedding, 0),
        )
    )


def _prepare_charge_spin(reference, values, *, num_graphs, device):
    r"""按SeZM先截断转换、后加偏移的实际算术准备类别。
    """
    embedding = reference.charge_spin_embedding
    if embedding is None:
        return None
    dtype = reference.type_embedding.adam_type_embedding.dtype
    if values.shape != (num_graphs, 2):
        raise ValueError("charge_spin must have shape (B,2)")
    values = values.to(device=device, dtype=dtype)
    specs = _charge_spin_specs(embedding)
    return prepare_conditions(
        {"charge": values[:, 0], "spin": values[:, 1]}, specs,
        num_nodes=0, num_graphs=num_graphs, device=device, dtype=dtype,
    )


def _default_charge_spin(reference):
    r"""将来源默认条件编码一次，供原生描述符的固定缓冲区使用。
    """
    if reference.charge_spin_embedding is None or reference.default_chg_spin is None:
        return None
    values = torch.tensor(
        reference.default_chg_spin,
        dtype=reference.type_embedding.adam_type_embedding.dtype,
    ).reshape(1, 2)
    prepared = _prepare_charge_spin(reference, values, num_graphs=1, device=values.device)
    return tuple(int(prepared[name][0]) for name in ("charge", "spin"))


def convert_inputs(
    reference,
    *,
    extended_coord,
    extended_atype,
    edge_index,
    edge_vec,
    edge_mask,
    charge_spin=None,
    force_embedding=None,
):
    r"""把单域稀疏边输入整理为规范AtomicDataDict。

    Args:
        reference (torch.nn.Module): 提供全局类型数与初始表示的来源描述符。
        extended_coord (torch.Tensor): 统一帧坐标(B,N,3)或(B,3*N)。
        extended_atype (torch.Tensor): 模型全局类型编号(B,N)，允许来源填充类型ntypes。
        edge_index (torch.Tensor): 展平节点上的[发送方,接收方]索引(2,E)。
        edge_vec (torch.Tensor): 来源接收方向发送方的位移(E,3)。
        edge_mask (torch.Tensor): 边有效标志(E,)。
        charge_spin (torch.Tensor | None): 图级类别条件(B,2)，按来源先截断后加偏移编码。
        force_embedding (torch.Tensor | None): 初始等变种子(B*N,D_initial,1,C)。

    Returns:
        dict: 新字典含pos、atom_types、batch、ptr、num_nodes、edge_index、
            edge_vectors、edge_cell_shift、edge_mask；可选写conditions与node_seed_features。
            pos为(N_total,3)，规范位移为-edge_vec；edge_cell_shift保留该位移与节点差的差值。
            连续张量保持自动微分连接。该入口只有一个节点域，域间通信需由调用方处理。
    """
    if (
        extended_atype.ndim != 2
        or extended_atype.shape[0] < 1
        or extended_atype.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("extended_atype must have shape (B,N) with B positive")
    B, N = extended_atype.shape
    if (
        extended_coord.shape not in ((B, N, 3), (B, 3 * N))
        or not extended_coord.is_floating_point()
    ):
        raise ValueError("Coordinates must match the declared frame/type axes")
    pos = extended_coord.reshape(B * N, 3)
    types = extended_atype.to(device=pos.device, dtype=torch.long).reshape(-1)
    if not torch.all((types >= 0) & (types <= reference.ntypes)):
        raise ValueError("Atom type is outside the model-wide table")
    if (
        edge_index.ndim != 2
        or edge_index.shape[0] != 2
        or edge_index.dtype not in (torch.int32, torch.int64)
    ):
        raise ValueError("edge_index must have shape (2,E)")
    edges = edge_index.to(device=pos.device, dtype=torch.long)
    E = edges.shape[1]
    if edge_vec.shape != (E, 3) or edge_mask.shape != (E,):
        raise ValueError("Sparse edge vector/mask axes differ")
    if not torch.all((edges >= 0) & (edges < B * N)):
        raise ValueError("Edge index outside the flattened node set")
    batch = torch.arange(B, device=pos.device).repeat_interleave(N)
    if not torch.equal(batch[edges[0]], batch[edges[1]]):
        raise ValueError("Edges cannot connect different graphs")
    vectors = -edge_vec.to(device=pos.device)
    data = dict(
        pos=pos,
        atom_types=types,
        batch=batch,
        ptr=torch.arange(B + 1, device=pos.device) * N,
        num_nodes=torch.full((B,), N, dtype=torch.long, device=pos.device),
        edge_index=edges,
        edge_vectors=vectors,
        edge_cell_shift=vectors - (pos[edges[1]] - pos[edges[0]]),
        edge_mask=edge_mask.to(device=pos.device, dtype=torch.bool),
    )
    if charge_spin is not None:
        if charge_spin.shape != (B, 2):
            raise ValueError("charge_spin must have shape (B,2)")
        conditions = _prepare_charge_spin(reference, charge_spin, num_graphs=B, device=pos.device)
        if conditions is not None:
            data["conditions"] = conditions
    if force_embedding is not None:
        expected = (
            B * N,
            (reference.node_l_schedule[0] + 1) ** 2,
            1,
            reference.channels,
        )
        if force_embedding.shape != expected:
            raise ValueError(
                "force_embedding does not match the initial representation"
            )
        data["node_seed_features"] = force_embedding.to(device=pos.device)
    return data


def convert_neighbor_inputs(
    reference,
    *,
    extended_coord,
    extended_atype,
    nlist,
    mapping=None,
    charge_spin=None,
    force_embedding=None,
):
    r"""展开来源邻居槽，在节点归属域中保留周期镜像几何。

    Args:
        reference (torch.nn.Module): 来源描述符，提供类型对排除规则及计算精度。
        extended_coord (torch.Tensor): (B,N_all,3)或(B,3*N_all)镜像坐标。
        extended_atype (torch.Tensor): 镜像与本地类型(B,N_all)。
        nlist (torch.Tensor): 邻居槽(B,N_local,K)，-1表示填充。
        mapping (torch.Tensor | None): 镜像到本地节点的映射(B,N_all)。
        charge_spin (torch.Tensor | None): 图级类别条件(B,2)。
        force_embedding (torch.Tensor | None): 本地初始种子(B*N_local,D_initial,1,C)。

    Returns:
        dict: 与convert_inputs相同键域的本地节点图，供input_mode='neighbors'描述符。
            删除填充、排除类型对及映射越界槽；索引使用本地owner，位移使用真实镜像坐标。
            不删除超截断半径的合法槽，截断由描述符包络处理。验证镜像与owner类型相等。
            无边时该执行策略跳过环境/几何初始化及交互，区别于sparse策略。
    """
    if (
        extended_atype.ndim != 2
        or nlist.ndim != 3
        or nlist.shape[0] != extended_atype.shape[0]
    ):
        raise ValueError("Neighbor frames/type axes differ")
    B, nall = extended_atype.shape
    _, nloc, width = nlist.shape
    if nloc > nall or extended_coord.shape not in ((B, nall, 3), (B, 3 * nall)):
        raise ValueError("Neighbor local/extended coordinate axes differ")
    coord = extended_coord.reshape(B, nall, 3)
    neighbors = nlist.to(device=coord.device, dtype=torch.long).reshape(-1)
    if not torch.all((neighbors >= -1) & (neighbors < nall)):
        raise ValueError("Neighbor slots must be -1 or valid extended indices")
    slots = torch.arange(neighbors.numel(), device=coord.device)[neighbors >= 0]
    frame = slots // (nloc * width) if nloc * width else slots
    center = slots % (nloc * width) // width if width else slots
    neighbor = neighbors[slots]
    if mapping is None:
        local = neighbor
    else:
        if mapping.shape != (B, nall):
            raise ValueError("mapping must have shape (B,N_all)")
        local = mapping.to(device=coord.device, dtype=torch.long)[frame, neighbor]
    keep = (local >= 0) & (local < nloc)
    types = extended_atype.to(device=coord.device, dtype=torch.long)
    if reference.exclude_types and not reference.emask.no_exclusion:
        type_i, type_j = types[frame, center], types[frame, neighbor]
        keep = (
            keep
            & reference.emask.type_mask.to(coord.device)[
                type_i * (reference.ntypes + 1) + type_j
            ].bool()
        )
    frame, center, neighbor, local = (
        value[keep] for value in (frame, center, neighbor, local)
    )
    if not torch.equal(types[frame, neighbor], types[frame, local]):
        raise ValueError("Mapped image type differs from its owner")
    edges = torch.stack((frame * nloc + local, frame * nloc + center))
    geom = coord.to(dtype=reference.compute_dtype)
    vectors = geom[frame, neighbor] - geom[frame, center]
    return convert_inputs(
        reference,
        extended_coord=coord[:, :nloc],
        extended_atype=types[:, :nloc],
        edge_index=edges,
        edge_vec=vectors,
        edge_mask=torch.ones(frame.numel(), dtype=torch.bool, device=coord.device),
        charge_spin=charge_spin,
        force_embedding=force_embedding,
    )


def convert_model_inputs(
    reference,
    *,
    coord,
    atype,
    edge_index,
    edge_vec,
    edge_scatter_index,
    edge_mask,
    fparam=None,
    aparam=None,
    charge_spin=None,
    coordinate_correction=None,
):
    r"""整理完整保守模型输入，分开消息节点域与力散射域。

    Args:
        reference (torch.nn.Module): 提供描述符、条件及类型元数据的来源SeZMModel。
        coord (torch.Tensor): 力散射坐标(B,N_scatter,3)或(B,3*N_scatter)。
        atype (torch.Tensor): 前N_local个本地节点类型(B,N_local)。
        edge_index (torch.Tensor): 本地消息索引(2,E)。
        edge_vec (torch.Tensor): 来源反向位移(E,3)。
        edge_scatter_index (torch.Tensor): 力域索引(2,E)，与消息边逐行对应。
        edge_mask (torch.Tensor): 有效边(E,)。
        fparam (torch.Tensor | None): 图级不变参数(B,K_f)。
        aparam (torch.Tensor | None): 原子不变参数(B,N_local,K_a)。
        charge_spin (torch.Tensor | None): 图级类别条件(B,2)，缺省可取来源默认值。
        coordinate_correction (torch.Tensor | None): 力散射域的坐标修正。

    Returns:
        dict: 描述符规范图，另写edge_scatter_index、scatter_positions、scatter_batch；
            可选写frame_parameters、atomic_parameters和coordinate_correction。
            消息节点数B*N_local，力散射节点数B*N_scatter。保留原坐标精度用于输出转换；
            准备步骤保持连续连接，完整模型derivatives=True另创建独立边位移叶张量。
    """
    from ...data import keys

    if atype.ndim != 2 or atype.shape[0] < 1:
        raise ValueError("Owned model types must have shape (B,N) with B positive")
    B, N = atype.shape
    if coord.ndim not in (2, 3) or coord.shape[0] != B or coord.numel() % (B * 3):
        raise ValueError("Conservative coordinate/frame axes differ")
    positions = coord.reshape(B, -1, 3)
    nscatter = positions.shape[1]
    if N > nscatter or edge_scatter_index.shape != edge_index.shape:
        raise ValueError("Owned/message and force-scatter domains differ")
    descriptor = reference.atomic_model.descriptor
    if descriptor.charge_spin_embedding is None:
        charge_spin = None
    else:
        if charge_spin is None:
            charge_spin = reference.atomic_model.get_default_chg_spin()
            if charge_spin is None:
                raise ValueError("charge_spin is required for this SeZM model")
        charge_spin = charge_spin.to(
            device=coord.device, dtype=reference.global_pt_float_precision
        )
        if charge_spin.shape == (2,):
            charge_spin = charge_spin.reshape(1, 2)
        if charge_spin.shape == (1, 2):
            charge_spin = charge_spin.expand(B, 2)
    graph = convert_inputs(
        descriptor,
        extended_coord=positions[:, :N],
        extended_atype=atype,
        edge_index=edge_index,
        edge_vec=edge_vec,
        edge_mask=edge_mask,
        charge_spin=charge_spin,
    )
    scatter_edges = edge_scatter_index.to(device=coord.device, dtype=torch.long)
    if not torch.all((scatter_edges >= 0) & (scatter_edges < B * nscatter)):
        raise ValueError("Force scatter edge outside the declared coordinate domain")
    graph[keys.EDGE_SCATTER_INDEX_KEY] = scatter_edges
    graph[keys.SCATTER_POSITIONS_KEY] = positions.reshape(-1, 3)
    graph[keys.SCATTER_BATCH_KEY] = torch.arange(
        B, device=coord.device
    ).repeat_interleave(nscatter)
    if fparam is not None:
        graph[keys.FRAME_PARAMETERS_KEY] = fparam.to(device=coord.device)
    if aparam is not None:
        graph[keys.ATOMIC_PARAMETERS_KEY] = aparam.to(device=coord.device).reshape(
            B * N, -1
        )
    if coordinate_correction is not None:
        graph[keys.COORDINATE_CORRECTION_KEY] = coordinate_correction.to(coord).reshape(
            B * nscatter, 3
        )
    return graph


def _source_activation(reference):
    name = reference.activation.lower()
    classes = {
        "silu": nn.SiLU,
        "relu": nn.ReLU,
        "relu6": nn.ReLU6,
        "tanh": nn.Tanh,
        "softplus": nn.Softplus,
        "sigmoid": nn.Sigmoid,
        "linear": nn.Identity,
        "none": nn.Identity,
    }
    if name in classes:
        return classes[name]()
    if name in ("gelu", "gelu_tf"):
        return nn.GELU(approximate="tanh")
    if reference.silut is not None:
        actual = reference.silut
        offset = actual.const_val if hasattr(actual, "const_val") else actual.const
        return TanhLimitedSiLU(actual.threshold, slope=actual.slope, offset=offset)
    raise ValueError(f"Unsupported source scalar activation: {name}")


def _check_activation(session, reference, native):
    expected = _source_activation(reference)
    if (
        type(expected) is not type(native)
        or expected.extra_repr() != native.extra_repr()
    ):
        raise ConversionError("Scalar activation mathematics differs", session.report)
    if isinstance(native, TanhLimitedSiLU) and (
        native.threshold,
        native.slope,
        native.offset,
    ) != (expected.threshold, expected.slope, expected.offset):
        raise ConversionError("SiLU continuation constants differ", session.report)


def map_spherical_linear(session, reference, target):
    r"""逐角阶和特征组映射球面线性参数。

    来源矩阵由(degree,input,focus*output)重排到(degree,focus,output,input)；
    没有显式特征组轴时移除单组轴。核对degree路由、偏置与低秩注册。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (DegreeChannelLinear): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    focus = 1 if target.num_focus is None else target.num_focus
    if (
        reference.lmax,
        reference.in_channels,
        reference.out_channels,
        reference.n_focus,
    ) != (target.layout.lmax, target.channels_in, target.channels_out, focus):
        raise ConversionError(
            "Spherical linear dimensions/focus differ", session.report
        )
    if not torch.equal(
        reference.expand_index.detach().cpu(), target.degree_index.detach().cpu()
    ):
        raise ConversionError("Spherical linear degree routing differs", session.report)
    if (reference.bias is None) != (target.bias is None):
        raise ConversionError(
            "Spherical scalar bias parameterization differs", session.report
        )
    map_source_low_rank(session, reference, target)

    def transform(value):
        value = value.reshape(
            reference.lmax + 1, reference.in_channels, focus, reference.out_channels
        ).permute(0, 2, 3, 1)
        return value.squeeze(1) if target.num_focus is None else value

    session.add(
        session.source_name(reference, "weight"),
        session.target_name(target, original_parameter_member(target, "weight")),
        operation="degree,input,focus*output -> degree,focus,output,input",
        transform=transform,
    )
    if reference.bias is not None:
        session.add(
            session.source_name(reference, "bias"),
            session.target_name(target, "bias"),
            operation="explicit scalar focus bias",
            transform=lambda value: value.reshape(target.bias.shape),
        )


def map_focus_gate(session, reference, target):
    r"""登记不变门生成矩阵和标量激活。

    核对l_major或m_negative布局及逐副本共享门路由；来源门生成矩阵
    重排为(focus,degree*channel,input)。纯Gate无可学习参数。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (FocusSphericalGate): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    mmax = reference.lmax if reference.mmax is None else reference.mmax
    order = "l_major" if reference.mmax is None else "m_negative"
    if (reference.lmax, mmax, order, reference.channels, reference.n_focus) != (
        target.layout.lmax,
        target.layout.mmax,
        target.layout.order,
        target.channels,
        target.num_focus,
    ):
        raise ConversionError("Focus gate layout/configuration differs", session.report)
    degrees = torch.tensor(
        [degree - 1 for degree, _, _ in target.layout.components[1:]], dtype=torch.long
    )
    if not torch.equal(reference.expand_index.detach().cpu(), degrees):
        raise ConversionError(
            "Focus gate actual source routing differs", session.report
        )
    if not torch.equal(target.vector_gate.gate_indices.detach().cpu(), degrees):
        raise ConversionError(
            "Native gate sharing/component route differs", session.report
        )
    _check_activation(
        session, reference.scalar_act, target.scalar_activation.activation
    )
    if reference.lmax:
        original = reference.gate_linear
        native = target.gate_generator
        if (original.bias is None) != (native.bias is None):
            raise ConversionError("Focus gate bias differs", session.report)
        session.add(
            session.source_name(original, "weight"),
            session.target_name(native, "weight"),
            operation="input,focus*degree*channel -> focus,degree*channel,input",
            transform=lambda value: value.reshape(
                target.channels, target.num_focus, target.layout.lmax * target.channels
            ).permute(1, 2, 0),
        )
        if original.bias is not None:
            session.add(
                session.source_name(original, "bias"),
                session.target_name(native, "bias"),
                operation="focus gate bias reshape",
                transform=lambda value: value.reshape(native.bias.shape),
            )


def _source_grid(reference):
    if reference.ffn_so3_grid:
        return "so3"
    if reference.s2_activation:
        return "s2_lebedev" if reference.lebedev_quadrature else "s2_equiangular"
    return "none"


def map_local_linear(session, reference, target):
    r"""将同频SO(2)矩阵连接到显式特征组权重。

    核对m_negative的零频和正负频索引，按频率重排input/focus/output轴。
    零频偏置仅写入指定副本；低秩参数角色同时登记。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (FocusSO2Linear): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    plan = SphericalLayout(reference.lmax, reference.mmax, order="m_negative")
    core = target.linear
    if (core.irreps_in, core.irreps_out, core.C_in, core.C_out, target.num_focus) != (
        plan.so2_irreps,
        plan.so2_irreps,
        reference.in_channels,
        reference.out_channels,
        reference.n_focus,
    ):
        raise ConversionError(
            "Local SO2 input/output/focus configuration differs", session.report
        )
    if target.bias_copy != (0 if reference.bias0 is not None else None):
        raise ConversionError("Local scalar bias restriction differs", session.report)
    map_source_low_rank(session, reference, target)
    m0 = reference.lmax + 1
    expected_neg = []
    expected_pos = []
    offset = m0
    for m in range(1, reference.mmax + 1):
        count = reference.lmax - m + 1
        expected_neg.extend(range(offset, offset + count))
        expected_pos.extend(range(offset + count, offset + 2 * count))
        offset += 2 * count
    for name, expected in (
        ("m0_idx", range(m0)),
        ("neg_indices", expected_neg),
        ("pos_indices", expected_pos),
    ):
        if not torch.equal(
            getattr(reference, name).detach().cpu(),
            torch.tensor(list(expected), dtype=torch.long),
        ):
            raise ConversionError(
                "Actual local source coefficient ranges differ", session.report
            )
    for index, (m, shape) in enumerate(core.weight_shapes.items()):
        key = session.source_name(
            reference, "weight_m0" if m == 0 else f"weight_m.{m - 1}"
        )
        session.add(
            key,
            session.target_name(
                target.parts, original_parameter_member(target.parts, str(index))
            ),
            operation="source input,focus*complex_output -> focus,complex_output,input",
            transform=lambda value, shape=shape: value.reshape(
                shape[-1], target.num_focus, shape[0]
            ).permute(1, 2, 0),
        )
    if reference.bias0 is not None:
        session.add(
            session.source_name(reference, "bias0"),
            session.target_name(target, "bias"),
            operation="single scalar-copy focus bias",
            transform=lambda value: value.reshape(target.bias.shape),
        )


def map_radial_mixing(session, reference, target):
    r"""登记径向生成矩阵及实际角阶路由。

    核对紧凑核和稠密核索引，degree模式对应shared，channel模式保留rank。
    标量生成矩阵转置为输出优先，通道基按实际状态映射。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (RadialDegreeMixing): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    mode = "shared" if reference.mode == "degree" else "channel"
    rank = reference.rank if mode == "channel" else 0
    if (reference.lmax, reference.mmax, reference.channels, mode, rank) != (
        target.layout.lmax,
        target.layout.mmax,
        target.channels,
        target.mode,
        target.rank,
    ):
        raise ConversionError(
            "Dynamic radial degree configuration differs", session.report
        )
    compact = []
    dense = []
    start = 0
    co = 0
    for m in range(reference.mmax + 1):
        n = reference.lmax - m + 1
        for component in range(1 if m == 0 else 2):
            for i in range(n):
                for o in range(n):
                    compact.append(co + i * n + o)
                    dense.append(
                        (start + component * n + o) * target.layout.dim
                        + start
                        + component * n
                        + i
                    )
        start += (1 if m == 0 else 2) * n
        co += n * n
    for key, values in (
        ("kernel_compact_index", compact),
        ("kernel_dense_index", dense),
    ):
        if not torch.equal(
            getattr(reference, key).detach().cpu(),
            torch.tensor(values, dtype=torch.long),
        ):
            raise ConversionError(
                "Actual radial kernel routing differs", session.report
            )
    session.add(
        session.source_name(reference, "weight"),
        session.target_name(target.projection, "weight"),
        operation="invariant radial input/output transpose",
        transform=lambda value: value.T,
    )
    if reference.channel_basis is not None:
        session.add(
            session.source_name(reference, "channel_basis"),
            session.target_name(target, "channel_basis"),
        )


def _group_linear(session, reference, target):
    if (reference.in_channels, reference.out_channels, reference.n_focus) != (
        target.in_features,
        target.out_features,
        target.groups,
    ):
        raise ConversionError("Grouped scalar source dimensions differ", session.report)
    session.add(
        session.source_name(reference, "weight"),
        session.target_name(target, "weight"),
        operation="input,focus*output -> focus,output,input",
        transform=lambda value: value.reshape(
            target.in_features, target.groups, target.out_features
        ).permute(1, 2, 0),
    )
    if (reference.bias is None) != (target.bias is None):
        raise ConversionError("Grouped scalar bias differs", session.report)
    if reference.bias is not None:
        session.add(
            session.source_name(reference, "bias"),
            session.target_name(target, "bias"),
            operation="group scalar bias",
            transform=lambda value: value.reshape(target.bias.shape),
        )


def _scalar_policy(reference):
    strict = sys.modules[type(reference).__module__].env.DP_DTYPE_PROMOTION_STRICT
    residual = "none"
    if reference.resnet:
        if reference.num_out == reference.num_in:
            residual = "add"
        elif reference.num_out == 2 * reference.num_in:
            residual = "double"
    return (None if strict else reference.prec), not strict, residual


def _map_scalar_affine(session, reference, target):
    if target.matrix_execution != "linear":
        raise ConversionError(
            "Source scalar affine matrix execution differs", session.report
        )
    if (
        reference.num_in,
        reference.num_out,
        reference.bias is not None,
        reference.idt is not None,
        *_scalar_policy(reference),
    ) != (
        target.linear.in_features,
        target.linear.out_features,
        target.linear.bias is not None,
        target.timestep is not None,
        target.compute_dtype,
        target.restore_input_dtype,
        target.residual,
    ):
        raise ConversionError(
            "Scalar affine dimensions/execution differ", session.report
        )
    _check_activation(session, reference.activate, target.activation)
    session.add(
        session.source_name(reference, "matrix"),
        session.target_name(target.linear, "weight"),
        operation="source scalar input,output -> output,input",
        transform=lambda value: value.T,
    )
    if reference.bias is not None:
        session.add(
            session.source_name(reference, "bias"),
            session.target_name(target.linear, "bias"),
        )
    if reference.idt is not None:
        session.add(
            session.source_name(reference, "idt"),
            session.target_name(target, "timestep"),
        )


def _map_embedding(session, reference, target):
    if (
        type(reference).__name__ != "SeZMTypeEmbedding"
        or (target.num_embeddings, target.embedding_dim)
        != (reference.ntypes + int(reference.padding), reference.embed_dim)
        or target.padding_idx is not None
        or target.max_norm is not None
        or target.scale_grad_by_freq
        or target.sparse
    ):
        raise ConversionError(
            "Type table dimensions/lookup gradients differ", session.report
        )
    session.add(
        session.source_name(reference, "adam_type_embedding"),
        session.target_name(target, "weight"),
    )


def _map_cutoff(session, reference, target):
    if (reference.rcut, reference.p) != (target.r_max, target.p) or not hasattr(
        target, "radius_value"
    ):
        raise ConversionError(
            "C3 radius/exponent/constant policy differs", session.report
        )
    for source, destination in (
        ("rcut_tensor", "radius_value"),
        ("coeff_a", "coeff_a"),
        ("coeff_b", "coeff_b"),
        ("coeff_c", "coeff_c"),
        ("coeff_d", "coeff_d"),
    ):
        session.constant_buffer(
            reference,
            source,
            target,
            destination,
            operation="actual C3 construction constant",
        )


def _map_radial_features(session, reference, target):
    basis = target.basis
    bessel = reference.basis_type == "bessel"
    if (
        (reference.n_radial, reference.rcut, "bessel_sin" if bessel else "gaussian")
        != (basis.num_basis, basis.r_cut, basis.kind)
        or basis.input_scale != 1
        or basis.input_shift != 0
        or (bessel and (basis.amplitude != 1 or basis.zero_policy != "torch_sinc"))
        or (not bessel and hasattr(basis, "log_sigma"))
    ):
        raise ConversionError("Radial basis parameterization differs", session.report)
    session.add(
        session.source_name(reference, "adam_freqs"),
        session.target_name(basis, "frequencies" if bessel else "centers"),
        operation="source 1,K radial parameter -> K",
        transform=lambda value: value.squeeze(0),
    )
    session.constant_buffer(
        reference,
        "pi_tensor" if bessel else "gaussian_coeff",
        basis,
        "bessel_pi" if bessel else "coefficient",
        operation="actual fixed radial normalization constant",
    )
    _map_cutoff(session, reference.envelope, target.cutoff)


def _map_geometric_seed(session, reference, target):
    if (reference.lmax, reference.channels) != (target.lmax, target.channels):
        raise ConversionError("Geometric seed layout differs", session.report)
    rows = torch.arange(1, target.dim)
    columns = torch.tensor(
        [
            degree * degree + degree
            for degree in range(1, target.lmax + 1)
            for _ in range(2 * degree + 1)
        ]
    )
    slots = torch.tensor(
        [
            degree - 1
            for degree in range(1, target.lmax + 1)
            for _ in range(2 * degree + 1)
        ]
    )
    for name, expected in (
        ("non_scalar_row_index", rows),
        ("zonal_m0_col_index_for_row", columns),
        ("radial_slot_index_for_row", slots),
    ):
        if not torch.equal(getattr(reference, name).detach().cpu(), expected):
            raise ConversionError(
                "Actual geometric seed routing differs", session.report
            )
        session.report.ignore(
            session.source_name(reference, name),
            "Actual zonal/degree routing checked against complete layout",
        )


def _map_environment_seed(session, reference, target):
    if (reference.embed_dim, reference.axis_dim, reference.eps) != (
        target.embed_dim,
        target.axis_dim,
        target.epsilon,
    ):
        raise ConversionError(
            "Environment seed Gram/epsilon configuration differs", session.report
        )
    _map_embedding(session, reference.env_type_embed, target.type_embedding)
    for source, destination in (
        (reference.rbf_proj_layer1, target.radial_projection[0]),
        (reference.rbf_proj_layer2, target.radial_projection[1]),
        (reference.g_layer1, target.filter_network[0]),
        (reference.g_layer2, target.filter_network[1]),
        (reference.output_proj, target.output_projection),
    ):
        _map_scalar_affine(session, source, destination)
    session.constant_buffer(
        reference,
        "eps_sq_tensor",
        target,
        "epsilon_squared",
        operation="actual environment squared norm epsilon",
    )


def _head_matrix(session, reference, name, target):
    session.add(
        session.source_name(reference, name),
        session.target_name(target, "weight"),
        operation="input,focus,head -> focus,head,input",
        transform=lambda value: value.permute(1, 2, 0),
    )


def map_edge_attention(session, reference, target):
    r"""登记逐特征组边注意力及可选投影。

    核对特征组、头数及组混合，映射查询/键/径向logit、分母偏置和输出门，
    并核对softmax epsilon与值投影/输出投影是否存在。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (FocusEdgeAttention): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    if (
        reference.attn_n_focus,
        reference.attn_focus_dim,
        reference.n_atten_head,
        reference.atten_f_mix,
    ) != (
        target.attention_focus,
        target.attention_channels,
        target.num_heads,
        target.merge_focus,
    ):
        raise ConversionError("Attention focus/head metadata differs", session.report)
    session.scalar_norm(reference.attn_qk_norm, target.query_norm)
    session.scalar_norm(reference.attn_output_gate_norm, target.output_gate_norm)
    _group_linear(session, reference.attn_q_proj, target.query)
    _group_linear(session, reference.attn_k_proj, target.key)
    _head_matrix(session, reference, "adamw_attn_logit_w", target.radial_logits)
    _head_matrix(session, reference, "adamw_attn_gate_w", target.output_gate)
    session.add(
        session.source_name(reference, "adamw_attn_z_bias_raw"),
        session.target_name(target.weights, "bias_raw"),
    )
    if reference.eps != target.weights.softmax.epsilon:
        raise ConversionError("Attention denominator epsilon differs", session.report)
    for source_name, target_name in (
        ("attn_focus_mix", "value_mix"),
        ("attn_v_proj", "value_projection"),
        ("attn_o_proj", "output_projection"),
    ):
        original, native = getattr(reference, source_name), getattr(target, target_name)
        if (original is None) != (native is None):
            raise ConversionError(
                "Attention projection composition differs", session.report
            )
        if original is not None:
            map_spherical_linear(session, original, native)


def map_message_passing(session, reference, target):
    r"""登记局部消息堆叠及其径向和残差分支。

    输入/输出角阶线性、局部SO(2)线性、归一化、门或网格、径向混合、
    注意力、组竞争和深度残差均在同一会话中映射。逆旋转尺度读取实际来源状态。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (SphericalMessagePassing): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    if (
        reference.lmax,
        reference.mmax,
        reference.channels,
        reference.n_focus,
        reference.so2_focus_dim,
        reference.so2_layers,
    ) != (
        target.layout.lmax,
        target.layout.mmax,
        target.input_linear.channels_in,
        target.num_focus,
        target.focus_channels,
        len(target.linears),
    ):
        raise ConversionError(
            "Spherical message stack/focus dimensions differ", session.report
        )
    for key, expected in (
        ("coeff_index_m", target.align.full_indices),
        ("degree_index_m", target.local_degrees),
    ):
        if not torch.equal(
            getattr(reference, key).detach().cpu(), expected.detach().cpu()
        ):
            raise ConversionError(
                "Source local projection metadata differs", session.report
            )
    session.constant_buffer(
        reference,
        "rotate_inv_rescale_full",
        target,
        "inverse_scale",
        operation="actual inverse-rotation amplitude",
    )
    map_spherical_linear(session, reference.pre_focus_mix, target.input_linear)
    map_spherical_linear(session, reference.post_focus_mix, target.output_linear)
    for index, (original, native) in enumerate(
        zip(reference.so2_linears, target.linears)
    ):
        map_local_linear(session, original, native)
        source_norm = reference.so2_inter_norms[index]
        target_norm = target.norms[index]
        if isinstance(target_norm, SphericalNorm):
            session.spherical_norm(source_norm, target_norm)
        elif not isinstance(source_norm, nn.Identity):
            raise ConversionError(
                "Local normalization composition differs", session.report
            )
        source_act, native_act = (
            reference.non_linearities[index],
            target.activations[index],
        )
        if isinstance(native_act, FocusSphericalGate):
            map_focus_gate(session, source_act, native_act)
        elif isinstance(native_act, PolynomialGridNetwork):
            map_polynomial_grid(session, source_act, native_act)
        elif not isinstance(source_act, nn.Identity):
            raise ConversionError(
                "Local nonlinearity composition differs", session.report
            )
    for original, native in (
        (reference.radial_degree_mixer, target.radial_mixer),
        (reference.node_wise_grid_product, target.node_product),
        (reference.message_node_grid_product, target.message_product),
    ):
        if (original is None) != (native is None):
            raise ConversionError(
                "Radial/grid message composition differs", session.report
            )
        if original is not None:
            (
                map_radial_mixing
                if isinstance(native, RadialDegreeMixing)
                else map_polynomial_grid
            )(session, original, native)
    if (reference.radial_hidden_proj is None) != (target.radial_projection is None):
        raise ConversionError("Radial width projection differs", session.report)
    if reference.radial_hidden_proj is not None:
        session.add(
            session.source_name(reference.radial_hidden_proj, "weight"),
            session.target_name(target.radial_projection, "weight"),
            operation="channel matrix transpose",
            transform=lambda value: value.T,
        )
    if reference.n_atten_head:
        if target.attention is None:
            raise ConversionError("Attention is missing", session.report)
        map_edge_attention(session, reference, target.attention)
    elif target.attention is not None:
        raise ConversionError("Unexpected attention branch", session.report)
    if (reference.focus_compete and reference.n_focus > 1) != (
        target.competition is not None
    ):
        raise ConversionError("Focus competition composition differs", session.report)
    if target.competition is not None:
        c = target.competition
        if (reference.focus_softmax_tau, reference.focus_label_smoothing) != (
            c.temperature,
            c.smoothing,
        ):
            raise ConversionError(
                "Focus competition scalar policy differs", session.report
            )
        session.scalar_norm(reference.focus_compete_norm, c.norm)
        session.add(
            session.source_name(reference, "adamw_focus_compete_w"),
            session.target_name(c.logits, "weight"),
            operation="input,focus -> focus,one,input",
            transform=lambda value: value.T.unsqueeze(1),
        )
        if reference.focus_compete_bias is not None:
            session.add(
                session.source_name(reference, "focus_compete_bias"),
                session.target_name(c.logits, "bias"),
                operation="focus bias column",
                transform=lambda value: value.unsqueeze(-1),
            )
    if (reference.so2_layer_attn_res is None) != (target.depth_residuals is None):
        raise ConversionError("Local depth attention differs", session.report)
    if target.depth_residuals is not None:
        for a, b in zip(reference.so2_layer_attn_res, target.depth_residuals):
            map_depth_attention(session, a, b)
    if (reference.adam_so2_layer_scales is None) != (target.layer_scales is None):
        raise ConversionError("Local residual scaling differs", session.report)
    if target.layer_scales is not None:
        for index in range(len(target.layer_scales)):
            session.add(
                session.source_name(reference, f"adam_so2_layer_scales.{index}"),
                session.target_name(target, f"layer_scales.{index}"),
            )


def map_ffn(session, reference, target):
    r"""登记球面前馈组合。

    核对角阶、隐藏宽度、网格及GLU策略；映射两端角阶线性，
    再映射中间门或多项式网格组合。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (EquivariantFeedForward): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    if (
        reference.lmax,
        reference.channels,
        reference.hidden_channels,
        _source_grid(reference),
    ) != (target.layout.lmax, target.channels, target.hidden_channels, target.grid):
        raise ConversionError(
            "Feed-forward width/grid configuration differs", session.report
        )
    if target.grid == "none" and reference.glu_activation != target.glu:
        raise ConversionError("Feed-forward scalar/GLU paths differ", session.report)
    map_spherical_linear(session, reference.so3_linear_1, target.input_linear)
    map_spherical_linear(session, reference.so3_linear_2, target.output_linear)
    if target.grid == "none":
        map_focus_gate(session, reference.act, target.activation)
    else:
        map_polynomial_grid(session, reference.act, target.activation)


def _constants(name):
    if name.endswith(
        (
            "expand_index",
            "m0_idx",
            "pos_indices",
            "neg_indices",
            "kernel_compact_index",
            "kernel_dense_index",
            "coeff_index_m",
            "degree_index_m",
        )
    ):
        return "Actual source degree/gate routing checked before conversion"
    return _grid_constant(name)


def _map_norm_or_identity(session, reference, target):
    if isinstance(target, nn.Identity):
        if not isinstance(reference, nn.Identity):
            raise ConversionError("Interaction normalization differs", session.report)
    else:
        session.spherical_norm(reference, target)


def map_interaction(session, reference, target):
    r"""登记消息、前馈及历史注意力组成的交互块。

    核对节点角阶、通道、前馈层数与unit/block历史策略，
    映射各归一化、层尺度及实际存在的深度注意力。

    Args:
        session (ConversionSession): 包含来源及目标的活动状态会话。
        reference (torch.nn.Module): 配置及布局完整的实际来源子模块。
        target (SphericalInteraction): 对应共享组合。

    Returns:
        None: 在session中登记映射；由外层finish统一检查与加载。
    """
    mode = (
        "unit"
        if reference.use_full_attn_res
        else "block"
        if reference.use_block_attn_res
        else None
    )
    if (reference.node_lmax, reference.channels, reference.ffn_blocks, mode) != (
        target.node_lmax,
        target.channels,
        len(target.ffns),
        target.attention,
    ):
        raise ConversionError(
            "Interaction node/history configuration differs", session.report
        )
    map_message_passing(session, reference.so2_conv, target.message)
    _map_norm_or_identity(session, reference.pre_so2_norm, target.pre_message_norm)
    _map_norm_or_identity(session, reference.post_so2_norm, target.post_message_norm)
    for index, (original, native) in enumerate(zip(reference.ffns, target.ffns)):
        map_ffn(session, original, native)
        _map_norm_or_identity(
            session, reference.pre_ffn_norms[index], target.pre_ffn_norms[index]
        )
        _map_norm_or_identity(
            session, reference.post_ffn_norms[index], target.post_ffn_norms[index]
        )
    if (reference.adam_ffn_layer_scales is None) != (target.ffn_scales is None):
        raise ConversionError("Interaction residual scaling differs", session.report)
    if target.ffn_scales is not None:
        for index in range(len(target.ffn_scales)):
            session.add(
                session.source_name(reference, f"adam_ffn_layer_scales.{index}"),
                session.target_name(target, f"ffn_scales.{index}"),
            )
    if mode is not None:
        prefix = "full_attn_res" if mode == "unit" else "block_attn_res"
        map_depth_attention(
            session, getattr(reference, prefix + "_so2"), target.depth_message
        )
        for original, native in zip(
            getattr(reference, prefix + "_ffns"), target.depth_ffns
        ):
            map_depth_attention(session, original, native)


def _wigner_tables(reference):
    r"""描述来源实际使用的低阶执行表。
    """
    tables = {}
    kernels = getattr(reference, "small_order_kernels", None)
    if reference.lmax >= 2:
        axes = torch.cartesian_prod(*(torch.arange(4) for _ in range(4)))
        exponents = torch.nn.functional.one_hot(axes, num_classes=4).sum(1)
        tables[2] = ("C_l2", None, 0, 25, exponents)
    for degree in range(3, min(reference.lmax, 10) + 1):
        if degree % 2 == 1 and degree < reference.lmax:
            upper = degree + 1
            coeff = f"C_combined_l{degree}l{upper}"
            start = 0
        elif degree % 2 == 0:
            upper = degree
            coeff = f"C_combined_l{degree - 1}l{degree}"
            start = (2 * (degree - 1) + 1) ** 2
        else:
            upper, coeff, start = degree, f"C_l{degree}", 0
        exp_name = f"exp_l{upper}"
        tables[degree] = (
            coeff,
            exp_name,
            start,
            start + (2 * degree + 1) ** 2,
            getattr(kernels, exp_name).detach(),
        )
    return tables


def _wigner_coefficient_map(table):
    name, _, start, stop, exponents = table
    signs = (1 - 2 * ((exponents[:, 2] + exponents[:, 3]) % 2)).detach().clone()

    def convert(value):
        value = value.reshape(25, 256) if name == "C_l2" else value[start:stop]
        return value * signs.to(value)

    return convert


def _build_wigner(reference):
    blocks = {}
    for degree, table in _wigner_tables(reference).items():
        coefficient = _wigner_coefficient_map(table)(
            getattr(reference.small_order_kernels, table[0])
        )
        blocks[degree] = (table[4], torch.zeros_like(coefficient))
    return WignerD(
        reference.lmax,
        normalization="epsilon",
        epsilon=reference.eps,
        polynomial_blocks=blocks,
        polynomial_evaluation="polar" if reference.lmax > 10 else "cartesian",
        complex_dtype=reference.dtype if reference.lmax > 10 else None,
        compute_dtype=reference.dtype,
    )


def _map_wigner(session, reference, target):
    if (
        reference.lmax != target.lmax
        or reference.eps != target.epsilon
        or target.normalization != "epsilon"
        or any(target.norm_powers)
        or target.compute_dtype != reference.dtype
    ):
        raise ConversionError("Wigner normalization/degree differs", session.report)
    if reference.lmax > 10:
        if (
            target.analytic_lmin != reference.poly_lmin
            or target.polynomial_evaluation != "polar"
            or target.complex_dtype != reference.dtype
        ):
            raise ConversionError(
                "Generic Wigner execution/precision differs", session.report
            )
        _map_generic_wigner(session, reference, target)
    for name, expected in (
        ("l1_perm", torch.tensor([1, 2, 0])),
        (
            "l1_sign_outer",
            torch.outer(
                torch.tensor([-1.0, -1.0, 1.0]), torch.tensor([-1.0, -1.0, 1.0])
            ),
        ),
    ):
        if not torch.equal(getattr(reference, name).detach().cpu(), expected):
            raise ConversionError("Source Wigner vector basis differs", session.report)
        session.report.ignore(
            session.source_name(reference, name),
            "Actual vector basis checked against quaternion conjugacy",
        )
    for degree, table in _wigner_tables(reference).items():
        coeff, exp_name, _, _, exponents = table
        block = target.polynomial_blocks[str(degree)]
        if not torch.equal(block.exponents.cpu(), exponents.cpu()):
            raise ConversionError(
                "Wigner polynomial monomial order differs", session.report
            )
        if exp_name is None:
            session.report.generate(
                session.target_name(block, "exponents"),
                "Explicit four-factor Cartesian tensor index plan",
            )
        else:
            session.constant_buffer(
                reference.small_order_kernels, exp_name, block, "exponents"
            )
        session.constant_buffer(
            reference.small_order_kernels,
            coeff,
            block,
            "coefficients",
            operation="actual real polynomial coefficients; fixed quaternion conjugacy signs",
            transform=_wigner_coefficient_map(table),
        )


def _map_generic_wigner(session, reference, target):
    source = reference.poly_coeffs
    for name in (
        "primary_row",
        "primary_col",
        "mp_plus_m",
        "m_minus_mp",
        "diagonal_mask",
        "anti_diagonal_mask",
        "special_2m",
        "anti_diag_sign",
        "derived_primary_idx",
        "derived_sign",
    ):
        session.constant_buffer(source, name, target, name)
    for prefix in ("case1", "case2"):
        case = getattr(source, prefix)
        for name in ("horner", "ra_exp", "rb_exp"):
            session.constant_buffer(case, name, target, prefix + "_" + name)
        session.add(
            (session.source_name(case, "coeff"), session.source_name(case, "sign")),
            session.target_name(target, prefix + "_signed_coeff"),
            operation="actual branch coefficient times sign",
            transform=lambda coeff, sign: coeff * sign,
        )
        session.add(
            session.source_name(case, "poly_len"),
            session.target_name(target, prefix + "_valid_mask"),
            operation="actual polynomial branch length > 0",
            transform=lambda value: value > 0,
        )
        steps = target.get_buffer(prefix + "_horner_step_mask").shape[1]
        session.add(
            session.source_name(case, "poly_len"),
            session.target_name(target, prefix + "_horner_step_mask"),
            operation="actual branch length to Horner execution mask",
            transform=lambda value, steps=steps: (
                torch.arange(steps, device=value.device)[None, :]
                < (value - 1).clamp_min(0)[:, None]
            ),
        )
        for name in ("signed_coeff", "valid_mask", "horner_step_mask"):
            expected = (
                case.coeff * case.sign
                if name == "signed_coeff"
                else case.poly_len > 0
                if name == "valid_mask"
                else torch.arange(steps, device=case.poly_len.device)[None, :]
                < (case.poly_len - 1).clamp_min(0)[:, None]
            )
            if not torch.equal(getattr(case, name), expected):
                raise ConversionError(
                    "Source generic polynomial cache is inconsistent", session.report
                )
            session.report.ignore(
                session.source_name(case, name),
                "Actual finalized branch cache checked against the mapped construction factors",
            )
    size, nprimary, nderived = source.size, source.n_primary, source.n_derived

    def gather_map(pr, pc, dr, dc):
        result = torch.full(
            (size * size,), nprimary + nderived, dtype=torch.long, device=pr.device
        )
        result[pr * size + pc] = torch.arange(nprimary, device=pr.device)
        result[dr * size + dc] = nprimary + torch.arange(nderived, device=pr.device)
        return result

    session.add(
        tuple(
            session.source_name(source, name)
            for name in ("primary_row", "primary_col", "derived_row", "derived_col")
        ),
        session.target_name(target, "flat_gather_idx"),
        operation="actual primary/derived matrix destinations to gather plan",
        transform=gather_map,
    )
    phase = torch.tensor(
        [
            (-1) ** (abs(m) + 1 if m < 0 else m)
            for degree in range(source.lmin, source.lmax + 1)
            for m in range(-degree, degree + 1)
        ]
    )
    for name in ("u_re", "u_im", "u_re_t", "u_im_t"):
        factors = phase[None, :] if name.endswith("_t") else phase[:, None]
        session.constant_buffer(
            reference,
            "poly_" + name,
            target,
            name,
            operation="actual high-degree complex-to-real matrix with fixed basis signs",
            transform=lambda value, factors=factors: value * factors.to(value),
        )


def _build_descriptor(reference, input_mode):
    if reference.version != 1.1 or float(reference.version_tensor) != 1.1:
        raise ValueError("Only the current SeZM descriptor version 1.1 is supported")

    def build(module):
        return None if module is None else from_reference(module)[0]

    history = (
        "unit"
        if reference.use_full_attn_res
        else "block"
        if reference.use_block_attn_res
        else None
    )
    final = (
        reference.final_full_attn_res
        if history == "unit"
        else reference.final_block_attn_res
    )
    film_norms = (
        None
        if not reference.use_env_seed
        else [build(reference.film_scale_norm), build(reference.film_shift_norm)]
    )
    strengths = (
        None
        if not reference.use_env_seed
        else [
            nn.Parameter(torch.zeros_like(value))
            for value in (
                reference.film_scale_strength_log,
                reference.film_shift_strength_log,
            )
        ]
    )
    clamp = (
        None
        if reference.inner_clamp is None
        else InnerClamp(reference.inner_clamp.r_inner, reference.inner_clamp.r_outer)
    )
    freeze = (
        None
        if reference.bridging_switch is None
        else SourceFreezeGate(
            BridgingSwitch(
                reference.bridging_switch.r_inner, reference.bridging_switch.r_outer
            )
        )
    )
    return SeZMDescriptor(
        build(reference.type_embedding),
        build(reference.radial_basis),
        build(reference.radial_embedding),
        build(reference.edge_envelope),
        build(reference.wigner_calc),
        [build(block) for block in reference.blocks],
        build(reference.output_ffn),
        node_degrees=reference.node_l_schedule,
        compute_dtype=reference.compute_dtype,
        parameter_dtype=reference.dtype,
        output_dtype=sys.modules[
            type(reference).__module__
        ].env.GLOBAL_PT_FLOAT_PRECISION,
        epsilon=reference.eps,
        degree_floor=reference.deg_norm_floor,
        environment=build(reference.env_seed_embedding),
        film_norms=film_norms,
        film_strengths=strengths,
        geometric=build(reference.gie) if reference.use_gie else None,
        extra_rotation=build(reference.gie_zonal_wigner_calc),
        condition=build(reference.charge_spin_embedding),
        default_condition=_default_charge_spin(reference),
        final_depth=build(final),
        history=history,
        random_gamma=reference.random_gamma,
        use_amp=reference.use_amp,
        input_mode=input_mode,
        inner_clamp=clamp,
        source_freeze=freeze,
        type_keep=None
        if not reference.exclude_types or reference.emask.no_exclusion
        else reference.emask.type_mask.reshape(
            reference.ntypes + 1, reference.ntypes + 1
        ).bool(),
        type_names=reference.type_map,
    )


def _map_descriptor(session, reference, target):
    history = (
        "unit"
        if reference.use_full_attn_res
        else "block"
        if reference.use_block_attn_res
        else None
    )
    if (
        reference.version != 1.1
        or float(reference.version_tensor) != 1.1
        or target.output_dtype
        != sys.modules[type(reference).__module__].env.GLOBAL_PT_FLOAT_PRECISION
        or (
            tuple(reference.node_l_schedule),
            reference.compute_dtype,
            reference.dtype,
            reference.eps,
            reference.deg_norm_floor,
            history,
            reference.random_gamma,
            reference.use_amp,
        )
        != (
            target.node_degrees,
            target.compute_dtype,
            target.parameter_dtype,
            target.epsilon,
            target.degree_floor,
            target.history,
            target.random_gamma,
            target.use_amp,
        )
        or (None if reference.type_map is None else tuple(reference.type_map))
        != target.type_names
        or _default_charge_spin(reference) != target.default_condition
    ):
        raise ConversionError(
            "Current descriptor configuration differs", session.report
        )
    for source, dest in (
        ("type_embedding", "type_embedding"),
        ("radial_basis", "radial_basis"),
        ("radial_embedding", "radial_embedding"),
        ("edge_envelope", "envelope"),
        ("wigner_calc", "rotation"),
        ("env_seed_embedding", "environment"),
        ("gie", "geometric"),
        ("gie_zonal_wigner_calc", "extra_rotation"),
        ("charge_spin_embedding", "condition"),
        ("output_ffn", "output"),
    ):
        original, native = getattr(reference, source, None), getattr(target, dest)
        if (original is None) != (native is None):
            raise ConversionError("Descriptor optional modules differ", session.report)
        if original is not None:
            _map_module(session, original, native)
    if len(reference.blocks) != len(target.blocks):
        raise ConversionError("Descriptor block count differs", session.report)
    for original, native in zip(reference.blocks, target.blocks):
        _map_module(session, original, native)
    if reference.use_env_seed:
        for index, name in enumerate(("scale", "shift")):
            session.scalar_norm(
                getattr(reference, f"film_{name}_norm"),
                target.film_norms[index],
            )
            session.add(
                session.source_name(reference, f"film_{name}_strength_log"),
                session.target_name(target, f"film_strengths.{index}"),
            )
    final = (
        reference.final_full_attn_res
        if history == "unit"
        else reference.final_block_attn_res
    )
    if history is not None:
        map_depth_attention(session, final, target.final_depth)
    for name in ("version_tensor", "mean", "stddev", "_empty_tensor"):
        session.report.ignore(
            session.source_name(reference, name),
            "Current version validated; unused descriptor-interface statistics/placeholders",
        )
    if (target.type_keep is None) != (
        not reference.exclude_types or reference.emask.no_exclusion
    ):
        raise ConversionError("Descriptor exclusion policy differs", session.report)
    if target.type_keep is not None:
        if not torch.equal(
            target.type_keep.cpu(),
            reference.emask.type_mask.reshape(target.type_keep.shape).bool().cpu(),
        ):
            raise ConversionError(
                "Actual descriptor exclusion table differs", session.report
            )
        session.report.generate(
            session.target_name(target, "type_keep"),
            "Actual unregistered source exclusion table checked as configuration",
        )
    for source, native in (
        (reference.inner_clamp, target.inner_clamp),
        (
            reference.bridging_switch,
            None
            if target.source_freeze is None
            else target.source_freeze.bridging_switch,
        ),
    ):
        if (source is None) != (native is None) or (
            source is not None
            and (source.r_inner, source.r_outer) != (native.r_inner, native.r_outer)
        ):
            raise ConversionError("Descriptor bridging window differs", session.report)


def _map_module(session, reference, target):
    if isinstance(target, (ForceEmbedding, SphericalVectorHead, DenoisingFitting)):
        map_denoising(session, reference, target, map_module=_map_module)
    elif isinstance(target, SeZMModel):
        map_model(session, reference, target, map_module=_map_module)
    elif isinstance(target, ScreenedPairEnergy):
        map_pair(session, reference, target)
    elif isinstance(
        target,
        (ScalarGatedLayer, ScalarFiLM, ScalarFittingNetwork, ScalarPropertyFitting),
    ):
        map_fitting(
            session,
            reference,
            target,
            map_module=_map_module,
            check_activation=_check_activation,
        )
    elif isinstance(target, SeZMDescriptor):
        _map_descriptor(session, reference, target)
    elif isinstance(target, WignerD):
        _map_wigner(session, reference, target)
    elif isinstance(target, ScalarAffine):
        _map_scalar_affine(session, reference, target)
    elif isinstance(target, nn.Embedding):
        _map_embedding(session, reference, target)
    elif isinstance(target, RadialFeatures):
        _map_radial_features(session, reference, target)
    elif isinstance(target, C3Cutoff):
        _map_cutoff(session, reference, target)
    elif isinstance(target, GeometricSeed):
        _map_geometric_seed(session, reference, target)
    elif isinstance(target, EnvironmentSeed):
        _map_environment_seed(session, reference, target)
    elif isinstance(target, ChargeSpinCondition):
        if target.condition_specs != _charge_spin_specs(reference):
            raise ConversionError("Charge/spin condition declarations differ", session.report)
        _map_embedding(session, reference.charge_embedding, target.charge_embedding)
        _map_embedding(session, reference.spin_embedding, target.spin_embedding)
        _map_scalar_affine(session, reference.mix_layer, target.mixing)
    elif isinstance(target, nn.Sequential):
        source = reference.net if type(reference).__name__ == "RadialMLP" else reference
        if not isinstance(source, nn.Sequential) or len(source) != len(target):
            raise ConversionError("Scalar sequential structure differs", session.report)
        for original, native in zip(source, target):
            _map_module(session, original, native)
    elif type(reference).__name__ == "ActivationFn":
        _check_activation(session, reference, target)
    elif isinstance(target, EquivariantFeedForward):
        map_ffn(session, reference, target)
    elif isinstance(target, FocusSphericalGate):
        map_focus_gate(session, reference, target)
    elif isinstance(target, DegreeChannelLinear):
        map_spherical_linear(session, reference, target)
    elif isinstance(target, FocusSO2Linear):
        map_local_linear(session, reference, target)
    elif isinstance(target, RadialDegreeMixing):
        map_radial_mixing(session, reference, target)
    elif isinstance(target, PolynomialGridNetwork):
        map_polynomial_grid(session, reference, target)
    elif isinstance(target, SphericalNorm):
        session.spherical_norm(reference, target)
    elif isinstance(target, ScalarNorm):
        session.scalar_norm(reference, target)
    elif isinstance(target, DepthAttentionResidual):
        map_depth_attention(session, reference, target)
    elif isinstance(target, SphericalMessagePassing):
        map_message_passing(session, reference, target)
    elif isinstance(target, SphericalInteraction):
        map_interaction(session, reference, target)
    else:
        raise ConversionError(
            "Native DPA-4 module route is not implemented", session.report
        )


def convert_weights(reference, target):
    r"""把支持的来源模块完整状态提交到已构造目标。

    Args:
        reference (torch.nn.Module): 保留实际布局与配置的来源模块、描述符或完整模型。
        target (torch.nn.Module): 配置匹配的共享组合，含实际存在的拟合分支。

    Returns:
        ConversionReport: 配置、参数及固定状态全部核对后加载的报告。
            各map入口只登记当前事务；此函数调用finish统一检查并提交。
    """
    session = ConversionSession(reference, target)
    with session.planning():
        _map_module(session, reference, target)
    return session.finish(source_constant=_constants, target_constant=_constants)


def from_reference(reference, *, input_mode="sparse"):
    r"""由来源配置构造并转换共享组合或完整模型。

    Args:
        reference (torch.nn.Module): 实际SeZM算子、描述符、拟合模块或SeZMModel。
        input_mode (str): 描述符的sparse或neighbors执行策略。
            非描述符仅允许默认sparse；两种策略的空边语义分别保留。

    Returns:
        tuple: (原生模块,ConversionReport)。完整模型保留已有能量/去噪分支及当前模式，
            DeNS矢量边界与主干实基对齐；独立头保留自己的来源坐标。转换本身不提供域通信。
    """
    kind = type(reference).__name__
    if input_mode != "sparse" and kind != "DescrptSeZM":
        raise ValueError("input_mode is an explicit descriptor-only execution option")
    if kind == "SeZMModel":
        target = build_model(reference, build=lambda module: from_reference(module)[0])
    elif kind == "InterPotential":
        target = build_pair(reference)
    elif kind in (
        "ForceEmbedding",
        "SeZMDirectForceHead",
        "SeZMDenoisingHead",
        "SeZMDeNSFittingNet",
    ):
        target = build_denoising(
            reference, build=lambda module: from_reference(module)[0]
        )
    elif kind in (
        "GLULayer",
        "CaseFiLMConditioner",
        "GLUFittingNet",
        "FN",
        "SeZMEnergyFittingNet",
        "SeZMDeNSEnergyHead",
        "EnergyFittingNet",
        "InvarFitting",
    ):
        target = build_fitting(
            reference,
            build=lambda module: from_reference(module)[0],
            activation=_source_activation,
        )
    elif kind == "DescrptSeZM":
        target = _build_descriptor(reference, input_mode)
    elif kind == "WignerDCalculator":
        target = _build_wigner(reference)
    elif kind == "MLPLayer":
        compute, restore, residual = _scalar_policy(reference)
        target = ScalarAffine(
            reference.num_in,
            reference.num_out,
            bias=reference.bias is not None,
            activation=_source_activation(reference.activate),
            compute_dtype=compute,
            restore_input_dtype=restore,
            residual=residual,
            timestep=reference.idt is not None,
            dtype=reference.matrix.dtype,
        )
    elif kind == "SeZMTypeEmbedding":
        target = nn.Embedding(
            reference.ntypes + int(reference.padding),
            reference.embed_dim,
            dtype=reference.adam_type_embedding.dtype,
        )
    elif kind == "C3CutoffEnvelope":
        target = C3Cutoff(
            reference.rcut, reference.p, dtype=reference.rcut_tensor.dtype
        )
    elif kind == "RadialBasis":
        bessel = reference.basis_type == "bessel"
        basis = RadialBasis(
            reference.n_radial,
            reference.rcut,
            "bessel_sin" if bessel else "gaussian",
            trainable=True,
            **(
                dict(
                    amplitude=1.0,
                    zero_policy="torch_sinc",
                    bessel_pi=reference.pi_tensor,
                )
                if bessel
                else dict(
                    trainable_width=False, gaussian_coefficient=reference.gaussian_coeff
                )
            ),
        )
        basis.to(dtype=reference.adam_freqs.dtype)
        target = RadialFeatures(basis, from_reference(reference.envelope)[0])
    elif kind in ("RadialMLP", "Sequential"):
        source = reference.net if kind == "RadialMLP" else reference
        target = nn.Sequential(*(from_reference(child)[0] for child in source))
    elif kind == "ActivationFn":
        target = _source_activation(reference)
    elif kind == "GeometricInitialEmbedding":
        target = GeometricSeed(reference.lmax, reference.channels)
    elif kind == "EnvironmentInitialEmbedding":
        target = EnvironmentSeed(
            from_reference(reference.env_type_embed)[0],
            nn.Sequential(
                from_reference(reference.rbf_proj_layer1)[0],
                from_reference(reference.rbf_proj_layer2)[0],
            ),
            nn.Sequential(
                from_reference(reference.g_layer1)[0],
                from_reference(reference.g_layer2)[0],
            ),
            from_reference(reference.output_proj)[0],
            embed_dim=reference.embed_dim,
            axis_dim=reference.axis_dim,
            epsilon=reference.eps,
            dtype=reference.eps_sq_tensor.dtype,
        )
    elif kind == "ChargeSpinEmbedding":
        target = ChargeSpinCondition(
            from_reference(reference.charge_embedding)[0],
            from_reference(reference.spin_embedding)[0],
            from_reference(reference.mix_layer)[0],
        )
    elif kind in ("SO3Linear", "LoRASO3"):
        target = DegreeChannelLinear(
            SphericalLayout(reference.lmax, reference.lmax),
            reference.in_channels,
            reference.out_channels,
            num_focus=reference.n_focus,
            bias=reference.bias is not None,
            dtype=reference.weight.dtype,
        )
        attach_source_low_rank(reference, target)
    elif kind == "GatedActivation":
        mmax = reference.lmax if reference.mmax is None else reference.mmax
        layout = SphericalLayout(
            reference.lmax,
            mmax,
            order="l_major" if reference.mmax is None else "m_negative",
        )
        target = FocusSphericalGate(
            layout,
            reference.channels,
            reference.n_focus,
            activation=_source_activation(reference.scalar_act),
            bias=reference.mlp_bias,
            dtype=reference.dtype,
        )
    elif kind == "EquivariantFFN":
        grid = _source_grid(reference)
        operation = (
            "branch"
            if reference.grid_branch > 0
            else "mlp"
            if reference.use_grid_mlp
            else "product"
        )
        activation = (
            _source_activation(reference.act.scalar_act) if grid == "none" else None
        )
        target = EquivariantFeedForward(
            reference.lmax,
            reference.channels,
            reference.hidden_channels,
            grid=grid,
            operation=operation,
            branches=max(1, reference.grid_branch),
            kmax=reference.kmax,
            activation=activation,
            glu=reference.glu_activation,
            bias=reference.mlp_bias,
            dtype=reference.dtype,
        )
        if type(reference.so3_linear_1).__name__ == "LoRASO3":
            target.input_linear = from_reference(reference.so3_linear_1)[0]
        if type(reference.so3_linear_2).__name__ == "LoRASO3":
            target.output_linear = from_reference(reference.so3_linear_2)[0]
    elif kind in ("SO2Linear", "LoRASO2"):
        plan = SphericalLayout(reference.lmax, reference.mmax, order="m_negative")
        target = FocusSO2Linear(
            ChanneledIrreps(plan.so2_irreps, reference.in_channels),
            ChanneledIrreps(plan.so2_irreps, reference.out_channels),
            reference.n_focus,
            bias_copy=0 if reference.bias0 is not None else None,
            dtype=reference.weight_m0.dtype,
        )
        attach_source_low_rank(reference, target)
    elif kind == "DynamicRadialDegreeMixer":
        plan = SphericalLayout(reference.lmax, reference.mmax, order="m_negative")
        target = RadialDegreeMixing(
            plan,
            reference.channels,
            mode="shared" if reference.mode == "degree" else "channel",
            rank=reference.rank,
            dtype=reference.weight.dtype,
        )
    elif kind in ("S2GridNet", "SO3GridNet"):
        projector = reference.projector
        order = "l_major" if projector.coefficient_layout == "packed" else "m_negative"
        spec = Irreps([(1, (degree, None)) for degree in range(projector.lmax + 1)])
        if kind == "SO3GridNet":
            projection = SO3GridProjection(
                spec,
                mmax=projector.mmax,
                kmax=projector.kmax,
                order=order,
                precision=projector.lebedev_precision,
                gamma_samples=projector.n_gamma,
                basis="sezm",
                dtype=projector.to_grid_mat.dtype,
            )
        else:
            precision = (
                (projector.theta_resolution, projector.phi_resolution)
                if projector.grid_method == "e3nn"
                else projector.lebedev_precision
            )
            projection = ToSphericalGrid(
                spec,
                mmax=projector.mmax,
                order=order,
                projection_scale="e3nn",
                grid="equiangular" if projector.grid_method == "e3nn" else "lebedev",
                grid_precision=precision,
                dtype=projector.to_grid_mat.dtype,
            )
        target = PolynomialGridNetwork(
            projection,
            reference.channels,
            reference.n_focus,
            mode=reference.mode,
            operation="product" if reference.op_type == "glu" else reference.op_type,
            branches=getattr(reference.grid_op, "n_branches", 1),
            expand_frames=reference.frame_expand is not None,
            scalar_bias=reference.mlp_bias,
            residual_scale=None if reference.residual_scale is None else 0.0,
            dtype=reference.dtype,
        )
    elif kind in ("EquivariantRMSNorm", "ReducedEquivariantRMSNorm"):
        reduced = kind == "ReducedEquivariantRMSNorm"
        target = SphericalNorm(
            reference.lmax,
            reference.channels,
            mmax=reference.mmax if reduced else reference.lmax,
            order="m_negative" if reduced else "l_major",
            epsilon=reference.eps,
            affine_batch_shape=(reference.n_focus,),
            dtype=reference.adam_scale.dtype,
            policy=NormalizationPolicy(
                fused_channels=True,
                inverse="rsqrt",
                affine_order="sequential",
                compute_dtype=reference.dtype,
                restore_input_dtype=True,
                epsilon_tensor=True,
            ),
        )
    elif kind in ("ScalarRMSNorm", "RMSNorm"):
        target = ScalarNorm(
            reference.channels,
            epsilon=reference.eps,
            affine_batch_shape=(reference.n_focus,) if kind == "ScalarRMSNorm" else (),
            compute_dtype=reference.dtype,
            restore_input_dtype=True,
            dtype=reference.adam_scale.dtype,
            epsilon_as_tensor=True,
        )
    elif kind == "DepthAttnRes":
        target = DepthAttentionResidual(
            reference.channels,
            input_dependent=reference.input_dependent,
            epsilon=reference.eps,
            bias=reference.query_proj.bias is not None
            if reference.input_dependent
            else False,
            dtype=reference.dtype,
        )
    elif kind == "SO2Convolution":
        target = _build_message(reference)
    elif kind == "SeZMInteractionBlock":

        def build(module):
            return (
                nn.Identity()
                if isinstance(module, nn.Identity)
                else from_reference(module)[0]
            )

        mode = (
            "unit"
            if reference.use_full_attn_res
            else "block"
            if reference.use_block_attn_res
            else None
        )
        prefix = "full_attn_res" if mode == "unit" else "block_attn_res"
        scales = (
            None
            if reference.adam_ffn_layer_scales is None
            else [
                nn.Parameter(torch.ones_like(value))
                for value in reference.adam_ffn_layer_scales
            ]
        )
        target = SphericalInteraction(
            build(reference.so2_conv),
            [build(f) for f in reference.ffns],
            build(reference.pre_so2_norm),
            build(reference.post_so2_norm),
            [build(n) for n in reference.pre_ffn_norms],
            [build(n) for n in reference.post_ffn_norms],
            ffn_scales=scales,
            attention=mode,
            node_lmax=reference.node_lmax,
            depth_message=None
            if mode is None
            else build(getattr(reference, prefix + "_so2")),
            depth_ffns=None
            if mode is None
            else [build(d) for d in getattr(reference, prefix + "_ffns")],
            checkpoint="eval_units"
            if reference._act_infer and not reference._compile_infer
            else "none",
        )
    else:
        raise TypeError(f"Unsupported source DPA-4 module: {kind}")
    states = list(reference.parameters()) + list(reference.buffers())
    if states:
        target.to(device=states[0].device)
    # This newly constructed target is not externally visible yet. Build the
    # parameter map before taking the final trainability snapshot.
    plan = ConversionSession(reference, target)
    with plan.planning():
        _map_module(plan, reference, target)
        source_params = dict(reference.named_parameters())
        target_params = dict(target.named_parameters())
        for transform in plan.report.transforms:
            if transform.target in target_params:
                flags = {
                    source_params[key].requires_grad
                    for key in transform.sources
                    if key in source_params
                }
                if len(flags) != 1:
                    raise ConversionError(
                        "Mixed source trainability cannot fit one target parameter",
                        plan.report,
                    )
                target_params[transform.target].requires_grad_(next(iter(flags)))
    target.train(reference.training)
    return target, convert_weights(reference, target)


def _build_message(reference):
    local = SphericalLayout(reference.lmax, reference.mmax, order="m_negative")
    full = SphericalLayout(reference.lmax, reference.lmax)
    F, C = reference.n_focus, reference.so2_focus_dim

    def build(module):
        return (
            nn.Identity()
            if isinstance(module, nn.Identity)
            else from_reference(module)[0]
        )

    pre = build(reference.pre_focus_mix)
    post = build(reference.post_focus_mix)
    linears = [build(module) for module in reference.so2_linears]
    norms = [build(module) for module in reference.so2_inter_norms]
    acts = [build(module) for module in reference.non_linearities]
    radial_projection = (
        nn.Linear(
            reference.channels,
            reference.hidden_channels,
            bias=False,
            dtype=reference.dtype,
        )
        if reference.radial_hidden_proj is not None
        else None
    )
    radial_mixer = (
        None
        if reference.radial_degree_mixer is None
        else build(reference.radial_degree_mixer)
    )
    attention = (
        FocusEdgeAttention(
            full,
            F,
            C,
            reference.n_atten_head,
            merge_focus=reference.atten_f_mix,
            value_projection=reference.use_atten_v_proj,
            output_projection=reference.use_atten_o_proj,
            epsilon=reference.eps,
            dtype=reference.compute_dtype,
        )
        if reference.n_atten_head
        else None
    )
    if attention is not None:
        for source_name, target_name in (
            ("attn_focus_mix", "value_mix"),
            ("attn_v_proj", "value_projection"),
            ("attn_o_proj", "output_projection"),
        ):
            original = getattr(reference, source_name)
            if original is not None and type(original).__name__ == "LoRASO3":
                setattr(attention, target_name, build(original))
    competition = (
        FocusCompetition(
            local,
            F,
            C,
            bias=reference.mlp_bias,
            temperature=reference.focus_softmax_tau,
            smoothing=reference.focus_label_smoothing,
            epsilon=reference.eps,
            dtype=reference.compute_dtype,
        )
        if reference.focus_compete and F > 1
        else None
    )
    depth = (
        None
        if reference.so2_layer_attn_res is None
        else [build(module) for module in reference.so2_layer_attn_res]
    )
    scales = (
        None
        if reference.adam_so2_layer_scales is None
        else [
            nn.Parameter(torch.ones_like(value))
            for value in reference.adam_so2_layer_scales
        ]
    )
    return SphericalMessagePassing(
        local,
        pre,
        post,
        linears,
        norms,
        acts,
        radial_projection=radial_projection,
        radial_mixer=radial_mixer,
        attention=attention,
        competition=competition,
        depth_residuals=depth,
        layer_scales=scales,
        node_product=None
        if reference.node_wise_grid_product is None
        else build(reference.node_wise_grid_product),
        message_product=None
        if reference.message_node_grid_product is None
        else build(reference.message_node_grid_product),
        inverse_scale=reference.rotate_inv_rescale_full,
        compute_dtype=reference.compute_dtype,
    )
