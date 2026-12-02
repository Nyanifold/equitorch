r"""完整SeZM模型的描述符、拟合分支、统计读出与解析对势转换。
"""

import sys
import torch
from ..base.report import ConversionError
from ..modules.denoising import build_denoising, map_denoising, SEZM_CARTESIAN_SIGNS
from ...nn.models.dpa4 import SeZMModel
from ...nn.readouts.physical_readout import ScreenedPairEnergy


def build_pair(reference):
    r"""读取来源物理常量构造屏蔽核对势。

    Args:
        reference (torch.nn.Module): 来源InterPotential，提供元素表与真实类型数。

    Returns:
        ScreenedPairEnergy: 采用来源ZBL系数、Bohr长度和库仑常量的目标。
            核电荷由map_pair填充，距离下限为1e-10。
    """
    source = sys.modules[type(reference).__module__]
    return ScreenedPairEnergy(
        torch.zeros_like(reference.atomic_numbers),
        real_type_count=reference.ntypes_real,
        screening_length=0.88534 * source._A_BOHR,
        exponent=0.23,
        coefficients=source._ZBL_A_COEFF,
        decays=source._ZBL_B_COEFF,
        coulomb=source._KE_EV_A,
    )


def map_pair(session, reference, target):
    r"""核对ZBL物理常量并登记实际核电荷表。

    Args:
        session (ConversionSession): 活动状态会话。
        reference (torch.nn.Module): mode为ZBL的来源InterPotential。
        target (ScreenedPairEnergy): 使用相同长度、指数、系数及距离下限的目标。

    Returns:
        None: 在会话中登记atomic_numbers固定表。
    """
    source = sys.modules[type(reference).__module__]
    if reference.mode != "ZBL" or (
        target.screening_length,
        target.exponent,
        target.coefficients,
        target.decays,
        target.coulomb,
        target.distance_floor,
    ) != (
        0.88534 * source._A_BOHR,
        0.23,
        tuple(source._ZBL_A_COEFF),
        tuple(source._ZBL_B_COEFF),
        source._KE_EV_A,
        1e-10,
    ):
        raise ConversionError("Screened pair physics differs", session.report)
    session.constant_buffer(reference, "atomic_numbers", target, "atomic_numbers")


def build_model(reference, *, build):
    r"""构造包含实际能量与去噪分支的SeZM完整模型。

    Args:
        reference (torch.nn.Module): 来源SeZMModel，能量声明对位置和晶胞可微。
        build (typing.Callable): 来源描述符、拟合和对势的递归构造器。

    Returns:
        SeZMModel: 共用描述符与类型偏置的双模式组合，保持来源当前模式。
            DeNS存在时另外构造其头、类型标准差和力RMS读出；矢量边界采用
            SEZM_CARTESIAN_SIGNS。域通信由调用方另行提供。
    """
    atomic = reference.atomic_model
    energy_def = atomic.fitting_net.output_def()["energy"]
    if not energy_def.r_differentiable or not energy_def.c_differentiable:
        raise TypeError("Direct force fitting uses a separate physical readout")
    source = sys.modules[type(reference).__module__]
    index = atomic.bias_keys.index("energy")
    keep = (
        torch.ones(
            len(atomic.type_map), dtype=torch.bool, device=atomic.out_bias.device
        )
        if atomic.atom_excl is None
        else atomic.atom_excl.type_mask.bool()
    )
    return SeZMModel(
        build(atomic.descriptor),
        build(atomic.fitting_net),
        type_bias=torch.zeros_like(atomic.out_bias[index, :, :1]),
        atom_keep=keep,
        edge_dtype=reference.global_pt_float_precision,
        reduction_dtype=source.env.GLOBAL_PT_ENER_FLOAT_PRECISION,
        output_energy_dtype=reference.global_pt_ener_float_precision,
        type_names=atomic.type_map,
        pair_energy=None
        if reference.inter_potential is None
        else build(reference.inter_potential),
        training_precision="high" if reference.enable_tf32 else "highest",
        eval_precision=reference._tf32_infer_precision,
        denoising=None
        if atomic.dens_fitting_net is None
        else build_denoising(
            atomic.dens_fitting_net, build=build,
            cartesian_signs=SEZM_CARTESIAN_SIGNS,
        ),
        type_std=None
        if atomic.dens_fitting_net is None
        else torch.zeros_like(atomic.out_std[index, :, :1]),
        force_scale=None
        if atomic.dens_fitting_net is None
        else torch.zeros_like(atomic.dens_force_rmsd),
        active_mode=reference.get_active_mode(),
    )


def map_model(session, reference, target, *, map_module):
    r"""登记完整模型的两类拟合分支及其实际统计语义。

    Args:
        session (ConversionSession): 统一状态会话。
        reference (torch.nn.Module): 实际SeZMModel。
        target (SeZMModel): 拓扑、精度、类型名及当前模式匹配的目标。
        map_module (typing.Callable): 使用同一会话的递归映射器。

    Returns:
        None: 映射描述符、保守拟合、可选去噪与解析对势；out_bias的energy切片
            写入共享type_bias，DeNS另读取out_std和dens_force_rmsd。
            ener不乘out_std，其未消费统计量显式登记为忽略；原子类型掩码作为配置核对。
    """
    atomic = reference.atomic_model
    if reference.get_active_mode() != target.get_active_mode() or (
        atomic.dens_fitting_net is None
    ) != (target.denoising is None):
        raise ConversionError("SeZM mode or denoising topology differs", session.report)
    source = sys.modules[type(reference).__module__]
    if (
        target.type_names,
        target.edge_dtype,
        target.reduction_dtype,
        target.output_energy_dtype,
        target.training_precision,
        target.eval_precision,
    ) != (
        tuple(atomic.type_map),
        reference.global_pt_float_precision,
        source.env.GLOBAL_PT_ENER_FLOAT_PRECISION,
        reference.global_pt_ener_float_precision,
        "high" if reference.enable_tf32 else "highest",
        reference._tf32_infer_precision,
    ):
        raise ConversionError(
            "Conservative model precision/type configuration differs", session.report
        )
    map_module(session, atomic.descriptor, target.descriptor)
    map_module(session, atomic.fitting_net, target.fitting)
    if target.denoising is not None:
        if target.denoising_readout.reduction_dtype != target.reduction_dtype:
            raise ConversionError("DeNS reduction dtype differs", session.report)
        map_denoising(
            session, atomic.dens_fitting_net, target.denoising,
            map_module=map_module, cartesian_signs=SEZM_CARTESIAN_SIGNS,
        )
        index = atomic.bias_keys.index("energy")
        session.constant_buffer(
            atomic,
            "out_std",
            target.denoising_readout,
            "type_std",
            transform=lambda value: value[index, :, :1],
            operation="per-type DeNS residual-energy std",
        )
        session.constant_buffer(
            atomic, "dens_force_rmsd", target.denoising_readout, "force_scale"
        )
    if (reference.inter_potential is None) != (target.pair_energy is None):
        raise ConversionError(
            "Conservative analytical pair branch differs", session.report
        )
    if target.pair_energy is not None:
        map_pair(session, reference.inter_potential, target.pair_energy)
        if (
            target.pair_energy.real_type_count
            != reference._get_inter_potential_real_type_count()
        ):
            raise ConversionError(
                "Analytical pair real/virtual type boundary differs", session.report
            )
    index = atomic.bias_keys.index("energy")
    session.constant_buffer(
        atomic,
        "out_bias",
        target,
        "type_bias",
        operation="shared per-type energy bias; ener ignores std, dens uses it",
        transform=lambda value: value[index, :, :1],
    )
    expected = (
        torch.ones_like(target.atom_keep)
        if atomic.atom_excl is None
        else atomic.atom_excl.type_mask.bool().to(target.atom_keep.device)
    )
    if not torch.equal(expected, target.atom_keep):
        raise ConversionError("Actual atomic contribution mask differs", session.report)
    session.report.generate(
        session.target_name(target, "atom_keep"),
        "Actual source atom mask checked as configuration",
    )
    unused_statistics = (
        (
            (
                atomic,
                "out_std",
                "Current conservative source adds only out_bias, not out_std",
            ),
            (
                atomic,
                "dens_force_rmsd",
                "Unused scalar statistic of absent denoising branch",
            ),
        )
        if target.denoising is None
        else ()
    )
    for module, name, reason in (
        *unused_statistics,
        (
            reference,
            "min_nbor_dist",
            "Neighbor-construction statistic outside prebuilt graph compute",
        ),
    ):
        session.report.ignore(session.source_name(module, name), reason)
