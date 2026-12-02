r"""SeZM力条件、去噪头与主干实基之间的状态和笛卡尔约定映射。
"""

import torch

from ..base.report import ConversionError
from ...nn.readouts.denoising import ForceEmbedding, SphericalVectorHead, DenoisingFitting
from ...core.spherical_harmonics import SphericalHarmonics


SEZM_CARTESIAN_SIGNS = (1.0, -1.0, 1.0)


def build_denoising(reference, *, build, cartesian_signs=(1.0, 1.0, 1.0)):
    r"""按显式笛卡尔约定构造力嵌入或去噪拟合组合。

    Args:
        reference (torch.nn.Module): 来源ForceEmbedding、直接力/去噪头或完整DeNS拟合。
        build (typing.Callable): 共享投影和标量拟合的递归构造器。
        cartesian_signs (tuple): 嵌入与读出边界的固定轴符号，默认恒等。
            完整SeZM模型使用SEZM_CARTESIAN_SIGNS=(1,-1,1)。

    Returns:
        torch.nn.Module: ForceEmbedding、SphericalVectorHead或DenoisingFitting。
            力为(...,3)，球面表示使用来源integral Legendre与Condon–Shortley相位；
            固定符号只连接两种坐标约定，不构成可学习参数。
    """
    kind = type(reference).__name__
    if kind == "ForceEmbedding":
        harmonics = SphericalHarmonics(
            reference.lmax,
            normalization="integral",
            normalize_input=False,
            evaluation="legendre",
            phase="condon_shortley",
        ).to(dtype=reference.dtype)
        return ForceEmbedding(
            harmonics,
            build(reference.proj),
            dtype=reference.dtype,
            scale=reference.sqrt_inv_3,
            epsilon=reference.eps,
            cartesian_signs=cartesian_signs,
        )
    if kind in ("SeZMDirectForceHead", "SeZMDenoisingHead"):
        return SphericalVectorHead(
            build(reference.proj),
            dtype=reference.dtype,
            scale=reference.cartesian_scale,
            condon_shortley=True,
            cartesian_signs=cartesian_signs,
        )
    if kind != "SeZMDeNSFittingNet":
        raise TypeError(f"Unsupported denoising source module: {kind}")
    return DenoisingFitting(
        build(reference.energy_head),
        None
        if reference.force_embedding is None
        else build_denoising(
            reference.force_embedding, build=build, cartesian_signs=cartesian_signs
        ),
        None
        if reference.direct_force_head is None
        else build_denoising(
            reference.direct_force_head, build=build, cartesian_signs=cartesian_signs
        ),
        None
        if reference.denoising_head is None
        else build_denoising(
            reference.denoising_head, build=build, cartesian_signs=cartesian_signs
        ),
    )


def map_denoising(
    session, reference, target, *, map_module, cartesian_signs=(1.0, 1.0, 1.0)
):
    r"""验证角基、精度及矢量约定并登记去噪头状态。

    Args:
        session (ConversionSession): 活动状态会话。
        reference (torch.nn.Module): 实际来源力嵌入、矢量头或DeNS拟合。
        target (torch.nn.Module): 对应原生组合。
        map_module (typing.Callable): 共享投影及能量拟合的递归映射器。
        cartesian_signs (tuple): 须与目标固定符号一致，独立模块默认为恒等。

    Returns:
        None: 映射投影、sqrt_inv_3、球谐规范和cartesian_scale等实际状态；
            验证球面到XYZ置换为[2,0,1]及可选分支拓扑。
    """
    if isinstance(target, (ForceEmbedding, SphericalVectorHead)):
        expected = target.cartesian_signs.new_tensor(cartesian_signs)
        if not torch.equal(target.cartesian_signs, expected):
            raise ConversionError("DeNS Cartesian convention differs", session.report)
        session.report.generate(
            session.target_name(target, "cartesian_signs"),
            f"Validated Cartesian axis signs {tuple(cartesian_signs)}",
        )
    if isinstance(target, ForceEmbedding):
        harmonics = target.harmonics
        if (reference.lmax, reference.dtype, reference.eps) != (
            harmonics.l_max,
            target.compute_dtype,
            target.epsilon,
        ) or (
            harmonics.normalization,
            harmonics.normalize_input,
            harmonics.evaluation,
            harmonics.phase,
        ) != ("integral", False, "legendre", "condon_shortley"):
            raise ConversionError(
                "Force angular/normalization policy differs", session.report
            )
        map_module(session, reference.proj, target.projection)
        session.constant_buffer(reference, "sqrt_inv_3", target, "scale")
        session.constant_buffer(reference, "sqrt_2", harmonics, "sqrt_two")
        session.constant_buffer(reference, "sh_norm", harmonics, "legendre_norm")
        session.report.generate(
            session.target_name(harmonics, "_scales"),
            "Polynomial normalization unused by integral Legendre evaluation",
        )
    elif isinstance(target, SphericalVectorHead):
        if target.compute_dtype != reference.dtype or not target.condon_shortley:
            raise ConversionError(
                "Vector-head dtype/angular basis differs", session.report
            )
        if target.cartesian.perm.tolist() != [2, 0, 1]:
            raise ConversionError(
                "Vector-head Cartesian permutation differs", session.report
            )
        map_module(session, reference.proj, target.projection)
        session.constant_buffer(reference, "cartesian_scale", target, "scale")
        session.report.generate(
            session.target_name(target.cartesian, "perm"),
            "Validated l=1 spherical-to-Cartesian permutation",
        )
    else:
        map_module(session, reference.energy_head, target.energy)
        for source_name, target_name in (
            ("force_embedding", "force_embedding"),
            ("direct_force_head", "clean"),
            ("denoising_head", "denoising"),
        ):
            source, native = (
                getattr(reference, source_name),
                getattr(target, target_name),
            )
            if (source is None) != (native is None):
                raise ConversionError(
                    "Denoising branch topology differs", session.report
                )
            if source is not None:
                map_denoising(
                    session, source, native, map_module=map_module,
                    cartesian_signs=cartesian_signs,
                )


def to_reference_denoising_inputs(inputs):
    r"""将物理XYZ输入力表示为来源完整SeZM的头坐标。

    Args:
        inputs (dict): 来源lower输入字典。可选force_input为(B,N,3)或(B,3*N)。

    Returns:
        dict: 浅副本，仅将存在的force_input乘(1,-1,1)并保持原形状。
            其他键和值引用保持不变，新力张量保留自动微分连接。
    """
    aligned = dict(inputs)
    forces = inputs.get("force_input")
    if forces is not None:
        if forces.ndim not in (2, 3) or forces.shape[-1] % 3:
            raise ValueError("Reference force inputs require (B,N,3) or (B,3*N)")
        if forces.ndim == 3 and forces.shape[-1] != 3:
            raise ValueError("Reference force inputs require (B,N,3) or (B,3*N)")
        nodes = forces.shape[1] if forces.ndim == 3 else forces.shape[1] // 3
        aligned["force_input"] = (
            forces.reshape(forces.shape[0], nodes, 3)
            * forces.new_tensor(SEZM_CARTESIAN_SIGNS)
        ).reshape_as(forces)
    return aligned


def from_reference_denoising_outputs(outputs):
    r"""将来源完整SeZM的矢量输出表示为物理XYZ。

    Args:
        outputs (dict): 来源lower输出字典，矢量末轴为3。

    Returns:
        dict: 浅副本，对存在的dforce、dforce_norm、clean_dforce_norm、
            denoising_dforce_norm乘(1,-1,1)。标量及其余值引用保持不变，
            固定反射保留自动微分连接，用于与完整原生模型的物理输出比较。
    """
    aligned = dict(outputs)
    for key in (
        "dforce",
        "dforce_norm",
        "clean_dforce_norm",
        "denoising_dforce_norm",
    ):
        value = outputs.get(key)
        if value is not None:
            if value.ndim == 0 or value.shape[-1] != 3:
                raise ValueError(f"Reference {key} must have a Cartesian last axis")
            aligned[key] = value * value.new_tensor(SEZM_CARTESIAN_SIGNS)
    return aligned
