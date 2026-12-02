r"""按MACE来源的实Wigner-3j递归构造固定次数耦合基。

来源为 [cg.py](https://github.com/ACEsuit/mace/blob/4d2da09413ac1407f37cdbb6b81fa28e4c15655e/mace/tools/cg.py)，作者Ilyes Batatia，MIT许可。
每次U_matrix_real调用指定一个correlation，保留递归耦合路径，
按输出标签交替返回标签与系数张量。该工具用于独立来源基核查。
"""

import collections

import torch
from e3nn import o3

_TP = collections.namedtuple("_TP", "op, args")
_INPUT = collections.namedtuple("_INPUT", "tensor, start, stop")


def _wigner_nj(irrepss, normalization="component", filter_ir_mid=None,
               dtype=None):
    r"""递归连接输入直和的实耦合系数和路径记录。

    Args:
        irrepss: e3nn可解析的有序输入表示序列。
        normalization: component每次乘sqrt(d_out)，norm乘sqrt(d_left*d_right)，
            其他标识使用Wigner-3j原始尺度。
        filter_ir_mid: 可选允许输出标签集合，施加于递归耦合步骤。
        dtype: 构造系数的浮点类型。

    Returns:
        list: (irrep,path,coefficients)记录，coefficients的首轴为输出分量，
            其后为各输入系数轴。单输入基础分支保持输入块及副本顺序，
            多输入递归分支按输出Irrep排序。
    """
    irrepss = [o3.Irreps(irreps) for irreps in irrepss]
    if filter_ir_mid is not None:
        filter_ir_mid = [o3.Irrep(ir) for ir in filter_ir_mid]

    if len(irrepss) == 1:
        (irreps,) = irrepss
        ret = []
        e = torch.eye(irreps.dim, dtype=dtype)
        i = 0
        for mul, ir in irreps:
            for _ in range(mul):
                sl = slice(i, i + ir.dim)
                ret += [(ir, _INPUT(0, sl.start, sl.stop), e[sl])]
                i += ir.dim
        return ret

    *irrepss_left, irreps_right = irrepss
    ret = []
    for ir_left, path_left, C_left in _wigner_nj(
        irrepss_left,
        normalization=normalization,
        filter_ir_mid=filter_ir_mid,
        dtype=dtype,
    ):
        i = 0
        for mul, ir in irreps_right:
            for ir_out in ir_left * ir:
                if filter_ir_mid is not None and ir_out not in filter_ir_mid:
                    continue

                C = o3.wigner_3j(ir_out.l, ir_left.l, ir.l, dtype=dtype)
                if normalization == "component":
                    C *= ir_out.dim**0.5
                if normalization == "norm":
                    C *= ir_left.dim**0.5 * ir.dim**0.5

                C = torch.einsum("jk,ijl->ikl", C_left.flatten(1), C)
                C = C.reshape(
                    ir_out.dim, *(irreps.dim for irreps in irrepss_left),
                    ir.dim
                )
                for u in range(mul):
                    E = torch.zeros(
                        ir_out.dim,
                        *(irreps.dim for irreps in irrepss_left),
                        irreps_right.dim,
                        dtype=dtype,
                    )
                    sl = slice(i + u * ir.dim, i + (u + 1) * ir.dim)
                    E[..., sl] = C
                    ret += [
                        (
                            ir_out,
                            _TP(
                                op=(ir_left, ir, ir_out),
                                args=(
                                    path_left,
                                    _INPUT(len(irrepss_left), sl.start,
                                           sl.stop),
                                ),
                            ),
                            E,
                        )
                    ]
            i += mul * ir.dim
    return sorted(ret, key=lambda x: x[0])


def U_matrix_real(
    irreps_in,
    irreps_out,
    correlation,
    normalization="component",
    filter_ir_mid=None,
    dtype=None,
):
    r"""为单个指定次数构造来源递归路径基。

    Args:
        irreps_in: e3nn可解析的非空输入直和，每个因子使用同一表示。
        irreps_out: 要保留的e3nn输出标签。
        correlation (int): 本次乘积的正整数因子数。
        normalization (str): 每步耦合的component、norm或原始3j尺度选择。
        filter_ir_mid: 递归允许标签。correlation=4时使用固定的l<12自然宇称集合，
            该集合同时约束相应递归步骤的输出。
        dtype: 固定系数的浮点类型。

    Returns:
        list: 交替的[irrep,U,...]。可达非标量基通常为(d_out,D,...,D,P)，
            输入轴重复correlation次，实际squeeze移除全部单例轴。
            候选非空但无目标匹配时，返回来源占位字符串及相应零系数张量。

    Note:
        同一调用固定一个次数，路径列保留递归坐标。
        正常多体原语的固定基由ContractionPlan按所选basis_mode构造。

    Raises:
        IndexError: 整个递归候选集合为空，无法读取首条记录。
    """
    irreps_out = o3.Irreps(irreps_out)
    irrepss = [o3.Irreps(irreps_in)] * correlation

    if correlation == 4:
        filter_ir_mid = [(i, 1 if i % 2 == 0 else -1) for i in range(12)]

    try:
        wigners = _wigner_nj(irrepss, normalization, filter_ir_mid, dtype)
    except NotImplementedError:
        raise NotImplementedError(
            "The requested Clebsch-Gordan coefficients are not implemented"
        )

    current_ir = wigners[0][0]
    out = []
    stack = torch.tensor([])

    for ir, _, base_o3 in wigners:
        if ir in irreps_out and ir == current_ir:
            stack = torch.cat((stack, base_o3.squeeze().unsqueeze(-1)), dim=-1)
            last_ir = current_ir
        elif ir in irreps_out and ir != current_ir:
            if len(stack) != 0:
                out += [last_ir, stack]
            stack = base_o3.squeeze().unsqueeze(-1)
            current_ir, last_ir = ir, ir
        else:
            current_ir = ir
    try:
        out += [last_ir, stack]
    except Exception:  # noqa: BLE001 —— MACE 原样（空输出时）
        first_dim = irreps_out.dim
        if first_dim != 1:
            size = [first_dim] + [o3.Irreps(irreps_in).dim] * correlation + [1]
        else:
            size = [o3.Irreps(irreps_in).dim] * correlation + [1]
        out = [str(irreps_out)[:-2], torch.zeros(size, dtype=dtype)]
    return out
