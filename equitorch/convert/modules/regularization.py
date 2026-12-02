r"""核对注意力、标量分支及随机掩码的实际结构与消费语义。
"""

import torch
from torch import nn
from ..base.session import ConversionSession
from ..base.report import ConversionError
from ...nn.regularization import GraphDropPath, EquivariantDropout


def check_scalar_dropout(session, source, target, *, slot):
    r"""核对标量/网格分支内实际非零dropout的位置和配置。

    比较相对模块名、Torch dropout类型、p及inplace，slot记录父模块数学位置。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module | None): 实际来源分支。
        target (nn.Module | None): 对应目标分支。
        slot (str): 该操作的诊断位置。
    """

    def signature(module):
        if module is None:
            return ()
        return tuple(
            (name, type(child).__name__, child.p, child.inplace)
            for name, child in module.named_modules()
            if isinstance(child, nn.modules.dropout._DropoutNd) and child.p != 0
        )

    if signature(source) != signature(target):
        raise ConversionError(
            f"Dropout placement/probability differs at {slot}", session.report
        )


def _scalar_operation_signature(module):
    r"""按实际标量公式、模块配置及子树构造可比较的语义签名。
    """
    from ...core.activations import SwiGLU, PairProduct
    from ...nn.scalars import LinearSwiGLU, LinearPairProduct
    from ...nn.scalar_network import ScalarGatedProduct, ScalarLayerNorm
    from ...nn.experts import ExpertLinear

    if module is None:
        return None
    if type(module) in (nn.LayerNorm, ScalarLayerNorm):
        return (
            "scalar_layer_norm",
            module.normalized_shape,
            module.eps,
            module.elementwise_affine,
            module.bias is not None,
        )
    name = type(module).__name__
    if isinstance(module, ExpertLinear) or (
        name in ("MOLE", "MOLEDGL") and type(module).__module__.endswith(".mole")
    ):
        execution = (
            module.execution
            if isinstance(module, ExpertLinear)
            else {"MOLE": "linear", "MOLEDGL": "matmul"}[name]
        )
        return (
            "expert_linear",
            module.num_experts,
            module.in_features,
            module.out_features,
            execution,
            module.bias is not None,
        )
    if isinstance(module, SwiGLU):
        return ("swiglu", module.scale)
    if name == "SwiGLU" and type(module).__module__.endswith(".activation"):
        if module.backend != "torch":
            raise ValueError("Unsupported actual source SwiGLU execution")
        return ("swiglu", 1.0)
    if isinstance(module, PairProduct) or (
        name == "Square" and type(module).__module__.endswith(".activation")
    ):
        return ("pair_product",)
    if isinstance(module, (LinearSwiGLU, LinearPairProduct)) or (
        name in ("LinearSwiGLU", "LinearSquare")
        and type(module).__module__.endswith(".activation")
    ):
        return (
            "projected_pair",
            _scalar_operation_signature(module.linear),
            _scalar_operation_signature(module.act),
        )
    children = tuple(
        (key, _scalar_operation_signature(child))
        for key, child in module.named_children()
    )
    if type(module) is ScalarGatedProduct or _source_gated_product(module):
        return ("scalar_gated_product", children)
    return (type(module), module.extra_repr(), children)


def _check_torch_scalar_branch(session, source, target, *, slot):
    r"""核对实际标量操作树、公式及其dropout位置。
    """
    from ...nn.scalar_network import ScalarGatedProduct

    if (
        _source_gated_product(source)
        or isinstance(source, ScalarGatedProduct)
        or isinstance(target, ScalarGatedProduct)
    ):
        check_scalar_gated_product(session, source, target, slot=slot)
    check_scalar_dropout(session, source, target, slot=slot)
    if _scalar_operation_signature(source) != _scalar_operation_signature(target):
        raise ConversionError(
            f"Scalar activation/network policy differs at {slot}", session.report
        )


def _source_gated_product(module):
    return type(module).__name__ == "GatedSwiGLUGridMLP" and type(
        module
    ).__module__.endswith(".transformer_block")


def check_scalar_gated_product(session, source, target, *, slot):
    r"""核对条件二次乘积的实际成员序列、公式与随机位置。

    匹配gating_linear、gate_act、grid_linear_1、grid_drop、grid_linear_2，
    再递归核对各分支的实际标量操作签名。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module): 实际EV3门控网格MLP或共享ScalarGatedProduct。
        target (ScalarGatedProduct): 对应共享条件二次乘积。
        slot (str): 数学位置。
    """
    from ...nn.scalar_network import ScalarGatedProduct

    members = (
        "gating_linear",
        "gate_act",
        "grid_linear_1",
        "grid_drop",
        "grid_linear_2",
    )
    if (
        not (type(source) is ScalarGatedProduct or _source_gated_product(source))
        or type(target) is not ScalarGatedProduct
        or tuple(source._modules) != members
        or tuple(target._modules) != members
    ):
        raise ConversionError(
            f"Scalar gated product structure differs at {slot}", session.report
        )
    for name in members:
        _check_torch_scalar_branch(
            session,
            getattr(source, name),
            getattr(target, name),
            slot=slot + "/" + name,
        )


def check_scalar_feed_forward(session, source, target, *, slot):
    r"""核对实际两仿射标量网络及隐藏随机位置。

    两端成员序列为linear_1、act、dropout、linear_2，逐分支核对操作签名。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module): 实际EV3标量读出或共享ScalarFeedForward。
        target (ScalarFeedForward): 对应共享组合。
        slot (str): 数学位置。
    """
    from ...nn.scalar_network import ScalarFeedForward

    supported_source = type(source) is ScalarFeedForward or (
        type(source).__name__ == "ScalarFeedForwardNetwork"
        and type(source).__module__.endswith(".output_block")
    )
    members = ("linear_1", "act", "dropout", "linear_2")
    if (
        not supported_source
        or type(target) is not ScalarFeedForward
        or tuple(source._modules) != members
        or tuple(target._modules) != members
    ):
        raise ConversionError(
            f"Scalar feed-forward structure differs at {slot}", session.report
        )
    for name in members:
        _check_torch_scalar_branch(
            session,
            getattr(source, name),
            getattr(target, name),
            slot=slot + "/" + name,
        )


def check_ev2_activation_policy(session, source, target, *, kind):
    r"""按EV2实际分支优先级核对门、网格及标量操作。

    FFN的grid_mlp优先，其余按gate及可分离网格选择。门路由、逐点激活、
    独立标量和dropout分别按有效分支比较，attention还检查alpha标量支路。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module): 实际EV2注意力或FFN。
        target (nn.Module): 对应原生组合。
        kind (str): attention或ffn。
    """
    if kind not in ("attention", "ffn"):
        raise ValueError("Declare EV2 attention or ffn policy")

    def policy(module):
        if kind == "ffn" and module.use_grid_mlp:
            return "grid_mlp_separable" if module.use_sep_s2_act else "grid_mlp"
        if module.use_gate_act:
            return "gate"
        return "separable_grid" if module.use_sep_s2_act else "grid"

    branch = policy(source)
    if branch != policy(target):
        raise ConversionError("EV2 nonlinear branch policy differs", session.report)
    if branch.startswith("grid_mlp"):
        _check_torch_scalar_branch(
            session, source.grid_mlp, target.grid_mlp, slot="ev2_ffn_grid"
        )
        if branch == "grid_mlp_separable":
            _check_torch_scalar_branch(
                session, source.scalar_mlp, target.scalar_mlp, slot="ev2_ffn_scalar"
            )
    elif branch == "gate":
        _check_torch_scalar_branch(
            session,
            source.gate_act.scalar_act,
            target.gate_act.scalar_act,
            slot="ev2_gate_scalar",
        )
        _check_torch_scalar_branch(
            session,
            source.gate_act.gate_act,
            target.gate_act.gate_act,
            slot="ev2_gate_values",
        )
        gate = target.gate_act
        route = (
            gate.gate_degrees.index_select(0, gate.tensor_gate.gate_indices)
            .detach()
            .cpu()
        )
        if not torch.equal(source.gate_act.expand_index.detach().cpu(), route):
            raise ConversionError(
                "EV2 scalar gate degree routing differs", session.report
            )
    else:
        native = target.s2_act
        if native.scalar_mode != ("replace" if branch == "separable_grid" else None):
            raise ConversionError("EV2 grid scalar composition differs", session.report)
        if branch == "separable_grid":
            _check_torch_scalar_branch(
                session,
                source.s2_act.scalar_act,
                native.scalar_activation,
                slot="ev2_separable_scalar",
            )
            source_grid = source.s2_act.s2_act
        else:
            source_grid = source.s2_act
        _check_torch_scalar_branch(
            session, source_grid.act, native.activation, slot="ev2_grid_activation"
        )

    if kind == "attention":
        if source.use_s2_act_attn != target.use_s2_act_attn:
            raise ConversionError("EV2 attention scalar branch differs", session.report)
        _check_torch_scalar_branch(
            session, source.alpha_norm, target.alpha_norm, slot="ev2_attention_norm"
        )
        if (
            type(source.alpha_act).__name__ != "SmoothLeakyReLU"
            or type(target.alpha_act).__name__ != "SmoothLeakyReLU"
            or source.alpha_act.alpha != target.alpha_act.negative_slope
            or target.alpha_act.scale != 1.0
        ):
            raise ConversionError(
                "EV2 attention scalar activation policy differs", session.report
            )


def check_ev3_activation_policy(session, source, target, *, slot):
    r"""核对EV3实际标量公式、网格/门组合及执行次序。

    依据目标组合检查degree门路由、网格乘积、scalar_mode及scalar_first，
    各标量分支递归比较实际操作与dropout。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module): 实际EV3激活。
        target (nn.Module): 对应共享激活组合。
        slot (str): 父操作声明的激活名与位置。
    """
    from ...nn.gating import SphericalGate
    from ...nn.grid import SphericalGridActivation, GatedSphericalGridActivation

    if isinstance(target, SphericalGate):
        route = (
            target.gate_degrees.index_select(0, target.tensor_gate.gate_indices)
            .detach()
            .cpu()
        )
        if not torch.equal(source.expand_index.detach().cpu(), route):
            raise ConversionError(
                "EV3 scalar gate degree routing differs", session.report
            )
        pairs = (
            (source.scalar_act, target.scalar_act, "scalar"),
            (source.gate_act, target.gate_act, "gate"),
        )
    elif isinstance(target, GatedSphericalGridActivation):
        from ...core.activations import PairProduct

        if not isinstance(target.grid_operation, PairProduct):
            raise ConversionError(
                "EV3 gated grid product policy differs", session.report
            )
        pairs = (
            (source.scalar_act, target.scalar_activation, "scalar"),
            (source.gate_act, target.gate_activation, "gate"),
            (source.grid_drop, target.grid_dropout, "grid_product"),
        )
    elif isinstance(target, SphericalGridActivation):
        separate = slot not in ("s2", "s2_swiglu", "s2_swiglu_mem")
        expected_mode = ("add" if "merge" in slot else "replace") if separate else None
        if target.scalar_mode != expected_mode:
            raise ConversionError("EV3 grid scalar composition differs", session.report)
        pairs = [(source.act, target.activation, "grid")]
        if target.scalar_mode is not None:
            pairs.append((source.act, target.scalar_activation, "scalar"))
            scalar_first = slot not in ("sep_s2_square", "sep-merge_s2_swiglu_mem")
            if target.scalar_first != scalar_first:
                raise ConversionError(
                    "Grid/scalar stochastic execution order differs", session.report
                )
    else:
        raise ConversionError(
            "Unknown EV3 activation stochastic contract", session.report
        )
    for original, native, name in pairs:
        _check_torch_scalar_branch(session, original, native, slot=slot + "/" + name)


def check_ev3_attention_stochastic(session, source, target):
    r"""核对EV3注意力归一化和三处随机作用。

    检查epsilon、exp_dropout、softcap、标量激活，以及点积前、指数到分组和前、
    softmax后dropout。目标采用add epsilon、detach_max=True与maximum=all。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module): 实际EV3注意力或对应输出头子类。
        target (nn.Module): 对应目标注意力组合。
    """
    source_cap = getattr(source.attn_softmax.softcap, "cap", None)
    smooth_policy_differs = type(target.alpha_act).__name__ == "SmoothLeakyReLU" and (
        getattr(source.alpha_act, "alpha", None) != target.alpha_act.negative_slope
        or target.alpha_act.scale != 1.0
    )
    if (
        source.attn_softmax.eps != target.attn_softmax.epsilon
        or source.attn_softmax.exp_dropout != target.attn_softmax.exp_dropout
        or source_cap != target.attn_softmax.softcap
        or target.attn_softmax.epsilon_mode != "add"
        or not target.attn_softmax.detach_max
        or target.attn_softmax.maximum != "all"
        or type(source.alpha_act).__name__ != type(target.alpha_act).__name__
        or smooth_policy_differs
    ):
        raise ConversionError(
            "Actual attention epsilon or dropout policy differs", session.report
        )
    check_scalar_dropout(
        session, source.alpha_dropout, target.alpha_dropout, slot="alpha_before_dot"
    )
    check_scalar_dropout(
        session,
        source.attn_softmax.dropout,
        target.attn_softmax.dropout,
        slot="exp_before_segment_sum",
    )
    check_scalar_dropout(
        session,
        source.attn_weights_dropout,
        target.attn_weights_dropout,
        slot="attention_after_softmax",
    )


def check_regularization(session, source, target, *, kind):
    r"""按实际概率、图共享及degree掩码路由核对正则模块。

    先比较概率，任一端为None时在概率匹配后返回。两端存在时，path检查目标
    GraphDropPath类型；all/degree检查目标EquivariantDropout、特征组轴、
    分量掩码索引、采样域及槽数。

    Args:
        session (ConversionSession): 当前规划会话。
        source (nn.Module | None): 实际来源EV正则模块或空分支。
        target (nn.Module | None): 对应共享正则模块或空分支。
        kind (str): path、all或degree。
    """
    source_p = (
        0.0 if source is None or source.drop_prob is None else float(source.drop_prob)
    )
    target_p = 0.0 if target is None else target.probability
    if source_p != target_p:
        raise ConversionError("Source/target drop probability differs", session.report)
    if source is None or target is None:
        return
    if kind == "path":
        if not isinstance(target, GraphDropPath):
            raise ConversionError("Target graph path operator differs", session.report)
        return
    if not isinstance(target, EquivariantDropout):
        raise ConversionError(
            "Target equivariant dropout operator differs", session.report
        )
    if target.focus_shape:
        raise ConversionError(
            "Reference dropout does not contain focus axes", session.report
        )
    if kind == "all":
        expected = torch.zeros(target.layout.dim, dtype=torch.long)
        sampling = "graph" if source.drop_graph else "node"
        num_masks = 1
    elif kind == "degree":
        expected = source.expand_index.detach().cpu()
        sampling, num_masks = "node", source.lmax + 1
    else:
        raise ValueError("Unknown reference dropout kind")
    if (
        target.sampling != sampling
        or target.num_masks != num_masks
        or not torch.equal(target.component_mask_indices.detach().cpu(), expected)
    ):
        raise ConversionError(
            "Source/target stochastic mask routing differs", session.report
        )


def convert_regularization(source, target, *, kind):
    r"""核对无参数来源正则并提交固定掩码路由状态。

    Args:
        source (nn.Module): 实际支持的来源正则模块。
        target (GraphDropPath | EquivariantDropout): 对应共享模块。
        kind (str): path、all或degree来源掩码语义。

    Returns:
        ConversionReport: 记录概率、路由核对和状态覆盖的完整报告。
    """
    session = ConversionSession(source, target)
    with session.planning():
        check_regularization(session, source, target, kind=kind)
    return session.finish(
        source_constant=lambda name: (
            "Actual stochastic mask routing checked" if name == "expand_index" else None
        ),
        target_constant=lambda _: None,
    )
