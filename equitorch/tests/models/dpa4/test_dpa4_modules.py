"""Original SeZM module migration with independent focus/frame coordinates.

Coefficients transform on their m axis, focus/channel/frame axes are independent.
Source linear/gate comparisons use the same physical coefficient basis. SO(3)
grid checks use the explicit SeZM real basis. Scalar losses give covariant input
gradients/HVPs and invariant parameter coordinates. Layout transposes occur in
the caller; native forward never guesses old/source layouts. All errors retain
representation L2 plus worst sample/channel L2.
"""

import importlib
import copy
import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference
from equitorch.convert.base.verification import compare_tensor
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.metrics import (
    _METRICS as _METRICS,
    _record_metrics as _record_metrics,
    _source as _source,
    _compare as _compare,
    _check as _check,
    _edge_inputs as _edge_inputs,
)

dtype = symmetry.dtype
device = symmetry.device


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "degree,focus,bias", [(0, 2, True), (2, 1, False), (3, 3, True), (2, 2, False)]
)
def test_original_focus_so3_linear(degree, focus, bias, dtype, device):
    reference = (
        _source("so3")
        .SO3Linear(
            lmax=degree,
            in_channels=3,
            out_channels=4,
            n_focus=focus,
            mlp_bias=bias,
            dtype=dtype,
            trainable=True,
        )
        .to(device)
    )
    if reference.bias is not None:
        reference.bias.requires_grad_(False)
    target, conversion = from_reference(reference)
    assert conversion.complete
    _check(
        reference,
        target,
        conversion,
        torch.randn(4, (degree + 1) ** 2, focus, 3, dtype=dtype, device=device),
    )
    assert target.bias is None or not target.bias.requires_grad


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("degree,order", [(0, None), (2, None), (2, 0), (2, 1), (3, 3)])
@pytest.mark.parametrize("glu", [False, True])
@pytest.mark.parametrize("layout", ["ndfc", "nfdc"])
def test_original_focus_gate_and_glu(degree, order, glu, layout, dtype, device):
    reference = (
        _source("activation")
        .GatedActivation(
            lmax=degree,
            mmax=order,
            channels=3,
            n_focus=2,
            layout=layout,
            mlp_bias=True,
            dtype=dtype,
            trainable=True,
        )
        .to(device)
    )
    target, conversion = from_reference(reference)
    x = torch.randn(4, target.layout.dim, 2, 3, dtype=dtype, device=device)
    gate = torch.randn_like(x) if glu else None

    def rc(module, value):
        actual = value if layout == "ndfc" else value.movedim(-3, -2)
        g = gate if layout == "ndfc" or gate is None else gate.movedim(-3, -2)
        result = module(actual, gate=g)
        return result if layout == "ndfc" else result.movedim(-3, -2)

    def tc(module, value):
        return module(value, gate=gate if glu else None)

    _check(reference, target, conversion, x, rc, tc)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "activation",
    ["gelu", "tanh", "relu", "relu6", "softplus", "sigmoid", "linear", "silut:2.5"],
)
def test_source_scalar_activation_presets(activation, dtype, device):
    reference = (
        _source("activation")
        .GatedActivation(
            lmax=2,
            channels=3,
            n_focus=2,
            layout="ndfc",
            activation_function=activation,
            mlp_bias=True,
            dtype=dtype,
            trainable=True,
        )
        .to(device)
    )
    target, conversion = from_reference(reference)
    _check(
        reference,
        target,
        conversion,
        torch.randn(4, 9, 2, 3, dtype=dtype, device=device) * 2,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("script", [False, True])
def test_original_silut_eager_and_custom_double_backward_at_join(script, dtype, device):
    reference = (
        _source("activation")
        .GatedActivation(
            lmax=2,
            channels=3,
            n_focus=2,
            layout="ndfc",
            activation_function="silut:2.5",
            mlp_bias=True,
            dtype=dtype,
            trainable=True,
        )
        .to(device)
    )
    utils = importlib.import_module("deepmd.pt.utils.utils")
    reference.scalar_act.silut = (utils.SiLUTScript if script else utils.SiLUT)(2.5)
    target, conversion = from_reference(reference)
    x = torch.randn(4, 9, 2, 3, dtype=dtype, device=device)
    x[:, 0, :, :] = torch.tensor(
        [2.5 - 1e-4, 2.5, 2.5 + 1e-4], dtype=dtype, device=device
    )
    _check(reference, target, conversion, x)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "grid,operation",
    [
        ("none", "scalar"),
        ("none", "glu"),
        ("s2_equiangular", "product"),
        ("s2_equiangular", "mlp"),
        ("s2_equiangular", "branch"),
        ("s2_lebedev", "product"),
        ("s2_lebedev", "mlp"),
        ("s2_lebedev", "branch"),
        ("so3", "product"),
        ("so3", "mlp"),
        ("so3", "branch"),
    ],
)
@pytest.mark.parametrize("bias", [False, True])
def test_original_ffn_complete_paths_nonzero_output(
    grid, operation, bias, dtype, device
):
    reference = (
        _source("ffn")
        .EquivariantFFN(
            lmax=2,
            channels=3,
            hidden_channels=4,
            s2_activation=grid.startswith("s2"),
            ffn_so3_grid=grid == "so3",
            kmax=1,
            grid_mlp=operation == "mlp",
            grid_branch=3 if operation == "branch" else 0,
            lebedev_quadrature=grid == "s2_lebedev",
            glu_activation=operation != "scalar",
            mlp_bias=bias,
            dtype=dtype,
            trainable=True,
        )
        .to(device)
    )
    # A zero-initialized final layer would conceal hidden-path errors.
    with torch.no_grad():
        reference.so3_linear_2.weight.normal_(std=0.2)
    reference.so3_linear_1.weight.requires_grad_(False)
    target, conversion = from_reference(reference)
    _check(
        reference,
        target,
        conversion,
        torch.randn(4, 9, 1, 3, dtype=dtype, device=device) * 0.3,
    )
    assert not target.input_linear.weight.requires_grad


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "degree,order,focus,bias",
    [(0, 0, 2, True), (2, 0, 3, True), (2, 1, 2, False), (3, 3, 2, True)],
)
def test_original_local_so2_linear(degree, order, focus, bias, dtype, device):
    reference = (
        _source("so2")
        .SO2Linear(
            lmax=degree,
            mmax=order,
            in_channels=3,
            out_channels=4,
            n_focus=focus,
            mlp_bias=bias,
            dtype=dtype,
            seed=None,
            trainable=True,
        )
        .to(device)
    )
    if reference.bias0 is not None:
        reference.bias0.requires_grad_(False)
    target, conversion = from_reference(reference)
    x = torch.randn(
        4, target.linear.input_layout.dim, focus, 3, dtype=dtype, device=device
    )

    def rc(module, value):
        return module(value.movedim(-3, -2)).movedim(-3, -2)

    _check(reference, target, conversion, x, rc)


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "mode,rank",
    [("degree", 0), ("degree", 2), ("degree_channel", 0), ("degree_channel", 2)],
)
def test_original_dynamic_radial_degree_kernel(mode, rank, dtype, device):
    reference = (
        _source("so2")
        .DynamicRadialDegreeMixer(
            lmax=2,
            mmax=1,
            channels=4,
            mode=mode,
            rank=rank,
            dtype=dtype,
            seed=None,
            trainable=True,
        )
        .to(device)
    )
    target, conversion = from_reference(reference)
    radial = torch.randn(6, 7, 4, dtype=dtype, device=device)

    def call(module, value):
        return module(value.squeeze(-2), radial).unsqueeze(-2)

    _check(
        reference,
        target,
        conversion,
        torch.randn(6, 7, 1, 4, dtype=dtype, device=device),
        call,
        call,
    )


_MESSAGE_PROFILES = [
    dict(n_atten_head=0, n_focus=1, focus_dim=0),
    dict(n_atten_head=1),
    dict(n_atten_head=2, so2_norm=True, layer_scale=True),
    dict(n_atten_head=2, atten_f_mix=True, atten_v_proj=True, atten_o_proj=True),
    dict(n_atten_head=0, radial_so2_mode="degree"),
    dict(n_atten_head=1, radial_so2_mode="degree_channel"),
    dict(n_atten_head=2, radial_so2_mode="degree_channel", radial_so2_rank=2),
    dict(n_atten_head=1, so2_attn_res="independent", so2_norm=True),
    dict(n_atten_head=2, so2_attn_res="dependent", layer_scale=True),
    dict(n_atten_head=1, s2_activation=True, lebedev_quadrature=True),
    dict(n_atten_head=1, node_wise_s2=True, node_wise_grid_mlp=True),
    dict(n_atten_head=1, node_wise_so3=True, node_wise_grid_branch=2),
    dict(n_atten_head=2, message_node_s2=True, message_node_grid_mlp=True),
    dict(n_atten_head=0, message_node_so3=True, message_node_grid_branch=2),
]


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("profile", _MESSAGE_PROFILES)
def test_original_complete_so2_message_paths(profile, dtype, device):
    options = dict(
        lmax=2,
        mmax=1,
        channels=3,
        n_focus=2,
        focus_dim=4,
        so2_layers=2,
        mlp_bias=True,
        dtype=dtype,
        seed=None,
        trainable=True,
    )
    options.update(profile)
    reference = _source("so2").SO2Convolution(**options).to(device)
    with torch.no_grad():
        reference.post_focus_mix.weight.normal_(std=0.2)
        for name, parameter in reference.named_parameters():
            if "bias" in name and "z_bias" not in name:
                parameter.normal_(std=0.03)
    reference.so2_linears[0].weight_m0.requires_grad_(False)
    target, conversion = from_reference(reference)
    index, cache = _edge_inputs(2, 3, dtype, device)
    radial = torch.randn(8, 3, 3, dtype=dtype, device=device) * 0.3

    def rc(module, value):
        return module(value.squeeze(-2), cache, radial).unsqueeze(-2)

    def tc(module, value):
        return module(
            value.squeeze(-2),
            radial,
            index,
            cache.D_full,
            rotation_inverse=cache.Dt_full,
            envelope=cache.edge_env,
            inverse_degree=cache.inv_sqrt_deg,
            source_weight=cache.edge_src_gate,
        ).unsqueeze(-2)

    _check(
        reference,
        target,
        conversion,
        torch.randn(5, 9, 1, 3, dtype=dtype, device=device) * 0.3,
        rc,
        tc,
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "profile",
    [
        {},
        dict(node_lmax=3, so2_post_norm=True, ffn_post_norm=True, layer_scale=True),
        dict(full_attn_res="independent"),
        dict(full_attn_res="dependent"),
        dict(block_attn_res="independent"),
        dict(block_attn_res="dependent"),
        dict(
            ffn_s2_activation=True,
            ffn_grid_mlp=True,
            ffn_lebedev_quadrature=True,
            so2_s2_activation=True,
        ),
        dict(ffn_so3_grid=True, ffn_grid_branch=2, so2_attn_res="dependent"),
    ],
)
def test_original_interaction_residual_and_history_combinations(profile, dtype, device):
    options = dict(
        lmax=2,
        mmax=1,
        channels=3,
        n_focus=2,
        focus_dim=4,
        so2_layers=2,
        n_atten_head=2,
        ffn_blocks=2,
        ffn_neurons=4,
        ffn_activation_function="silu",
        mlp_bias=True,
        dtype=dtype,
        seed=None,
        trainable=True,
    )
    options.update(profile)
    reference = _source("block").SeZMInteractionBlock(**options).to(device)
    with torch.no_grad():
        reference.so2_conv.post_focus_mix.weight.normal_(std=0.2)
        for ffn in reference.ffns:
            ffn.so3_linear_2.weight.normal_(std=0.2)
        for name, parameter in reference.named_parameters():
            if "query_proj.weight" in name or "adamw_pseudo_query" in name:
                parameter.normal_(std=0.1)
    target, conversion = from_reference(reference)
    index, cache = _edge_inputs(reference.node_lmax, 3, dtype, device)
    radial = torch.randn(8, 3, 3, dtype=dtype, device=device) * 0.3
    history_mode = reference.use_full_attn_res or reference.use_block_attn_res

    def rc(module, value):
        return module(
            value,
            cache,
            radial,
            unit_history=[value * 0.4, value] if history_mode else None,
        )[0]

    def tc(module, value):
        return module(
            value,
            radial,
            index,
            cache.D_full,
            rotation_inverse=cache.Dt_full,
            envelope=cache.edge_env,
            inverse_degree=cache.inv_sqrt_deg,
            source_weight=cache.edge_src_gate,
            history=[value * 0.4, value] if history_mode else None,
        )[0]

    x = (
        torch.randn(5, (reference.node_lmax + 1) ** 2, 1, 3, dtype=dtype, device=device)
        * 0.3
    )
    _check(reference, target, conversion, x, rc, tc)
    actual = target(
        x,
        radial,
        index,
        cache.D_full,
        envelope=cache.edge_env,
        inverse_degree=cache.inv_sqrt_deg,
        source_weight=cache.edge_src_gate,
        history=[x * 0.4, x] if history_mode else None,
    )
    expected = reference(
        x, cache, radial, unit_history=[x * 0.4, x] if history_mode else None
    )
    for a, b in zip(actual[1:], expected[1:]):
        if b is None:
            assert a is None
        elif isinstance(b, list):
            for u, v in zip(a, b):
                _compare(v, u, "history_unit_output")
        else:
            _compare(b, a, "block_summary")


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "profile",
    [
        dict(n_atten_head=0),
        dict(n_atten_head=2, atten_f_mix=True, atten_v_proj=True, atten_o_proj=True),
        dict(
            n_atten_head=2,
            radial_so2_mode="degree_channel",
            radial_so2_rank=2,
            so2_norm=True,
            so2_attn_res="dependent",
        ),
    ],
)
def test_message_joint_geometry_radial_envelope_derivatives(profile, dtype, device):
    reference = (
        _source("so2")
        .SO2Convolution(
            lmax=2,
            mmax=1,
            channels=3,
            n_focus=2,
            focus_dim=4,
            so2_layers=2,
            mlp_bias=True,
            dtype=dtype,
            seed=None,
            trainable=True,
            **profile,
        )
        .to(device)
    )
    with torch.no_grad():
        reference.post_focus_mix.weight.normal_(std=0.2)
    target, _ = from_reference(reference)
    index, cache = _edge_inputs(2, 3, dtype, device)
    variables = (
        torch.randn(5, 9, 3, dtype=dtype, device=device, requires_grad=True),
        torch.randn(8, 3, 3, dtype=dtype, device=device, requires_grad=True),
        cache.edge_env.detach().requires_grad_(True),
        cache.D_full.detach().requires_grad_(True),
        cache.edge_src_gate.detach().requires_grad_(True),
    )
    x, radial, env, rotation, keep = variables
    inv = (
        (
            torch.zeros(5, dtype=dtype, device=device).index_add(
                0, index[1], env.square().squeeze(-1)
            )
            + 1e-7
        )
        .rsqrt()
        .reshape(5, 1, 1)
    )
    original = cache._replace(
        edge_env=env,
        D_full=rotation,
        Dt_full=rotation.transpose(-1, -2),
        inv_sqrt_deg=inv,
        edge_src_gate=keep,
    )
    a = reference(x, original, radial)
    b = target(
        x, radial, index, rotation, envelope=env, inverse_degree=inv, source_weight=keep
    )
    _compare(a.unsqueeze(-2), b.unsqueeze(-2), "joint_input_forward")
    ga = torch.autograd.grad(a.square().sum(), variables, create_graph=True)
    gb = torch.autograd.grad(b.square().sum(), variables, create_graph=True)
    directions = tuple(torch.randn_like(v) for v in variables)
    ha = torch.autograd.grad(
        sum((g * v).sum() for g, v in zip(ga, directions)), variables, retain_graph=True
    )
    hb = torch.autograd.grad(
        sum((g * v).sum() for g, v in zip(gb, directions)), variables
    )
    for name, u, v, p, q in zip(
        ("nodes", "radial", "envelope", "rotation", "source_weight"), ga, gb, ha, hb
    ):
        axes = (
            (-2,)
            if name in ("nodes", "radial")
            else (-2, -1)
            if name == "rotation"
            else ()
        )
        for order, left, right in (("gradient", u, v), ("HVP", p, q)):
            metric = compare_tensor(
                left,
                right,
                representation_axes=axes,
                name=name + "/" + order,
                atol=(1e-8 if order == "HVP" else 1e-10)
                if dtype == torch.float64
                else (1e-4 if order == "HVP" else 1e-5),
                rtol=(1e-6 if order == "HVP" else 1e-8)
                if dtype == torch.float64
                else (1e-3 if order == "HVP" else 1e-4),
            )
            _METRICS.append(
                dict(
                    name=name + "/" + order,
                    dtype=str(dtype),
                    worst_l2=metric.worst_l2,
                    reference_norm=metric.reference_norm,
                )
            )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "profile",
    [
        dict(n_atten_head=0),
        dict(n_atten_head=2, atten_f_mix=True, atten_v_proj=True, atten_o_proj=True),
        dict(
            n_atten_head=2,
            so2_norm=True,
            layer_scale=True,
            s2_activation=True,
            lebedev_quadrature=True,
        ),
    ],
)
def test_message_global_rotation_and_node_edge_permutations(profile, dtype, device):
    reference = (
        _source("so2")
        .SO2Convolution(
            lmax=2,
            mmax=1,
            channels=3,
            n_focus=2,
            focus_dim=4,
            so2_layers=2,
            mlp_bias=True,
            dtype=dtype,
            seed=None,
            trainable=True,
            **profile,
        )
        .to(device)
    )
    with torch.no_grad():
        reference.post_focus_mix.weight.normal_(std=0.2)
    target, _ = from_reference(reference)
    index, cache = _edge_inputs(2, 3, dtype, device)
    radial = torch.randn(8, 3, 3, dtype=dtype, device=device) * 0.3
    x = torch.randn(5, 9, 3, dtype=dtype, device=device) * 0.3
    q = torch.tensor([[0.8, 0.2, -0.3, 0.4]], dtype=dtype, device=device)
    q = q / q.norm(dim=-1, keepdim=True)
    global_rotation = (
        _source("wignerd").WignerDCalculator(2, dtype=dtype).to(device)(q)[0][0]
    )

    def run(
        value,
        r=cache.D_full,
        edges=index,
        rad=radial,
        env=cache.edge_env,
        inv=cache.inv_sqrt_deg,
        keep=cache.edge_src_gate,
    ):
        return target(
            value, rad, edges, r, envelope=env, inverse_degree=inv, source_weight=keep
        )

    rotated_x = torch.einsum("ij,njc->nic", global_rotation, x)
    transformed_frame = cache.D_full @ global_rotation.T
    a = run(rotated_x, r=transformed_frame)
    b = torch.einsum("ij,njc->nic", global_rotation, run(x))
    _compare(a.unsqueeze(-2), b.unsqueeze(-2), "global_rotation_action")
    permutation = torch.tensor([3, 1, 4, 0, 2], device=device)
    inverse = torch.argsort(permutation)
    edge_permutation = torch.tensor([3, 6, 1, 0, 7, 2, 4, 5], device=device)
    actual = run(
        x[permutation],
        r=cache.D_full[edge_permutation],
        edges=inverse[index[:, edge_permutation]],
        rad=radial[edge_permutation],
        env=cache.edge_env[edge_permutation],
        inv=cache.inv_sqrt_deg[permutation],
        keep=cache.edge_src_gate[edge_permutation],
    )
    _compare(
        actual.unsqueeze(-2),
        run(x)[permutation].unsqueeze(-2),
        "node_edge_permutation_action",
    )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize(
    "kind", ["ffn", "grid_ffn", "message", "interaction_unit", "interaction_block"]
)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_native_dpa4_combination_cuda_compile(kind, dtype):
    torch.compiler.reset()
    if kind in ("ffn", "grid_ffn"):
        reference = (
            _source("ffn")
            .EquivariantFFN(
                lmax=2,
                channels=3,
                hidden_channels=4,
                ffn_so3_grid=kind == "grid_ffn",
                grid_branch=2 if kind == "grid_ffn" else 0,
                mlp_bias=True,
                dtype=dtype,
                seed=None,
                trainable=True,
            )
            .cuda()
        )
        with torch.no_grad():
            reference.so3_linear_2.weight.normal_(std=0.2)
        target, _ = from_reference(reference)
        x = torch.randn(5, 9, 1, 3, dtype=dtype, device="cuda", requires_grad=True)

        def call(value):
            return target(value)
    else:
        options = dict(
            lmax=2,
            mmax=1,
            channels=3,
            n_focus=2,
            focus_dim=4,
            so2_layers=2,
            n_atten_head=2,
            atten_f_mix=True,
            atten_v_proj=True,
            atten_o_proj=True,
            so2_norm=True,
            mlp_bias=True,
            dtype=dtype,
            seed=None,
            trainable=True,
        )
        if kind == "message":
            reference = _source("so2").SO2Convolution(**options).cuda()
            with torch.no_grad():
                reference.post_focus_mix.weight.normal_(std=0.2)
        else:
            reference = (
                _source("block")
                .SeZMInteractionBlock(
                    **options,
                    ffn_neurons=4,
                    ffn_blocks=2,
                    ffn_activation_function="silu",
                    full_attn_res="dependent" if kind == "interaction_unit" else "none",
                    block_attn_res="dependent"
                    if kind == "interaction_block"
                    else "none",
                )
                .cuda()
            )
            with torch.no_grad():
                reference.so2_conv.post_focus_mix.weight.normal_(std=0.2)
                for ffn in reference.ffns:
                    ffn.so3_linear_2.weight.normal_(std=0.2)
        target, _ = from_reference(reference)
        index, cache = _edge_inputs(2, 3, dtype, "cuda")
        radial = torch.randn(8, 3, 3, dtype=dtype, device="cuda") * 0.3
        x = torch.randn(5, 9, 1, 3, dtype=dtype, device="cuda", requires_grad=True)

        def call(value):
            args = dict(
                envelope=cache.edge_env,
                inverse_degree=cache.inv_sqrt_deg,
                source_weight=cache.edge_src_gate,
            )
            if kind == "message":
                return target(
                    value.squeeze(-2), radial, index, cache.D_full, **args
                ).unsqueeze(-2)
            return target(
                value, radial, index, cache.D_full, history=[value * 0.4, value], **args
            )[0]

    compiled = torch.compile(call, fullgraph=True, dynamic=False)
    compiled(x)
    a, b = compiled(x), call(x)
    _compare(a, b, "compiled_forward")
    variables = (x, *[p for p in target.parameters() if p.requires_grad])
    ga = torch.autograd.grad(a.square().sum(), variables, allow_unused=True)
    gb = torch.autograd.grad(b.square().sum(), variables, allow_unused=True)
    _compare(ga[0], gb[0], "compiled_input_gradient")
    for parameter, left, right in zip(variables[1:], ga[1:], gb[1:]):
        left = torch.zeros_like(parameter) if left is None else left
        right = torch.zeros_like(parameter) if right is None else right
        metric = compare_tensor(
            left,
            right,
            representation_axes=tuple(range(left.ndim)),
            name="compiled_parameter_gradient",
            atol=1e-10 if dtype == torch.float64 else 1e-5,
            rtol=1e-8 if dtype == torch.float64 else 1e-4,
        )
        _METRICS.append(
            dict(
                name="compiled_parameter_gradient",
                dtype=str(dtype),
                worst_l2=metric.worst_l2,
                reference_norm=metric.reference_norm,
            )
        )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("history", ["none", "unit", "block"])
def test_interaction_checkpoint_execution_and_fresh_state(history, dtype, device):
    reference = (
        _source("block")
        .SeZMInteractionBlock(
            lmax=2,
            mmax=1,
            channels=3,
            n_focus=2,
            focus_dim=4,
            so2_layers=2,
            n_atten_head=2,
            ffn_blocks=2,
            ffn_neurons=4,
            ffn_activation_function="silu",
            full_attn_res="dependent" if history == "unit" else "none",
            block_attn_res="dependent" if history == "block" else "none",
            layer_scale=True,
            mlp_bias=True,
            dtype=dtype,
            seed=None,
            trainable=True,
        )
        .to(device)
    )
    with torch.no_grad():
        reference.so2_conv.post_focus_mix.weight.normal_(std=0.2)
        for ffn in reference.ffns:
            ffn.so3_linear_2.weight.normal_(std=0.2)
    target, conversion = from_reference(reference)
    index, cache = _edge_inputs(2, 3, dtype, device)
    radial = torch.randn(8, 3, 3, dtype=dtype, device=device) * 0.3

    def rc(module, value):
        return module(
            value,
            cache,
            radial,
            unit_history=None if history == "none" else [value * 0.4, value],
        )[0]

    def tc(module, value):
        return module(
            value,
            radial,
            index,
            cache.D_full,
            envelope=cache.edge_env,
            inverse_degree=cache.inv_sqrt_deg,
            source_weight=cache.edge_src_gate,
            history=None if history == "none" else [value * 0.4, value],
        )[0]

    x = torch.randn(5, 9, 1, 3, dtype=dtype, device=device) * 0.3
    target.checkpoint = "units"
    _check(reference, target, conversion, x, rc, tc)
    state = copy.deepcopy(target.state_dict())
    fresh, _ = from_reference(reference)
    fresh.load_state_dict(state)
    _compare(tc(fresh, x), tc(target, x), "fresh_interaction_checkpoint")
    # Native module moves retain the declared computation policy; use the same
    # construction configuration on both sides, not a stale moved source dtype.
    moved = target.cpu().double()
    restored, _ = from_reference(reference)
    restored = restored.cpu().double()
    restored.load_state_dict(moved.state_dict())
    value = x.cpu().double()
    graph = index.cpu()
    R = cache.D_full.cpu().double()
    r = radial.cpu().double()
    args = dict(
        envelope=cache.edge_env.cpu().double(),
        inverse_degree=cache.inv_sqrt_deg.cpu().double(),
        source_weight=cache.edge_src_gate.cpu().double(),
        history=None if history == "none" else [value * 0.4, value],
    )
    _compare(
        moved(value, r, graph, R, **args)[0],
        restored(value, r, graph, R, **args)[0],
        "native_dtype_move_state",
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "problem", ["activation", "focus", "bias", "history", "extra_parameter"]
)
def test_dpa4_semantic_and_unknown_parameter_rejection_is_atomic(problem):
    from equitorch.convert.models.dpa4 import convert_weights
    from equitorch.convert import ConversionError

    reference = (
        _source("activation")
        .GatedActivation(
            lmax=2,
            channels=3,
            n_focus=2,
            layout="ndfc",
            dtype=torch.float64,
            trainable=True,
            mlp_bias=True,
        )
        .cpu()
    )
    target, _ = from_reference(reference)
    if problem == "activation":
        target.scalar_activation.activation = torch.nn.Tanh()
    elif problem == "focus":
        target.num_focus = 3
    elif problem == "bias":
        target.gate_generator.bias = None
    elif problem == "history":
        reference.expand_index = reference.expand_index.roll(1)
    else:
        reference.register_parameter(
            "unmapped", torch.nn.Parameter(torch.ones(2, 3, dtype=torch.float64))
        )
    before = {name: value.clone() for name, value in target.state_dict().items()}
    with pytest.raises(ConversionError):
        convert_weights(reference, target)
    for name, value in target.state_dict().items():
        assert torch.equal(value, before[name])
