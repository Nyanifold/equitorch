"""Shared stochastic contracts helpers.

Kept separate from test modules so callers share state without importing tests.
"""

import torch
from equitorch.convert.models.equiformer_v3 import (
    convert_attention,
    convert_ffn,
    convert_transformer,
)
from equitorch.tests.utils.metrics import _compare, _METRICS


def _pair(
    dtype,
    device,
    *,
    activation="gate",
    grid=False,
    hidden=6,
    alpha_drop=0.2,
    radial_degree=True,
    add_merge=False,
):
    from equitorch.tests.utils.equiformer_v3 import REF, default_dtype
    from equitorch.nn.models.equiformer_v3 import TransBlockV3

    args = dict(
        num_in_channels=4,
        attn_hidden_channels=4,
        num_heads=2,
        attn_alpha_channels=2,
        attn_value_channels=2,
        ffn_hidden_channels=hidden,
        num_out_channels=3,
        lmax=2,
        mmax=1,
        attn_grid_resolution_list=[8, 8],
        ffn_grid_resolution_list=[8, 8],
        max_num_elements=10,
        edge_channels_list=[3, 4, 4],
        use_atom_edge_embedding=False,
        attn_activation=activation,
        ffn_activation=activation,
        use_grid_mlp=grid,
        use_rad_l_parametrization=radial_degree,
        use_add_merge=add_merge,
        alpha_drop=alpha_drop,
        attn_mask_rate=0.15,
        attn_weights_drop=0.1,
        value_drop=0.25,
        drop_path_rate=0.2,
        proj_drop=0.15,
        ffn_drop=0.2,
        softcap=1.7,
        attn_eps=0.03,
        norm_type="sep_layer_norm",
    )
    with default_dtype(dtype):
        rotation = REF["so3"].SO3Rotation(2, 1).to(device)
        source = (
            REF["transformer_block"]
            .TransBlockV3(**args, so3_rotation=rotation)
            .to(device)
            .train()
        )
        target = TransBlockV3(**args).to(device).train()
    return source, target, rotation


def verify_actual_nonzero_dropout_residual_transformer(
    activation, grid, dtype, device, radial_degree=True, add_merge=False
):
    from equitorch.tests.utils.equiformer_v3 import REF, default_dtype
    from equitorch.convert.base.verification import parameter_gradient_check

    torch.manual_seed(918)
    source, target, rotation = _pair(
        dtype,
        device,
        activation=activation,
        grid=grid,
        radial_degree=radial_degree,
        add_merge=add_merge,
    )
    conversion = convert_transformer(source, target)
    assert conversion.complete
    edge = torch.tensor(
        [[0, 1, 0, 1, 2, 3, 2, 3], [1, 0, 1, 0, 3, 2, 3, 2]], device=device
    )
    batch = torch.tensor([0, 0, 1, 1], device=device)
    z = torch.tensor([1, 6, 1, 8], device=device)
    radial = torch.randn(8, 3, dtype=dtype, device=device)
    vector = torch.randn(8, 3, dtype=dtype, device=device)
    envelope = torch.linspace(0.4, 1.0, 8, dtype=dtype, device=device)[:, None]
    with default_dtype(dtype):
        rotation.set_wigner(REF["edge_rot_mat"].init_edge_rot_mat(vector))
    inverse_order = torch.argsort(target.ga.align.perm)
    wigner = rotation.wigner.index_select(1, inverse_order)
    inverse = rotation.wigner_inv.index_select(2, inverse_order)

    def rc(module, value):
        return module(
            value,
            z[edge[0]],
            z[edge[1]],
            radial,
            edge,
            edge_envelope_weight=envelope,
            batch=batch,
        )

    def tc(module, value):
        return module(
            value,
            z[edge[0]],
            z[edge[1]],
            radial,
            edge,
            wigner,
            inverse,
            edge_envelope_weight=envelope,
            batch=batch,
            num_graphs=2,
        )

    rng_devices = [torch.cuda.current_device()] if device == "cuda" else []

    def seeded(call, module, value):
        with torch.random.fork_rng(devices=rng_devices):
            torch.manual_seed(330)
            result = call(module, value)
            return (
                result,
                torch.get_rng_state().clone(),
                torch.cuda.get_rng_state().clone() if device == "cuda" else None,
            )

    x = (torch.randn(4, 9, 4, dtype=dtype, device=device) * 0.3).requires_grad_(True)
    a, ca, da = seeded(rc, source, x)
    b, cb, db = seeded(tc, target, x)
    assert torch.equal(ca, cb)
    if device == "cuda":
        assert torch.equal(da, db)
    _compare(a, b, "actual training residual output", representation_axes=(-2,))
    probe = torch.randn_like(a)

    def loss(value):
        return 0.2 * (value * probe).sum().sin() + value.square().sum()

    ga = torch.autograd.grad(loss(a), x, create_graph=True)[0]
    gb = torch.autograd.grad(loss(b), x, create_graph=True)[0]
    _compare(ga, gb, "training residual input gradient", representation_axes=(-2,))
    for _ in range(3):
        direction = torch.randn_like(x)
        ha = torch.autograd.grad((ga * direction).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), x, retain_graph=True)[0]
        assert ha.norm() > 1e-4
        _compare(
            ha,
            hb,
            "training residual input HVP",
            second=True,
            representation_axes=(-2,),
        )
    metrics = parameter_gradient_check(
        conversion,
        source,
        target,
        variable=x,
        reference_objective=lambda m, v: loss(seeded(rc, m, v)[0]),
        target_objective=lambda m, v: loss(seeded(tc, m, v)[0]),
        parameter_hvp_projections=3,
    )()
    _METRICS.extend(
        dict(
            name=k,
            dtype=str(dtype),
            worst_l2=m.worst_l2,
            reference_norm=m.reference_norm,
        )
        for k, m in metrics.items()
    )
    # Public component converters consume the same actual runtime contracts.
    assert convert_attention(source.ga, target.ga).complete
    assert convert_ffn(source.ffn, target.ffn).complete
