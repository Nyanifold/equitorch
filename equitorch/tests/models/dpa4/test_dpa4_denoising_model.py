"""Actual current DeNS model, normalization, dual-head state and compilation.

Positions and force inputs are Cartesian vectors, while types/masks/auxiliary
conditions are invariant. The required physical contract has invariant energies
and vector clean/denoising forces. Complete-model conversion aligns the input and
output conventions with the backbone. Reference comparisons explicitly apply
the matching convention maps. The raw source counterexample remains a strict
xfail. Public geometry is detached; auxiliary AD remains.
Force-input derivatives cannot be compared to the source's broken in-place
Legendre AD and are verified independently at the shared primitive layer.
Parameter coordinates include both heads, even when one is inactive.
"""

import copy
import pytest
import torch

from equitorch.convert.models.dpa4 import from_reference, convert_weights, convert_denoising_inputs
from equitorch.convert.models.dpa4 import (
    to_reference_denoising_inputs, from_reference_denoising_outputs,
)
from equitorch.convert.base.report import ConversionError
from equitorch.convert.base.verification import parameter_gradient_check, VerificationError
from equitorch.nn import DenoisingReadout
from equitorch.nn.low_rank import merge_low_rank
from equitorch.tests.utils.dpa4_energy_model_helpers import (
    _model as _energy_model,
    _inputs as _energy_inputs,
    _source_call,
    _compare_outputs,
)
from equitorch.tests.utils.metrics import _compare, _METRICS, _source, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

from equitorch.tests.utils.dpa4_denoising_model_helpers import (
    _model as _model,
    _inputs as _inputs,
    _raw_source_dens as _raw_source_dens,
    _source_dens as _source_dens,
    _OUTPUTS as _OUTPUTS,
)

dtype, device = symmetry.dtype, symmetry.device


def _compare_dens(source, native, dtype):
    for sk, tk, vector in _OUTPUTS:
        a, b = source[sk], native[tk].reshape(source[sk].shape)
        assert a.dtype == b.dtype, (sk, a.dtype, b.dtype)
        _compare(
            a.to(dtype),
            b.to(dtype),
            "DeNS " + tk,
            representation_axes=(-1,) if vector else (),
        )
    assert source["mask"].dtype == native["atom_mask"].dtype
    assert torch.equal(source["mask"].reshape(-1), native["atom_mask"])


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize(
    "config",
    [
        {},
        {"images": True},
        {"empty": True},
        {"width": 6},
        {"condition": True},
        pytest.param(
            {"exclude": True},
            marks=pytest.mark.xfail(
                strict=True,
                raises=RuntimeError,
                reason="Source DeNS stats multiplies bool atom_mask in-place by int exclusion mask",
            ),
        ),
        {"optional": True},
    ],
)
def test_actual_complete_denoising_model(config, dtype, device):
    source = _model(
        dtype,
        device,
        **{k: v for k, v in config.items() if k in ("condition", "exclude")},
    )
    native, report = from_reference(source)
    inputs = _inputs(
        dtype,
        device,
        **{k: v for k, v in config.items() if k in ("images", "empty", "width")},
    )
    if config.get("optional"):
        inputs.pop("force_input")
        inputs.pop("noise_mask")
    graph = convert_denoising_inputs(source, **inputs)
    expected, actual = _source_dens(source, inputs), native(graph)
    _compare_dens(expected, actual, dtype)
    assert report.complete
    # A noisy target must not change the public physical clean-force branch.
    _compare(
        actual["forces"].to(dtype),
        (actual["normalized_clean_forces"] * 3.7).to(actual["forces"].dtype).to(dtype),
        "clean public force",
        representation_axes=(-1,),
    )
    if inputs.get("noise_mask") is not None:
        mask = inputs["noise_mask"].flatten()[:, None]
        assert torch.equal(
            actual["normalized_forces"],
            torch.where(
                mask,
                actual["normalized_denoising_forces"],
                actual["normalized_clean_forces"],
            ),
        )
    # No new parameters are made when switching between configured branches.
    identities = {name: id(p) for name, p in native.named_parameters()}
    native.set_active_mode("ener")
    native.set_active_mode("dens")
    assert identities == {name: id(p) for name, p in native.named_parameters()}


@pytest.mark.model
@pytest.mark.parity
def test_native_neighbor_adapter_matches_current_source(dtype, device):
    source = _model(dtype, device)
    for images, width, empty in ((False, 3, False), (True, 6, False), (False, 3, True)):
        inputs = _inputs(dtype, device, images=images, width=width, empty=empty)
        coord = inputs["extended_coord"].to(source.global_pt_float_precision)
        nlist = source.format_nlist(coord, inputs["extended_atype"], inputs["nlist"])
        edges, vectors, keep, _ = source.build_edge_list_from_nlist(
            extended_coord=coord, nlist=nlist, mapping=inputs["mapping"]
        )
        actual = convert_denoising_inputs(source, **inputs)
        assert torch.equal(edges, actual["edge_index"])
        assert torch.equal(keep, actual["edge_mask"])
        assert torch.equal(-vectors, actual["edge_vectors"])


@pytest.mark.model
@pytest.mark.parity
def test_denoising_statistics_match_source_and_roundtrip(dtype, device):
    source = _model(dtype, device).atomic_model
    types = torch.tensor([[0, 1, 0], [1, 0, 1]], device=device)
    types[0, 0] = -1
    batch = torch.arange(2, device=device).repeat_interleave(3)
    native = DenoisingReadout(
        source.out_std[0], source.dens_force_rmsd, reduction_dtype=torch.float64
    ).to(device)
    bias, keep = source.out_bias[0], torch.ones(2, dtype=torch.bool, device=device)
    graph_energy = torch.randn(2, 1, device=device, dtype=dtype)
    expected = source.norm_dens_energy(graph_energy, types)
    actual = native.normalize_energy(
        graph_energy[:, 0], types.flatten(), batch, 2, type_bias=bias, type_keep=keep
    )
    _compare(
        expected[:, 0],
        actual,
        "global type-zero energy normalization",
        representation_axes=(),
    )
    restored = native.denormalize_energy(
        actual, types.flatten(), batch, 2, type_bias=bias, type_keep=keep
    )
    _compare(
        graph_energy[:, 0], restored, "energy target roundtrip", representation_axes=()
    )
    force = torch.randn(6, 3, device=device, dtype=dtype)
    _compare(
        source.norm_dens_force(force),
        native.normalize_force(force),
        "force target norm",
        representation_axes=(-1,),
    )
    _compare(
        force,
        native.denormalize_force(native.normalize_force(force)),
        "force target roundtrip",
        representation_axes=(-1,),
    )
    raw = dict(
        energy=torch.randn(2, 3, 1, device=device, dtype=dtype),
        clean_dforce=force.reshape(2, 3, 3),
        denoising_dforce=force.flip(0).reshape(2, 3, 3),
    )
    mask = types == 0
    expected = source.apply_out_stat_dens(
        raw, types, noise_mask=mask, energy_redu_dtype=torch.float64
    )
    actual = native(
        raw["energy"].reshape(6, 1),
        force,
        raw["denoising_dforce"].reshape(6, 3),
        types.flatten(),
        batch,
        2,
        mask=mask.flatten(),
        type_bias=bias,
        type_keep=keep,
    )
    _compare_dens(expected, actual, dtype)


@pytest.mark.model
@pytest.mark.parity
def test_both_fitting_heads_survive_conversion_mode_and_state(dtype, device):
    source = _model(dtype, device)
    source.set_active_mode("ener")
    native, report = from_reference(source)
    assert report.complete and native.denoising is not None
    inputs = _energy_inputs(dtype, device)
    from equitorch.convert.models.dpa4 import convert_model_inputs

    _compare_outputs(
        _source_call(source, inputs),
        native(convert_model_inputs(source, **inputs)),
        dtype,
    )
    source.set_active_mode("dens")
    native.set_active_mode("dens")
    dens_inputs = _inputs(dtype, device)
    graph = convert_denoising_inputs(source, **dens_inputs)
    before = native(graph)
    clone = copy.deepcopy(native)
    with torch.no_grad():
        for value in clone.state_dict().values():
            value.zero_()
    clone.load_state_dict(native.state_dict())
    _compare_dens(_source_dens(source, dens_inputs), clone(graph), dtype)
    for _, key, vector in _OUTPUTS:
        _compare(
            before[key].to(dtype),
            clone(graph)[key].to(dtype),
            "native state " + key,
            representation_axes=(-1,) if vector else (),
        )
    assert dict(native.fitting.named_parameters()).keys()
    assert dict(native.denoising.named_parameters()).keys()
    source.set_active_mode("ener")
    snapshot = {k: v.clone() for k, v in native.state_dict().items()}
    with pytest.raises(ConversionError, match="mode"):
        convert_weights(source, native)
    assert all(torch.equal(snapshot[k], v) for k, v in native.state_dict().items())


@pytest.mark.model
@pytest.mark.parity
def test_full_denoising_parameter_derivatives_and_geometry_boundary(dtype, device):
    source = _model(dtype, device, condition=True)
    native, report = from_reference(source)
    inputs = _inputs(dtype, device)
    coord = inputs["extended_coord"].detach().requires_grad_(True)
    inputs["extended_coord"] = coord
    graph = convert_denoising_inputs(source, **inputs)
    for energy in (
        _source_dens(source, inputs)["energy_redu"],
        native(graph)["total_energy"],
    ):
        assert torch.autograd.grad(energy.sum(), coord, allow_unused=True)[0] is None

    def loss(result, source_result=False):
        energy = result["energy_redu"] if source_result else result["total_energy"]
        force = result["dforce_norm"] if source_result else result["normalized_forces"]
        return energy.to(dtype).square().sum() / 2 + force.to(dtype).square().sum() / 6

    checked = parameter_gradient_check(
        report,
        source,
        native,
        variable=inputs["fparam"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: loss(
            _source_dens(m, dict(inputs, fparam=x)), True
        ),
        target_objective=lambda m, x: loss(m(dict(graph, frame_parameters=x))),
    )()
    assert checked
    for name, metric in checked.items():
        _METRICS.append(
            dict(
                name="DeNS " + name,
                dtype=str(dtype),
                worst_l2=metric.worst_l2,
                reference_norm=metric.reference_norm,
            )
        )
    a = inputs["fparam"].detach().requires_grad_(True)
    b = a.detach().clone().requires_grad_(True)
    ga = torch.autograd.grad(
        loss(_source_dens(source, dict(inputs, fparam=a)), True), a, create_graph=True
    )[0]
    gb = torch.autograd.grad(
        loss(native(dict(graph, frame_parameters=b))), b, create_graph=True
    )[0]
    _compare(ga, gb, "DeNS frame gradient", representation_axes=())
    for _ in range(3):
        direction = torch.randn_like(a)
        ha = torch.autograd.grad((ga * direction).sum(), a, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), b, retain_graph=True)[0]
        _compare(ha, hb, "DeNS frame HVP", second=True, representation_axes=())


@pytest.mark.model
@pytest.mark.parity
def test_native_excluded_atoms_apply_mask_after_fitting(dtype, device):
    source = _model(dtype, device, exclude=True)
    native, report = from_reference(source)
    graph = convert_denoising_inputs(source, **_inputs(dtype, device))
    actual = native(graph)
    excluded = graph["atom_types"] == 1
    for key in (
        "atomic_energy",
        "forces",
        "normalized_atomic_energy",
        "normalized_forces",
        "normalized_clean_forces",
        "normalized_denoising_forces",
    ):
        assert torch.count_nonzero(actual[key][excluded]) == 0
    assert torch.linalg.vector_norm(actual["forces"][~excluded]) > 0
    assert report.complete


@pytest.mark.model
@pytest.mark.parity
def test_actual_source_l1_basis_conflict(dtype, device):
    source = _model(dtype, device)
    R = symmetry.rotation_matrix(dtype, device)
    axis = torch.tensor([2.0, -3.0, 5.0], device=device, dtype=dtype)
    axis = axis / torch.linalg.vector_norm(axis)
    angle = axis.new_tensor(0.731 / 2)
    q = torch.cat((angle.cos()[None], angle.sin() * axis))
    action = source.atomic_model.descriptor.wigner_calc(q[None])[0][0, 1:4, 1:4]
    backbone_basis = q.new_tensor([[0, 1, 0], [0, 0, 1], [-1, 0, 0]])
    head_basis = q.new_tensor([[0, -1, 0], [0, 0, 1], [-1, 0, 0]])
    _compare(
        action,
        backbone_basis @ R @ backbone_basis.T,
        "actual Source l1 Wigner basis",
        representation_axes=(-2, -1),
    )
    assert torch.linalg.vector_norm(action - head_basis @ R @ head_basis.T) > 1
    embedding = (
        _source("dens")
        .ForceEmbedding(
            lmax=1,
            channels=1,
            precision="float64" if dtype == torch.float64 else "float32",
        )
        .to(device)
    )
    with torch.no_grad():
        embedding.proj.weight.fill_(1)
        embedding.proj.bias.zero_()
    forces = torch.tensor([[0.5, -0.3, 0.8]], device=device, dtype=dtype)
    expected = forces @ head_basis.T / (4 * torch.pi) ** 0.5
    _compare(
        embedding(forces)[:, 1:4, 0, 0],
        expected,
        "actual Source l1 embedding basis",
        representation_axes=(-1,),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.xfail(
    strict=True,
    raises=VerificationError,
    reason="Original source vector readout fails Cartesian covariance even without force seed",
)
def test_original_source_vector_rotation_contract_pending(dtype, device):
    source = _model(dtype, device)
    inputs = _inputs(dtype, device)
    inputs["noise_mask"].zero_()
    R = symmetry.rotation_matrix(dtype, device)
    a = _raw_source_dens(source, inputs)
    rotated = dict(
        inputs,
        extended_coord=inputs["extended_coord"] @ R.T,
        force_input=inputs["force_input"] @ R.T,
    )
    b = _raw_source_dens(source, rotated)
    _compare(
        a["energy"].to(dtype),
        b["energy"].to(dtype),
        "original unseeded scalar rotation",
        representation_axes=(),
    )
    difference = b["dforce"].to(dtype) - a["dforce"].to(dtype) @ R.T
    _METRICS.append(
        dict(
            name="known_source_vector_rotation_defect",
            dtype=str(dtype),
            worst_l2=float(torch.linalg.vector_norm(difference, dim=-1).max()),
            reference_norm=float(torch.linalg.vector_norm(a["dforce"], dim=-1).max()),
        )
    )
    _compare(
        (a["dforce"].to(dtype) @ R.T),
        b["dforce"].to(dtype),
        "original unseeded Cartesian rotation",
        representation_axes=(-1,),
    )


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("rotation", [False, True])
def test_complete_denoising_group_actions(rotation, dtype, device):
    source = _model(dtype, device)
    native, _ = from_reference(source)
    inputs = _inputs(dtype, device)
    base = native(convert_denoising_inputs(source, **inputs))
    if rotation:
        R = symmetry.rotation_matrix(dtype, device)
        rotated = dict(
            inputs,
            extended_coord=inputs["extended_coord"] @ R.T + 0.7,
            force_input=inputs["force_input"] @ R.T,
        )
        actual = native(convert_denoising_inputs(source, **rotated))
        _compare_dens(_source_dens(source, rotated), actual, dtype)
        for _, key, vector in _OUTPUTS:
            expected = base[key] @ R.T.to(base[key]) if vector else base[key]
            _compare(
                expected.to(dtype),
                actual[key].to(dtype),
                "DeNS rotation " + key,
                representation_axes=(-1,) if vector else (),
            )
        return
    perm = torch.tensor([2, 0, 1], device=device)
    inverse = perm.argsort()
    neighbors = inputs["nlist"][:, perm]
    neighbors = torch.where(neighbors >= 0, inverse[neighbors.clamp_min(0)], neighbors)
    permuted = dict(
        inputs,
        extended_coord=inputs["extended_coord"][:, perm],
        extended_atype=inputs["extended_atype"][:, perm],
        nlist=neighbors,
        mapping=None,
        force_input=inputs["force_input"][:, perm],
        noise_mask=inputs["noise_mask"][:, perm],
        aparam=inputs["aparam"][:, perm],
    )
    actual = native(convert_denoising_inputs(source, **permuted))
    for _, key, vector in _OUTPUTS:
        expected = (
            base[key].reshape(2, 3, -1)[:, perm].reshape_as(base[key])
            if base[key].shape[0] == 6
            else base[key]
        )
        _compare(
            expected.to(dtype),
            actual[key].to(dtype),
            "DeNS node permutation " + key,
            representation_axes=(-1,) if vector else (),
        )


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
@pytest.mark.cuda
def test_complete_denoising_native_inductor(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source = _model(dtype, "cuda", condition=True)
    native, _ = from_reference(source)
    inputs = _inputs(dtype, "cuda")
    graph = convert_denoising_inputs(source, **inputs)
    eager = native(graph)

    def loss(ret):
        return (
            ret["total_energy"].to(dtype).square().sum() / 2
            + ret["normalized_forces"].to(dtype).square().sum() / 6
        )

    params = tuple(p for p in native.parameters() if p.requires_grad)
    ga = torch.autograd.grad(loss(eager), params, allow_unused=True)
    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    native.compile_denoising(dynamic=False)
    actual = native(graph)
    assert counters["stats"]["unique_graphs"] > before
    _compare_dens(_source_dens(source, inputs), actual, dtype)
    gb = torch.autograd.grad(loss(actual), params, allow_unused=True)
    nonzero = 0
    for a, b in zip(ga, gb):
        if a is None:
            assert b is None
        else:
            assert b is not None
            _compare(
                a.to(dtype),
                b.to(dtype),
                "compiled DeNS parameter gradient",
                second=True,
                representation_axes=tuple(range(a.ndim)),
            )
            nonzero += int(torch.linalg.vector_norm(a.detach()) > 0)
    assert nonzero > 10
    assert native._compiled_denoising is not None
    clone = copy.deepcopy(native)
    assert clone._compiled_denoising is None
    native.to(dtype=dtype)
    assert native._compiled_denoising is None


@pytest.mark.model
@pytest.mark.parity
def test_denoising_rejects_analytical_bridge_and_absent_branch(dtype, device):
    energy = _energy_model(dtype, device)
    native, _ = from_reference(energy)
    with pytest.raises(ValueError, match="No denoising"):
        native.set_active_mode("dens")
    source = _model(dtype, device, bridge=True)
    native, report = from_reference(source)
    assert report.complete
    with pytest.raises(NotImplementedError, match="bridging"):
        _source_dens(source, _inputs(dtype, device))
    with pytest.raises(NotImplementedError, match="bridging"):
        native(convert_denoising_inputs(source, **_inputs(dtype, device)))


@pytest.mark.model
@pytest.mark.compile
@pytest.mark.parity
def test_denoising_lora_both_heads_gradients_and_merge(dtype, device):
    source = _model(dtype, device, condition=True)
    _source("lora").apply_lora_to_sezm(source, rank=2, alpha=1.3)
    source.to(device)
    with torch.no_grad():
        for name, p in source.named_parameters():
            if any(part in name for part in (".B_by_l", ".B_m0", ".B_m.")):
                p.normal_(std=0.05)
    native, report = from_reference(source)
    inputs = _inputs(dtype, device)
    graph = convert_denoising_inputs(source, **inputs)
    _compare_dens(_source_dens(source, inputs), native(graph), dtype)

    def loss(ret, reference=False):
        force = ret["dforce_norm"] if reference else ret["normalized_forces"]
        energy = ret["energy_redu"] if reference else ret["total_energy"]
        return force.to(dtype).square().sum() / 6 + energy.to(dtype).square().sum() / 2

    metrics = parameter_gradient_check(
        report,
        source,
        native,
        variable=inputs["fparam"],
        parameter_hvp_projections=3,
        reference_objective=lambda m, x: loss(
            _source_dens(m, dict(inputs, fparam=x)), True
        ),
        target_objective=lambda m, x: loss(m(dict(graph, frame_parameters=x))),
    )()
    for name, value in metrics.items():
        _METRICS.append(
            dict(
                name="DeNS LoRA " + name,
                dtype=str(dtype),
                worst_l2=value.worst_l2,
                reference_norm=value.reference_norm,
            )
        )
    native.compile_denoising()
    merged = merge_low_rank(native)
    assert merged._compiled_denoising is None
    assert native._compiled_denoising is not None
    _compare_dens(_source_dens(source, inputs), merged(graph), dtype)
    assert merged.denoising is not None and merged.fitting is not None


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("periodic", [False, True])
@pytest.mark.parametrize("mixed_precision", [False, True])
def test_actual_denoising_public_forward(periodic, mixed_precision, dtype, device):
    source = _model(dtype, device, condition=True)
    native, _ = from_reference(source)
    inputs = _inputs(dtype, device)
    pos, types = inputs["extended_coord"], inputs["extended_atype"]
    if mixed_precision:
        pos = pos.to(torch.float32 if dtype == torch.float64 else torch.float64)
    box = (
        pos.new_tensor([[5.0, 0.1, 0.0], [0.0, 5.5, 0.2], [0.0, 0.0, 6.0]])
        .reshape(1, 9)
        .expand(2, 9)
        if periodic
        else None
    )
    reference_inputs = to_reference_denoising_inputs(inputs)
    public = source(
        pos,
        types,
        box=box,
        fparam=inputs["fparam"],
        aparam=inputs["aparam"],
        force_input=reference_inputs["force_input"],
        noise_mask=inputs["noise_mask"],
    )
    coords, atom_types, nlist, mapping = source.build_extended_neighbor_list(
        pos.to(source.global_pt_float_precision),
        types,
        None if box is None else box.to(source.global_pt_float_precision),
    )
    graph = convert_denoising_inputs(
        source,
        extended_coord=coords,
        extended_atype=atom_types,
        nlist=nlist,
        mapping=mapping,
        force_input=inputs["force_input"],
        noise_mask=inputs["noise_mask"],
        fparam=inputs["fparam"],
        aparam=inputs["aparam"],
        input_dtype=pos.dtype,
    )
    expected = dict(
        energy=public["atom_energy"],
        energy_redu=public["energy"],
        dforce=public["force"],
        energy_norm=public["energy_norm"],
        atom_energy_norm=public["atom_energy_norm"],
        dforce_norm=public["force_norm"],
        clean_dforce_norm=public["clean_force_norm"],
        denoising_dforce_norm=public["denoising_force_norm"],
        mask=public["mask"],
    )
    _compare_dens(from_reference_denoising_outputs(expected), native(graph), dtype)


@pytest.mark.model
@pytest.mark.parity
def test_denoising_conversion_checks_cartesian_convention(dtype, device):
    source = _model(dtype, device)
    native, report = from_reference(source)
    assert report.complete
    for name in ("force_embedding", "clean", "denoising"):
        child = getattr(native.denoising, name)
        assert torch.equal(
            child.cartesian_signs, child.cartesian_signs.new_tensor([1, -1, 1])
        )
        with torch.no_grad():
            child.cartesian_signs[1] = 1
        with pytest.raises(ConversionError, match="Cartesian convention"):
            convert_weights(source, native)
        with torch.no_grad():
            child.cartesian_signs[1] = -1


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("flattened", [False, True])
def test_denoising_reference_convention_roundtrip(flattened, dtype, device):
    forces = torch.randn(2, 3, 3, device=device, dtype=dtype, requires_grad=True)
    value = forces.flatten(1) if flattened else forces
    inputs = dict(force_input=value, noise_mask=None)
    aligned = to_reference_denoising_inputs(inputs)
    assert aligned is not inputs and inputs["force_input"] is value
    assert torch.equal(to_reference_denoising_inputs(aligned)["force_input"], value)
    result = from_reference_denoising_outputs(
        dict(dforce=aligned["force_input"].reshape_as(forces))
    )
    assert torch.equal(result["dforce"], forces)
    gradient = torch.autograd.grad(result["dforce"].square().sum(), forces)[0]
    assert torch.equal(gradient, 2 * forces)
    assert to_reference_denoising_inputs({}) == {}
    with pytest.raises(ValueError, match="force inputs"):
        to_reference_denoising_inputs(dict(force_input=forces[..., :2]))
