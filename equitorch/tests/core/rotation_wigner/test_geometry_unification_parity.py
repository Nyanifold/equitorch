"""Actual edge frame/gauge contracts and cached representation block actions.

Edge vectors and input gradients/HVPs are Cartesian. Random detached frames
carry no input AD; smooth frames do. For arbitrary feature probes the covector
is held in the same physical coefficient basis. Quaternion AD retains its full
four-dimensional norm, frame matrices both Cartesian indices, irreps their m
axis. Truncated inverse retains the declared scale and is not a true inverse.
"""

import copy
import pytest
import torch
from equitorch.nn.geometry import EdgeFrame, random_edge_frame
from equitorch.core.rotation import RotationBlockPlan
from equitorch.irreps import Irreps
from equitorch.core.wigner_d import WignerD
from equitorch.core.rotation import (
    build_edge_quaternion,
    _quaternion_multiply,
    _rectangular_from_flat,
)
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils.initialization import _initialization_rng  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _edges(dtype, device):
    return torch.tensor(
        [
            [0.3, 0.7, -0.5],
            [1.0, -0.2, 0.6],
            [1e-5, 1.0, -1e-5],
            [1e-5, -1.0, 1e-5],
            [0.2, -0.4, 1.3],
        ],
        dtype=dtype,
        device=device,
    )


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("generation", [2, 3])
def test_actual_random_detached_frame_rng(generation, dtype, device):
    from equitorch.tests.utils import equiformer_v2, equiformer_v3

    source = (equiformer_v2._REF if generation == 2 else equiformer_v3.REF)[
        "edge_rot_mat"
    ].init_edge_rot_mat
    x = _edges(dtype, device).requires_grad_(True)
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device == "cuda" else []
    ):
        torch.manual_seed(313)
        expected = source(x)
        cpu = torch.get_rng_state().clone()
        cuda = torch.cuda.get_rng_state().clone() if device == "cuda" else None
        torch.manual_seed(313)
        actual = random_edge_frame(x)
        assert torch.equal(cpu, torch.get_rng_state())
        if device == "cuda":
            assert torch.equal(cuda, torch.cuda.get_rng_state())
    _compare(
        expected, actual, "actual detached random frame", representation_axes=(-2, -1)
    )
    assert not actual.requires_grad and not expected.requires_grad
    unit = x / x.norm(dim=-1, keepdim=True)
    aligned = torch.einsum("nij,nj->ni", actual, unit)
    _compare(
        aligned,
        aligned.new_tensor([0, 1, 0]).expand_as(aligned),
        "random frame +Y alignment",
        representation_axes=(-1,),
    )


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("degree,order", [(0, 0), (2, 0), (2, 1), (3, 3)])
def test_actual_ev2_detached_wigner_actions(degree, order, dtype, device):
    from equitorch.tests.utils.equiformer_v2 import _REF, default_dtype

    x = _edges(dtype, device)
    reps = Irreps([(1, (ell, None)) for ell in range(degree + 1)])
    frame = EdgeFrame(
        reps,
        order,
        reference="sampled_cartesian",
        gradient_mode="detached",
        global_basis="cyclic",
    ).to(device=device, dtype=dtype)
    calc = WignerD(degree, irreps=reps).to(device=device, dtype=dtype)
    with torch.random.fork_rng(
        devices=[torch.cuda.current_device()] if device == "cuda" else []
    ):
        torch.manual_seed(513)
        matrix = _REF["edge_rot_mat"].init_edge_rot_mat(x)
        source = _REF["so3"].SO3_Rotation(degree).to(device)
        with default_dtype(dtype):
            source.set_wigner(matrix)
        torch.manual_seed(513)
        forward, inverse = frame(x, calc)
    features = torch.randn(5, (degree + 1) ** 2, 3, dtype=dtype, device=device)
    with default_dtype(dtype):
        expected = source.rotate(features, degree, order)
    _compare(
        expected,
        forward @ features,
        "actual Source detached rotate",
        representation_axes=(-2,),
    )
    local = torch.randn_like(expected)
    with default_dtype(dtype):
        restored = source.rotate_inv(local, degree, order)
    _compare(
        restored,
        inverse @ local,
        "actual Source detached inverse",
        representation_axes=(-2,),
    )
    assert not forward.requires_grad


@pytest.mark.parity
@pytest.mark.parametrize("degree,order", [(0, 0), (2, 0), (3, 1), (3, 3)])
def test_cached_rotation_pair_derivatives_and_move(degree, order, dtype, device):
    reps = Irreps([(1, (ell, None)) for ell in range(degree + 1)])
    calc = WignerD(degree, irreps=reps).to(device=device, dtype=dtype)
    plan = RotationBlockPlan(reps, order).to(device=device, dtype=dtype)
    q = torch.randn(4, 4, dtype=dtype, device=device, requires_grad=True)
    packed = calc(q)
    a, b = plan(packed)
    x = _rectangular_from_flat(reps, packed, order, False)
    y = _rectangular_from_flat(reps, packed, order, True)
    _compare(x, a, "planned forward", representation_axes=(-2, -1))
    _compare(y, b, "planned inverse", representation_axes=(-2, -1))
    if degree == 0:
        return
    left = torch.randn_like(x)
    right = torch.randn_like(y)
    ga = torch.autograd.grad(
        (a * left).sum() + (b * right).sum(), q, create_graph=True
    )[0]
    gb = torch.autograd.grad(
        (x * left).sum() + (y * right).sum(), q, create_graph=True
    )[0]
    _compare(ga, gb, "rotation plan quaternion gradient", representation_axes=(-1,))
    for _ in range(3):
        direction = torch.randn_like(q)
        ha = torch.autograd.grad((ga * direction).sum(), q, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * direction).sum(), q, retain_graph=True)[0]
        _compare(
            ha,
            hb,
            "rotation plan quaternion HVP",
            second=True,
            representation_axes=(-1,),
        )
    moved = copy.deepcopy(plan).to(dtype=torch.float32).to(dtype=dtype)
    aa, bb = moved(packed.detach())
    _compare(a, aa, "plan dtype roundtrip forward", representation_axes=(-2, -1))
    _compare(b, bb, "plan dtype roundtrip inverse", representation_axes=(-2, -1))
    assert not plan.state_dict()


@pytest.mark.parity
@pytest.mark.cuda
@pytest.mark.parametrize("roll", [False, True])
def test_smooth_frame_input_derivatives_and_rng(roll, dtype, device):
    reps = Irreps("1x0+1x1+1x2")
    frame = EdgeFrame(
        reps, 1, reference="smooth", roll_mode="uniform" if roll else "fixed"
    ).to(device=device, dtype=dtype)
    calc = WignerD(2, irreps=reps).to(device=device, dtype=dtype)
    x = _edges(dtype, device).requires_grad_(True)

    def evaluate(planned):
        with torch.random.fork_rng(
            devices=[torch.cuda.current_device()] if device == "cuda" else []
        ):
            torch.manual_seed(14)
            if planned:
                return frame(x, calc)
            q = build_edge_quaternion(x)
            if roll:
                angle = torch.rand(x.shape[0], dtype=dtype, device=device) * (
                    2 * torch.pi
                )
                z = torch.zeros_like(angle)
                q = _quaternion_multiply(
                    torch.stack((torch.cos(angle / 2), z, z, torch.sin(angle / 2)), 1),
                    q,
                )
            packed = calc(q)
            return _rectangular_from_flat(
                reps, packed, 1, False
            ), _rectangular_from_flat(reps, packed, 1, True)

    a, b = evaluate(True)
    c, d = evaluate(False)
    _compare(c, a, "smooth frame", representation_axes=(-2, -1))
    _compare(d, b, "smooth inverse", representation_axes=(-2, -1))
    probe = torch.randn_like(a)
    ga = torch.autograd.grad((a * probe).sum(), x, create_graph=True)[0]
    gb = torch.autograd.grad((c * probe).sum(), x, create_graph=True)[0]
    _compare(ga, gb, "smooth frame Cartesian gradient", representation_axes=(-1,))
    for _ in range(3):
        v = torch.randn_like(x)
        ha = torch.autograd.grad((ga * v).sum(), x, retain_graph=True)[0]
        hb = torch.autograd.grad((gb * v).sum(), x, retain_graph=True)[0]
        _compare(
            ha, hb, "smooth frame Cartesian HVP", second=True, representation_axes=(-1,)
        )


@pytest.mark.parity
@pytest.mark.parametrize("reference", ["smooth", "sampled_cartesian"])
def test_frame_uses_one_prebuilt_calculator(reference, dtype, device, monkeypatch):
    import equitorch.core.rotation as rotation

    reps = Irreps("1x0+1x1+1x2")
    frame = EdgeFrame(reps, 1, reference=reference).to(device=device, dtype=dtype)
    calc = WignerD(2, irreps=reps).to(device=device, dtype=dtype)
    calls = []
    hook = calc.register_forward_hook(lambda *args: calls.append(1))

    def forbidden(*args, **kwargs):
        raise AssertionError(
            "A new Wigner calculator was constructed inside frame.forward"
        )

    monkeypatch.setattr(rotation, "WignerD", forbidden)
    try:
        pair = frame(_edges(dtype, device), calc)
    finally:
        hook.remove()
    assert calls == [1] and pair[0].shape == (5, 7, 9)


@pytest.mark.parity
@pytest.mark.compile
@pytest.mark.cuda
def test_shared_frame_cuda_inductor(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    reps = Irreps("1x0+1x1+1x2")
    frame = EdgeFrame(reps, 1).to(device="cuda", dtype=dtype)
    calc = WignerD(2, irreps=reps).to(device="cuda", dtype=dtype)
    x = _edges(dtype, "cuda").detach().requires_grad_(True)
    probe = torch.randn(5, 7, 9, dtype=dtype, device="cuda")

    def compute(value):
        a, b = frame(value, calc)
        gradient = torch.func.grad(lambda v: (frame(v, calc)[0] * probe).sum())(value)
        return a, b, gradient

    torch._dynamo.reset()
    from torch._dynamo.utils import counters

    before = counters["stats"]["unique_graphs"]
    eager = compute(x)
    compiled = torch.compile(compute, fullgraph=True)(x)
    assert counters["stats"]["unique_graphs"] > before
    for index, (a, b) in enumerate(zip(eager, compiled)):
        _compare(
            a,
            b,
            "compiled cached frame",
            representation_axes=(-1,) if index == 2 else (-2, -1),
        )
    # Differentiate the materialized gradient: a real input Hessian action.
    direction = torch.randn_like(x)
    ha = torch.autograd.grad((eager[2] * direction).sum(), x)[0]
    hb = torch.autograd.grad((compiled[2] * direction).sum(), x)[0]
    _compare(
        ha,
        hb,
        "compiled cached frame Hessian action",
        second=True,
        representation_axes=(-1,),
    )


@pytest.mark.parity
def test_random_frame_zero_domain_rejected_without_stdout(capsys):
    with pytest.raises(RuntimeError, match="nonzero"):
        random_edge_frame(torch.zeros(1, 3))
    assert capsys.readouterr().out == ""
