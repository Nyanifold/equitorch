"""Model-wide invariant species indices, eager/compiled lookup and source AD.

Atomic numbers and type ids are invariant discrete labels: they have no input
gradient or Hessian. Node permutations transport their rows. GGNN's initial
features carry the declared O(3) irreps (only even scalars can be nonzero here).
Source weight derivatives and three HVPs are compared in full source parameter
coordinates with Frobenius norms. No source method or lookup is replaced.
"""

import copy
import importlib

import pytest
import torch
from e3nn import o3

from equitorch.data import SpeciesTable, validate_atomic_numbers, validate_type_indices
from equitorch.convert.modules.linear import LinearConversionPlan
from equitorch.convert.models.ggnn import map_linear
from equitorch.convert.base.session import ConversionSession
from equitorch.nn.models.ggnn import OneHotNodeEmbedding
from equitorch.tests.utils.metrics import _compare, _METRICS, _record_metrics  # noqa: F401
from equitorch.tests.utils.ggnn_layers_helpers import _ref_to_eqt
from equitorch.tests.utils import symmetry
from equitorch.tests.utils.ggnn import import_reference_equflash_v2

dtype, device = symmetry.dtype, symmetry.device


@pytest.fixture
def _isolated_compilation():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.contract
@pytest.mark.compile
def test_ggnn_onehot_without_scalar_output_preserves_module_dtype(
    dtype, device, _isolated_compilation
):
    import_reference_equflash_v2()
    source_class = importlib.import_module(
        "GGNN.model.EquFlashV2.nn.node_embedding"
    ).OneHotNodeEmbedding
    mapping = {8: 0, 1: 1}
    # Keep the actual source in fp32. Its zero map has no matrix parameters,
    # so it also provides a valid oracle for native dtype movement.
    source = source_class(2, o3.Irreps("1x0o+2x1o"), False, mapping).to(device)
    target = OneHotNodeEmbedding(2, "1x0o+2x1o", False, mapping).to(
        dtype=dtype, device=device
    )
    session = ConversionSession(source, target)
    with session.planning():
        map_linear(session, source.input_linear, target.input_linear)
    report = session.finish(
        source_constant=lambda name: "Source reachability mask"
        if name.endswith("output_mask") else None,
        target_constant=lambda name: None,
    )
    assert report.complete and tuple(target.parameters()) == ()
    compiled = torch.compile(target, fullgraph=True)
    for numbers in (
        torch.tensor([1, 8, 1, 8], dtype=torch.long, device=device),
        torch.empty(0, dtype=torch.long, device=device),
    ):
        expected = source({"atomic_numbers": numbers})
        for model in (target, compiled, copy.deepcopy(target)):
            output = model({"atom_types": target.species.encode(numbers)})
            assert output["x"].shape == (numbers.shape[0], 7)
            assert output["x"].dtype == dtype and output["x"].device == numbers.device
            assert torch.equal(output["x"], expected["x"].to(dtype))
            assert torch.equal(output["atom_types"], expected["atom_mapper"])


def _pair(dtype, device):
    import_reference_equflash_v2()
    cls = importlib.import_module(
        "GGNN.model.EquFlashV2.nn.node_embedding"
    ).OneHotNodeEmbedding
    # Deliberately neither sorted Z order nor order of first appearance.
    mapping = {8: 0, 1: 1, 6: 2}
    irreps = "4x0e+2x1o+3x2e"
    source = cls(3, o3.Irreps(irreps), False, mapping).to(dtype=dtype, device=device)
    target = OneHotNodeEmbedding(3, irreps, False, mapping).to(
        dtype=dtype, device=device
    )
    plan = LinearConversionPlan(source.input_linear, target.input_linear.linear)
    with torch.no_grad():
        target.input_linear.linear.weights.copy_(plan(source.input_linear.weight))
    return source, target, plan


@pytest.mark.contract
def test_onehot_retains_live_matrix_dtype_under_functional_replacement():
    target = OneHotNodeEmbedding(2, "3x0e", False, {1: 0, 8: 1}).float()
    weights = target.input_linear.linear.weights.double().detach().requires_grad_()
    data = {"atom_types": target.species.encode(torch.tensor([1, 8, 1]))}
    actual = torch.func.functional_call(
        target, {"input_linear.linear.weights": weights}, (dict(data),)
    )["x"]
    assert actual.dtype == torch.float64
    assert target.feature_anchor is None
    assert target.input_linear.linear.weights.dtype == torch.float32
    gradient = torch.autograd.grad(actual.square().sum(), weights, create_graph=True)[0]
    hvp = torch.autograd.grad(gradient.sum(), weights)[0]
    assert torch.isfinite(gradient).all() and torch.isfinite(hvp).all()


@pytest.mark.contract
def test_actual_ggnn_species_order_parameter_gradients_and_three_hvps(dtype, device):
    torch.manual_seed(186)
    source, target, plan = _pair(dtype, device)
    numbers = torch.tensor([6, 1, 8, 6, 8, 1], device=device, dtype=torch.int32)
    a = source({"atomic_numbers": numbers})
    b = target({"atom_types": target.species.encode(numbers)})
    assert torch.equal(a["atom_mapper"], b["atom_types"])
    assert torch.equal(b["atom_types"], SpeciesTable((8, 1, 6)).encode(numbers))
    _compare(
        _ref_to_eqt(a["x"], target.input_linear.irreps_out),
        b["x"],
        "actual species embedding",
        representation_axes=(-1,),
    )

    def outputs(weight, native):
        module = target if native else source
        state = (
            {"input_linear.linear.weights": plan(weight)}
            if native
            else {"input_linear.weight": weight}
        )
        return torch.func.functional_call(
            module, state, ({"atom_types": target.species.encode(numbers)} if native else {"atomic_numbers": numbers},)
        )["x"]

    def loss(weight, native):
        return (outputs(weight, native).square().sum() * 0.1).sin()

    weight = source.input_linear.weight.detach().clone().requires_grad_()
    ga, gb = [
        torch.autograd.grad(loss(weight, native), weight, create_graph=True)[0]
        for native in (False, True)
    ]
    _compare(ga, gb, "species source parameter gradient", representation_axes=(0,))
    for _ in range(3):
        direction = torch.randn_like(weight)
        ha, hb = [
            torch.autograd.grad((g * direction).sum(), weight, retain_graph=True)[0]
            for g in (ga, gb)
        ]
        _compare(
            ha,
            hb,
            "species source parameter HVP",
            second=True,
            representation_axes=(0,),
        )
    permutation = torch.tensor([5, 2, 0, 4, 1, 3], device=device)
    assert torch.equal(
        target({"atom_types": target.species.encode(numbers[permutation])})["x"], b["x"][permutation]
    )
    symmetry.assert_equivariant(
        b["x"],
        symmetry.rotate_features(b["x"], target.input_linear.irreps_out),
        atol=1e-10 if dtype == torch.float64 else 1e-5,
    )
    symmetry.assert_equivariant(
        b["x"],
        symmetry.rotate_features(b["x"], target.input_linear.irreps_out, improper=True),
        atol=1e-10 if dtype == torch.float64 else 1e-5,
    )
    for boundary in (numbers[:1], numbers[:0]):
        expected = source({"atomic_numbers": boundary})
        actual = target({"atom_types": target.species.encode(boundary)})
        assert torch.equal(expected["atom_mapper"], actual["atom_types"])
        if boundary.numel():
            _compare(
                _ref_to_eqt(expected["x"], target.input_linear.irreps_out), actual["x"],
                "single-node source embedding", representation_axes=(-1,),
            )
        else:
            assert expected["x"].shape == actual["x"].shape == (0, 25)
    for clone in (copy.deepcopy(target), _pair(dtype, device)[1]):
        clone.load_state_dict(target.state_dict())
        assert torch.equal(clone({"atom_types": target.species.encode(numbers)})["x"], b["x"])


@pytest.mark.contract
@pytest.mark.parametrize(
    "integer_dtype", [torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64]
)
def test_species_integer_storage_and_empty_rows(integer_dtype, device):
    z = torch.tensor([8, 1, 6], dtype=integer_dtype, device=device)
    assert torch.equal(validate_atomic_numbers(z, num_embeddings=10), z.long())
    assert torch.equal(validate_type_indices(z - 1, 9), z.long() - 1)
    empty = z[:0]
    assert validate_atomic_numbers(empty, num_embeddings=10).shape == (0,)
    assert SpeciesTable((8, 1, 6)).encode(empty).shape == (0,)


@pytest.mark.contract
@pytest.mark.parametrize(
    "bad",
    [
        torch.tensor([1.9]),
        torch.tensor([True]),
        torch.tensor([[1]]),
        torch.tensor([-114]),
        torch.tensor([0]),
        torch.tensor([120]),
        torch.tensor([7]),
    ],
)
def test_ggnn_rejects_noncanonical_or_undeclared_species(bad):
    target = OneHotNodeEmbedding(3, "3x0e", False, {8: 0, 1: 1, 6: 2})
    data = {"atomic_numbers": bad}
    with pytest.raises(
        (ValueError, RuntimeError), match="atomic_numbers|Unknown atomic"
    ):
        target.species.encode(data["atomic_numbers"])
    assert set(data) == {"atomic_numbers"}


@pytest.mark.contract
def test_model_entrypoints_do_not_truncate_atomic_numbers():
    from equitorch.nn.models.equiformer_v2 import EquiformerV2EnergyModel
    from equitorch.nn.models.equiformer_v3 import EquiformerV3EnergyModel
    from equitorch.nn.models.fairchem import eSCNMDBackbone

    common = dict(lmax=1, mmax=1, num_layers=0)
    models = [
        EquiformerV2EnergyModel(**common, sphere_channels=4),
        EquiformerV3EnergyModel(**common, num_channels=4),
        eSCNMDBackbone(
            **common, sphere_channels=4, ff_type="spectral", use_dataset_embedding=False
        ),
    ]
    for model in models:
        for bad in (torch.tensor([1.9, 6.0]), torch.tensor([True, True])):
            data = dict(pos=torch.zeros(2, 3), atomic_numbers=bad)
            with pytest.raises(ValueError, match="atomic_numbers must be an integer"):
                model(data)
            assert data["atomic_numbers"] is bad


@pytest.mark.contract
def test_graph_preparation_rejects_atomic_number_casting():
    from equitorch.convert.models.equiformer_v2 import convert_atomic_data

    for bad in (
        torch.tensor([1.9, 6.0]),
        torch.tensor([True, True]),
        torch.tensor([0, 6]),
        torch.tensor([-114, 6]),
        torch.tensor([120, 6]),
    ):
        with pytest.raises((ValueError, RuntimeError), match="atomic_numbers"):
            convert_atomic_data(
                dict(pos=torch.zeros(2, 3), atomic_numbers=bad), 2.0, torch.float32
            )


@pytest.mark.contract
def test_nequip_and_allegro_type_domains():
    from equitorch.nn.models.nequip.embedding import NodeTypeEmbed
    from equitorch.nn.models.allegro.edgeembed import ProductTypeEmbedding

    node = NodeTypeEmbed(["O", "H", "C"], 4)
    edge = ProductTypeEmbedding(
        ["O", "H", "C"], 4, irreps_in={"edge_embedding": "4x0e"}
    )
    for bad in (
        torch.tensor([0.5, 1.0]),
        torch.tensor([-1, 1]),
        torch.tensor([3, 1]),
        torch.tensor([True, False]),
    ):
        with pytest.raises((ValueError, RuntimeError), match="atom_types"):
            node({"atom_types": bad})
        with pytest.raises((ValueError, RuntimeError), match="edge_type"):
            edge(dict(edge_type=bad.expand(2, 2), edge_embedding=torch.ones(2, 4)))


@pytest.mark.contract
@pytest.mark.compile
def test_compiled_atomic_number_assertions_remain_effective():
    compiled = torch.compile(
        lambda z: validate_atomic_numbers(z, num_embeddings=10),
        fullgraph=True, dynamic=False,
    )
    valid = torch.tensor([1, 6])
    assert torch.equal(compiled(valid), valid)
    for invalid in (torch.tensor([-1, 6]), torch.tensor([0, 6]), torch.tensor([10, 6])):
        with pytest.raises(RuntimeError, match="atomic_numbers"):
            compiled(invalid)


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
def test_species_cuda_compile_export_and_parameter_curvature(dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    source, target, plan = _pair(dtype, "cuda")
    numbers = torch.tensor([8, 1, 6, 1], device="cuda", dtype=torch.int32)
    canonical = {"atom_types": target.species.encode(numbers)}
    compiled = torch.compile(target, fullgraph=True, dynamic=False)
    compiled(dict(canonical))
    actual = compiled(dict(canonical))["x"]
    expected = target(dict(canonical))["x"]
    _compare(expected, actual, "compiled species output", representation_axes=(-1,))
    gradients = [
        torch.autograd.grad(v.square().sum(), target.input_linear.linear.weights)[0]
        for v in (expected, actual)
    ]
    _compare(
        *gradients, "compiled species parameter gradient", representation_axes=(0,)
    )

    def loss(weight):
        state = {"input_linear.linear.weights": plan(weight)}
        y = torch.func.functional_call(target, state, (dict(canonical),))[
            "x"
        ]
        return (y.square().sum() * 0.1).sin()

    gradient = torch.func.grad(loss)

    def bundle(weight, direction):
        second = torch.func.grad(lambda w: (gradient(w) * direction).sum())
        return gradient(weight), second(weight)

    materialized = torch.compile(bundle, fullgraph=True, dynamic=False)
    w = source.input_linear.weight.detach()
    for _ in range(3):
        args = (w, torch.randn_like(w))
        for a, b in zip(bundle(*args), materialized(*args)):
            _compare(
                a,
                b,
                "compiled species source-coordinate AD",
                second=True,
                representation_axes=(0,),
            )
    exported = torch.export.export(target, (dict(canonical),))
    assert any("_assert_async" in str(node.target) for node in exported.graph.nodes)
    assert torch.equal(exported.module()(dict(canonical))["x"], expected)
