"""NN selection paths retain mixed feature/parameter compiled derivatives.

Features carry the explicitly declared spherical/component axes; focus,
channels, scalar conditions and weight coordinates are invariant. Readout
errors retain both Cartesian tensor axes. Selection plans are fixed integer
metadata. New tests check execution against eager mathematics; actual-source
equivalence remains in the independent module/model regression suites.
"""

import pytest
import torch
from torch.func import functional_call

from equitorch import Irreps, ChanneledIrreps, SphericalLayout
from equitorch.nn.feature_normalization import IrrepsRMSNorm, SphericalNorm
from equitorch.nn.linears import DegreeChannelLinear
from equitorch.nn.gating import SphericalGate
from equitorch.nn.readouts.tensor_readout import SymmetricTensorReadout
from equitorch.nn.spherical_harmonics import SphericalHarmonicEmbedding
from equitorch.nn.attention import FocusEdgeAttention, SourceFreezeGate
from equitorch.nn.conditioning import ScalarConditionEmbedding
from equitorch.data import ConditionSpec
from equitorch.core.radials import BridgingSwitch
from equitorch.nn import ScalarLayerNorm
from equitorch.convert import ConversionError
from equitorch.convert.base.session import ConversionSession
from equitorch.convert.modules.regularization import _check_torch_scalar_branch
from equitorch.nn.message_passing import TensorProductMessage
from equitorch.core import configure_execution
from equitorch.core._indexing import overwrite_axis
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


def _module_joint(model, inputs, output_axes, input_axes, name, call=None):
    parameters = {name: p for name, p in model.named_parameters() if p.requires_grad}
    count = len(inputs)
    values = (*inputs, *(p.detach() for p in parameters.values()))

    def run(*args):
        weights = dict(zip(parameters, args[count:]))
        if call is None:
            return functional_call(model, weights, args[:count])
        return call(weights, args[:count])

    axes = (*input_axes, *(tuple(range(p.ndim)) for p in parameters.values()))
    _joint(run, run, values, output_axes, axes, name)


@pytest.mark.backend
@pytest.mark.parametrize("axis", [0, 1, -1])
def test_unique_overwrite_compiled_joint_three_hvps(axis, dtype, device):
    x = torch.randn(3, 4, 5, dtype=dtype, device=device)
    index = torch.tensor([0, 2], device=device)
    shape = list(x.shape)
    shape[axis] = 2
    updates = torch.randn(shape, dtype=dtype, device=device)
    _joint(
        lambda a, b: overwrite_axis(a, index, b, dim=axis),
        lambda a, b: a.index_copy(axis, index, b),
        (x, updates),
        (axis,),
        ((axis,), (axis,)),
        "unique axis overwrite",
    )


@pytest.mark.backend
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("center", [False, True])
def test_irreps_norm_scalar_overwrites_and_copy_affine_joint_hvps(
    channels, center, dtype, device
):
    irreps = Irreps("2x0e+1x0o+2x1e+3x1o+1x2e")
    spec = irreps if channels is None else ChanneledIrreps(irreps, channels)
    model = IrrepsRMSNorm(spec, center_scalar=center).to(device=device, dtype=dtype)
    shape = (2, 3, irreps.dim) if channels is None else (2, 3, irreps.dim, channels)
    x = torch.randn(shape, dtype=dtype, device=device)
    axis = -1 if channels is None else -2
    _module_joint(model, (x,), (axis,), ((axis,),), "NN arbitrary norm")


@pytest.mark.backend
@pytest.mark.parametrize("scope", ["degree", "higher", "all"])
def test_spherical_norm_degree_routes_joint_hvps(scope, dtype, device):
    model = SphericalNorm(2, 3, mmax=1, order="m_block", scope=scope, dtype=dtype).to(
        device
    )
    x = torch.randn(2, 3, model.layout.dim, 3, dtype=dtype, device=device)
    _module_joint(model, (x,), (-2,), ((-2,),), "NN spherical norm")


@pytest.mark.backend
@pytest.mark.parametrize("focus", [None, 2])
def test_degree_channel_weight_routes_joint_hvps(focus, dtype, device):
    layout = SphericalLayout(2, 1, order="m_negative")
    model = DegreeChannelLinear(
        layout, 3, 2, num_focus=focus, bias=True, dtype=dtype
    ).to(device)
    x = torch.randn(2, layout.dim, focus or 4, 3, dtype=dtype, device=device)
    _module_joint(model, (x,), (-3,), ((-3,),), "NN degree channel map")


@pytest.mark.backend
@pytest.mark.parametrize("order,M", [("l_major", 2), ("m_block", 1)])
def test_spherical_gate_degree_routes_joint_hvps(order, M, dtype, device):
    model = SphericalGate(2, M, 3, order=order).to(device)
    x = torch.randn(2, 3, model.plan.dim, 3, dtype=dtype, device=device)
    gates = torch.randn(2, 3, 2, 3, dtype=dtype, device=device)
    _module_joint(
        model, (x, gates), (-2,), ((-2,), tuple(range(gates.ndim))), "NN spherical gate"
    )


@pytest.mark.backend
@pytest.mark.parametrize("basis", ["native", "cyclic"])
def test_factorized_cartesian_readout_compiled_three_hvps(basis, dtype, device):
    matrix = SymmetricTensorReadout(
        coefficient_basis=basis, execution="matrix", dtype=dtype
    ).to(device)
    factor = SymmetricTensorReadout(
        coefficient_basis=basis, execution="factorized", dtype=dtype
    ).to(device)
    x = torch.randn(2, 9, dtype=dtype, device=device)
    _joint(
        lambda a: factor(a).reshape(2, 3, 3),
        lambda a: matrix(a).reshape(2, 3, 3),
        (x,),
        (-2, -1),
        ((-1,),),
        "NN Cartesian readout",
    )


@pytest.mark.backend
def test_sparse_harmonics_coordinate_routes_compiled_three_hvps(dtype, device):
    model = SphericalHarmonicEmbedding(
        Irreps("2x1o+1x3o"), input_parity=-1, cartesian_order=(2, 0, 1)
    ).to(device)
    x = torch.randn(5, 3, dtype=dtype, device=device)
    _module_joint(model, (x,), (-1,), ((-1,),), "NN sparse harmonics")


@pytest.mark.backend
def test_graph_condition_live_broadcast_joint_hvps(dtype, device):
    model = ScalarConditionEmbedding(
        [ConditionSpec("temperature", "continuous", "graph", 3, input_dim=2)], 4
    ).to(device=device, dtype=dtype)
    batch = torch.tensor([0, 1, 0, 1, 1], device=device)
    values = torch.randn(3, 2, dtype=dtype, device=device)

    def call(weights, args):
        return functional_call(
            model, weights, (batch, {"temperature": args[0]}), dict(num_graphs=3)
        )

    _module_joint(
        model, (values,), (-1,), ((-1,),), "NN condition broadcast", call=call
    )


@pytest.mark.backend
def test_source_freeze_product_broadcast_compiled_three_hvps(dtype, device):
    model = SourceFreezeGate(BridgingSwitch(1.0, 2.0)).to(device)
    distances = torch.tensor(
        [[0.5], [1.2], [1.4], [1.7], [2.2]], dtype=dtype, device=device
    )
    source = torch.tensor([0, 0, 1, 1, 3], device=device)
    _joint(
        lambda x: model(x, source, 5),
        lambda x: model(x, source, 5),
        (distances,),
        (-1,),
        ((-1,),),
        "NN source freeze broadcast",
    )


@pytest.mark.backend
@pytest.mark.parametrize("independent_outputs", [False, True])
def test_tp_message_node_gather_repeated_edges_joint_hvps(
    independent_outputs, dtype, device
):
    nodes = ChanneledIrreps(Irreps("1x0e+1x1o"), 2)
    edges = Irreps("1x0e+1x1o")
    output = (
        None if independent_outputs
        else ChanneledIrreps(Irreps("1x0e+1x1o+1x2e"), 2)
    )
    model = TensorProductMessage(nodes, edges, output).to(device=device, dtype=dtype)
    configure_execution(model, policy="autograd")
    source = torch.tensor([0, 1, 1, 3, 0], device=device)
    destination = torch.tensor([1, 0, 3, 1, 3], device=device)
    x = (
        torch.randn(
            5, nodes.irreps.dim * nodes.num_channels, dtype=dtype, device=device
        )
        * 0.1
    )
    attr = torch.randn(5, edges.dim, dtype=dtype, device=device) * 0.1
    weight = torch.randn(5, model.weight_numel, dtype=dtype, device=device) * 0.1

    def call(weights, args):
        return functional_call(
            model,
            weights,
            args,
            dict(edge_src=source, edge_dst=destination, num_nodes=5),
        )

    _module_joint(
        model,
        (x, attr, weight),
        (-1,),
        ((-1,), (-1,), tuple(range(weight.ndim))),
        "NN TP message",
        call=call,
    )


@pytest.mark.backend
@pytest.mark.parametrize("merge", [False, True])
def test_attention_endpoint_routes_all_inputs_and_parameters_joint_hvps(
    merge, dtype, device
):
    layout = SphericalLayout(1, 1)
    model = FocusEdgeAttention(
        layout,
        2,
        2,
        2,
        merge_focus=merge,
        value_projection=True,
        output_projection=True,
        dtype=dtype,
    ).to(device)
    edges = torch.tensor([[0, 1, 1, 3, 0], [1, 0, 3, 1, 3]], device=device)
    nodes = torch.randn(4, 4, 2, 2, dtype=dtype, device=device)
    values = torch.randn(5, 4, 2, 2, dtype=dtype, device=device)
    radial = torch.randn(5, 2, 2, dtype=dtype, device=device)
    envelope = torch.rand(5, 1, dtype=dtype, device=device) + 0.2

    def call(weights, args):
        return functional_call(model, weights, (*args[:3], edges, args[3]))

    _module_joint(
        model,
        (nodes, values, radial, envelope),
        (-3,),
        ((-3,), (-3,), tuple(range(radial.ndim)), tuple(range(envelope.ndim))),
        "NN edge attention",
        call=call,
    )


@pytest.mark.backend
@pytest.mark.parametrize(
    "options",
    [
        dict(eps=1e-3),
        dict(normalized_shape=4),
        dict(bias=False),
        dict(elementwise_affine=False),
    ],
)
def test_scalar_norm_semantic_conversion_rejects_mismatch_atomically(options):
    source = torch.nn.LayerNorm(3)
    target = ScalarLayerNorm(**{"normalized_shape": 3, **options})
    session = ConversionSession(source, target)
    before = {key: value.clone() for key, value in target.state_dict().items()}
    with pytest.raises(ConversionError, match="policy differs"):
        _check_torch_scalar_branch(session, source, target, slot="scalar norm")
    assert all(
        torch.equal(value, target.state_dict()[key]) for key, value in before.items()
    )
