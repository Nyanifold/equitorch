"""Runtime table and geometric gathers preserve their declared input domains.

Scalar tables and lattice shifts are invariant. Positions/cell rows and edge
vectors carry Cartesian axes. Parameter derivatives keep complete Frobenius
coordinates. Python indexed tables allow in-range negative ids, while layout
plans use index_select's nonnegative domain. Compiled JVPs/HVPs compare against
the original eager indexing definitions with three shared directions.
"""

import pytest
import torch
from torch.func import functional_call

from equitorch.core._indexing import gather_axis
from equitorch.nn.readouts.scaling import ScalarScaleShift
from equitorch.nn.models.fairchem.escn_md import balance_channels_batched
from equitorch.processing.graph import edge_displacements
from equitorch.tests.utils.edge_displacements_helpers import _data
from equitorch.tests.utils.harness import _joint
from equitorch.tests.utils.metrics import _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device


@pytest.mark.backend
@pytest.mark.parametrize("scalar", [False, True])
def test_indexed_scalar_table_negative_ids_and_joint_compiled_hvps(
    scalar, dtype, device
):
    shape = () if scalar else (3,)
    scale = torch.randn(shape, dtype=dtype, device=device)
    shift = torch.randn(shape, dtype=dtype, device=device)
    model = ScalarScaleShift(
        scale,
        shift,
        scale_mode="indexed",
        shift_mode="indexed",
        scale_trainable=True,
        shift_trainable=True,
    ).to(device)
    index = torch.tensor(
        [-1, 0, -1, 0, -1] if scalar else [-3, -1, 1, 1, 0], device=device
    )
    x = torch.randn(5, 1, dtype=dtype, device=device)

    def actual(a, s, b):
        return functional_call(model, {"scale": s, "shift": b}, (a, index))

    def expected(a, s, b):
        return a * s.reshape(-1)[index, None] + b.reshape(-1)[index, None]

    _joint(
        actual,
        expected,
        (x, scale, shift),
        (-1,),
        ((-1,), tuple(range(scale.ndim)), tuple(range(shift.ndim))),
        "indexed scalar table",
    )


@pytest.mark.backend
@pytest.mark.parametrize("execution", ["einsum", "sum", "matmul", "baddbmm"])
def test_periodic_geometry_all_input_compiled_three_hvps(execution, dtype, device):
    positions, cells, shifts, batch, edges = _data(dtype, device)

    def actual(p, c, s):
        return edge_displacements(
            p, edges, unit_shifts=s, cell=c, batch=batch, matrix_execution=execution
        )

    def expected(p, c, s):
        vector = p[edges[1]] - p[edges[0]]
        selected = c[batch[edges[0]]]
        if execution == "baddbmm":
            return torch.baddbmm(
                vector.unsqueeze(-2), s.unsqueeze(-2), selected
            ).squeeze(-2)
        if execution == "sum":
            return vector + (s.unsqueeze(-1) * selected).sum(-2)
        if execution == "matmul":
            return vector + torch.bmm(s.unsqueeze(-2), selected).squeeze(-2)
        return vector + torch.einsum("ei,eij->ej", s, selected)

    _joint(
        actual,
        expected,
        (positions, cells, shifts),
        (-1,),
        ((-1,), (-2, -1), tuple(range(shifts.ndim))),
        "periodic live gather",
    )


@pytest.mark.backend
def test_charge_channel_balance_live_graph_broadcast_compiled_hvps(dtype, device):
    batch = torch.tensor([0, 1, 0, 1, 1], device=device)
    natoms = torch.tensor([2, 3], device=device)
    emb = torch.randn(5, 4, 4, dtype=dtype, device=device)
    charge = torch.randn(2, dtype=dtype, device=device)

    def actual(x, q):
        return balance_channels_batched(x, q, natoms, batch, 1, 3)

    def expected(x, q):
        value = x[:, 0, 1:3]
        sums = torch.stack((value[batch == 0].sum(0), value[batch == 1].sum(0)))
        correction = (sums - q[:, None]) / natoms[:, None]
        output = x.clone()
        output[:, 0, 1:3] = value - correction[batch]
        return output

    _joint(
        actual,
        expected,
        (emb, charge),
        (-2,),
        ((-2,), tuple(range(charge.ndim))),
        "charge balance gather",
    )


@pytest.mark.backend
def test_wrapped_table_domain_and_layout_domain_are_independent():
    table = torch.tensor([2.0, 3.0, 5.0])
    index = torch.tensor([-3, -1, 1, 1])
    assert torch.equal(
        gather_axis(table, index, dim=0, wrap_negative=True), table[index]
    )
    for invalid in (torch.tensor([-4]), torch.tensor([3])):
        with pytest.raises(RuntimeError):
            gather_axis(table, invalid, dim=0, wrap_negative=True)
    with pytest.raises(RuntimeError):
        gather_axis(table, torch.tensor([-1]), dim=0)
    model = ScalarScaleShift(torch.ones(3, 1), scale_mode="embedding")
    with pytest.raises((RuntimeError, IndexError)):
        model(torch.ones(1, 1), torch.tensor([-1]))
