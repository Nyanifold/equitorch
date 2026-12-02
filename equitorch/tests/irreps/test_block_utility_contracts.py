"""Block/copy/channel contracts for utility modules.

O(3) acts on m; base copies, C and leading sample axes are invariant. Squared
contractions return even scalars. Split chunks retain their declared blocks;
Separable uses SiLU only on 0e and tanh on 0o, leaving higher degrees unchanged.
Input gradients/HVPs carry the dual representation. All numeric comparisons use
component L2/worst vectors; scalar outputs declare no representation axis.
"""

import copy

import pytest
import torch
from torch import nn

from equitorch import ChanneledIrreps, Irreps, Separable, SplitIrreps, TensorDot, TensorNorm
from equitorch.tests.utils.metrics import _compare, _record_metrics  # noqa: F401
from equitorch.tests.utils import symmetry

dtype, device = symmetry.dtype, symmetry.device
BASE = Irreps("2x0e+1x0o+2x1e+3x1o+1x2e")


@pytest.mark.contract
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("prefix", [(), (2, 3), (0, 2)])
def test_sample_axes_state_and_storage_rejection(channels, prefix, dtype, device):
    spec = BASE if channels is None else ChanneledIrreps(BASE, channels)
    shape = (*prefix, BASE.dim) if channels is None else (*prefix, BASE.dim, channels)
    x = torch.randn(shape, dtype=dtype, device=device, requires_grad=True)
    split = SplitIrreps(spec, [2, 0, ...])
    parts = split(x)
    assert parts[1].shape[split.dim] == 0
    assert torch.equal(torch.cat(parts, dim=split.dim), x)
    for value, layout in zip(parts, split.output_layouts):
        layout.validate(value)
    for module in (
        TensorDot(spec),
        TensorNorm(spec),
        Separable(spec, [2, 0, ...], [None] * 3),
    ):
        y = module(x, x) if isinstance(module, TensorDot) else module(x)
        restored = copy.deepcopy(module)
        restored.load_state_dict(module.state_dict())
        assert torch.equal(restored(x, x) if isinstance(restored, TensorDot) else restored(x), y)
        wrong = x.unsqueeze(-1) if channels is None else x[..., 0]
        with pytest.raises(ValueError, match="trailing shape"):
            module(wrong, wrong) if isinstance(module, TensorDot) else module(wrong)
        if channels is not None:
            with pytest.raises(ValueError, match="trailing shape"):
                invalid = torch.empty(
                    *prefix, BASE.dim, channels + 1, dtype=dtype, device=device
                )
                if isinstance(module, TensorDot):
                    module(x, invalid)
                else:
                    module(invalid)
        gradient = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        hvp = torch.autograd.grad(gradient.square().sum(), x)[0]
        assert hvp.shape == x.shape and torch.isfinite(hvp).all()


@pytest.mark.contract
@pytest.mark.parametrize(
    "sizes", [[True, 4], [1.0, 4], [-2, 7], [-1, ...], [6, -1], [1, 1], ["1", 4]]
)
def test_reject_invalid_block_partitions(sizes):
    with pytest.raises(ValueError):
        SplitIrreps(BASE, sizes)


@pytest.mark.contract
@pytest.mark.parametrize("channels", [None, 1, 3])
def test_empty_representation_keeps_gradient_connection(channels, dtype, device):
    empty = Irreps([])
    spec = empty if channels is None else ChanneledIrreps(empty, channels)
    shape = (2, 0) if channels is None else (2, 0, channels)
    x = torch.empty(shape, dtype=dtype, device=device, requires_grad=True)
    for module in (TensorDot(spec), TensorNorm(spec), Separable(spec, [-1], [None])):
        y = module(x, x) if isinstance(module, TensorDot) else module(x)
        assert y.shape == x.shape
        gradient = torch.autograd.grad(y.square().sum(), x, create_graph=True)[0]
        hvp = torch.autograd.grad(gradient.square().sum(), x)[0]
        assert gradient.shape == hvp.shape == x.shape


@pytest.mark.contract
@pytest.mark.compile
@pytest.mark.cuda
@pytest.mark.parametrize("channels", [None, 1, 3])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_default_cuda_fullgraph_utilities(channels, dtype):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    spec = BASE if channels is None else ChanneledIrreps(BASE, channels)
    dot, norm = TensorDot(spec), TensorNorm(spec)
    split = SplitIrreps(spec, [1, 1, -1])
    sep = Separable(spec, [1, 1, -1], [nn.SiLU(), nn.Tanh(), None])
    shape = (2, 3, BASE.dim) if channels is None else (2, 3, BASE.dim, channels)
    x = torch.randn(shape, dtype=dtype, device="cuda", requires_grad=True)

    def run(value):
        return (
            dot(value, value),
            norm(value),
            sep(value),
            torch.cat(split(value), dim=split.dim),
        )

    a, b = run(x), torch.compile(run, fullgraph=True)(x)
    axis = -1 if channels is None else -2
    probes = tuple(torch.randn_like(value) for value in a)
    for index, (u, v) in enumerate(zip(a, b)):
        _compare(
            u,
            v,
            "utility compiled output",
            representation_axes=() if index < 2 else (axis,),
        )
    ga, gb = [
        torch.autograd.grad(sum((v * p).sum().sin() for v, p in zip(out, probes)), x)[0]
        for out in (a, b)
    ]
    _compare(ga, gb, "utility compiled gradient", representation_axes=(axis,))
