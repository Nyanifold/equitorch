"""QHNet 转换拒绝、冻结状态、checkpoint 与原始源码完整性。"""

import copy
import hashlib
import json
from pathlib import Path

import pytest
import torch
from torch import nn

from equitorch.nn import QHNet
from equitorch.convert.models.qhnet import from_reference, convert_weights, convert_atomic_data
from equitorch.convert import ConversionError
from equitorch.tests.utils.qhnet import stable_reference
from equitorch.tests.utils.allegro import default_dtype
from equitorch.tests.utils.qhnet_model_helpers import _data


@pytest.mark.model
@pytest.mark.parity
@pytest.mark.parametrize("change", ["activation", "residual", "alpha", "embedding"])
def test_unsupported_semantics_reject_without_target_state_changes(change):
    with default_dtype(torch.float32):
        source = stable_reference(
            hidden_size=2, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        )
        target, _ = from_reference(source)
        before = {key: value.clone() for key, value in target.state_dict().items()}
        if change == "activation":
            source.e3_gnn_layer[0].conv.norm_gate.fc[1] = nn.Tanh()
        elif change == "residual":
            source.e3_gnn_node_layer[0].resnet = False
        elif change == "alpha":
            source.distance_expansion.fix_alpha = False
        else:
            source.node_embedding.scale_grad_by_freq = True
        with pytest.raises(ConversionError):
            convert_weights(source, target)
        assert all(
            torch.equal(value, target.state_dict()[key])
            for key, value in before.items()
        )


@pytest.mark.model
@pytest.mark.parity
def test_frozen_state_and_checkpoint_use_current_native_schema():
    with default_dtype(torch.float64):
        source = stable_reference(
            hidden_size=2, bottle_hidden_size=2, num_gnn_layers=4, radius_embed_dim=3
        )
        source.node_embedding.weight.requires_grad_(False)
        source.distance_expansion._alpha.requires_grad_(False)
        target, report = from_reference(source)
        assert report.complete
        assert not target.node_embedding.weight.requires_grad
        assert not target.distance_expansion._alpha.requires_grad
        data = convert_atomic_data(_data(torch.float64))
        expected = target(data)["hamiltonian"]
        clone = QHNet(**target.config)
        clone.load_state_dict(copy.deepcopy(target.state_dict()))
        torch.testing.assert_close(expected, clone(data)["hamiltonian"], atol=0, rtol=0)


@pytest.mark.model
@pytest.mark.parity
def test_actual_reference_files_match_recorded_upstream_bytes():
    root = Path(__file__).resolve().parents[4] / "references/QHNet/upstream"
    record = json.loads((root / "PROVENANCE.json").read_text())
    for name, digest in record["files"].items():
        assert hashlib.sha256((root / name).read_bytes()).hexdigest() == digest
