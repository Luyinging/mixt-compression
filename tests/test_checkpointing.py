import json

import pytest
import torch
from torch import nn

from mixt_compression.checkpointing import load_incremental_checkpoint, save_incremental_checkpoint


def test_incremental_checkpoint_round_trip_and_json_safe_config(tmp_path):
    first = nn.Linear(3, 2)
    for parameter in first.parameters():
        parameter.requires_grad_(True)
    first.config = {"architectures": {"Test"}}
    save_incremental_checkpoint(first, tmp_path, manifest={"set": {"a", "b"}}, step=7)
    second = nn.Linear(3, 2)
    load_incremental_checkpoint(second, tmp_path)
    assert torch.allclose(first.weight, second.weight)
    assert json.loads((tmp_path / "manifest.json").read_text())["step"] == 7
    assert json.loads((tmp_path / "base_model_config.json").read_text())["architectures"] == [
        "Test"
    ]


@pytest.mark.parametrize("failure", ["shape", "nonfinite"])
def test_invalid_incremental_checkpoint_does_not_partially_modify_model(tmp_path, failure):
    model = nn.Linear(3, 2)
    before = {key: value.detach().clone() for key, value in model.named_parameters()}
    save_incremental_checkpoint(model, tmp_path, manifest={})
    state = {key: value + 1 for key, value in before.items()}
    state["bias"] = torch.zeros(3) if failure == "shape" else torch.full((2,), float("nan"))
    torch.save(state, tmp_path / "trainable_state.pt")
    with pytest.raises(RuntimeError):
        load_incremental_checkpoint(model, tmp_path)
    assert all(torch.equal(before[key], value) for key, value in model.named_parameters())
