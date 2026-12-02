"""Portable incremental checkpoints for a MixT-compressed model."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch


def sanitize_config(value: Any) -> Any:
    """Convert HF configuration values to JSON-safe primitive containers."""
    if isinstance(value, dict):
        return {str(key): sanitize_config(item) for key, item in value.items()}
    if isinstance(value, (set, frozenset, tuple)):
        return [sanitize_config(item) for item in value]
    if isinstance(value, list):
        return [sanitize_config(item) for item in value]
    if hasattr(value, "to_dict"):
        return sanitize_config(value.to_dict())
    return value


def named_trainable_state(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu().contiguous()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def save_incremental_checkpoint(
    model: torch.nn.Module,
    output_dir: str | Path,
    *,
    manifest: dict[str, Any],
    optimizer: torch.optim.Optimizer | None = None,
    step: int | None = None,
) -> Path:
    """Save only trainable MixT/RMSNorm tensors, never the base model weights."""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    torch.save(named_trainable_state(model), output / "trainable_state.pt")
    if optimizer is not None:
        torch.save(optimizer.state_dict(), output / "optimizer_state.pt")
    payload = dict(manifest)
    payload["step"] = step
    payload["format"] = "mixt-compression-incremental-v1"
    (output / "manifest.json").write_text(
        json.dumps(sanitize_config(payload), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    model_config = getattr(model, "config", None)
    if model_config is not None:
        (output / "base_model_config.json").write_text(
            json.dumps(sanitize_config(model_config), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    return output


@torch.no_grad()
def load_incremental_checkpoint(model: torch.nn.Module, checkpoint: str | Path) -> dict[str, Any]:
    checkpoint = Path(checkpoint)
    state_path = checkpoint / "trainable_state.pt" if checkpoint.is_dir() else checkpoint
    manifest_path = state_path.parent / "manifest.json"
    state = torch.load(state_path, map_location="cpu", weights_only=True)
    expected = {
        name: parameter for name, parameter in model.named_parameters() if parameter.requires_grad
    }
    missing, unexpected, mismatched = [], [], []
    for name, value in state.items():
        parameter = expected.get(name)
        if parameter is None:
            unexpected.append(name)
            continue
        if tuple(parameter.shape) != tuple(value.shape):
            mismatched.append(
                f"{name}: checkpoint={tuple(value.shape)}, model={tuple(parameter.shape)}"
            )
            continue
        if not torch.isfinite(value).all():
            mismatched.append(f"{name}: nonfinite tensor")
    for name, parameter in expected.items():
        if parameter.requires_grad and name not in state:
            missing.append(name)
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "incremental checkpoint/model mismatch:\n"
            f"missing={missing[:4]} unexpected={unexpected[:4]} mismatched={mismatched[:4]}"
        )
    for name, value in state.items():
        expected[name].copy_(value.to(device=expected[name].device, dtype=expected[name].dtype))
    return json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
