"""Configuration loading and reproducibility guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().open("r", encoding="utf-8") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"expected a YAML mapping in {path}")
    return value


def require_pinned_revision(value: str | None, field: str) -> str:
    """Reject placeholder and floating revisions in reproducible commands."""
    if not value or not isinstance(value, str) or value.startswith("PIN_"):
        raise ValueError(
            f"{field} must be a pinned Hugging Face git revision, not {value!r}. "
            "Record the resolved commit hash in the YAML file before training."
        )
    return value


def ensure_parent(path: str | Path) -> Path:
    result = Path(path).expanduser()
    result.parent.mkdir(parents=True, exist_ok=True)
    return result
