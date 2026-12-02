"""Shared model construction for initialization, recovery, and evaluation."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .adapters import replace_qwen_targets, set_recovery_trainable
from .config import require_pinned_revision


def torch_dtype(name: str) -> torch.dtype:
    values = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    if name not in values:
        raise ValueError(f"unsupported dtype {name!r}; choose one of {sorted(values)}")
    return values[name]


def load_tokenizer(config: dict):
    model = config["model"]
    revision = require_pinned_revision(model.get("revision"), "model.revision")
    return AutoTokenizer.from_pretrained(
        model["name_or_path"], revision=revision, trust_remote_code=False
    )


def load_compressed_model(config: dict, *, device: str, initialize: bool):
    """Load Qwen, install MixT modules, and expose recovery trainables."""
    model_cfg = config["model"]
    revision = require_pinned_revision(model_cfg.get("revision"), "model.revision")
    dtype = torch_dtype(model_cfg.get("dtype", "bf16"))
    model = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"], revision=revision, torch_dtype=dtype, trust_remote_code=False
    ).to(device)
    specs, reports = replace_qwen_targets(model, config, initialize=initialize)
    trainable = set_recovery_trainable(model, specs)
    return model, specs, reports, trainable
