"""Model-family adapter for Qwen3 decoder MLP projections."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

from torch import nn

from .initialization import initialize_hybrid_mixt
from .layers import HybridMixTLinear


@dataclass(frozen=True)
class TargetSpec:
    layer: int
    projection: str
    module_name: str


def qwen_decoder_layers(model: nn.Module) -> nn.ModuleList:
    layers = getattr(getattr(model, "model", None), "layers", None)
    if not isinstance(layers, nn.ModuleList):
        raise TypeError("expected a Hugging Face Qwen-style model.model.layers ModuleList")
    return layers


def default_target_specs(config: dict) -> list[TargetSpec]:
    compression = config["compression"]
    layers = [int(layer) for layer in compression["layers"]]
    aliases = {
        "q": "q_proj",
        "k": "k_proj",
        "v": "v_proj",
        "o": "o_proj",
        "gate": "gate_proj",
        "up": "up_proj",
        "down": "down_proj",
    }
    projections = [aliases.get(str(item), str(item)) for item in compression["projections"]]
    allowed = {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    invalid = set(projections) - allowed
    if invalid:
        raise ValueError(f"unknown projections: {sorted(invalid)}")
    specs = []
    for layer in layers:
        for projection in projections:
            module_name = (
                f"model.layers.{layer}.self_attn.{projection}"
                if projection.endswith("_proj") and projection[0] in {"q", "k", "v", "o"}
                else f"model.layers.{layer}.mlp.{projection}"
            )
            specs.append(TargetSpec(layer, projection, module_name))
    return specs


def _parent_and_name(model: nn.Module, dotted_name: str) -> tuple[nn.Module, str]:
    parent: nn.Module = model
    pieces = dotted_name.split(".")
    for piece in pieces[:-1]:
        parent = getattr(parent, piece)
    return parent, pieces[-1]


def replace_qwen_targets(
    model: nn.Module,
    config: dict,
    *,
    initialize: bool,
) -> tuple[list[TargetSpec], list[dict]]:
    """Replace selected projections in-place and optionally fit their dense weights."""
    compression = config["compression"]
    specs = default_target_specs(config)
    reports: list[dict] = []
    for spec in specs:
        parent, attribute = _parent_and_name(model, spec.module_name)
        dense = getattr(parent, attribute)
        if not isinstance(dense, nn.Linear):
            raise TypeError(f"{spec.module_name} must be nn.Linear before replacement")
        replacement = HybridMixTLinear(
            dense.in_features,
            dense.out_features,
            d=int(compression["d"]),
            n_t=int(compression["n_t"]),
            residual_rank=int(compression["residual_rank"]),
            bias=dense.bias is not None,
            device=dense.weight.device,
            dtype=dense.weight.dtype,
        )
        report = {
            "layer": spec.layer,
            "projection": spec.projection,
            "module": spec.module_name,
            "in_features": dense.in_features,
            "out_features": dense.out_features,
        }
        if initialize:
            report.update(
                initialize_hybrid_mixt(
                    replacement,
                    dense,
                    sweeps=int(compression.get("als_sweeps", 60)),
                    tolerance=float(compression.get("als_tolerance", 1e-7)),
                )
            )
        setattr(parent, attribute, replacement)
        reports.append(report)
    return specs, reports


def set_recovery_trainable(model: nn.Module, specs: Iterable[TargetSpec]) -> int:
    """Train MixT replacements and the corresponding decoder RMSNorm layers only."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    layers = qwen_decoder_layers(model)
    target_layers = sorted({spec.layer for spec in specs})
    for layer_index in target_layers:
        block = layers[layer_index]
        for norm_name in ("input_layernorm", "post_attention_layernorm"):
            norm = getattr(block, norm_name, None)
            if norm is not None:
                norm.float()
                for parameter in norm.parameters():
                    parameter.requires_grad_(True)
    for spec in specs:
        module = dict(model.named_modules())[spec.module_name]
        module.float()
        for parameter in module.parameters():
            parameter.requires_grad_(True)
    return sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)


def compression_manifest(config: dict, specs: Iterable[TargetSpec]) -> dict:
    model = config["model"]
    compression = config["compression"]
    return {
        "model_id": model["name_or_path"],
        "model_revision": model["revision"],
        "architecture": "hybrid_mixt",
        "d": int(compression["d"]),
        "n_t": int(compression["n_t"]),
        "residual_rank": int(compression["residual_rank"]),
        "targets": [spec.__dict__ for spec in specs],
    }
