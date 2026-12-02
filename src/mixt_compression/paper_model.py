"""LLaMA/Qwen decoder replacement for the revision experiments."""

from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from .config import require_pinned_revision
from .initialization import initialize_mixt_linear
from .mpo import LocalMPOMixT, MPOLinear, budget_candidates, contract, factors, tt_svd
from .operators import CoordinateLinear, ExecutableMixT, permutation

PROJECTIONS = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def pretrained_kwargs(config):
    spec = config["model"]
    name = str(Path(spec["name_or_path"]).expanduser())
    if Path(name).is_dir():
        if not (Path(name) / "config.json").is_file():
            raise ValueError("missing local model config")
        return dict(
            pretrained_model_name_or_path=name, local_files_only=True, trust_remote_code=False
        )
    revision = require_pinned_revision(spec.get("revision"), "model.revision")
    return dict(
        pretrained_model_name_or_path=spec["name_or_path"],
        revision=revision,
        trust_remote_code=False,
    )


@torch.no_grad()
def expand_mlp(model):
    """Zero-pad the complete FFN, keeping its function before compression."""
    for block in model.model.layers:
        old = block.mlp.gate_proj.out_features
        new = 1 << (old - 1).bit_length()
        if old == new:
            continue
        for name in ["gate_proj", "up_proj", "down_proj"]:
            dense = getattr(block.mlp, name)
            ins = new if name == "down_proj" else dense.in_features
            outs = dense.out_features if name == "down_proj" else new
            replacement = nn.Linear(
                ins,
                outs,
                bias=dense.bias is not None,
                device=dense.weight.device,
                dtype=dense.weight.dtype,
            )
            replacement.weight.zero_()
            replacement.weight[: dense.out_features, : dense.in_features].copy_(dense.weight)
            if dense.bias is not None:
                replacement.bias.zero_()
                replacement.bias[: dense.out_features].copy_(dense.bias)
            setattr(block.mlp, name, replacement)
        block.mlp.intermediate_size = new
    model.config.intermediate_size = model.model.layers[0].mlp.gate_proj.out_features


def replace(model, config, *, initialize, layouts=None):
    comp = config["compression"]
    method = comp["method"]
    nt = int(comp.get("n_t", 4))
    if method not in ["mixt", "local_mpo", "mpo", "dense_random"]:
        raise ValueError(method)
    if comp.get("expand_mlp", method in ["mixt", "local_mpo"]):
        expand_mlp(model)
    model.requires_grad_(False)
    depth = len(model.model.layers)
    nb = int(comp["n_b"])
    selected = comp.get("layers", list(range(depth - nb, depth)))
    if (
        not selected
        or len(set(selected)) != len(selected)
        or min(selected) < 0
        or max(selected) >= depth
    ):
        raise ValueError("invalid or duplicate compression layers")
    records = {}
    coordinate = comp.get("coordinate", "identity")
    for layer in selected:
        for projection in comp.get("projections", PROJECTIONS):
            name = f"model.layers.{layer}.{projection}"
            parent, leaf = name.rsplit(".", 1)
            dense = model.get_submodule(name)
            if not isinstance(dense, nn.Linear) or dense.bias is not None:
                raise ValueError(
                    f"{name}: revision configurations expect bias-free dense projections"
                )
            record = dict(
                in_features=dense.in_features, out_features=dense.out_features, method=method
            )
            weight = dense.weight.detach().float()
            if coordinate != "identity":
                weight = weight.index_select(
                    0, permutation(dense.out_features, coordinate).to(weight.device)
                )
                weight = weight.index_select(
                    1, permutation(dense.in_features, coordinate).to(weight.device)
                )
            if method in ["mixt", "local_mpo"]:
                module = ExecutableMixT(
                    dense.in_features,
                    dense.out_features,
                    n_t=nt,
                    execution=comp.get("execution", "reference"),
                    device=weight.device,
                    dtype=torch.float32,
                )
                if initialize:
                    record["matching"] = initialize_mixt_linear(
                        module,
                        weight,
                        sweeps=comp.get("als_sweeps", 120),
                        tolerance=comp.get("als_tolerance", 1e-8),
                    )
                if method == "local_mpo":
                    if initialize:
                        module = LocalMPOMixT(module, comp.get("execution", "reference"))
                    else:
                        if layouts is None:
                            raise ValueError("local-MPO reload needs checkpoint layouts")
                        new = LocalMPOMixT.__new__(LocalMPOMixT)
                        nn.Module.__init__(new)
                        new.in_features = module.in_features
                        new.out_features = module.out_features
                        new.d = 2
                        new.n_t = nt
                        new.execution = comp.get("execution", "reference")
                        new.local_cores = nn.ModuleList(
                            [
                                nn.ParameterList(
                                    [
                                        nn.Parameter(torch.zeros(shape, device=weight.device))
                                        for shape in group
                                    ]
                                )
                                for group in layouts[name]["core_shapes"]
                            ]
                        )
                        module = new
                    record["core_shapes"] = [
                        [list(c.shape) for c in group] for group in module.local_cores
                    ]
            elif method == "mpo":
                if coordinate != "identity":
                    raise ValueError("MPO coordinate intervention is not configured")
                ins = factors(dense.in_features, comp.get("cores", 3))
                outs = factors(dense.out_features, comp.get("cores", 3))
                # Budget derives from the padded NT local-sum shape, including all local tensors.
                pin = 1 << (dense.in_features - 1).bit_length()
                pout = 1 << (dense.out_features - 1).bit_length()
                budget = nt * (pin // 2 ** (nt - 1)) * (pout // 2 ** (nt - 1))
                if initialize:
                    trials = []
                    for ranks in budget_candidates(ins, outs, budget):
                        cores = tt_svd(weight, ins, outs, ranks)
                        error = float(
                            (contract(cores) - weight).norm() / weight.norm().clamp_min(1e-30)
                        )
                        trials.append((error, cores, ranks))
                    error, cores, ranks = min(trials, key=lambda trial: trial[0])
                    record.update(
                        relative_frobenius_error=error,
                        candidates=[dict(error=t[0], ranks=t[2]) for t in trials],
                    )
                else:
                    if layouts is None:
                        raise ValueError("MPO reload needs checkpoint layouts")
                    cores = [
                        torch.zeros(shape, device=weight.device)
                        for shape in layouts[name]["core_shapes"]
                    ]
                module = MPOLinear(cores, comp.get("execution", "materialized"))
                record.update(core_shapes=[list(c.shape) for c in cores], parameter_budget=budget)
            else:
                module = dense.float()
                if initialize:
                    with torch.no_grad():
                        module.weight.normal_(0, model.config.initializer_range)
            if coordinate != "identity":
                module = CoordinateLinear(module, coordinate)
            module.requires_grad_(True)
            setattr(model.get_submodule(parent), leaf, module)
            record["trainable_parameters"] = sum(p.numel() for p in module.parameters())
            records[name] = record
        for norm in ["input_layernorm", "post_attention_layernorm"]:
            getattr(model.model.layers[layer], norm).float().requires_grad_(True)
    model.config.use_cache = False
    return records


def load_model(config, device, *, initialize=False, layouts=None):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        **pretrained_kwargs(config),
        torch_dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
        attn_implementation="sdpa",
    ).to(device)
    records = replace(model, config, initialize=initialize, layouts=layouts)
    return model, records


@torch.no_grad()
def materialize(model):
    """Quality evaluation only. Native timing must not call this function."""
    for name, module in list(model.named_modules()):
        if not name or not hasattr(module, "materialize_weight"):
            continue
        # Parent wrappers replace their complete subtree in one operation.
        try:
            current = model.get_submodule(name)
        except AttributeError:
            continue
        if current is not module:
            continue
        weight = module.materialize_weight().to(model.lm_head.weight.dtype)
        dense = nn.Linear(
            weight.shape[1], weight.shape[0], bias=False, device=weight.device, dtype=weight.dtype
        )
        dense.weight.copy_(weight)
        dense.weight.requires_grad_(False)
        parent, leaf = name.rsplit(".", 1)
        setattr(model.get_submodule(parent), leaf, dense)
    return model
