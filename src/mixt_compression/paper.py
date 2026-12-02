"""Portable initialize/train commands for fixed-budget revision experiments."""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from .checkpointing import named_trainable_state
from .config import load_yaml
from .paper_model import load_model, pretrained_kwargs
from .recovery import (
    BatchStream,
    atomic_json,
    atomic_save,
    digest,
    file_sha,
    learning_rate,
    load_resume,
    load_trainable,
    restore_rng,
    save_resume,
    token_losses,
)


def read_config(path):
    cfg = load_yaml(path)
    for group, key in [("model", "name_or_path"), ("data", "prepared_dir")]:
        if group in cfg and key in cfg[group]:
            value = os.path.expandvars(os.path.expanduser(cfg[group][key]))
            if "$" in value:
                raise ValueError(f"Set the environment variable in {group}.{key}")
            cfg[group][key] = value
    return cfg


def base_identity(config):
    kw = pretrained_kwargs(config)
    path = Path(kw["pretrained_model_name_or_path"])
    if not path.is_dir():
        return kw
    files = sorted(
        p for p in path.iterdir() if p.name.endswith((".safetensors", ".bin", ".json", ".model"))
    )
    if not any(p.suffix in [".safetensors", ".bin"] for p in files):
        raise ValueError("No local model weights")
    return {p.name: file_sha(p) for p in files}


def autocast(device):
    return (
        torch.autocast("cuda", dtype=torch.bfloat16)
        if str(device).startswith("cuda")
        else contextlib.nullcontext()
    )


def read_batch(data, indices, device):
    columns = data[indices]
    return {
        k: torch.tensor(columns[k], device=device, dtype=torch.long)
        for k in ["input_ids", "attention_mask", "labels"]
    }


def ce_loss(model, batch, device):
    if str(device).startswith("cuda") and not model.lm_head.weight.requires_grad:
        from .cuda_ops import FrozenHeadCE

        hidden = model.model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False
        ).last_hidden_state
        return FrozenHeadCE.apply(
            hidden[:, :-1].reshape(-1, hidden.shape[-1]),
            model.lm_head.weight,
            batch["labels"][:, 1:].reshape(-1),
            256,
        )
    ce, _, count = token_losses(
        model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits,
        batch["labels"],
    )
    return ce / max(1, count)


@torch.no_grad()
def validate(model, data, device, count=128):
    model.eval()
    total = 0.0
    tokens = 0
    for index in range(min(count, len(data))):
        batch = read_batch(data, [index], device)
        n = int(batch["labels"][:, 1:].ne(-100).sum())
        if n:
            with autocast(device):
                loss = ce_loss(model, batch, device)
            total += float(loss) * n
            tokens += n
    model.train()
    if not tokens:
        raise ValueError("validation contains no supervised tokens")
    return dict(nll=total / tokens, supervised_tokens=tokens, examples=min(count, len(data)))


def initialize(config, out, device):
    if out.exists():
        raise FileExistsError("Use a fresh initialization directory")
    torch.manual_seed(config["training"]["seed"])
    identity = base_identity(config)
    model, layouts = load_model(config, device, initialize=True)
    out.mkdir(parents=True)
    atomic_save(out / "trainable_state.pt", named_trainable_state(model))
    atomic_json(
        out / "manifest.json",
        dict(
            format="mixt-paper-init-v1",
            config=config,
            base_identity=identity,
            layouts=layouts,
            trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
            weights_sha256=file_sha(out / "trainable_state.pt"),
        ),
    )


def train(config, init, out, device, resume=None, stop_step=None):
    from datasets import load_from_disk

    spec = config["training"]
    seed = int(spec["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    manifest = json.loads((init / "manifest.json").read_text())
    if (
        manifest["config"]["compression"] != config["compression"]
        or manifest["config"]["model"] != config["model"]
    ):
        raise ValueError("initialization structure/base differs from training configuration")
    if base_identity(config) != manifest["base_identity"]:
        raise ValueError("base model files changed")
    if file_sha(init / "trainable_state.pt") != manifest["weights_sha256"]:
        raise ValueError("initialization changed")
    data = Path(config["data"]["prepared_dir"])
    if not (data / "manifest.json").is_file():
        raise ValueError("prepared data must have a manifest")
    tr = load_from_disk(str(data / "train"))
    va = load_from_disk(str(data / "val"))
    if not len(tr) or not len(va):
        raise ValueError("empty recovery dataset")
    data_files = {
        str(p.relative_to(data)): file_sha(p)
        for split in ["train", "val"]
        for p in sorted((data / split).glob("*"))
        if p.is_file()
    }
    identity = dict(
        config=digest(config),
        base=digest(manifest["base_identity"]),
        initialization=manifest["weights_sha256"],
        data_manifest=file_sha(data / "manifest.json"),
        data_files=data_files,
    )
    model, _ = load_model(config, device, layouts=manifest["layouts"])
    load_trainable(
        model, torch.load(init / "trainable_state.pt", map_location="cpu", weights_only=True)
    )
    if spec.get("gradient_checkpointing", True):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    parameters = [p for p in model.parameters() if p.requires_grad]
    if any(p.dtype != torch.float32 for p in parameters):
        raise ValueError("trainable tensors must be FP32")
    optimizer = torch.optim.AdamW(
        parameters,
        lr=float(spec["learning_rate"]),
        betas=tuple(spec.get("betas", [0.9, 0.999])),
        eps=float(spec.get("eps", 1e-8)),
        weight_decay=float(spec.get("weight_decay", 0)),
        fused=str(device).startswith("cuda"),
    )
    step = 0
    stream = BatchStream(len(tr), seed)
    seen_input = seen_supervised = 0
    if resume:
        state, stream = load_resume(resume, model, optimizer, identity)
        step = state["step"]
        seen_input = state["seen_input"]
        seen_supervised = state["seen_supervised"]
    elif out.exists():
        raise FileExistsError("Use a fresh output directory or --resume")
    out.mkdir(parents=True, exist_ok=True)
    atomic_json(
        out / "manifest.json",
        dict(
            config=config,
            initialization_manifest=manifest,
            identity=identity,
            execution_note="CUDA CE uses the frozen-head streaming kernel; quality evaluation may materialize weights",
        ),
    )
    end = int(stop_step or spec["max_steps"])
    if not step < end <= spec["max_steps"]:
        raise ValueError("stop step must be later than resume and within the fixed schedule")
    teacher = None
    if float(spec.get("kd_weight", 0)):
        from transformers import AutoModelForCausalLM

        teacher = (
            AutoModelForCausalLM.from_pretrained(
                **pretrained_kwargs(config),
                torch_dtype=torch.bfloat16 if str(device).startswith("cuda") else torch.float32,
                attn_implementation="sdpa",
            )
            .to(spec.get("teacher_device", device))
            .eval()
            .requires_grad_(False)
        )
    if resume:
        restore_rng(state["rng"])
    model.train()
    started = time.time()
    while step < end:
        indices = stream.take(int(spec["effective_batch"]))
        batch = read_batch(tr, indices, device)
        valid = int(batch["labels"][:, 1:].ne(-100).sum())
        if not valid:
            raise ValueError("effective batch contains no supervision")
        optimizer.zero_grad(set_to_none=True)
        loss_value = 0.0
        for start in range(0, len(indices), int(spec["micro_batch"])):
            micro = {k: v[start : start + int(spec["micro_batch"])] for k, v in batch.items()}
            n = int(micro["labels"][:, 1:].ne(-100).sum())
            if not n:
                continue
            with autocast(device):
                if teacher is None:
                    loss = (
                        ce_loss(model, micro, device) * float(spec.get("ce_weight", 1)) * n / valid
                    )
                else:
                    teacher_device = next(teacher.parameters()).device
                    with torch.no_grad(), autocast(str(teacher_device)):
                        target = teacher(
                            input_ids=micro["input_ids"].to(teacher_device),
                            attention_mask=micro["attention_mask"].to(teacher_device),
                        ).logits.to(device)
                    logits = model(
                        input_ids=micro["input_ids"], attention_mask=micro["attention_mask"]
                    ).logits
                    ce, kd, _ = token_losses(
                        logits, micro["labels"], target, float(spec.get("kd_temperature", 1))
                    )
                    loss = (
                        float(spec.get("ce_weight", 1)) * ce + float(spec["kd_weight"]) * kd
                    ) / valid
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite loss")
            loss.backward()
            loss_value += float(loss.detach())
        norm = torch.nn.utils.clip_grad_norm_(
            parameters, float(spec.get("clip_gradient_norm", 1)), error_if_nonfinite=True
        )
        step += 1
        lr = learning_rate(step, spec)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.step()
        seen_input += batch["input_ids"].numel()
        seen_supervised += valid
        record = dict(
            type="train",
            step=step,
            loss=loss_value,
            lr=lr,
            grad_norm=float(norm),
            seen_input=seen_input,
            seen_supervised=seen_supervised,
            epoch=stream.epoch,
            position=stream.position,
            time=time.time(),
        )
        with (out / "metrics.jsonl").open("a") as log:
            log.write(json.dumps(record) + "\n")
        if step % 20 == 0 or step == 1:
            print(json.dumps(record), flush=True)
        if step % int(spec.get("validation_every", 1000)) == 0 or step == end:
            record = dict(
                type="validation",
                step=step,
                **validate(model, va, device, int(spec.get("validation_examples", 128))),
            )
            with (out / "metrics.jsonl").open("a") as log:
                log.write(json.dumps(record) + "\n")
        if step in spec["milestones"] or step == end:
            atomic_save(out / f"weights_step{step:05d}.pt", named_trainable_state(model))
            save_resume(
                out / "latest.pt",
                model,
                optimizer,
                stream,
                step,
                identity,
                seen_input=seen_input,
                seen_supervised=seen_supervised,
            )
        atomic_json(
            out / "progress.json",
            dict(step=step, target=spec["max_steps"], elapsed_seconds=time.time() - started),
        )
    atomic_json(
        out / f"stage_step{end:05d}.json",
        dict(step=end, complete=end == spec["max_steps"], identity=identity),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("action", choices=["init", "train"])
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--init", type=Path)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--stop-step", type=int)
    a = ap.parse_args()
    cfg = read_config(a.config)
    if a.action == "init":
        initialize(cfg, a.out, a.device)
    else:
        if not a.init:
            ap.error("--init is required for training")
        train(cfg, a.init, a.out, a.device, a.resume, a.stop_step)


if __name__ == "__main__":
    main()
