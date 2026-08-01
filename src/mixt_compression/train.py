"""One complete epoch of KD recovery for a frozen prepared MixT corpus."""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path

import torch
from datasets import load_from_disk
from torch.nn import functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForCausalLM

from .adapters import compression_manifest
from .checkpointing import load_incremental_checkpoint, save_incremental_checkpoint
from .config import load_yaml, require_pinned_revision
from .runtime import load_compressed_model, torch_dtype


def collate(batch: list[dict], *, pad_token_id: int) -> dict[str, torch.Tensor]:
    length = max(len(item["input_ids"]) for item in batch)
    ids = torch.full((len(batch), length), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), length), -100, dtype=torch.long)
    mask = torch.zeros((len(batch), length), dtype=torch.long)
    for row, item in enumerate(batch):
        count = len(item["input_ids"])
        ids[row, :count] = torch.tensor(item["input_ids"], dtype=torch.long)
        labels[row, :count] = torch.tensor(item["labels"], dtype=torch.long)
        mask[row, :count] = 1
    return {"input_ids": ids, "labels": labels, "attention_mask": mask}


def _teacher(config: dict, device: str):
    model_cfg = config["model"]
    revision = require_pinned_revision(model_cfg["revision"], "model.revision")
    teacher = AutoModelForCausalLM.from_pretrained(
        model_cfg["name_or_path"], revision=revision, torch_dtype=torch_dtype(model_cfg["dtype"]), trust_remote_code=False
    ).to(device)
    teacher.eval()
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    return teacher


def train(config_path: Path, init_checkpoint: Path, output_dir: Path | None = None) -> None:
    config = load_yaml(config_path)
    train_cfg = config["training"]
    torch.manual_seed(int(train_cfg["seed"]))
    student_device = train_cfg["student_device"]
    teacher_device = train_cfg["teacher_device"]
    student, specs, _, trainable = load_compressed_model(config, device=student_device, initialize=False)
    load_incremental_checkpoint(student, init_checkpoint)
    if train_cfg.get("gradient_checkpointing", False):
        student.gradient_checkpointing_enable()
        student.config.use_cache = False
    teacher = _teacher(config, teacher_device)

    from .runtime import load_tokenizer
    tokenizer = load_tokenizer(config)
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    if pad_token_id is None:
        raise ValueError("tokenizer must have pad_token_id or eos_token_id")
    corpus = load_from_disk(config["data"]["prepared_dir"])["train"]
    loader = DataLoader(
        corpus,
        batch_size=int(train_cfg["micro_batch_size"]),
        shuffle=False,
        collate_fn=lambda batch: collate(batch, pad_token_id=pad_token_id),
    )
    optimizer = torch.optim.AdamW(
        (parameter for parameter in student.parameters() if parameter.requires_grad),
        lr=float(train_cfg["learning_rate"]), weight_decay=float(train_cfg["weight_decay"]),
    )
    total_steps = math.ceil(len(loader) / int(train_cfg["gradient_accumulation_steps"]))
    if total_steps == 0:
        raise ValueError("prepared training split is empty")
    warmup = int(train_cfg["warmup_steps"])
    global_step = 0
    student.train()
    optimizer.zero_grad(set_to_none=True)
    for epoch in range(int(train_cfg["num_epochs"])):
        for micro_step, batch in enumerate(loader, start=1):
            batch = {name: value.to(student_device) for name, value in batch.items()}
            with torch.no_grad():
                teacher_logits = teacher(
                    input_ids=batch["input_ids"].to(teacher_device),
                    attention_mask=batch["attention_mask"].to(teacher_device),
                ).logits.to(student_device)
            student_logits = student(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
            temperature = float(train_cfg["kd_temperature"])
            kd = F.kl_div(
                F.log_softmax(student_logits.float() / temperature, dim=-1),
                F.softmax(teacher_logits.float() / temperature, dim=-1),
                reduction="batchmean",
            ) * temperature**2
            ce = F.cross_entropy(
                student_logits[:, :-1].float().reshape(-1, student_logits.shape[-1]),
                batch["labels"][:, 1:].reshape(-1),
                ignore_index=-100,
            )
            loss = float(train_cfg["kd_weight"]) * kd + float(train_cfg["ce_weight"]) * ce
            (loss / int(train_cfg["gradient_accumulation_steps"])).backward()
            if micro_step % int(train_cfg["gradient_accumulation_steps"]) != 0 and micro_step != len(loader):
                continue
            global_step += 1
            lr = float(train_cfg["learning_rate"]) * min(1.0, global_step / max(1, warmup))
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if global_step % 20 == 0 or global_step == 1:
                print(json.dumps({"step": global_step, "total_steps": total_steps, "kd": float(kd), "ce": float(ce), "lr": lr}))
            if global_step % int(train_cfg["save_every_steps"]) == 0:
                directory = (output_dir or Path(train_cfg["output_dir"])) / f"checkpoint-{global_step}"
                manifest = compression_manifest(config, specs)
                manifest.update({"recovery_protocol": "one complete epoch of frozen KD corpus", "trainable_parameters": trainable})
                save_incremental_checkpoint(student, directory, manifest=manifest, optimizer=optimizer, step=global_step)
    directory = (output_dir or Path(train_cfg["output_dir"])) / "checkpoint-final"
    manifest = compression_manifest(config, specs)
    manifest.update({"recovery_protocol": "one complete epoch of frozen KD corpus", "trainable_parameters": trainable})
    save_incremental_checkpoint(student, directory, manifest=manifest, optimizer=optimizer, step=global_step)
    print(f"complete epoch finished at optimizer step {global_step}; saved {directory}")


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--init-checkpoint", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    train(args.config, args.init_checkpoint, args.output_dir)


if __name__ == "__main__":
    main()
