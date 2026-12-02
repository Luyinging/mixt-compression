"""Token-weighted objectives, deterministic batches and exact optimizer resumes."""

from __future__ import annotations

import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for data in iter(lambda: stream.read(8 * 2**20), b""):
            h.update(data)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2, default=str) + "\n")
    temporary.replace(path)


def atomic_save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    torch.save(value, temporary)
    temporary.replace(path)


class BatchStream:
    def __init__(self, size, seed, epoch=0, position=0):
        if size < 1 or not 0 <= position < size:
            raise ValueError("invalid training cursor")
        self.size = size
        self.seed = seed
        self.epoch = epoch
        self.position = position
        self.order = np.random.default_rng(seed + epoch).permutation(size)

    def take(self, count):
        if count < 1:
            raise ValueError("positive batch size required")
        values = []
        while len(values) < count:
            n = min(count - len(values), self.size - self.position)
            values.extend(self.order[self.position : self.position + n].tolist())
            self.position += n
            if self.position == self.size:
                self.epoch += 1
                self.position = 0
                self.order = np.random.default_rng(self.seed + self.epoch).permutation(self.size)
        return values

    def state(self):
        return dict(size=self.size, seed=self.seed, epoch=self.epoch, position=self.position)


def learning_rate(step, config):
    peak = float(config["learning_rate"])
    end = int(config["max_steps"])
    if config.get("schedule") == "llama_revision_replay":
        if end != 20000 or not 1 <= step <= end:
            raise ValueError("Replay schedule requires 20,000 updates")
        if step <= 50:
            return peak * step / 50
        if step <= 3000:
            return peak
        if step <= 7000:
            return peak / 2
        if step <= 7100:
            return peak / 2 + peak / 2 * (step - 7000) / 100
        return peak if step <= 15000 else peak / 2
    warmup = int(config.get("warmup_steps", 200))
    hold = int(config.get("hold_steps", warmup))
    floor = float(config.get("min_learning_rate", peak))
    if not 1 <= step <= end or not 0 <= warmup <= hold <= end:
        raise ValueError("invalid learning-rate schedule")
    if step <= warmup:
        return peak * step / max(1, warmup)
    if step <= hold:
        return peak
    return floor + (peak - floor) * (1 + math.cos(math.pi * (step - hold) / max(1, end - hold))) / 2


def token_losses(logits, labels, teacher_logits=None, temperature=1.0, chunk=256):
    """Sums over supervised next-token positions; never score padding or prompts."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    targets = labels[:, 1:].reshape(-1)
    keep = targets.ne(-100)
    count = int(keep.sum())
    zero = logits.reshape(-1)[0].float() * 0
    if not count:
        return zero, zero, 0
    student = logits[:, :-1].reshape(-1, logits.shape[-1])[keep]
    teacher = (
        None
        if teacher_logits is None
        else teacher_logits[:, :-1].reshape(-1, teacher_logits.shape[-1])[keep]
    )
    ce = zero
    kd = zero
    for start in range(0, count, chunk):
        part = student[start : start + chunk].float()
        ce = ce + F.cross_entropy(part, targets[keep][start : start + chunk], reduction="sum")
        if teacher is not None:
            kd = (
                kd
                + F.kl_div(
                    F.log_softmax(part / temperature, dim=-1),
                    F.softmax(
                        teacher[start : start + chunk].detach().float() / temperature, dim=-1
                    ),
                    reduction="sum",
                )
                * temperature**2
            )
    return ce, kd, count


def rng_state():
    return dict(
        torch=torch.get_rng_state(),
        numpy=np.random.get_state(),
        python=random.getstate(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if state["cuda"]:
        torch.cuda.set_rng_state_all(state["cuda"])


@torch.no_grad()
def load_trainable(model, state):
    expected = {n: p for n, p in model.named_parameters() if p.requires_grad}
    if set(expected) != set(state):
        raise ValueError("checkpoint parameter names differ from selected trainables")
    if any(expected[n].shape != t.shape or not torch.isfinite(t).all() for n, t in state.items()):
        raise ValueError("invalid checkpoint shape or nonfinite weights")
    for n, t in state.items():
        expected[n].copy_(t)


def save_resume(path, model, optimizer, stream, step, identity, **extra):
    atomic_save(
        path,
        dict(
            format="mixt-recovery-v2",
            step=step,
            identity=identity,
            trainable={n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad},
            optimizer=optimizer.state_dict(),
            stream=stream.state(),
            rng=rng_state(),
            **extra,
        ),
    )


def load_resume(path, model, optimizer, identity):
    # Resume files contain RNG objects; only load a locally generated trusted file.
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state["format"] != "mixt-recovery-v2" or state["identity"] != identity:
        raise ValueError("resume model/data/config identity differs")
    load_trainable(model, state["trainable"])
    optimizer.load_state_dict(state["optimizer"])
    restore_rng(state["rng"])
    return state, BatchStream(**state["stream"])
