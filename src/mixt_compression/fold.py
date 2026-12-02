"""Fold a local-MPO checkpoint into the unchanged MixT deployment structure."""

import argparse
import copy
import json
from pathlib import Path

import torch

from .mpo import contract
from .recovery import atomic_json, atomic_save, file_sha


def fold_checkpoint(initialization, checkpoint, output):
    if output.exists():
        raise FileExistsError("Use a fresh folded-checkpoint directory")
    manifest = json.loads((initialization / "manifest.json").read_text())
    if manifest["config"]["compression"]["method"] != "local_mpo":
        raise ValueError("Expected local_mpo initialization")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    folded = {k: v for k, v in state.items() if ".local_cores." not in k}
    consumed = set(folded)
    for name, layout in manifest["layouts"].items():
        prefix = name + (
            ".operator"
            if manifest["config"]["compression"].get("coordinate", "identity") != "identity"
            else ""
        )
        matrices = []
        for branch, shapes in enumerate(layout["core_shapes"]):
            keys = [f"{prefix}.local_cores.{branch}.{i}" for i in range(len(shapes))]
            if any(list(state[k].shape) != shape for k, shape in zip(keys, shapes)):
                raise ValueError("Core shape mismatch")
            matrices.append(contract([state[k] for k in keys]).t().contiguous())
            consumed.update(keys)
        folded[prefix + ".bricks"] = torch.stack(matrices)
    if consumed != set(state):
        raise ValueError("Unrecognized checkpoint entries")
    if not all(torch.isfinite(v).all() for v in folded.values()):
        raise ValueError("Nonfinite weights")
    new = copy.deepcopy(manifest)
    new["config"]["compression"]["method"] = "mixt"
    new["folded_from_sha256"] = file_sha(checkpoint)
    new["trainable_parameters"] = sum(v.numel() for v in folded.values())
    for name, layout in new["layouts"].items():
        layout.pop("core_shapes", None)
        layout["method"] = "mixt"
        prefix = name + (
            ".operator"
            if new["config"]["compression"].get("coordinate", "identity") != "identity"
            else ""
        )
        layout["trainable_parameters"] = folded[prefix + ".bricks"].numel()
        if "matching" in layout:
            layout["original_initialization_matching"] = layout.pop("matching")
    output.mkdir(parents=True)
    atomic_save(output / "trainable_state.pt", folded)
    new["weights_sha256"] = file_sha(output / "trainable_state.pt")
    atomic_json(output / "manifest.json", new)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    fold_checkpoint(a.init, a.checkpoint, a.out)


if __name__ == "__main__":
    main()
