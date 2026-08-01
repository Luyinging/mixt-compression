"""Closed-form ALS initialization for the explicit MixT brick layout."""

from __future__ import annotations

import argparse
import json
from collections.abc import Iterable
from pathlib import Path

import torch

from .layers import HybridMixTLinear, MixTLinear


def branch_layout(n_t: int) -> list[tuple[int, int]]:
    """Return (left passthrough legs, right passthrough legs) for each branch."""
    return [(branch, n_t - 1 - branch) for branch in range(n_t)]


def _kron3(d: int, left: int, local: torch.Tensor, right: int) -> torch.Tensor:
    result = local.contiguous()
    if left:
        result = torch.kron(torch.eye(d ** left, dtype=local.dtype, device=local.device), result.contiguous())
    if right:
        result = torch.kron(result.contiguous(), torch.eye(d ** right, dtype=local.dtype, device=local.device))
    return result


def _partial_trace(
    residual: torch.Tensor, d: int, left: int, k_out: int, k_in: int, right: int
) -> torch.Tensor:
    """Partial trace over the passthrough legs for one branch."""
    dl, dr = d ** left, d ** right
    out_local, in_local = d ** k_out, d ** k_in
    shaped = residual.reshape(dl, out_local, dr, dl, in_local, dr)
    return torch.einsum("aobaib->oi", shaped)


@torch.no_grad()
def als_fit(
    weight: torch.Tensor,
    *,
    d: int,
    n_t: int,
    k_in: int,
    k_out: int,
    sweeps: int = 60,
    tolerance: float = 1e-7,
) -> tuple[list[torch.Tensor], dict]:
    """Minimize relative Frobenius error by closed-form branch updates.

    The representation is linear in every branch brick and jointly convex in
    the brick entries. Each coordinate update is the exact least-squares
    minimizer with the other branches fixed.
    """
    if weight.ndim != 2:
        raise ValueError("weight must be a matrix with shape (out_features, in_features)")
    layout = branch_layout(n_t)
    expected = (d ** (k_out + n_t - 1), d ** (k_in + n_t - 1))
    if tuple(weight.shape) != expected:
        raise ValueError(f"expected weight shape {expected}, got {tuple(weight.shape)}")

    matrices = [
        torch.zeros(d ** k_out, d ** k_in, device=weight.device, dtype=weight.dtype)
        for _ in layout
    ]
    estimate = torch.zeros_like(weight)
    scale = 1.0 / n_t
    denominator = float(d ** (n_t - 1))
    norm = weight.norm().clamp_min(1e-30)
    history = []
    previous = float("inf")
    for _ in range(sweeps):
        for index, (left, right) in enumerate(layout):
            old = _kron3(d, left, matrices[index], right)
            residual = weight - (estimate - scale * old)
            updated = n_t * _partial_trace(residual, d, left, k_out, k_in, right) / denominator
            estimate = estimate - scale * old + scale * _kron3(d, left, updated, right)
            matrices[index] = updated
        relative = float(((weight - estimate).norm() / norm).item())
        history.append(relative)
        if previous - relative < tolerance * max(previous, 1e-12):
            break
        previous = relative
    return matrices, {"rel_fro_error": history[-1], "sweeps": len(history), "history": history}


@torch.no_grad()
def initialize_mixt_linear(module: MixTLinear, dense_weight: torch.Tensor, *, sweeps=60, tolerance=1e-7) -> dict:
    """Fit a power-of-d MixT layer and verify the brick-to-forward layout."""
    target = dense_weight.detach().to(module.bricks.device, torch.float32).contiguous()
    matrices, result = als_fit(
        target,
        d=module.d,
        n_t=module.n_t,
        k_in=module.k_in,
        k_out=module.k_out,
        sweeps=sweeps,
        tolerance=tolerance,
    )
    # MixTLinear stores forward matrices as (input_local, output_local).
    module.bricks.copy_(torch.stack([matrix.transpose(0, 1) for matrix in matrices]).to(module.bricks.dtype))
    if module.bias is not None:
        module.bias.zero_()
    materialized = module.materialize_weight().float()
    rel_layout = float(((materialized - target).norm() / target.norm().clamp_min(1e-30)).item())
    if abs(rel_layout - result["rel_fro_error"]) > 1e-5:
        raise RuntimeError(
            "MixT forward/layout verification failed: ALS objective and materialized "
            f"forward differ ({result['rel_fro_error']:.3e} vs {rel_layout:.3e})"
        )
    result["materialized_rel_fro_error"] = rel_layout
    result["spectral_rel_error"] = float(
        torch.linalg.matrix_norm(target - materialized, ord=2)
        .div(torch.linalg.matrix_norm(target, ord=2).clamp_min(1e-30))
        .item()
    )
    return result


@torch.no_grad()
def initialize_hybrid_mixt(module: HybridMixTLinear, dense: torch.nn.Linear, *, sweeps=60, tolerance=1e-7) -> dict:
    """Initialize each disjoint hybrid block with its Frobenius-optimal rule."""
    weight = dense.weight.detach().to(module.main.bricks.device, torch.float32)
    main_weight = weight[: module.main_out, : module.main_in]
    result = initialize_mixt_linear(module.main, main_weight, sweeps=sweeps, tolerance=tolerance)
    if module.tail_to_main is not None:
        module.tail_to_main.load_from_dense(weight[: module.main_out, module.main_in :])
    if module.main_to_tail is not None:
        module.main_to_tail.load_from_dense(weight[module.main_out :, : module.main_in])
    if module.tail_to_tail is not None:
        module.tail_to_tail.weight.copy_(
            weight[module.main_out :, module.main_in :].to(module.tail_to_tail.weight.dtype)
        )
    if module.bias is not None:
        if dense.bias is None:
            module.bias.zero_()
        else:
            module.bias.copy_(dense.bias.detach().to(module.bias.dtype))
    complete = module.materialize_weight().float()
    result["full_rel_fro_error"] = float(
        ((weight - complete).norm() / weight.norm().clamp_min(1e-30)).item()
    )
    result["full_spectral_rel_error"] = float(
        torch.linalg.matrix_norm(weight - complete, ord=2)
        .div(torch.linalg.matrix_norm(weight, ord=2).clamp_min(1e-30))
        .item()
    )
    return result


def _self_test() -> None:
    torch.manual_seed(0)
    module = MixTLinear(32, 32, d=2, n_t=4, dtype=torch.float64)
    truth = torch.randn_like(module.bricks)
    with torch.no_grad():
        module.bricks.copy_(truth)
    weight = module.materialize_weight()
    recovered = MixTLinear(32, 32, d=2, n_t=4, dtype=torch.float64)
    info = initialize_mixt_linear(recovered, weight, sweeps=200, tolerance=1e-14)
    # Initialization intentionally computes in fp32 so the production path is
    # identical for bf16/fp16 checkpoints; residual round-off is expected.
    assert info["rel_fro_error"] < 1e-6, info
    assert all(
        info["history"][index + 1] <= info["history"][index] + 1e-6
        for index in range(len(info["history"]) - 1)
    )
    print(json.dumps(info, indent=2))


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--config", type=Path, help="Qwen recovery YAML configuration")
    parser.add_argument("--output-dir", type=Path, help="incremental checkpoint directory")
    parser.add_argument("--device", default="cuda", help="model device, e.g. cuda:0 or cpu")
    args = parser.parse_args(argv)
    if args.self_test:
        _self_test()
        return
    if args.config is None:
        parser.error("--config is required unless --self-test is used")

    from .adapters import compression_manifest
    from .checkpointing import save_incremental_checkpoint
    from .config import load_yaml
    from .runtime import load_compressed_model

    config = load_yaml(args.config)
    model, specs, reports, trainable = load_compressed_model(config, device=args.device, initialize=True)
    output_dir = args.output_dir or Path(config["training"]["output_dir"]) / "init"
    manifest = compression_manifest(config, specs)
    manifest["trainable_parameters"] = trainable
    manifest["initialization"] = {
        "objective": "minimize relative Frobenius error by iterative closed-form ALS updates",
        "reports": reports,
    }
    save_incremental_checkpoint(model, output_dir, manifest=manifest, step=0)
    (output_dir / "initialization_quality.json").write_text(
        json.dumps(reports, indent=2) + "\n", encoding="utf-8"
    )
    print(f"saved {len(reports)} initialized MixT modules to {output_dir}")


if __name__ == "__main__":
    main()
