"""Freeze actual BF16 MixT operators and prepare numerically equivalent MPOs on CPU."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import torch
from operators import BlockMPO, MPO, dense_from_mixt, local_mpos, mixt, tt_dense, tt_svd


KINDS = {
    'q': ('self_attn.q_proj', [16, 16, 16], [16, 16, 16]),
    'gate': ('mlp.gate_proj', [16, 16, 16], [16, 32, 32]),
    'down': ('mlp.down_proj', [16, 32, 32], [16, 16, 16]),
}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(8 * 1024 ** 2), b''):
            h.update(b)
    return h.hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--threads', type=int, default=2)
    p.add_argument('--layer', type=int, default=31)
    args = p.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(20261112)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'manifest.json').exists():
        raise RuntimeError('Assets are immutable: select a new output directory.')
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=True, mmap=True)
    if 'state_dict' in state:
        state = state['state_dict']
    manifest = dict(status='preparing', source_checkpoint=args.checkpoint,
                    checkpoint_sha256=sha256(args.checkpoint), torch_version=torch.__version__,
                    cpu_threads=args.threads, cuda_initialized=torch.cuda.is_initialized(),
                    operator_definition='BF16-rounded bricks, exact mean of four local terms; no bias',
                    conversion_dtype='float64', svd_relative_tail_tolerance=1e-10,
                    stored_assets_dtype='float32', fp32_acceptance_relative_l2=1e-5,
                    bf16_action_acceptance_relative_l2=0.02, records={})
    atomic_json(out / 'manifest.json', manifest)
    for kind, (suffix, ii, oo) in KINDS.items():
        key = f'model.layers.{args.layer}.{suffix}.bricks'
        if key not in state:
            raise KeyError((key, list(state)[:8]))
        print(json.dumps(dict(stage='start', kind=kind, key=key)), flush=True)
        start = time.perf_counter()
        bricks = state[key].to(torch.bfloat16).float().contiguous()
        mats = [m.t().contiguous().double() for m in bricks]
        w = dense_from_mixt(mats)
        dense_seconds = time.perf_counter() - start
        start = time.perf_counter()
        coarse, coarse_report = tt_svd(w, ii, oo, tolerance=1e-10)
        coarse_seconds = time.perf_counter() - start
        coarse = [c.float() for c in coarse]
        coarse_error = float((tt_dense(coarse).double() - w).norm() / w.norm())
        print(json.dumps(dict(stage='coarse_complete', kind=kind, seconds=coarse_seconds,
                              ranks=coarse_report['ranks'], error=coarse_error)), flush=True)
        start = time.perf_counter()
        blocks64, block_reports = local_mpos(mats, tolerance=1e-10)
        blocks = [[c.float() for c in cs] for cs in blocks64]
        block_seconds = time.perf_counter() - start
        local_errors = [float((tt_dense(cs).double() - m).norm() / m.norm())
                        for cs, m in zip(blocks, mats)]
        x = torch.randn(8, w.shape[1]).to(torch.bfloat16).float()
        expected = x.double() @ w.t()
        functions = {'mixt_reference': lambda t: mixt(t, [m.float() for m in mats])}
        for label, cls, cores in [('mpo_coarse', MPO, coarse), ('mpo_block', BlockMPO, blocks)]:
            for rev in (False, True):
                functions[label + ('_rl' if rev else '_lr')] = cls(cores, rev)
        action_errors = {name: float((f(x).double() - expected).norm() / expected.norm())
                         for name, f in functions.items()}
        assert max([coarse_error, *local_errors, *action_errors.values()]) < 1e-5
        costs = {}
        for name, f in functions.items():
            if hasattr(f, 'resources'):
                costs[name] = {str(t): f.resources(t) for t in [1, 8, 32, 128, 512, 2048]}
        input_dim, output_dim = w.shape[1], w.shape[0]
        for t in [1, 8, 32, 128, 512, 2048]:
            costs.setdefault('mixt', {})[str(t)] = dict(
                gemm_flops=2 * t * 8 * bricks.numel(), stored_parameters=bricks.numel(),
                addition_and_scaling_flops=4 * t * output_dim)
            costs.setdefault('dense_cached', {})[str(t)] = dict(
                gemm_flops=2 * t * input_dim * output_dim, stored_parameters=w.numel())
        asset = out / f'{kind}.pt'
        torch.save(dict(bricks=bricks, weight=w.float(), coarse=coarse, blocks=blocks), asset)
        record = dict(key=key, asset=str(asset), asset_sha256=sha256(asset),
                      operator_bricks_sha256=hashlib.sha256(bricks.numpy().tobytes()).hexdigest(),
                      input_dim=input_dim, output_dim=output_dim,
                      preparation_seconds=dict(dense=dense_seconds, coarse=coarse_seconds, block=block_seconds),
                      coarse=dict(**coarse_report, input_factors=ii, output_factors=oo,
                                  fp32_weight_relative_error=coarse_error),
                      local_block_reports=block_reports, fp32_local_weight_relative_errors=local_errors,
                      fp32_action_relative_errors=action_errors, costs=costs)
        manifest['records'][kind] = record
        atomic_json(out / 'manifest.json', manifest)
        print(json.dumps(dict(stage='complete', kind=kind, action_errors=action_errors)), flush=True)
        del w, mats, coarse, blocks, blocks64, asset, functions
    manifest['status'] = 'cpu_prepared_and_validated_gpu_pending'
    manifest['cuda_initialized'] = torch.cuda.is_initialized()
    assert not manifest['cuda_initialized']
    atomic_json(out / 'manifest.json', manifest)


if __name__ == '__main__':
    main()
