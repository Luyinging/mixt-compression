"""One GPU, one operator implementation, one shape, one timing mode per process."""
import argparse
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback
import torch
from operators import BlockMPO, MPO, mixt
from prepare import atomic_json, sha256
from backend_env import configure


METHODS = ['mixt_reference', 'mixt_optimized', 'mpo_coarse_lr', 'mpo_coarse_rl',
           'mpo_block_lr', 'mpo_block_rl']


def gpu_snapshot():
    uuid = os.environ['CUDA_VISIBLE_DEVICES']
    raw = subprocess.check_output(['nvidia-smi', '-i', uuid,
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True)
    pids = [int(x) for x in raw.splitlines() if x.strip().isdigit()]
    foreign = [pid for pid in pids if pid != os.getpid()]
    if foreign:
        raise RuntimeError(f'External GPU processes observed; measurement rejected: {foreign}')
    fields = ['uuid', 'temperature.gpu', 'clocks.current.sm', 'clocks.current.memory',
              'power.draw', 'memory.used', 'utilization.gpu']
    values = subprocess.check_output(['nvidia-smi', '-i', uuid, '--query-gpu=' + ','.join(fields),
                                      '--format=csv,noheader,nounits'], text=True).strip().split(',')
    return dict(values=dict(zip(fields, [v.strip() for v in values])), pids=pids,
                foreign_pids=foreign, unix_time=time.time())


def process_memory():
    try:
        rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_gpu_memory',
                                        '--format=csv,noheader,nounits'], text=True).splitlines()
        return sum(int(row.split(',')[1]) * 1024 ** 2 for row in rows
                   if int(row.split(',')[0]) == os.getpid())
    except (ValueError, subprocess.SubprocessError):
        return None


def stats(samples):
    ordered = sorted(samples)
    return dict(median=statistics.median(samples), minimum=min(samples),
                p95=ordered[max(0, math.ceil(len(samples) * .95) - 1)], samples=samples)


def elapsed(fn, iterations):
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    start = time.perf_counter()
    begin.record()
    for _ in range(iterations):
        fn()
    end.record()
    end.synchronize()
    return begin.elapsed_time(end) / iterations, (time.perf_counter() - start) * 1000 / iterations


def build(asset, method, x, optimized_root):
    workspace, tensors, details = [], [], {}
    if method == 'mixt_optimized':
        configure()
        sys.path.insert(0, str(Path(optimized_root).resolve()))
        from optimized import h100
        raw = asset['bricks'].to(device='cuda', dtype=torch.bfloat16)
        packed = h100.pack_gates(raw)
        del raw
        activation = torch.empty(h100.activation_prelayout_shape(x.shape[0], asset['bricks'].shape[1]),
                                 device='cuda', dtype=torch.bfloat16)
        output = torch.empty(x.shape[0], asset['weight'].shape[0], device='cuda', dtype=torch.bfloat16)
        tensors, workspace = [packed], [activation, output]
        def fn():
            h100.pack_activation(x, out=activation)
            return h100.run(activation, packed, out=output)
        policy = os.environ.get('MIXT_DECODE_SPLIT_K', 'auto')
        splits = h100.decode_splits(x.shape[0], asset['bricks'].shape[1], asset['bricks'].shape[2]) if policy == 'auto' else int(policy)
        details['split_k_policy'] = policy
        details['split_k'] = min(splits if x.shape[0] <= 8 else 1, asset['bricks'].shape[1] // h100.STAGE_K)
        details['online_activation_pack_included'] = True
        details['source_hashes'] = {str(p): sha256(p) for p in Path(h100.__file__).parent.iterdir()
                                    if p.is_file() and p.suffix in ('.py', '.cu', '.cuh', '.h')}
    elif method == 'mixt_reference':
        tensors = [m.t().contiguous().to(device='cuda', dtype=torch.bfloat16) for m in asset['bricks']]
        fn = lambda: mixt(x, tensors)
    elif method.startswith('mpo_'):
        reverse = method.endswith('_rl')
        if method.startswith('mpo_coarse'):
            op = MPO([c.to(device='cuda', dtype=torch.bfloat16) for c in asset['coarse']], reverse)
            tensors = op.matrices
        else:
            op = BlockMPO([[c.to(device='cuda', dtype=torch.bfloat16) for c in cs]
                           for cs in asset['blocks']], reverse)
            tensors = [t for b in op.blocks for t in b.matrices]
        fn = lambda: op(x)
        details['contraction_resources'] = op.resources(x.shape[0])
    else:
        raise ValueError(method)
    return fn, sum(t.numel() * t.element_size() for t in tensors), sum(t.numel() * t.element_size() for t in workspace), details


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Equal GEMM accumulation policy; BF16 parameters and activations throughout.
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if torch.cuda.device_count() != 1:
        raise RuntimeError('Set CUDA_VISIBLE_DEVICES to exactly one exclusive GPU before launching.')
    manifest = json.loads((Path(args.assets) / 'manifest.json').read_text())
    record = manifest['records'][args.kind]
    asset_path = Path(args.assets) / f'{args.kind}.pt'
    if sha256(asset_path) != record['asset_sha256']:
        raise RuntimeError('Asset hash mismatch')
    asset = torch.load(asset_path, map_location='cpu', weights_only=True, mmap=True)
    torch.manual_seed(20261112)
    x_cpu = torch.randn(args.tokens, record['input_dim']).to(torch.bfloat16)
    x = x_cpu.cuda()
    del x_cpu
    torch.cuda.synchronize()
    gpu_before = gpu_snapshot()
    baseline = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    process_nvml_bytes=process_memory())
    start = time.perf_counter()
    fn, weight_bytes, workspace_bytes, details = build(asset, args.method, x, args.optimized_root)
    # The graph does not own external weights. Retain their Python closure.
    eager_fn = fn
    first = fn()  # Includes first-use compilation; explicitly outside timing.
    torch.cuda.synchronize()
    setup_seconds = time.perf_counter() - start
    w_ref = asset['weight'].cuda()
    expected = x.float() @ w_ref.t()
    delta = first.float() - expected
    numerical = dict(relative_l2=float(delta.norm() / expected.norm()), max_absolute=float(delta.abs().max()),
                     output_finite=bool(torch.isfinite(first).all()), reference='common FP32 operator, TF32 off')
    if not numerical['output_finite'] or numerical['relative_l2'] > manifest['bf16_action_acceptance_relative_l2']:
        raise RuntimeError(f'BF16 numerical acceptance failed: {numerical}')
    del first, expected, delta, w_ref
    gc.collect()
    torch.cuda.empty_cache()
    warmup = []
    stable = False
    for i in range(60):
        ms, _ = elapsed(fn, 1)
        warmup.append(ms)
        if i >= 19:
            old, new = statistics.median(warmup[-10:-5]), statistics.median(warmup[-5:])
            if abs(new / max(old, 1e-12) - 1) < .05:
                stable = True
                break
    # No output tensors retained by reference/MPO between calls.
    # Optimized MixT output and activation buffers remain and are explicitly counted.
    torch.cuda.synchronize()
    gc.collect()
    torch.cuda.empty_cache()
    eager_resident = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                          process_nvml_bytes=process_memory())
    graph = None
    capture_memory = None
    if args.mode == 'graph':
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(3):
                fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            graph_output = fn()
        capture_memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                              peak_reserved_bytes=torch.cuda.max_memory_reserved())
        # Keep graph output alive so its buffer remains valid and memory is counted.
        graph.replay()
        torch.cuda.synchronize()
        captured = graph_output.clone()
        eager_check = fn()
        graph_error = float((captured.float() - eager_check.float()).norm() /
                            eager_check.float().norm().clamp_min(1e-20))
        numerical['graph_vs_eager_relative_l2'] = graph_error
        if not math.isfinite(graph_error) or graph_error > 1e-5:
            raise RuntimeError(f'CUDA Graph numerical check failed: {graph_error}')
        del captured, eager_check
        gc.collect()
        torch.cuda.empty_cache()
        fn = graph.replay
    resident = dict(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                    process_nvml_bytes=process_memory())
    live_tensor_lower_bound = x.numel() * x.element_size() + weight_bytes + workspace_bytes
    assert resident['allocated'] >= live_tensor_lower_bound, (resident, live_tensor_lower_bound)
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    estimate, _ = elapsed(fn, 3)
    iterations = min(100, max(1, math.ceil(10 / max(estimate, .001))))
    torch.cuda.reset_peak_memory_stats()
    cuda_ms, wall_ms = [], []
    for _ in range(args.samples):
        device, wall = elapsed(fn, iterations)
        cuda_ms.append(device)
        wall_ms.append(wall)
    gpu_after = gpu_snapshot()
    steady_peak_allocated = torch.cuda.max_memory_allocated()
    steady_peak_reserved = torch.cuda.max_memory_reserved()
    peak_allocated = max(steady_peak_allocated, (capture_memory or {}).get('peak_allocated_bytes', 0))
    peak_reserved = max(steady_peak_reserved, (capture_memory or {}).get('peak_reserved_bytes', 0))
    memory = dict(baseline_with_input=baseline, prepared_weights_bytes=weight_bytes,
                  prepared_workspace_and_output_bytes=workspace_bytes,
                  input_bytes=x.numel() * x.element_size(), eager_resident=eager_resident,
                  mode_resident=resident, peak_allocated_bytes=peak_allocated,
                  peak_reserved_bytes=peak_reserved, capture_peak=capture_memory,
                  steady_replay_peak_allocated_bytes=steady_peak_allocated,
                  steady_replay_peak_reserved_bytes=steady_peak_reserved,
                  peak_scope='Maximum of capture and steady measurement; setup/correctness reference excluded.',
                  incremental_peak_allocated_bytes=peak_allocated - resident['allocated'],
                  live_tensor_lower_bound_bytes=live_tensor_lower_bound,
                  post_timing_process_nvml_bytes=process_memory(),
                  nvml_note='Resident samples, not an instantaneous NVML peak; allocator peak is separately reported.')
    prop = torch.cuda.get_device_properties(0)
    result = dict(status='completed', kind=args.kind, method=args.method, tokens=args.tokens,
                  mode=args.mode, round=args.round, dtype='bfloat16', numerical=numerical,
                  setup_and_first_call_seconds=setup_seconds, memory=memory, details=details,
                  warmup_calls=len(warmup), warmup_stable=stable, warmup_cuda_ms=warmup,
                  batch_iterations=iterations, latency_cuda_ms=stats(cuda_ms), latency_wall_ms=stats(wall_ms),
                  asset_sha256=record['asset_sha256'], checkpoint_sha256=manifest['checkpoint_sha256'],
                  gpu_name=prop.name, gpu_uuid=str(getattr(prop, 'uuid', 'unavailable')),
                  gpu_samples=[gpu_before, gpu_after], pid=os.getpid(),
                  ownership_note='No external PID observed at start/end samples; not continuous exclusion.',
                  torch_version=torch.__version__, cuda_version=torch.version.cuda,
                  kernel_environment={k: v for k, v in os.environ.items()
                                      if k.startswith('MIXT_') or k in ['CUDA_HOME', 'CUDA_VISIBLE_DEVICES']},
                  bf16_reduced_precision_reduction=False, tf32=False,
                  graph_external_tensor_owner_retained=True,
                  script_hashes={p.name: sha256(p) for p in Path(__file__).parent.glob('*.py')})
    atomic_json(args.output, result)
    print(json.dumps({k: result[k] for k in ['status', 'kind', 'method', 'tokens', 'mode', 'round']}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--assets', required=True)
    p.add_argument('--kind', choices=['q', 'gate', 'down'], required=True)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--tokens', type=int, required=True)
    p.add_argument('--mode', choices=['eager', 'graph'], required=True)
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--samples', type=int, default=15)
    p.add_argument('--optimized-root', default=str(Path(__file__).resolve().parents[1]))
    p.add_argument('--output', required=True)
    args = p.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    try:
        run(args)
    except Exception as exc:
        atomic_json(args.output, dict(status='failed', method=args.method, kind=args.kind,
                                     tokens=args.tokens, mode=args.mode, round=args.round,
                                     error=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
