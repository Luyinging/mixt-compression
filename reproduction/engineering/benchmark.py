"""Isolated whole-model native inference with actual autoregressive KV updates."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time
import traceback

os.environ.update(HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', TOKENIZERS_PARALLELISM='false')
os.environ.pop('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE', None)
os.environ['NVIDIA_TF32_OVERRIDE'] = '0'
import torch
import transformers
from model_adapter import load_model, METHODS, ROOT, OPTIMIZED_ROOT, BASE
from optimized import graph
graph.torch = torch
sys.path.insert(0, str(ROOT / 'x5_v2'))
from prepare import atomic_json, sha256
import importlib.util
spec = importlib.util.spec_from_file_location('operator_worker', ROOT / 'x5_v2/worker.py')
operator_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(operator_worker)
gpu_snapshot, process_memory = operator_worker.gpu_snapshot, operator_worker.process_memory


class Sink:
    def __init__(self):
        self.records = []

    def emit(self, event, **record):
        self.records.append(dict(event=event, **record))


def sample(context, captured):
    context.reset()
    if not captured:
        context.prefill_logits = context.decode_logits = None
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    events = [torch.cuda.Event(enable_timing=True) for _ in range(3)]
    start = time.perf_counter()
    events[0].record()
    (context.prefill_graph.replay if captured else context._prefill)()
    events[1].record()
    first_token = context.token.cpu()  # First token becomes available to the host.
    first = time.perf_counter() - start
    for _ in range(1, context.n):
        (context.decode_graph.replay if captured else context._decode)()
    events[2].record()
    generated = context.generated.cpu()
    torch.cuda.synchronize()
    wall = time.perf_counter() - start
    memory = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                  peak_reserved_bytes=torch.cuda.max_memory_reserved())
    metrics = graph.timing_metrics(context.b, context.s, context.n, wall, first,
        events[0].elapsed_time(events[1]), events[1].elapsed_time(events[2]), events[0].elapsed_time(events[2]))
    state = context.validate_state()
    assert torch.equal(first_token, generated[:, :1])
    return dict(**metrics, memory=memory, state=state), generated


def dynamic_trace(model, ids, case):
    from transformers.cache_utils import DynamicCache
    cache = DynamicCache()
    selected = set(graph.check_positions(case['new_tokens']))
    trace = {}
    s = case['input_length']
    trace[0] = graph.forward(model, ids[:, :s], cache).logits[:, -1].cpu()
    for i in range(1, case['new_tokens']):
        logits = graph.forward(model, ids[:, s + i - 1:s + i], cache).logits[:, -1]
        if i in selected:
            trace[i] = logits.cpu()
    return trace


def compare_traces(actual, reference, label):
    assert set(actual) == set(reference)
    result = {str(i): graph.compare(actual[i], reference[i], (.03, .999)) for i in sorted(actual)}
    assert all(r['passed'] for r in result.values()), (label, result)
    return result


def eager_future_cache_check(context, ids):
    context.reset()
    context._prefill()
    context.token.copy_(ids[:, context.s:context.s + 1])
    context._decode()
    clean = context.decode_logits.cpu().clone()
    context.reset()
    context._prefill()
    cache = graph.cache_tensors(context.cache)
    prefix = [t[:, :, :min(8, context.s)].clone() for t in cache]
    for t in cache:
        t[:, :, context.s:].fill_(17)
    context.token.copy_(ids[:, context.s:context.s + 1])
    context._decode()
    result = graph.compare(context.decode_logits.cpu(), clean, (.03, .999))
    result['prefix_unchanged'] = all(torch.equal(t[:, :, :p.shape[2]], p) for t, p in zip(cache, prefix))
    assert result['passed'] and result['prefix_unchanged'], result
    context.reset()
    return result


@torch.inference_mode()
def run(args):
    torch.set_num_threads(2)
    assert transformers.__version__ == '4.51.0'
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (9, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    assert not torch._C._get_cublas_allow_tf32()
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.manual_seed(20261112)
    before = gpu_snapshot()
    case = dict(batch=args.batch, input_length=args.input_length, new_tokens=args.new_tokens)
    progress = args.output.with_suffix('.progress.json')
    atomic_json(progress, dict(stage='loading_and_checking_projections', method=args.method, time=time.time()))
    setup_started = time.monotonic()
    model, workspace, metadata = load_model(args.method, args.assets)
    ids = graph.synthetic_ids(model, case, 20261112).cuda()
    prompt_hash = graph.tensor_hash(ids)
    checks = {}
    reused = None
    if args.validation_reference:
        reference = json.loads(args.validation_reference.read_text())
        assert reference['status'] == 'completed' and reference['method'] == args.method
        assert reference['case'] == case and reference['mode'] == 'graph' and reference['round'] == 0
        assert reference['model']['checkpoint_sha256'] == metadata['checkpoint_sha256']
        assert reference['protocol']['prompt_sha256'] == prompt_hash
        assert all(sha256(Path(path)) == digest for path, digest in reference['source_hashes'].items())
        reused = torch.load(args.validation_reference.with_suffix('.trace.pt'), map_location='cpu', weights_only=True)
        assert torch.equal(reused['input_ids'], ids.cpu())
        checks['reused_validation'] = dict(result=str(args.validation_reference),
            result_sha256=sha256(args.validation_reference),
            trace_sha256=sha256(args.validation_reference.with_suffix('.trace.pt')),
            identity_checks_passed=True,
            scope='Reuse same-method/shape first-round cache and eager references with identical checkpoint, inputs and source hashes. New captures and every measured greedy sequence are checked against them.')
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        context = graph.GraphCase(model, case, ids)
        atomic_json(progress, dict(stage='validating_cache_and_eager_outputs', time=time.time()))
        sink = Sink()
        if reused is None:
            teacher_trace, _, _ = context.trace(ids, graph=False)
            reference_dynamic = dynamic_trace(model, ids, case)
            checks['static_vs_dynamic'] = compare_traces(teacher_trace, reference_dynamic, 'static_vs_dynamic')
            del reference_dynamic
            context.producer_v_ownership_oracle(sink, args.method)
            assert all(r['passed'] for r in sink.records)
            eager_trace, eager_generated, _ = context.trace(graph=False)
        else:
            teacher_trace, eager_trace, eager_generated = (reused[k] for k in ['teacher_logits', 'greedy_logits', 'greedy_ids'])
            if args.mode == 'eager':
                current, _, _ = context.trace(ids, graph=False)
                checks['eager_vs_first_round'] = compare_traces(current, teacher_trace, 'eager_repeat')
                del current
        checks['cache_oracles'] = sink.records
        context.reset()
        context.prefill_logits = context.decode_logits = None
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        capture_peak = None
        if args.mode == 'graph':
            atomic_json(progress, dict(stage='capturing_and_checking_graphs', time=time.time()))
            torch.cuda.reset_peak_memory_stats()
            graph._capture_context(context)
            capture_peak = dict(peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                                peak_reserved_bytes=torch.cuda.max_memory_reserved())
            actual_teacher, _, _ = context.trace(ids, graph=True)
            checks['graph_teacher_vs_eager'] = compare_traces(actual_teacher, teacher_trace, 'graph_teacher')
            actual_greedy, generated, _ = context.trace(graph=True)
            checks['graph_greedy_vs_eager'] = compare_traces(actual_greedy, eager_trace, 'graph_greedy')
            assert torch.equal(generated, eager_generated), 'Graph changes the own-model greedy sequence'
            del actual_teacher, actual_greedy, generated
            if reused is None:
                context.future_cache_oracle(ids, sink, args.method)
                assert all(r['passed'] for r in sink.records)
        elif reused is None:
            checks['eager_future_cache'] = eager_future_cache_check(context, ids)
        atomic_json(progress, dict(stage='warming_and_measuring', time=time.time()))
        for _ in range(args.warmup):
            sample(context, args.mode == 'graph')
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        resident = dict(allocated_bytes=torch.cuda.memory_allocated(), reserved_bytes=torch.cuda.memory_reserved(),
                        nvml_bytes=process_memory())
        rows = []
        for _ in range(args.samples):
            row, generated = sample(context, args.mode == 'graph')
            assert torch.equal(generated, eager_generated), 'Greedy sequence changed across repeats'
            rows.append(row)
        peak_allocated = max([r['memory']['peak_allocated_bytes'] for r in rows] +
                             ([capture_peak['peak_allocated_bytes']] if capture_peak else []))
        peak_reserved = max([r['memory']['peak_reserved_bytes'] for r in rows] +
                            ([capture_peak['peak_reserved_bytes']] if capture_peak else []))
        memory = dict(resident=resident, capture_peak=capture_peak,
                      peak_allocated_bytes=peak_allocated, peak_reserved_bytes=peak_reserved,
                      post_timing_nvml_bytes=process_memory(),
                      kv_bytes=sum(t.numel() * t.element_size() for t in graph.cache_tensors(context.cache)),
                      shared_workspace_bytes=sum(t.numel() * t.element_size() for t in workspace.buffers.values()),
                      scope='All resident model weights, full KV cache and workspace; graph peak includes capture; excludes loading and numerical-validation references.',
                      nvml_note='Resident samples, not instantaneous physical-memory peak.')
        assert resident['allocated_bytes'] >= metadata['deployed_weight_bytes'] + memory['kv_bytes']
    after = gpu_snapshot()
    torch.save(dict(teacher_logits=teacher_trace, greedy_logits=eager_trace, greedy_ids=eager_generated,
                    input_ids=ids.cpu()), args.output.with_suffix('.trace.pt'))
    metric_names = ['host_ttft_ms', 'host_tpot_ms', 'host_wall_seconds', 'output_tokens_per_second_host_e2e',
                    'cuda_event_prefill_ms', 'decode_ms_per_step_cuda_event', 'decode_output_tokens_per_second_host']
    summary = {k: statistics.median(r[k] for r in rows) for k in metric_names}
    record = dict(status='completed', method=args.method, mode=args.mode, round=args.round, case=case,
        samples=rows, medians=summary, memory=memory, model=metadata, checks=checks,
        setup_validation_and_measurement_seconds=time.monotonic() - setup_started,
        protocol=dict(input='fixed seeded synthetic tokens; identical prompts and teacher-forced validation IDs for every arm',
            prompt_sha256=prompt_hash, synthetic_inputs=True, fixed_output_length=True, ignore_eos=True,
            timing='Warm resident model and preallocated StaticCache. Host TTFT includes first-token D2H; TPOT covers remaining N-1 autoregressive steps and final generated-token D2H. Tokenization, loading, graph capture, cache allocation/reset excluded.',
            precision='BF16 parameters and activations, including recovered RMSNorm weights; FP32 RoPE; TF32 off',
            independent_process=True, native_mpo_only=True, final_task_accuracy_certified=False),
        gpu_samples=[before, after], software=dict(torch=torch.__version__, cuda=torch.version.cuda, transformers=transformers.__version__),
        source_hashes={str(p): sha256(p) for p in [*ROOT.glob('*.py'), ROOT/'x5_v2/operators.py',
                        *list((OPTIMIZED_ROOT/'optimized').glob('*.py'))]},
        base_config_sha256=sha256(BASE/'config.json'))
    atomic_json(args.output, record)
    atomic_json(progress, dict(stage='completed', time=time.time()))
    print(json.dumps(dict(method=args.method, mode=args.mode, case=case, medians=summary, memory=memory)), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--batch', type=int, default=1)
    p.add_argument('--input-length', type=int, required=True)
    p.add_argument('--new-tokens', type=int, default=32)
    p.add_argument('--mode', choices=['graph', 'eager'], required=True)
    p.add_argument('--samples', type=int, default=3)
    p.add_argument('--warmup', type=int, default=1)
    p.add_argument('--round', type=int, default=0)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--validation-reference', type=Path)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    assert not args.output.exists()
    try:
        run(args)
    except BaseException as exc:
        atomic_json(args.output, dict(status='failed', method=args.method, mode=args.mode,
                    error=str(exc), traceback=traceback.format_exc()))
        raise


if __name__ == '__main__':
    main()
