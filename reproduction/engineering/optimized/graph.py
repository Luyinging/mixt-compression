"""StaticCache Graph execution, checks and pre-validation memory sampling.

Inference only; GPU revalidation is required in the target environment.
"""
from __future__ import annotations
import contextlib
import gc
import hashlib
import inspect
import math
import statistics
import time
torch = None
LIMITS = {'static_vs_dynamic': (0.03, 0.999), 'optimized_vs_original': (0.05, 0.999), 'graph_vs_own_eager': (0.03, 0.999)}

def require(condition, message):
    if not condition:
        raise RuntimeError(message)

def validate_cases(items, family):
    require(isinstance(items, list) and items, 'cases must be a nonempty JSON list')
    result, seen = ([], set())
    for item in items:
        require(isinstance(item, dict) and set(item) == {'batch', 'input_length', 'new_tokens'}, 'case fields must be exactly batch,input_length,new_tokens')
        require(all((type(v) is int for v in item.values())), 'case values must be integers')
        b, s, n = (item['batch'], item['input_length'], item['new_tokens'])
        require(b > 0 and s > 0 and (n >= 0), 'B/S must be positive; N=0 means pure Prefill')
        require(b in (1, 2, 4, 8), 'reviewed batch candidates are 1/2/4/8')
        require(family != 'llama' or s + max(n - 1, 0) <= 4096, 'Llama case exceeds native 4096 context')
        key = (b, s, n)
        require(key not in seen, 'duplicate case')
        seen.add(key)
        result.append(dict(item))
    return result

def check_positions(n):
    if n <= 1:
        return [0]
    return sorted({0, 1, min(2, n - 1), min(15, n - 1), n // 2, n - 1})

def case_name(case):
    return f"B{case['batch']}_S{case['input_length']}_N{case['new_tokens']}"

def timing_metrics(b, s, n, wall, first_host, prefill_ms, decode_ms, total_ms):
    require(all((math.isfinite(x) for x in (wall, first_host, prefill_ms, decode_ms, total_ms))), 'Nonfinite timing')
    require(wall >= first_host > 0 and prefill_ms > 0 and (total_ms > 0), 'Invalid timing order')
    require(n <= 1 or (wall > first_host and decode_ms > 0), 'Nonpositive decode interval')
    return {'host_wall_seconds': wall, 'host_ttft_ms': first_host * 1000 if n else None, 'host_prefill_ms': first_host * 1000, 'host_decode_ms': (wall - first_host) * 1000 if n > 1 else None, 'host_tpot_ms': (wall - first_host) * 1000 / (n - 1) if n > 1 else None, 'output_tokens_per_second_host_e2e': b * n / wall if n else None, 'prefill_input_tokens_per_second_host': b * s / first_host, 'decode_output_tokens_per_second_host': b * (n - 1) / (wall - first_host) if n > 1 else None, 'cuda_event_prefill_ms': prefill_ms, 'cuda_event_decode_ms': decode_ms if n > 1 else None, 'cuda_event_total_ms': total_ms, 'decode_ms_per_step_cuda_event': decode_ms / (n - 1) if n > 1 else None, 'decode_output_tokens_per_second_cuda_event': b * (n - 1) * 1000 / decode_ms if n > 1 else None, 'prefill_input_tokens_per_second_cuda_event': b * s * 1000 / prefill_ms}

def memory():
    return {'allocated_bytes': torch.cuda.memory_allocated(), 'reserved_bytes': torch.cuda.memory_reserved(), 'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'peak_reserved_bytes': torch.cuda.max_memory_reserved()}

def tensor_hash(value):
    return hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()

def compare(actual, reference, limit=None):
    a, b = (actual.float().reshape(-1), reference.float().reshape(-1))
    finite = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
    require(finite, 'Nonfinite correctness output')
    rel = float(torch.linalg.vector_norm(a - b) / torch.linalg.vector_norm(b).clamp_min(1e-12))
    cosine = float(torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)).clamp_min(1e-12))
    exact = bool(torch.equal(actual, reference))
    passed = exact if limit is None else rel <= limit[0] and cosine >= limit[1]
    return {'finite': finite, 'relative_l2': rel, 'cosine': cosine, 'exact_equal': exact, 'max_abs': float((a - b).abs().max()), 'passed': passed, 'top1_agreement': float((actual.argmax(-1) == reference.argmax(-1)).float().mean()), 'limits': None if limit is None else list(limit)}

def synthetic_ids(model, case, seed):
    b, s, n = (case['batch'], case['input_length'], case['new_tokens'])
    generator = torch.Generator(device='cpu').manual_seed(seed + s * 1009 + b * 17)
    high = min(model.config.vocab_size, 151643)
    ids = torch.randint(3, high, (b, s + max(n - 1, 0)), generator=generator)
    ids[:, 0] = model.config.bos_token_id or 1
    return ids

def forward(model, ids, cache, position=None, mask=None):
    return model(input_ids=ids, past_key_values=cache, use_cache=True, cache_position=position, position_ids=None if position is None else position.unsqueeze(0), attention_mask=mask, logits_to_keep=1, output_attentions=False, output_hidden_states=False, return_dict=True)

def new_static_cache(model, b, capacity):
    from transformers.cache_utils import StaticCache
    parameters = inspect.signature(StaticCache.__init__).parameters
    if 'max_batch_size' in parameters:
        cache = StaticCache(config=model.config, max_batch_size=b, max_cache_len=capacity, device=torch.device('cuda'), dtype=torch.bfloat16)
    else:
        cache = StaticCache(config=model.config, max_cache_len=capacity)
        require(all((type(layer).__name__ == 'StaticLayer' for layer in cache.layers)), 'Sliding/dynamic cache layers cannot enter this graph protocol')
        cache.early_initialization(batch_size=b, num_heads=model.config.num_key_value_heads, head_dim=getattr(model.config, 'head_dim', model.config.hidden_size // model.config.num_attention_heads), dtype=torch.bfloat16, device=torch.device('cuda'))
    require(not getattr(cache, 'offloading', False), 'Cache offloading unsupported')
    return cache

def cache_tensors(cache):
    if hasattr(cache, 'layers'):
        return [t for layer in cache.layers for t in (getattr(layer, 'keys', None), getattr(layer, 'values', None)) if isinstance(t, torch.Tensor)]
    return list(cache.key_cache) + list(cache.value_cache)

class GraphCase:

    def __init__(self, model, case, ids):
        self.model, self.case = (model, case)
        self.b, self.s, self.n = (case['batch'], case['input_length'], case['new_tokens'])
        self.capacity = self.s + max(self.n - 1, 0)
        self.ids = ids[:, :self.s].contiguous().clone()
        self.token = torch.zeros((self.b, 1), dtype=torch.long, device='cuda')
        self.position = torch.full((1,), self.s, dtype=torch.long, device='cuda')
        self.output_index = torch.full((1,), int(self.n > 0), dtype=torch.long, device='cuda')
        self.prefill_positions = torch.arange(self.s, device='cuda')
        self.key_positions = torch.arange(self.capacity, device='cuda').view(1, 1, 1, -1)
        self.generated = torch.full((self.b, self.n), -1, dtype=torch.long, device='cuda')
        self.prefill_mask = torch.empty((1, 1, self.s, self.capacity), dtype=torch.bfloat16, device='cuda')
        self.prefill_mask.copy_(torch.where(self.key_positions > self.prefill_positions.view(1, 1, -1, 1), torch.finfo(torch.bfloat16).min, 0.0))
        self.decode_mask = torch.empty((1, 1, 1, self.capacity), dtype=torch.bfloat16, device='cuda')
        self.cache = new_static_cache(model, self.b, self.capacity)
        self.prefill_graph = self.decode_graph = None
        self.prefill_logits = self.decode_logits = None

    def reset(self):
        self.cache.reset()
        self.position.fill_(self.s)
        self.output_index.fill_(int(self.n > 0))
        self.token.zero_()
        self.generated.fill_(-1)

    def _prefill(self):
        output = forward(self.model, self.ids, self.cache, self.prefill_positions, self.prefill_mask)
        self.prefill_logits = output.logits[:, -1, :]
        if self.n:
            torch.argmax(self.prefill_logits, dim=-1, keepdim=True, out=self.token)
            self.generated[:, :1].copy_(self.token)

    def _decode(self):
        self.decode_mask.copy_(torch.where(self.key_positions > self.position.view(1, 1, 1, 1), torch.finfo(torch.bfloat16).min, 0.0))
        output = forward(self.model, self.token, self.cache, self.position, self.decode_mask)
        self.decode_logits = output.logits[:, -1, :]
        torch.argmax(self.decode_logits, dim=-1, keepdim=True, out=self.token)
        self.generated.index_copy_(1, self.output_index, self.token)
        self.position.add_(1)
        self.output_index.add_(1)

    def validate_state(self):
        expected = self.capacity
        lengths = [int(self.cache.get_seq_length(i)) for i in range(self.model.config.num_hidden_layers)]
        require(lengths == [expected] * len(lengths), f'Cache lengths are not {expected}: {lengths}')
        require(int(self.position.cpu()[0]) == expected, 'GPU position did not advance')
        require(int(self.output_index.cpu()[0]) == self.n, 'GPU output index did not advance')
        require(bool((self.generated >= 0).all()), 'Output token buffer not fully written')
        final_logits = self.decode_logits if self.n > 1 else self.prefill_logits
        require(bool(torch.isfinite(final_logits).all()), 'Nonfinite final logits')
        return {'expected_cache_length': expected, 'per_layer_cache_lengths': lengths, 'output_tokens': self.b * self.n, 'decode_forwards': max(self.n - 1, 0), 'generated_sha256': tensor_hash(self.generated)}

    def trace(self, teacher_ids=None, graph=False):
        self.reset()
        trace = {}
        selected = set(check_positions(self.n))
        (self.prefill_graph.replay if graph else self._prefill)()
        trace[0] = self.prefill_logits.detach().cpu().clone()
        for step in range(1, self.n):
            if teacher_ids is not None:
                self.token.copy_(teacher_ids[:, self.s + step - 1:self.s + step])
            (self.decode_graph.replay if graph else self._decode)()
            if step in selected:
                trace[step] = self.decode_logits.detach().cpu().clone()
        torch.cuda.synchronize()
        state = self.validate_state()
        return (trace, self.generated.detach().cpu().clone(), state)

    def future_cache_oracle(self, teacher_ids, sink, label):
        if self.n < 2:
            sink.emit('cache_oracle', case_id=label, applicable=False, reason='no_decode', passed=True)
            return None
        self.reset()
        self.prefill_graph.replay()
        self.token.copy_(teacher_ids[:, self.s:self.s + 1])
        self.decode_graph.replay()
        clean = self.decode_logits.detach().cpu().clone()
        self.reset()
        self.prefill_graph.replay()
        tensors = cache_tensors(self.cache)
        snapshots = []
        for tensor in tensors:
            width = min(8, self.s)
            snapshots.append((tensor, tensor[:, :, :width, :].clone(), tensor[:, :, self.s - width:self.s, :].clone()))
            tensor[:, :, self.s:, :].fill_(17.0)
        self.token.copy_(teacher_ids[:, self.s:self.s + 1])
        self.decode_graph.replay()
        actual = self.decode_logits.detach().cpu().clone()
        metric = compare(actual, clean, LIMITS['graph_vs_own_eager'])
        prefix_unchanged = all((torch.equal(t[:, :, :a.shape[2], :], a) and torch.equal(t[:, :, self.s - b.shape[2]:self.s, :], b) for t, a, b in snapshots))
        expected_mask = torch.where(self.key_positions > self.s, torch.finfo(torch.bfloat16).min, 0.0).to(torch.bfloat16)
        mask_position_correct = torch.equal(self.decode_mask, expected_mask) and int(self.position.cpu()[0]) == self.s + 1 and (int(self.output_index.cpu()[0]) == 2)
        storage_unchanged = self.cache_addresses == [t.data_ptr() for t in cache_tensors(self.cache)]
        structural = prefix_unchanged and mask_position_correct and storage_unchanged
        passed = metric['passed'] and structural
        sink.emit('cache_oracle', case_id=label, applicable=True, passed=passed, future_poison=17.0, future_masked_logits=metric, prefix_first_last_positions=min(8, self.s), prefix_all_layers_kv_unchanged=prefix_unchanged, cache_tensors=len(tensors), outside_timing=True, clean_reference='same_graph_clean_cache', structural_checks_passed=structural, mask_position_correct=mask_position_correct, cache_storage_unchanged=storage_unchanged, numerical_review_required=not metric['passed'])
        require(structural, 'Future KV mask position / preserved prefix / cache storage oracle failed')
        self.reset()
        return metric

    def producer_v_ownership_oracle(self, sink, label):
        require(self.prefill_graph is None and self.decode_graph is None, 'Producer oracle must precede capture')
        self.reset()
        outputs = {}
        handles = []
        projectors = []
        before = []
        for index, layer in enumerate(self.model.model.layers):
            projector = layer.self_attn.v_proj
            projectors.append(projector)
            before.append(set(projector._forward_hooks))

            def remember(module, args, output, index=index):
                require(index not in outputs, 'V projector unexpectedly ran twice')
                require(isinstance(output, torch.Tensor), 'V projector must return a Tensor')
                outputs[index] = output
            handles.append(projector.register_forward_hook(remember))
        try:
            self._prefill()
        finally:
            for handle in handles:
                handle.remove()
        hooks_restored = all((set(projector._forward_hooks) == old for projector, old in zip(projectors, before)))
        require(hooks_restored, 'Diagnostic V hooks were not restored')
        require(len(outputs) == self.model.config.num_hidden_layers, 'Missing V producer observations')
        tensors = cache_tensors(self.cache)
        cache_pointers = {tensor.untyped_storage().data_ptr() for tensor in tensors}
        disjoint = all((value.untyped_storage().data_ptr() not in cache_pointers for value in outputs.values()))
        require(disjoint, 'V producer aliases native StaticCache backing storage')
        width = min(8, self.s)
        snapshots = [(tensor, tensor[:, :, :width, :].clone(), tensor[:, :, self.s - width:self.s, :].clone()) for tensor in tensors]
        for value in outputs.values():
            value.fill_(19.0)
        prefix_unchanged = all((torch.equal(t[:, :, :width, :], a) and torch.equal(t[:, :, self.s - width:self.s, :], b) for t, a, b in snapshots))
        passed = disjoint and prefix_unchanged and hooks_restored
        sink.emit('producer_v_oracle', case_id=label, execution='eager', outside_timing=True, passed=passed, producer_count=len(outputs), cache_tensors=len(tensors), producer_poison=19.0, all_producer_storage_disjoint_from_all_cache=disjoint, prefix_first_last_positions=width, prefix_all_layers_kv_unchanged=prefix_unchanged, diagnostic_hooks_restored=hooks_restored, formal_capture_has_diagnostic_hooks=False, graph_pool_producer_directly_poisoned=False)
        require(passed, 'V producer overwrite changed retained StaticCache prefix')
        self.reset()

def validate_trace(actual, reference, kind, sink, label, stage='seeded'):
    require(set(actual) == set(reference), 'Missing correctness positions')
    results = []
    for step in sorted(reference):
        result = compare(actual[step], reference[step], LIMITS[kind])
        sink.emit('check', case=label, kind=kind, stage=stage, output_token_index=step, numerical_review_required=not result['passed'], **result)
        results.append(result)
    return results

@contextlib.contextmanager
def forbid_capture(runtime):
    old_class, old_context = (runtime.cuda.CUDAGraph, runtime.cuda.graph)

    def forbidden(*args, **kwargs):
        raise RuntimeError('execution-memory must never construct or capture CUDA Graphs')
    runtime.cuda.CUDAGraph = runtime.cuda.graph = forbidden
    try:
        yield
    finally:
        runtime.cuda.CUDAGraph, runtime.cuda.graph = (old_class, old_context)

def clear_graphs(context, runtime):
    runtime.cuda.synchronize()
    if context is not None:
        for name in ('decode_graph', 'prefill_graph'):
            graph = getattr(context, name, None)
            if graph is not None:
                graph.reset()
            setattr(context, name, None)
        context.prefill_logits = context.decode_logits = None
    gc.collect()
    runtime.cuda.synchronize()

def cache_workspace_gate(context, candidate):
    cache = cache_tensors(context.cache)
    keys = lambda values: {(str(t.device), t.untyped_storage().data_ptr()) for t in values}
    cache_keys = keys(cache)
    require(len(cache_keys) == 2 * context.model.config.num_hidden_layers, 'Cache K/V backing storage aliases or is incomplete')
    require(not cache_keys & keys(candidate.workspace_tensors()), 'Arena aliases persistent KV cache')
    return [t.data_ptr() for t in cache]

def _capture_context(context):
    runtime = torch
    stream = runtime.cuda.current_stream()
    require(stream != runtime.cuda.default_stream(), 'Capture needs the dedicated non-default stream')
    context.reset()
    context._prefill()
    if context.n > 1:
        context._decode()
    context.reset()
    runtime.cuda.synchronize()
    context.prefill_graph = runtime.cuda.CUDAGraph()
    with runtime.cuda.graph(context.prefill_graph, stream=stream):
        context._prefill()
    if context.n > 1:
        context.decode_graph = runtime.cuda.CUDAGraph()
        with runtime.cuda.graph(context.decode_graph, stream=stream):
            context._decode()
    runtime.cuda.synchronize()
    context.reset()
    context.cache_addresses = [t.data_ptr() for t in cache_tensors(context.cache)]

def sample(context, *, graph):
    runtime = torch
    context.reset()
    if not graph:
        context.prefill_logits = context.decode_logits = None
    events = [runtime.cuda.Event(enable_timing=True) for _ in range(3)] if graph else None
    runtime.cuda.synchronize()
    runtime.cuda.reset_peak_memory_stats()
    before = memory()
    begun = time.perf_counter()
    if graph:
        events[0].record()
        context.prefill_graph.replay()
        events[1].record()
        events[1].synchronize()
    else:
        context._prefill()
        runtime.cuda.synchronize()
    first = time.perf_counter() - begun
    for _ in range(1, context.n):
        (context.decode_graph.replay if graph else context._decode)()
    if graph:
        events[2].record()
    runtime.cuda.synchronize()
    wall = time.perf_counter() - begun
    measured = memory()
    result = {'memory': measured, 'before_execution': before, 'memory_read_before_validation': True, 'memory_scope': 'graph_inclusive_diagnostic_only' if graph else 'never_captured_execution_peak'}
    if graph:
        start, middle, end = events
        result.update(timing_metrics(context.b, context.s, context.n, wall, first, start.elapsed_time(middle), middle.elapsed_time(end), start.elapsed_time(end)))
    result['state'] = context.validate_state()
    return result

def traces(context, stages):
    result = {}
    for stage, ids in stages.items():
        context.ids.copy_(ids[:, :context.s])
        result[stage], _, _ = context.trace(ids)
    return result

def poison_workspaces(candidate):
    seen = set()
    for tensor in candidate.workspace_tensors():
        storage = tensor.untyped_storage()
        key = (str(tensor.device), storage.data_ptr())
        if key in seen:
            continue
        seen.add(key)
        require(storage.nbytes() % tensor.element_size() == 0, 'Invalid workspace storage size')
        tensor.as_strided((storage.nbytes() // tensor.element_size(),), (1,), storage_offset=0).fill_(19.0)

def run_storage_case(model, args, sink, tracker):
    case = args.cases[0]
    label = case_name(case)
    runtime = torch
    ids_cpu = synthetic_ids(model, case, args.seed)
    changed_cpu = synthetic_ids(model, case, args.seed + 10000019)
    ids, changed = (ids_cpu.to('cuda'), changed_cpu.to('cuda'))
    stages = dict(seeded=ids, changed=changed, restored=ids)
    sink.emit('case_start', case=case, case_id=label, round=args.round, teacher_ids_sha256=tensor_hash(ids_cpu), changed_ids_sha256=tensor_hash(changed_cpu), numerical_failure_policy='record_not_certificate', graph_memory_excluded_from_target=True)
    original = GraphCase(model, case, ids)
    original_traces = traces(original, stages)
    clear_graphs(original, runtime)
    del original
    gc.collect()
    runtime.cuda.empty_cache()
    runtime.cuda.synchronize()
    sink.emit('memory_stage', stage='before_install', memory=memory())
    candidate = context = None
    numeric = []
    try:
        counts = sorted({case['batch'], case['batch'] * case['input_length']})
        candidate = install_storage_optimization(model, policy=args.policy, tokens=counts)
        runtime.cuda.synchronize()
        sink.emit('memory_stage', stage='after_prepare', memory=memory())
        sink.emit('storage_configuration', metadata=candidate.metadata())
        context = GraphCase(model, case, ids)
        addresses = cache_workspace_gate(context, candidate)
        context.producer_v_ownership_oracle(sink, label)
        eager = traces(context, stages)
        for stage in stages:
            numeric.extend(validate_trace(eager[stage], original_traces[stage], 'optimized_vs_original', sink, label, stage))
        numeric.extend(validate_trace(eager['restored'], eager['seeded'], 'graph_vs_own_eager', sink, label, 'eager_repeat_control'))
        poison_workspaces(candidate)
        context.ids.copy_(ids[:, :context.s])
        poison_trace, _, _ = context.trace(ids)
        numeric.extend(validate_trace(poison_trace, eager['seeded'], 'graph_vs_own_eager', sink, label, 'workspace_poison'))
        use_graph = args.measure == 'graph-speed'
        if use_graph:
            tracker.capture(context)
            for stage, value in stages.items():
                context.ids.copy_(value[:, :context.s])
                actual, _, _ = context.trace(value, graph=True)
                numeric.extend(validate_trace(actual, eager[stage], 'graph_vs_own_eager', sink, label, stage))
            context.ids.copy_(ids[:, :context.s])
            future = context.future_cache_oracle(ids, sink, label)
            if future is not None:
                numeric.append(future)
        context.ids.copy_(ids[:, :context.s])
        _, generated, _ = context.trace(graph=use_graph)
        expected_hash = tensor_hash(generated)
        for _ in range(args.warmup):
            sample(context, graph=use_graph)
        records = []
        for index in range(args.samples):
            record = sample(context, graph=use_graph)
            require(addresses == cache_workspace_gate(context, candidate), 'KV cache addresses moved')
            record['generated_matches_validation'] = record['state']['generated_sha256'] == expected_hash
            records.append(record)
            sink.emit('sample', sample_index=index, **record)
        sink.emit('summary', case=case, samples=len(records), all_recorded_numerical_checks_passed=all((x['passed'] for x in numeric)), greedy_repeat_exact=all((x['generated_matches_validation'] for x in records)), peak_allocated_bytes_median=statistics.median((x['memory']['peak_allocated_bytes'] for x in records)), host_tpot_ms_median=statistics.median((x['host_tpot_ms'] for x in records)) if use_graph and context.n > 1 else None, host_prefill_ms_median=statistics.median((x['host_prefill_ms'] for x in records)) if use_graph else None, correctness_certified=False, memory_target_eligible=not use_graph, graph_memory_subtracted=False)
    finally:
        clear_graphs(context, runtime)
        context = None
        gc.collect()
        runtime.cuda.synchronize()
        if candidate is not None:
            candidate.restore(graphs_destroyed=True)
            sink.emit('restored', graphs_destroyed_before_restore=True)

def cache_gate(context, candidate=None):
    tensors = cache_tensors(context.cache)
    keys = {(str(t.device), t.untyped_storage().data_ptr()) for t in tensors}
    require(len(tensors) == len(keys) == 2 * context.model.config.num_hidden_layers, 'Cache K/V backing storage aliases or is incomplete')
    if candidate is not None:
        workspace = {(str(t.device), t.untyped_storage().data_ptr()) for t in candidate.workspace_tensors()}
        require(not keys & workspace, 'Arena aliases persistent KV cache')
    return [t.data_ptr() for t in tensors]

class CountedGraph:

    def __init__(self, graph, receipt, key):
        self.graph, self.receipt, self.key = (graph, receipt, key)

    def replay(self):
        result = self.graph.replay()
        self.receipt[self.key] += 1
        return result

    def reset(self):
        return self.graph.reset()

class ExecutionTracker:

    def __init__(self):
        self.record = dict(captured_prefill=False, captured_decode=False, cuda_graph_ever_created=False, prefill_replay_count=0, decode_replay_count=0, counts_include_validation_warmup_samples=True)

    def capture(self, context):
        _capture_context(context)
        self.record.update(captured_prefill=True, captured_decode=context.n > 1, cuda_graph_ever_created=True)
        context.prefill_graph = CountedGraph(context.prefill_graph, self.record, 'prefill_replay_count')
        if context.decode_graph is not None:
            context.decode_graph = CountedGraph(context.decode_graph, self.record, 'decode_replay_count')

def run_dense(model, args, sink, tracker):
    case, runtime = (args.cases[0], torch)
    label = case_name(case)
    ids_cpu = synthetic_ids(model, case, args.seed)
    changed_cpu = synthetic_ids(model, case, args.seed + 10000019)
    ids, changed = (ids_cpu.to('cuda'), changed_cpu.to('cuda'))
    stages = dict(seeded=ids, changed=changed, restored=ids)
    sink.emit('case_start', case=case, case_id=label, round=args.round, teacher_ids_sha256=tensor_hash(ids_cpu), changed_ids_sha256=tensor_hash(changed_cpu), numerical_failure_policy='record_not_certificate', graph_memory_excluded_from_target=True)
    sink.emit('memory_stage', stage='before_install', memory=memory())
    sink.emit('storage_configuration', metadata=dict(policy='dense', applicability='not_applicable', candidate_installed=False, workspace_policy='native_model_only', original_weight_offload=False))
    sink.emit('memory_stage', stage='after_prepare', memory=memory())
    sink.emit('workspace_oracle', applicable=False, status='not_applicable', reason='public_dense_has_no_candidate_workspace')
    context = None
    numeric = []
    try:
        context = GraphCase(model, case, ids)
        addresses = cache_gate(context)
        sink.emit('cache_workspace_gate', passed=True, cache_tensors=len(addresses), cache_storage_count=len(addresses), workspace_alias_gate_applicable=False)
        context.producer_v_ownership_oracle(sink, label)
        eager = traces(context, stages)
        numeric.extend(validate_trace(eager['restored'], eager['seeded'], 'graph_vs_own_eager', sink, label, 'eager_repeat_control'))
        use_graph = args.measure == 'graph-speed'
        if use_graph:
            tracker.capture(context)
            for stage, value in stages.items():
                context.ids.copy_(value[:, :context.s])
                actual, _, _ = context.trace(value, graph=True)
                numeric.extend(validate_trace(actual, eager[stage], 'graph_vs_own_eager', sink, label, stage))
            context.ids.copy_(ids[:, :context.s])
            future = context.future_cache_oracle(ids, sink, label)
            if future is not None:
                numeric.append(future)
        context.ids.copy_(ids[:, :context.s])
        _, generated, _ = context.trace(graph=use_graph)
        expected_hash = tensor_hash(generated)
        for _ in range(args.warmup):
            sample(context, graph=use_graph)
        records = []
        for index in range(args.samples):
            record = sample(context, graph=use_graph)
            require(addresses == cache_gate(context), 'KV cache addresses moved')
            record['generated_matches_validation'] = record['state']['generated_sha256'] == expected_hash
            records.append(record)
            sink.emit('sample', sample_index=index, **record)
        sink.emit('summary', case=case, samples=len(records), all_recorded_numerical_checks_passed=all((x['passed'] for x in numeric)), greedy_repeat_exact=all((x['generated_matches_validation'] for x in records)), peak_allocated_bytes_median=statistics.median((x['memory']['peak_allocated_bytes'] for x in records)), host_tpot_ms_median=statistics.median((x['host_tpot_ms'] for x in records)) if use_graph and context.n > 1 else None, host_prefill_ms_median=statistics.median((x['host_prefill_ms'] for x in records)) if use_graph else None, correctness_certified=False, memory_target_eligible=not use_graph, graph_memory_subtracted=False)
    finally:
        clear_graphs(context, runtime)
        context = None
        gc.collect()
        runtime.cuda.synchronize()
        sink.emit('restored', applicable=False, status='not_applicable', reason='public_dense_no_candidate_installed', graphs_destroyed_before_restore=True)
