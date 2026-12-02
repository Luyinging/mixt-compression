"""Native compressed operators in the shared Hugging Face Llama/SDPA model."""
import gc
import json
from pathlib import Path
import sys
import torch

ROOT = Path(__file__).resolve().parent
EXPERIMENT = ROOT
sys.path.insert(0, str(EXPERIMENT / 'x5_v2'))
from operators import MPO, BlockMPO, mixt
from two_core import NativeTwoCore, dense as two_core_dense
from prepare import sha256
from backend_env import configure
configure()
OPTIMIZED_ROOT = ROOT
sys.path.insert(0, str(OPTIMIZED_ROOT))
from optimized import h100, llama_ops
from optimized.splitk_reduce import reduce_swiglu
from transformers import AutoModelForCausalLM

import os
BASE = Path(os.environ.get('MIXT_MODEL', 'MODEL_PATH_REQUIRED'))
CHECKPOINTS = {key: Path(os.environ.get(env, 'CHECKPOINT_REQUIRED')) for key,env in
    [('mixt','MIXT_CHECKPOINT'),('mpo','MPO_CHECKPOINT'),('two_core','MPO2_CHECKPOINT')]}
EXPECTED = {}
METHODS = ['mixt_optimized','mpo_budget','mpo_same_coarse','mpo_same_block','two_core_auto','two_core_left']
KINDS = ['q', 'k', 'v', 'o', 'gate', 'up', 'down']


def name_for(layer, kind):
    part = 'self_attn' if kind in KINDS[:4] else 'mlp'
    return f'model.layers.{layer}.{part}.{kind}_proj'


class Workspace:
    """Buffers shared across sequential decoder layers, never with persistent KV."""
    def __init__(self):
        self.buffers = {}

    def get(self, key, shape):
        identity = (key, tuple(shape))
        if identity not in self.buffers:
            assert not torch.cuda.is_current_stream_capturing(), identity
            self.buffers[identity] = torch.empty(shape, device='cuda', dtype=torch.bfloat16)
        return self.buffers[identity]


class Projection(torch.nn.Module):
    def __init__(self, source, method, kind, workspace):
        super().__init__()
        self.method, self.kind, self.workspace = method, kind, workspace
        self.cpu_bricks = source.get('bricks')
        if method.startswith('mixt'):
            raw = source['bricks'].cuda().bfloat16()
            self.kin, self.kout = raw.shape[1:]
            self.in_features, self.out_features = self.kin * 8, self.kout * 8
            if method == 'mixt_optimized':
                self.register_buffer('packed', h100.pack_gates(raw))
            else:
                self.register_buffer('bricks', raw)
        elif method.startswith('two_core'):
            cores = [c.cuda().bfloat16() for c in source['cores']]
            self.op = NativeTwoCore(cores, None if method == 'two_core_auto' else 'left')
            self.in_features = self.op.m1 * self.op.m2
            self.out_features = self.op.n1 * self.op.n2
        else:
            if method == 'mpo_same_block':
                reverse = kind in ['gate', 'up']
                cores = [[c.cuda().bfloat16() for c in cs] for cs in source['blocks']]
                self.op = BlockMPO(cores, reverse)
                matrices = [m for block in self.op.blocks for m in block.matrices]
                self.in_features, self.out_features = self.op.di * 8, self.op.do * 8
            else:
                reverse = kind == 'down'
                cores = [c.cuda().bfloat16() for c in source['coarse' if method == 'mpo_same_coarse' else 'cores']]
                self.op = MPO(cores, reverse)
                matrices = self.op.matrices
                self.in_features = int(torch.tensor([c.shape[1] for c in cores]).prod())
                self.out_features = int(torch.tensor([c.shape[2] for c in cores]).prod())
            self.reverse = reverse
            for i, matrix in enumerate(matrices):
                self.register_buffer(f'core_matrix_{i}', matrix)

    def forward(self, x):
        shape = x.shape[:-1]
        flat = x.reshape(-1, self.in_features).contiguous()
        if self.method == 'mixt_optimized':
            activation = self.workspace.get('projection_input', h100.activation_prelayout_shape(flat.shape[0], self.kin))
            # DynamicCache retains V directly on its first update. The established
            # optimized attention implementation likewise gives V fresh storage.
            output = (torch.empty(flat.shape[0], self.out_features, device='cuda', dtype=torch.bfloat16)
                      if self.kind == 'v' else
                      self.workspace.get('projection_' + self.kind, (flat.shape[0], self.out_features)))
            h100.pack_activation(flat, out=activation)
            result = h100.run(activation, self.packed, out=output)
        elif self.method == 'mixt_reference':
            result = mixt(flat, [m.t() for m in self.bricks])
        else:
            result = self.op(flat)
        return result.reshape(*shape, self.out_features)


class MLP(torch.nn.Module):
    def __init__(self, projections, workspace, optimized):
        super().__init__()
        for k, p in projections.items():
            setattr(self, k + '_proj', p)
        self.workspace, self.optimized = workspace, optimized

    def forward(self, x):
        shape, rows = x.shape[:-1], x.numel() // x.shape[-1]
        width = self.gate_proj.out_features
        pool = self.workspace
        if not self.optimized:
            gate, up = self.gate_proj(x).reshape(rows, width), self.up_proj(x).reshape(rows, width)
            hidden = pool.get('mlp_swiglu', (rows, width))
            llama_ops.swiglu(gate, up, hidden)
            return self.down_proj(hidden).reshape(*shape, 4096)
        activation = pool.get('mlp_input', h100.activation_prelayout_shape(rows, 512))
        gate, up = [pool.get('mlp_' + k, (rows, width)) for k in ['gate', 'up']]
        hidden = pool.get('mlp_hidden_common', h100.activation_prelayout_shape(rows, 2048))
        output = pool.get('mlp_output', (rows, 4096))
        h100.pack_activation(x.reshape(rows, 4096).contiguous(), out=activation)
        if rows == 1 and h100.decode_splits(rows, 512, 2048) > 1:
            g = h100.run(activation, self.gate_proj.packed, out=gate, partials_only=True)
            u = h100.run(activation, self.up_proj.packed, out=up, partials_only=True)
            reduce_swiglu(g, u, hidden)
        else:
            h100.run(activation, self.gate_proj.packed, out=gate)
            h100.run(activation, self.up_proj.packed, out=up)
            llama_ops.swiglu(gate, up, hidden, common=True)
        return h100.run(hidden, self.down_proj.packed, out=output).reshape(*shape, 4096)


@torch.inference_mode()
def check_projection(module, source, method):
    generator = torch.Generator(device='cpu').manual_seed(20261112)
    x = torch.randn(2, module.in_features, generator=generator).bfloat16().cuda()
    actual = module(x).float().clone()
    if method.startswith('two_core'):
        # FP32 dense oracle exists only in validation, never in deployed forward.
        expected = torch.nn.functional.linear(x.float(), two_core_dense([c.cuda().float() for c in source['cores']]))
    elif method == 'mpo_budget':
        reference_op = MPO([c.cuda().float() for c in source['cores']], module.reverse)
        expected = reference_op(x.float())
    else:
        expected = mixt(x.float(), [m.t().contiguous().cuda().float() for m in source['bricks']])
    error = float((actual - expected).norm() / expected.norm())
    assert torch.isfinite(actual).all() and error < .02, (method, module.kind, error)
    return error


@torch.inference_mode()
def load_model(method, assets, validate=True):
    arm = 'two_core' if method.startswith('two_core') else ('mpo' if method == 'mpo_budget' else 'mixt')
    checkpoint = CHECKPOINTS[arm]
    if not checkpoint.is_file():raise FileNotFoundError(f'Set the checkpoint environment variable for {arm}')
    EXPECTED[arm] = sha256(checkpoint)
    state = torch.load(checkpoint, map_location='cpu', mmap=True, weights_only=True)
    manifest = json.loads((assets / 'manifest.json').read_text()) if method.startswith('mpo_same') else None
    if manifest:
        assert manifest['status'] == 'completed' and manifest['checkpoint_sha256'] == EXPECTED['mixt']
    model, loading = AutoModelForCausalLM.from_pretrained(
        str(BASE), local_files_only=True, torch_dtype=torch.bfloat16, attn_implementation='sdpa',
        low_cpu_mem_usage=True, output_loading_info=True)
    assert not loading['missing_keys'] and not loading.get('mismatched_keys') and not loading.get('error_msgs')
    allowed_extra = {f'model.layers.{i}.self_attn.rotary_emb.inv_freq' for i in range(32)}
    assert set(loading['unexpected_keys']).issubset(allowed_extra)
    model.requires_grad_(False).eval()
    model.config.use_cache = True
    model.config.pretraining_tp = 1
    workspace = Workspace()
    records = []
    consumed = set()
    for layer in range(15, 32):
        projections = {}
        for kind in KINDS:
            name = name_for(layer, kind)
            if method.startswith('mpo_same'):
                item = manifest['records'][name]
                path = assets / item['file']
                assert sha256(path) == item['sha256']
                source = torch.load(path, map_location='cpu', mmap=True, weights_only=True)
                consumed.add(name + '.bricks')
            elif arm == 'mixt':
                source = dict(bricks=state[name + '.bricks'].bfloat16().float())
                consumed.add(name + '.bricks')
            else:
                keys = [name + f'.cores.{i}' for i in range(2 if arm == 'two_core' else 3)]
                source = dict(cores=[state[k] for k in keys])
                consumed.update(keys)
            module = Projection(source, method, kind, workspace).eval()
            error = check_projection(module, source, method) if validate else None
            records.append(dict(name=name, bf16_relative_l2=error,
                parameters=sum(t.numel() for t in module.buffers()),
                direction=module.op.direction if method.startswith('two_core') else (('rl' if module.reverse else 'lr') if hasattr(module, 'reverse') else None)))
            if kind in KINDS[:4]:
                setattr(model.model.layers[layer].self_attn, kind + '_proj', module)
            else:
                projections[kind] = module
        model.model.layers[layer].mlp = MLP(projections, workspace, method == 'mixt_optimized').eval()
        for label in ['input_layernorm', 'post_attention_layernorm']:
            key = f'model.layers.{layer}.{label}.weight'
            getattr(model.model.layers[layer], label).weight.copy_(state[key].bfloat16())
            consumed.add(key)
    assert consumed == set(state), (consumed ^ set(state))
    model.cuda()
    assert all(p.dtype == torch.bfloat16 for p in model.parameters())
    assert model.model.rotary_emb.inv_freq.dtype == torch.float32
    # Projection-check buffers used only for 2 rows must not inflate deployment memory.
    workspace.buffers.clear()
    del state, source, module
    gc.collect()
    torch.cuda.empty_cache()
    weight_tensors = list(model.parameters()) + [b for n, b in model.named_buffers() if 'rotary' not in n]
    metadata = dict(method=method, checkpoint=str(checkpoint), checkpoint_sha256=EXPECTED[arm],
        parameter_dtype='bfloat16 including recovered RMSNorm weights', rope_dtype='float32',
        compressed_projections=len(records), projections=records,
        deployed_weight_bytes=sum(t.numel() * t.element_size() for t in weight_tensors),
        attention='shared unmodified HF SDPA', optimized_mixt='existing TMA/auto-Split-K projection kernels and fused MLP activation layout; HF attention/RMSNorm unchanged',
        native_only=True, final_task_quality_certified=False)
    return model, workspace, metadata
