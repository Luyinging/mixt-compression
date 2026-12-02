"""H100 Llama MLP and Q/K/V/O primitives.

Inference only; GPU revalidation is required in the target environment.
"""
from __future__ import annotations
import math
import os
from dataclasses import dataclass
from typing import Callable, Mapping
import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from . import h100
HIDDEN = 4096
INTERMEDIATE = 16384
DEFAULT_EPS = 1e-05

@triton.jit
def _rmsnorm_kernel(x, weight, out, FEATURES: tl.constexpr, EPS: tl.constexpr, COMMON_OUTPUT: tl.constexpr, BLOCK: tl.constexpr):
    token = tl.program_id(0)
    h = tl.arange(0, BLOCK)
    mask = h < FEATURES
    values = tl.load(x + token * FEATURES + h, mask=mask, other=0.0).to(tl.float32)
    variance = tl.sum(values * values, axis=0) / FEATURES
    normalized_bf16 = (values * tl.rsqrt(variance + EPS)).to(tl.bfloat16)
    gamma = tl.load(weight + h, mask=mask, other=0.0).to(tl.float32)
    result = normalized_bf16.to(tl.float32) * gamma
    if COMMON_OUTPUT:
        k: tl.constexpr = FEATURES // 8
        destination = ((h & 7) + 8 * (h // k)) * (k // 8) + h // 8 % (k // 8)
    else:
        destination = h
    tl.store(out + token * FEATURES + destination, result, mask=mask)

@triton.jit
def _swiglu_kernel(gate, up, out, FEATURES: tl.constexpr, ELEMENTS: tl.constexpr, COMMON_OUTPUT: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = index < ELEMENTS
    g = tl.load(gate + index, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up + index, mask=mask, other=0.0).to(tl.float32)
    silu_bf16 = tl.div_rn(g, 1.0 + libdevice.exp(-g)).to(tl.bfloat16)
    result = silu_bf16.to(tl.float32) * u
    if COMMON_OUTPUT:
        k: tl.constexpr = FEATURES // 8
        token = index // FEATURES
        h = index % FEATURES
        physical = ((h & 7) + 8 * (h // k)) * (k // 8) + h // 8 % (k // 8)
        destination = token * FEATURES + physical
    else:
        destination = index
    tl.store(out + destination, result, mask=mask)

def _check_tensor(name: str, tensor: torch.Tensor, shape: tuple[int, ...] | None=None, device: torch.device | None=None) -> None:
    if tensor.dtype != torch.bfloat16 or not tensor.is_cuda or (not tensor.is_contiguous()):
        raise ValueError(f'{name} must be contiguous CUDA BF16')
    if shape is not None and tuple(tensor.shape) != shape:
        raise ValueError(f'{name} shape {tuple(tensor.shape)} does not match {shape}')
    if device is not None and tensor.device != device:
        raise ValueError(f'{name} must be on {device}, not {tensor.device}')

def _common_shape(tokens: int, features: int) -> tuple[int, int, int]:
    if features < 64 or features & features - 1:
        raise ValueError('common-layout extent must be a power of two >=64')
    return (tokens, 64, features // 64)

def _check_eps(eps: float) -> float:
    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('RMSNorm epsilon must be finite and positive')
    return eps

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, out: torch.Tensor, *, eps: float=DEFAULT_EPS, common: bool=False) -> torch.Tensor:
    _check_tensor('x', x)
    if x.ndim != 2 or min(x.shape) <= 0:
        raise ValueError('x must have shape [positive T, positive features]')
    tokens, features = map(int, x.shape)
    _check_tensor('RMSNorm weight', weight, (features,), x.device)
    shape = _common_shape(tokens, features) if common else (tokens, features)
    _check_tensor('RMSNorm output', out, shape, x.device)
    eps = _check_eps(eps)
    block = triton.next_power_of_2(features)
    if block > 65536:
        raise ValueError('RMSNorm supports feature extents up to 65536')
    _rmsnorm_kernel[tokens,](x, weight, out, FEATURES=features, EPS=eps, COMMON_OUTPUT=common, BLOCK=block, num_warps=4 if block <= 4096 else 8, enable_fp_fusion=False)
    return out

def swiglu(gate: torch.Tensor, up: torch.Tensor, out: torch.Tensor, *, common: bool=False) -> torch.Tensor:
    _check_tensor('gate', gate)
    if gate.ndim != 2 or min(gate.shape) <= 0:
        raise ValueError('gate must have shape [positive T, positive features]')
    tokens, features = map(int, gate.shape)
    _check_tensor('up', up, (tokens, features), gate.device)
    shape = _common_shape(tokens, features) if common else (tokens, features)
    _check_tensor('SwiGLU output', out, shape, gate.device)
    elements = tokens * features
    block = 1024
    _swiglu_kernel[triton.cdiv(elements, block),](gate, up, out, FEATURES=features, ELEMENTS=elements, COMMON_OUTPUT=common, BLOCK=block, num_warps=4, enable_fp_fusion=False)
    return out

@dataclass(frozen=True)
class BackendBinding:
    name: str
    pack_gates: Callable
    run: Callable
H100_BACKEND = BackendBinding(name='common_activation_tma_ab_async_160t_pg8_regacc', pack_gates=h100.pack_gates, run=h100.run)

@dataclass(frozen=True)
class ProjectorWeights:
    in_features: int
    out_features: int
    gates: torch.Tensor
    packed_gates: torch.Tensor

@dataclass(frozen=True)
class LayerWeights:
    rms_weight: torch.Tensor
    eps: float
    gate: ProjectorWeights
    up: ProjectorWeights
    down: ProjectorWeights
    backend: BackendBinding

@dataclass
class Workspace:
    normalized: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    swiglu: torch.Tensor
    output: torch.Tensor

def prepare_weights(gates: Mapping[str, torch.Tensor], rms_weight: torch.Tensor, eps: float=DEFAULT_EPS) -> LayerWeights:
    _check_tensor('RMSNorm weight', rms_weight, (HIDDEN,))
    eps = _check_eps(eps)
    expected = {'gate': (HIDDEN, INTERMEDIATE), 'up': (HIDDEN, INTERMEDIATE), 'down': (INTERMEDIATE, HIDDEN)}
    for name, (din, dout) in expected.items():
        if name not in gates:
            raise KeyError(f'missing Llama projector {name!r}')
        _check_tensor(name, gates[name], (4, din // 8, dout // 8), rms_weight.device)
    backend = H100_BACKEND
    prepared = {name: ProjectorWeights(in_features=din, out_features=dout, gates=gates[name], packed_gates=backend.pack_gates(gates[name])) for name, (din, dout) in expected.items()}
    return LayerWeights(rms_weight=rms_weight, eps=eps, gate=prepared['gate'], up=prepared['up'], down=prepared['down'], backend=backend)

def new_workspace(tokens: int, weights: LayerWeights) -> Workspace:
    if not isinstance(tokens, int) or isinstance(tokens, bool) or tokens <= 0:
        raise ValueError('tokens must be a positive integer')
    kwargs = {'device': weights.rms_weight.device, 'dtype': torch.bfloat16}
    return Workspace(normalized=torch.empty(_common_shape(tokens, HIDDEN), **kwargs), gate=torch.empty((tokens, INTERMEDIATE), **kwargs), up=torch.empty((tokens, INTERMEDIATE), **kwargs), swiglu=torch.empty(_common_shape(tokens, INTERMEDIATE), **kwargs), output=torch.empty((tokens, HIDDEN), **kwargs))

def run(x: torch.Tensor, weights: LayerWeights, workspace: Workspace) -> torch.Tensor:
    _check_tensor('x', x, tuple(workspace.output.shape), weights.rms_weight.device)
    rmsnorm(x, weights.rms_weight, workspace.normalized, eps=weights.eps, common=True)
    if (x.shape[0] == 1 and os.environ.get('MIXT_FUSE_DECODE_SWIGLU','0') == '1'
            and h100.decode_splits(1,512,2048) > 1
            and os.environ.get('MIXT_DECODE_SPLIT_K','auto') != '1'):
        from .splitk_reduce import reduce_swiglu
        gate=h100.run(workspace.normalized,weights.gate.packed_gates,out=workspace.gate,partials_only=True)
        up=h100.run(workspace.normalized,weights.up.packed_gates,out=workspace.up,partials_only=True)
        reduce_swiglu(gate,up,workspace.swiglu)
        weights.backend.run(workspace.swiglu,weights.down.packed_gates,out=workspace.output)
        return workspace.output
    weights.backend.run(workspace.normalized, weights.gate.packed_gates, out=workspace.gate)
    weights.backend.run(workspace.normalized, weights.up.packed_gates, out=workspace.up)
    swiglu(workspace.gate, workspace.up, workspace.swiglu, common=True)
    weights.backend.run(workspace.swiglu, weights.down.packed_gates, out=workspace.output)
    return workspace.output
ATTENTION_K = ATTENTION_N = 512
ATTENTION_KINDS = ('q', 'k', 'v', 'o')

def _check_attention_tensor(name: str, value: torch.Tensor, shape: tuple[int, ...], device=None) -> None:
    if not isinstance(value, torch.Tensor) or not value.is_cuda or value.is_meta or (value.dtype != torch.bfloat16) or (not value.is_contiguous()) or (tuple(value.shape) != shape) or (device is not None and value.device != device):
        raise ValueError(f'{name} must be contiguous CUDA BF16 {shape} on {device}')

@dataclass(frozen=True)
class AttentionWeights:
    projectors: Mapping[str, ProjectorWeights]
    rms_weight: torch.Tensor
    eps: float
    backend: BackendBinding

@dataclass
class AttentionWorkspace:
    qkv_common: torch.Tensor
    o_common: torch.Tensor
    q: torch.Tensor
    k: torch.Tensor
    o: torch.Tensor

@torch.no_grad()
def prepare_attention_weights(gates: Mapping[str, torch.Tensor], rms_weight: torch.Tensor, eps: float=1e-05) -> AttentionWeights:
    _check_attention_tensor('input RMSNorm weight', rms_weight, (HIDDEN,))
    if set(gates) != set(ATTENTION_KINDS):
        raise ValueError('Exactly q/k/v/o prepared gates are required')
    eps = float(eps)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('RMSNorm epsilon must be finite and positive')
    for kind in ATTENTION_KINDS:
        _check_attention_tensor(f'{kind} gates', gates[kind], (4, ATTENTION_K, ATTENTION_N), rms_weight.device)
    projectors = {kind: ProjectorWeights(in_features=HIDDEN, out_features=HIDDEN, gates=gates[kind], packed_gates=H100_BACKEND.pack_gates(gates[kind])) for kind in ATTENTION_KINDS}
    return AttentionWeights(projectors, rms_weight, eps, H100_BACKEND)

def new_attention_workspace(tokens: int, weights: AttentionWeights) -> AttentionWorkspace:
    if type(tokens) is not int or tokens <= 0:
        raise ValueError('tokens must be a positive integer')
    kwargs = {'device': weights.rms_weight.device, 'dtype': torch.bfloat16}
    return AttentionWorkspace(qkv_common=torch.empty((tokens, 64, 64), **kwargs), o_common=torch.empty((tokens, 64, 64), **kwargs), q=torch.empty((tokens, HIDDEN), **kwargs), k=torch.empty((tokens, HIDDEN), **kwargs), o=torch.empty((tokens, HIDDEN), **kwargs))

def run_attention_input_norm(x: torch.Tensor, weights: AttentionWeights, workspace: AttentionWorkspace) -> torch.Tensor:
    _check_attention_tensor('input RMSNorm input', x, tuple(workspace.q.shape), weights.rms_weight.device)
    return rmsnorm(x, weights.rms_weight, workspace.qkv_common, eps=weights.eps, common=True)

def run_attention_projection(x: torch.Tensor, kind: str, weights: AttentionWeights, workspace: AttentionWorkspace, *, input_is_common: bool=False) -> torch.Tensor:
    if kind not in ATTENTION_KINDS:
        raise ValueError(f'Unknown Attention projection: {kind}')
    tokens = workspace.q.shape[0]
    device = weights.rms_weight.device
    if input_is_common:
        if kind == 'o':
            raise ValueError('O consumes canonical SDPA output, never common input')
        _check_attention_tensor(f'{kind} common input', x, (tokens, 64, 64), device)
        activation = x
    else:
        _check_attention_tensor(f'{kind} canonical input', x, (tokens, HIDDEN), device)
        activation = workspace.o_common if kind == 'o' else workspace.qkv_common
        h100.pack_activation(x, out=activation)
    output = torch.empty((tokens, HIDDEN), device=device, dtype=torch.bfloat16) if kind == 'v' else getattr(workspace, kind)
    return weights.backend.run(activation, weights.projectors[kind].packed_gates, out=output)
