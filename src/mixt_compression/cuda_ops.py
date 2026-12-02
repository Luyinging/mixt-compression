"""Training-only candidates. Parameters/state dicts are never replaced.

Frozen-head CE computes dHidden once and saves only that derivative. MixT uses
cuBLAS batched GEMMs with explicit differentiable layout kernels; it saves the
original input, not one input copy per branch. BF16 rounding is intentional.
"""

import types

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _ce_loss_grad(Z, T, L, NVALID, V: tl.constexpr, STRIDE: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    target = tl.load(T + row)
    col = tl.arange(0, BLOCK)
    maximum = tl.full((), -float("inf"), tl.float32)
    denominator = tl.full((), 0.0, tl.float32)
    for start in range(tl.cdiv(V, BLOCK)):
        ids = start * BLOCK + col
        z = tl.load(Z + row * STRIDE + ids, ids < V, -float("inf")).to(tl.float32)
        newmax = tl.maximum(maximum, tl.max(z, 0))
        denominator = denominator * tl.exp(maximum - newmax) + tl.sum(tl.exp(z - newmax), 0)
        maximum = newmax
    target_z = tl.load(Z + row * STRIDE + target, target >= 0, 0.0).to(tl.float32)
    count = tl.load(NVALID).to(tl.float32)
    norm = 1.0 / tl.maximum(count, 1.0)
    loss = (maximum + tl.log(denominator) - target_z) * norm
    tl.store(L + row, tl.where(target == -100, 0.0, loss))
    for start in range(tl.cdiv(V, BLOCK)):
        ids = start * BLOCK + col
        z = tl.load(Z + row * STRIDE + ids, ids < V, -float("inf")).to(tl.float32)
        derivative = (tl.exp(z - maximum) / denominator - (ids == target)) * norm
        tl.store(Z + row * STRIDE + ids, tl.where(target == -100, 0.0, derivative), ids < V)


class FrozenHeadCE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, target, chunk):
        assert not weight.requires_grad, "FrozenHeadCE cannot train an output head"
        assert hidden.is_cuda and weight.dtype == torch.bfloat16
        n, h = hidden.shape
        grad_hidden = torch.empty_like(hidden)
        losses = torch.empty(n, device=hidden.device, dtype=torch.float32)
        valid = (target != -100).sum()
        # Explicit casts reproduce the autocast head, including rounded logits
        # and rounded logit gradients. Weight is already BF16 and frozen.
        with torch.autocast("cuda", enabled=False):
            for i in range(0, n, chunk):
                x = hidden[i : i + chunk].to(torch.bfloat16)
                logits = F.linear(x, weight)
                _ce_loss_grad[(len(x),)](
                    logits,
                    target[i : i + chunk],
                    losses[i : i + chunk],
                    valid,
                    weight.shape[0],
                    logits.stride(0),
                    8192,
                    num_warps=8,
                )
                grad_hidden[i : i + chunk] = logits @ weight
        ctx.save_for_backward(grad_hidden)
        return losses.sum()

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_loss):
        (gradient,) = ctx.saved_tensors
        return gradient * grad_loss, None, None, None


@triton.jit
def _pack(
    X,
    P,
    STARTS,
    M: tl.constexpr,
    Q: tl.constexpr,
    K: tl.constexpr,
    ROW_STRIDE: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    branch = tl.program_id(1).to(tl.int64)
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = 1 << Q
    local = 1 << K
    unaffected = 1 << (Q - K)
    start = tl.load(STARTS + branch)
    right = Q - K - start
    i = offset % local
    u = offset // local % unaffected
    n = offset // width
    suffix = u & ((1 << right) - 1)
    prefix = u >> right
    col = ((prefix * local + i) << right) + suffix
    value = tl.load(X + n * ROW_STRIDE + col, offset < M * width, 0).to(tl.float32) * SCALE
    tl.store(P + branch * M * width + offset, value, offset < M * width)


@triton.jit
def _unpack_sum(
    P,
    Y,
    STARTS,
    M: tl.constexpr,
    Q: tl.constexpr,
    K: tl.constexpr,
    G: tl.constexpr,
    REVERSE: tl.constexpr,
    BF16_SUM: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK: tl.constexpr,
):
    offset = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = 1 << Q
    local = 1 << K
    n = offset // width
    col = offset % width
    acc = tl.full((BLOCK,), 0.0, tl.float32)
    for j in tl.static_range(G):
        branch = tl.full((), G - 1 - j if REVERSE else j, tl.int64)
        start = tl.load(STARTS + branch)
        right = Q - K - start
        suffix = col & ((1 << right) - 1)
        prefix = col >> (right + K)
        i = (col >> right) & (local - 1)
        u = (prefix << right) + suffix
        p = (n * (1 << (Q - K)) + u) * local + i
        val = tl.load(P + branch * M * width + p, offset < M * width, 0).to(tl.float32)
        acc += val
        if BF16_SUM:
            acc = acc.to(tl.bfloat16).to(tl.float32)
    tl.store(Y + offset, acc * SCALE, offset < M * width)


class BatchedMixT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bricks, bias, starts_device, starts, q, kin, kout):
        leading = x.shape[:-1]
        flat = x.reshape(-1, 1 << q)
        m, g, u = len(flat), len(starts), 1 << (q - kin)
        packed = torch.empty((g, m * u, 1 << kin), device=x.device, dtype=torch.bfloat16)
        _pack[(triton.cdiv(m * (1 << q), 1024), g)](
            flat, packed, starts_device, m, q, kin, flat.stride(0), 1.0, 1024
        )
        weight = (bricks + bias).reshape(g, 1 << kin, 1 << kout).to(torch.bfloat16)
        with torch.autocast("cuda", enabled=False):
            projected = torch.bmm(packed, weight)
        outq = q - kin + kout
        output = torch.empty((*leading, 1 << outq), device=x.device, dtype=torch.bfloat16)
        _unpack_sum[(triton.cdiv(m * (1 << outq), 1024),)](
            projected, output, starts_device, m, outq, kout, g, False, True, 1.0 / g, 1024
        )
        ctx.save_for_backward(x, weight, starts_device)
        ctx.spec = (starts, q, kin, kout, bricks.shape, bias.shape, bricks.dtype, bias.dtype)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight, starts_device = ctx.saved_tensors
        starts, q, kin, kout, bshape, zshape, bdtype, zdtype = ctx.spec
        flat = x.reshape(-1, 1 << q)
        m, g, u = len(flat), len(starts), 1 << (q - kin)
        outq = q - kin + kout
        grad = grad.reshape(m, 1 << outq).contiguous()
        dy = torch.empty((g, m * u, 1 << kout), device=x.device, dtype=torch.bfloat16)
        _pack[(triton.cdiv(m * (1 << outq), 1024), g)](
            grad, dy, starts_device, m, outq, kout, grad.stride(0), 1.0 / g, 1024
        )
        px = torch.empty((g, m * u, 1 << kin), device=x.device, dtype=torch.bfloat16)
        _pack[(triton.cdiv(m * (1 << q), 1024), g)](
            flat, px, starts_device, m, q, kin, flat.stride(0), 1.0, 1024
        )
        with torch.autocast("cuda", enabled=False):
            dw = torch.bmm(px.transpose(1, 2), dy).to(bdtype)
            del px
            if ctx.needs_input_grad[0]:
                dx_branches = torch.bmm(dy, weight.transpose(1, 2))
                dx = torch.empty_like(x, memory_format=torch.contiguous_format)
                _unpack_sum[(triton.cdiv(m * (1 << q), 1024),)](
                    dx_branches,
                    dx,
                    starts_device,
                    m,
                    q,
                    kin,
                    g,
                    True,
                    x.dtype == torch.bfloat16,
                    1.0,
                    1024,
                )
            else:
                dx = None
        db = dw.sum((1, 2)).reshape(zshape).to(zdtype)
        return dx, dw.reshape(bshape), db, None, None, None, None, None


def install_mixt(model):
    installed = []
    for name, module in model.named_modules():
        if type(module).__name__ not in ("ADTN_Ensemble_Projector", "ADTNEnsembleProjector"):
            continue
        assert module.d == 2
        starts = tuple(p[0] for p in module.op_indices)
        assert all(p == list(range(p[0], p[0] + module.k_in)) for p in module.op_indices)
        module._train_starts = torch.tensor(starts, dtype=torch.int32, device=module.bricks.device)
        module._train_starts_tuple = starts
        module._reference_forward = module.forward

        def forward(self, x):
            if (
                not torch.is_autocast_enabled("cuda")
                or torch.get_autocast_dtype("cuda") != torch.bfloat16
            ):
                return self._reference_forward(x)
            return BatchedMixT.apply(
                x,
                self.bricks,
                self.bias,
                self._train_starts,
                self._train_starts_tuple,
                self.q_number,
                self.k_in,
                self.k_out,
            )

        module.forward = types.MethodType(forward, module)
        installed.append(name)
    return installed
