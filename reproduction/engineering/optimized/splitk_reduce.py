"""Deterministic FP32 split-K reduction, with a single final BF16 rounding."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _reduce(Partial, Out, SIZE: tl.constexpr, SPLITS: tl.constexpr,
            BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    part = tl.arange(0, SPLITS)
    values = tl.load(Partial + part[:, None] * SIZE + index[None, :],
                     index[None, :] < SIZE, other=0)
    total = tl.sum(values, axis=0)
    tl.store(Out + index, total, index < SIZE)


def reduce_partials(partials, out):
    _reduce[(triton.cdiv(out.numel(), 256),)](
        partials, out, out.numel(), partials.shape[0], 256, num_warps=4)


@triton.jit
def _reduce_swiglu(Gate,Up,Out,SIZE:tl.constexpr,SPLITS:tl.constexpr,
                   WIDTH:tl.constexpr,BLOCK:tl.constexpr):
    index=tl.program_id(0)*BLOCK+tl.arange(0,BLOCK)
    part=tl.arange(0,SPLITS)
    offset=part[:,None]*SIZE+index[None,:]
    gate=tl.sum(tl.load(Gate+offset,index[None,:]<SIZE,other=0),axis=0).to(tl.bfloat16).to(tl.float32)
    up=tl.sum(tl.load(Up+offset,index[None,:]<SIZE,other=0),axis=0).to(tl.bfloat16).to(tl.float32)
    silu=tl.div_rn(gate,1.+libdevice.exp(-gate)).to(tl.bfloat16).to(tl.float32)
    k:tl.constexpr=WIDTH//8
    token=index//WIDTH;h=index%WIDTH
    physical=((h&7)+8*(h//k))*(k//8)+(h//8)%(k//8)
    tl.store(Out+token*WIDTH+physical,silu*up,index<SIZE)


def reduce_swiglu(gate,up,out):
    if gate.shape!=up.shape or gate.shape[-1]!=16384:
        raise ValueError('Expected equal Gate/Up FP32 split buffers of width 16384')
    _reduce_swiglu[(triton.cdiv(out.numel(),256),)](
        gate,up,out,out.numel(),gate.shape[0],16384,256,num_warps=4,enable_fp_fusion=False)
