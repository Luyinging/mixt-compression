"""Portable local-sum execution and fixed coordinate interventions."""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .layers import MixTLinear


def apply_bricks(x, bricks, d=2, execution="reference"):
    n_t, local_in, local_out = bricks.shape
    if execution == "cuda":
        if d != 2 or not x.is_cuda or not torch.is_autocast_enabled("cuda"):
            raise ValueError("CUDA backend requires binary sites and CUDA BF16 autocast")
        from .cuda_ops import BatchedMixT

        kin = int(math.log2(local_in))
        kout = int(math.log2(local_out))
        zero = torch.zeros(n_t, 1, 1, device=x.device, dtype=bricks.dtype)
        starts = torch.arange(n_t, device=x.device, dtype=torch.int32)
        return BatchedMixT.apply(
            x, bricks, zero, starts, tuple(range(n_t)), kin + n_t - 1, kin, kout
        )
    if execution != "reference":
        raise ValueError(execution)
    total = None
    for start, brick in enumerate(bricks):
        left, right = d**start, d ** (n_t - 1 - start)
        z = x.reshape(-1, left, local_in, right).transpose(-1, -2)
        z = (z @ brick).transpose(-1, -2).reshape(*x.shape[:-1], local_out * d ** (n_t - 1))
        total = z if total is None else total + z
    return total / n_t


class ExecutableMixT(MixTLinear):
    def __init__(self, *args, execution="reference", **kwargs):
        super().__init__(*args, **kwargs)
        self.execution = execution

    def forward(self, x):
        value = apply_bricks(x, self.bricks, self.d, self.execution)
        return value + self.bias if self.bias is not None else value


def permutation(size, kind):
    if kind == "identity":
        return torch.arange(size)
    n = int(math.log2(size))
    if 2**n != size:
        raise ValueError("coordinate interventions require dyadic dimensions")
    if kind == "random":
        return torch.from_numpy(np.random.default_rng(20261124 + size).permutation(size))
    if kind == "interleaved":
        order = list(range(0, n, 2)) + list(range(1, n, 2))
        return torch.arange(size).reshape([2] * n).permute(order).reshape(-1)
    raise ValueError(kind)


class CoordinateLinear(nn.Module):
    def __init__(self, operator, kind):
        super().__init__()
        self.operator = operator
        self.in_features = operator.in_features
        self.out_features = operator.out_features
        device = next(operator.parameters()).device
        self.register_buffer("pin", permutation(self.in_features, kind).to(device))
        self.register_buffer(
            "pout_inverse", torch.argsort(permutation(self.out_features, kind)).to(device)
        )

    def forward(self, x):
        return self.operator(x.index_select(-1, self.pin)).index_select(-1, self.pout_inverse)

    def materialize_weight(self):
        return (
            self.operator.materialize_weight()
            .index_select(0, self.pout_inverse)
            .index_select(1, torch.argsort(self.pin))
        )
