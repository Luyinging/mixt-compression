"""TT-matrix baselines and exact local-MPO optimization of a MixT layer.

Cores have shape (left_bond, input_site, output_site, right_bond).
Bond dimensions are tensorization ranks, not the rank of the global matrix.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from .layers import MixTLinear


def factors(size: int, count: int = 3) -> list[int]:
    known = {4096: [16, 16, 16], 11008: [16, 16, 43], 16384: [16, 32, 32]}
    if count == 3 and size in known:
        return known[size].copy()
    if count < 1 or size < 1:
        raise ValueError("positive dimension and core count required")
    result = []
    for remaining in range(count, 1, -1):
        divisor = max(1, round(size ** (1 / remaining)))
        while size % divisor:
            divisor -= 1
        result.append(divisor)
        size //= divisor
    return sorted(result + [size])


def parameter_count(ins, outs, ranks):
    bonds = [1, *ranks, 1]
    return sum(a * b * bonds[i] * bonds[i + 1] for i, (a, b) in enumerate(zip(ins, outs)))


def full_bonds(ins, outs):
    dims = [a * b for a, b in zip(ins, outs)]
    return [min(math.prod(dims[:i]), math.prod(dims[i:])) for i in range(1, len(dims))]


def budget_candidates(ins, outs, budget):
    caps = full_bonds(ins, outs)
    if len(ins) == 2:
        rank = min(caps[0], budget // (ins[0] * outs[0] + ins[1] * outs[1]))
        if rank < 1:
            raise ValueError("budget cannot hold even rank one")
        return [[rank]]
    if len(ins) != 3:
        raise ValueError("budget search supports two or three cores")
    candidates = []
    for ratio in [0.5, 1.0, 2.0]:
        feasible = [
            [r, max(1, round(r * ratio))]
            for r in range(1, caps[0] + 1)
            if max(1, round(r * ratio)) <= caps[1]
            and parameter_count(ins, outs, [r, max(1, round(r * ratio))]) <= budget
        ]
        if feasible:
            best = max(feasible, key=lambda rs: parameter_count(ins, outs, rs))
            if best not in candidates:
                candidates.append(best)
    if not candidates:
        raise ValueError("budget cannot hold even rank one")
    return candidates


@torch.no_grad()
def tt_svd(weight, ins, outs, ranks=None):
    if (
        math.prod(ins) != weight.shape[1]
        or math.prod(outs) != weight.shape[0]
        or len(ins) != len(outs)
    ):
        raise ValueError("tensor factors must multiply to the matrix dimensions")
    ranks = full_bonds(ins, outs) if ranks is None else list(ranks)
    if len(ranks) != len(ins) - 1 or any(r < 1 for r in ranks):
        raise ValueError("invalid bonds")
    n = len(ins)
    current = weight.reshape(*outs, *ins).permute(*[j for i in range(n) for j in (n + i, i)])
    cores = []
    left = 1
    for i in range(n - 1):
        matrix = current.reshape(left * ins[i] * outs[i], -1)
        # The CUDA gesvd driver avoids expensive wide Jacobi decompositions.
        kw = {"driver": "gesvd"} if matrix.is_cuda else {}
        if matrix.shape[0] < matrix.shape[1]:
            u, s, vh = torch.linalg.svd(matrix.t().contiguous(), full_matrices=False, **kw)
            u, vh = vh.t(), u.t()
        else:
            u, s, vh = torch.linalg.svd(matrix, full_matrices=False, **kw)
        right = min(ranks[i], len(s))
        cores.append(u[:, :right].reshape(left, ins[i], outs[i], right).contiguous())
        current = s[:right, None] * vh[:right]
        left = right
    cores.append(current.reshape(left, ins[-1], outs[-1], 1).contiguous())
    return cores


def contract(cores):
    value = cores[0]
    for core in cores[1:]:
        value = torch.tensordot(value, core, dims=([-1], [0]))
    value = value.squeeze(0).squeeze(-1)
    n = len(cores)
    return value.permute(*range(1, 2 * n, 2), *range(0, 2 * n, 2)).reshape(
        math.prod(c.shape[2] for c in cores), math.prod(c.shape[1] for c in cores)
    )


class MPOLinear(nn.Module):
    def __init__(self, cores, execution="materialized"):
        super().__init__()
        if execution not in ("native", "materialized"):
            raise ValueError(execution)
        self.cores = nn.ParameterList([nn.Parameter(c.clone()) for c in cores])
        self.in_features = math.prod(c.shape[1] for c in cores)
        self.out_features = math.prod(c.shape[2] for c in cores)
        self.execution = execution

    def materialize_weight(self):
        with torch.autocast(self.cores[0].device.type, enabled=False):
            return contract(self.cores)

    def forward(self, x):
        if self.execution == "materialized":
            return F.linear(x, self.materialize_weight())
        value = x.reshape(-1, *[c.shape[1] for c in self.cores]).unsqueeze(1)
        for core in self.cores:
            value = torch.tensordot(value, core, dims=([1, 2], [0, 1])).movedim(-1, 1)
        return value.reshape(*x.shape[:-1], self.out_features)


class LocalMPOMixT(nn.Module):
    """Untruncated local TT-SVD: train more factors, deploy the same MixT supports."""

    def __init__(self, mixt, execution="reference"):
        super().__init__()
        if mixt.bias is not None:
            raise ValueError("local-MPO experiment expects bias-free MixT")
        self.in_features = mixt.in_features
        self.out_features = mixt.out_features
        self.d = mixt.d
        self.n_t = mixt.n_t
        self.execution = execution
        self.local_cores = nn.ModuleList()
        for brick in mixt.bricks:
            ins = (
                [8, 8, brick.shape[0] // 64]
                if brick.shape[0] in (512, 2048)
                else factors(brick.shape[0])
            )
            outs = (
                [8, 8, brick.shape[1] // 64]
                if brick.shape[1] in (512, 2048)
                else factors(brick.shape[1])
            )
            cores = tt_svd(brick.detach().double().t(), ins, outs)
            norms = torch.stack([c.norm() for c in cores])
            if (norms > 0).all():
                target = norms.log().mean().exp()
                cores = [c * (target / n) for c, n in zip(cores, norms)]
            self.local_cores.append(nn.ParameterList([nn.Parameter(c.to(brick)) for c in cores]))

    def materialized_bricks(self):
        with torch.autocast(self.local_cores[0][0].device.type, enabled=False):
            return torch.stack([contract(group).t() for group in self.local_cores])

    def forward(self, x):
        from .operators import apply_bricks

        return apply_bricks(x, self.materialized_bricks(), self.d, self.execution)

    def fold(self):
        bricks = self.materialized_bricks().detach()
        layer = MixTLinear(
            self.in_features,
            self.out_features,
            d=self.d,
            n_t=self.n_t,
            device=bricks.device,
            dtype=bricks.dtype,
        )
        with torch.no_grad():
            layer.bricks.copy_(bricks)
        return layer

    def materialize_weight(self):
        return self.fold().materialize_weight()
