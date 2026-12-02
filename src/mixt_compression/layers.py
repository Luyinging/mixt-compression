"""Local MixT linear layers independent of a forked Transformers model."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def is_power_of(value: int, base: int) -> bool:
    if value < 1 or base < 2:
        return False
    while value > 1 and value % base == 0:
        value //= base
    return value == 1


def log_base_exact(value: int, base: int) -> int:
    if not is_power_of(value, base):
        raise ValueError(f"{value} is not a power of {base}")
    result = 0
    while value > 1:
        value //= base
        result += 1
    return result


def largest_power_at_most(value: int, base: int) -> int:
    if value < 1:
        raise ValueError("value must be positive")
    result = 1
    while result * base <= value:
        result *= base
    return result


class MixTLinear(nn.Module):
    """Sliding-window ensemble of local tensor maps.

    The layer represents an operator from ``d**q_in`` to ``d**q_out``.  It
    averages ``n_t`` local maps. A branch replaces ``k_in`` consecutive input
    tensor legs with ``k_out`` output legs; branch starts slide from left to
    right. Bricks use the explicit matrix layout ``(d**k_in, d**k_out)``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        d: int = 2,
        n_t: int = 4,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.d = int(d)
        self.n_t = int(n_t)
        if self.d < 2 or self.n_t < 1:
            raise ValueError("d must be >= 2 and n_t must be >= 1")
        self.q_in = log_base_exact(self.in_features, self.d)
        self.q_out = log_base_exact(self.out_features, self.d)
        self.k_in = self.q_in - self.n_t + 1
        self.k_out = self.q_out - self.n_t + 1
        if self.k_in < 1 or self.k_out < 1:
            raise ValueError(
                f"n_t={self.n_t} is too large for {self.in_features}->{self.out_features}"
            )
        self.local_in = self.d**self.k_in
        self.local_out = self.d**self.k_out
        self.bricks = nn.Parameter(
            torch.empty(self.n_t, self.local_in, self.local_out, device=device, dtype=dtype)
        )
        self.bias = (
            nn.Parameter(torch.zeros(self.out_features, device=device, dtype=dtype))
            if bias
            else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.bricks, std=1.0 / math.sqrt(self.local_in))
        if self.bias is not None:
            nn.init.zeros_(self.bias)

    def _branch(self, tensor: torch.Tensor, brick: torch.Tensor, start: int) -> torch.Tensor:
        """Apply one local brick while preserving the tensor-leg ordering."""
        affected = list(range(start, start + self.k_in))
        unaffected = [idx for idx in range(self.q_in) if idx not in affected]
        permute_in = [0] + [idx + 1 for idx in unaffected + affected]
        moved = tensor.permute(permute_in)
        prefix_shape = moved.shape[: 1 + len(unaffected)]
        flat = moved.reshape(-1, self.local_in)
        projected = flat @ brick
        intermediate = projected.reshape(*prefix_shape, *([self.d] * self.k_out))

        source_axis = {original: 1 + axis for axis, original in enumerate(unaffected)}
        output_axis = 1 + len(unaffected)
        order = [0]
        for position in range(self.q_out):
            if start <= position < start + self.k_out:
                order.append(output_axis + position - start)
            else:
                original = position if position < start else position - self.k_out + self.k_in
                order.append(source_axis[original])
        return intermediate.permute(order)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected input width {self.in_features}, got {x.shape[-1]}")
        leading = x.shape[:-1]
        tensor = x.reshape(-1, *([self.d] * self.q_in))
        total = None
        for start, brick in enumerate(self.bricks):
            value = self._branch(tensor, brick, start)
            total = value if total is None else total + value
        result = total.reshape(-1, self.out_features) / self.n_t
        if self.bias is not None:
            result = result + self.bias
        return result.reshape(*leading, self.out_features)

    @torch.no_grad()
    def materialize_weight(self) -> torch.Tensor:
        from .initialization import _kron3

        return (
            sum(
                _kron3(self.d, j, brick.t(), self.n_t - 1 - j)
                for j, brick in enumerate(self.bricks)
            )
            / self.n_t
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"d={self.d}, n_t={self.n_t}, local={self.local_in}->{self.local_out}"
        )


class FactorizedResidual(nn.Module):
    """A residual branch used by HybridMixTLinear, not a standalone baseline."""

    def __init__(self, in_features: int, out_features: int, rank: int, *, device=None, dtype=None):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.rank = min(max(1, int(rank)), self.in_features, self.out_features)
        self.right = nn.Parameter(
            torch.empty(self.rank, self.in_features, device=device, dtype=dtype)
        )
        self.left = nn.Parameter(
            torch.empty(self.out_features, self.rank, device=device, dtype=dtype)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.right, a=math.sqrt(5))
        nn.init.zeros_(self.left)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(x, self.right), self.left)

    @torch.no_grad()
    def load_from_dense(self, weight: torch.Tensor) -> None:
        u, s, vh = torch.linalg.svd(weight.float(), full_matrices=False)
        used = min(self.rank, s.numel())
        sqrt_s = s[:used].sqrt()
        self.left.zero_()
        self.right.zero_()
        self.left[:, :used].copy_((u[:, :used] * sqrt_s).to(self.left.dtype))
        self.right[:used].copy_((sqrt_s[:, None] * vh[:used]).to(self.right.dtype))


class HybridMixTLinear(nn.Module):
    """MixT main block with explicit residual blocks for non-power-of-d widths.

    Qwen FFN dimensions are not generally powers of two. The top-left largest
    power-of-d block is represented by MixT. The remaining off-diagonal blocks
    are factorized residual maps and the bottom-right corner is retained as a
    small dense residual. All branches are counted as part of MixT.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        d: int = 2,
        n_t: int = 4,
        residual_rank: int = 64,
        bias: bool = False,
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.main_in = largest_power_at_most(self.in_features, d)
        self.main_out = largest_power_at_most(self.out_features, d)
        self.tail_in = self.in_features - self.main_in
        self.tail_out = self.out_features - self.main_out
        self.main = MixTLinear(
            self.main_in, self.main_out, d=d, n_t=n_t, bias=False, device=device, dtype=dtype
        )
        self.tail_to_main = (
            FactorizedResidual(
                self.tail_in, self.main_out, residual_rank, device=device, dtype=dtype
            )
            if self.tail_in
            else None
        )
        self.main_to_tail = (
            FactorizedResidual(
                self.main_in, self.tail_out, residual_rank, device=device, dtype=dtype
            )
            if self.tail_out
            else None
        )
        self.tail_to_tail = (
            nn.Linear(self.tail_in, self.tail_out, bias=False, device=device, dtype=dtype)
            if self.tail_in and self.tail_out
            else None
        )
        self.bias = (
            nn.Parameter(torch.zeros(self.out_features, device=device, dtype=dtype))
            if bias
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-1] != self.in_features:
            raise ValueError(f"expected input width {self.in_features}, got {x.shape[-1]}")
        x0, x1 = x[..., : self.main_in], x[..., self.main_in :]
        y0 = self.main(x0)
        if self.tail_to_main is not None:
            y0 = y0 + self.tail_to_main(x1)
        if self.tail_out:
            y1 = self.main_to_tail(x0) if self.main_to_tail is not None else None
            if self.tail_to_tail is not None:
                tail = self.tail_to_tail(x1)
                y1 = tail if y1 is None else y1 + tail
            output = torch.cat([y0, y1], dim=-1)
        else:
            output = y0
        return output + self.bias if self.bias is not None else output

    @torch.no_grad()
    def materialize_weight(self) -> torch.Tensor:
        weight = torch.empty(
            self.out_features,
            self.in_features,
            device=self.main.bricks.device,
            dtype=self.main.bricks.dtype,
        )
        weight[: self.main_out, : self.main_in] = self.main.materialize_weight()
        if self.tail_to_main is not None:
            weight[: self.main_out, self.main_in :] = (
                self.tail_to_main.left @ self.tail_to_main.right
            )
        if self.main_to_tail is not None:
            weight[self.main_out :, : self.main_in] = (
                self.main_to_tail.left @ self.main_to_tail.right
            )
        if self.tail_to_tail is not None:
            weight[self.main_out :, self.main_in :] = self.tail_to_tail.weight
        return weight
