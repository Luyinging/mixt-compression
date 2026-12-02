import copy
import random

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F

from mixt_compression.config import require_pinned_revision
from mixt_compression.initialization import initialize_mixt_linear
from mixt_compression.layers import MixTLinear
from mixt_compression.mpo import (
    LocalMPOMixT,
    MPOLinear,
    budget_candidates,
    contract,
    parameter_count,
    tt_svd,
)
from mixt_compression.operators import CoordinateLinear, ExecutableMixT, permutation
from mixt_compression.recovery import (
    BatchStream,
    learning_rate,
    load_resume,
    save_resume,
    token_losses,
)


@pytest.mark.parametrize("value", [None, "main", "v1.0", "PIN_ME", "abc"])
def test_floating_revisions_rejected(value):
    with pytest.raises(ValueError):
        require_pinned_revision(value, "model")


@pytest.mark.parametrize("dims", [(16, 32), (32, 16), (32, 32)])
def test_local_sum_matches_independent_kronecker_forward_and_gradient(dims):
    layer = ExecutableMixT(*dims, n_t=3, dtype=torch.float64)
    x = torch.randn(2, 3, dims[0], dtype=torch.float64, requires_grad=True)
    expected = (
        sum(
            torch.kron(
                torch.eye(2**j, dtype=x.dtype),
                torch.kron(b.t().contiguous(), torch.eye(2 ** (2 - j), dtype=x.dtype)),
            )
            for j, b in enumerate(layer.bricks)
        )
        / 3
    )
    actual = layer(x)
    truth = F.linear(x, expected)
    assert torch.allclose(actual, truth, atol=1e-12, rtol=1e-12)
    a = torch.autograd.grad(actual.square().sum(), (x, layer.bricks), retain_graph=True)
    b = torch.autograd.grad(truth.square().sum(), (x, layer.bricks))
    assert all(torch.allclose(u, v, atol=1e-10, rtol=1e-10) for u, v in zip(a, b))


def test_matching_monotonic_and_stationary():
    torch.manual_seed(2)
    w = torch.randn(32, 16)
    m = MixTLinear(16, 32, n_t=3)
    report = initialize_mixt_linear(m, w, sweeps=120, tolerance=1e-8)
    assert all(b <= a + 1e-6 for a, b in zip(report["history"], report["history"][1:]))
    residual = w - m.materialize_weight()
    for j in range(3):
        local = residual.reshape(2**j, m.local_out, 2 ** (2 - j), 2**j, m.local_in, 2 ** (2 - j))
        assert torch.einsum("aobaib->oi", local).norm() / w.norm() < 1e-5


@pytest.mark.parametrize("ins,outs", [([2, 2, 2], [2, 2, 4]), ([4, 2], [2, 8])])
def test_tt_native_reconstruction_and_gradient(ins, outs):
    weight = torch.randn(np.prod(outs), np.prod(ins), dtype=torch.float64)
    cores = tt_svd(weight, ins, outs)
    assert torch.allclose(contract(cores), weight, atol=1e-12, rtol=1e-12)
    model = MPOLinear(cores, execution="native")
    x = torch.randn(3, np.prod(ins), dtype=torch.float64, requires_grad=True)
    expected = F.linear(x, model.materialize_weight())
    actual = model(x)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)
    params = (x, *model.parameters())
    a = torch.autograd.grad(actual.square().sum(), params, retain_graph=True)
    b = torch.autograd.grad(expected.square().sum(), params)
    assert all(torch.allclose(u, v, atol=1e-9, rtol=1e-9) for u, v in zip(a, b))


def test_budget_and_local_mpo_deployment():
    for ranks in budget_candidates([4, 4, 4], [4, 4, 4], 600):
        assert parameter_count([4, 4, 4], [4, 4, 4], ranks) <= 600
    layer = MixTLinear(32, 64, n_t=2, dtype=torch.float64)
    mpo = LocalMPOMixT(layer)
    x = torch.randn(4, 32, dtype=torch.float64)
    assert torch.allclose(layer(x), mpo(x), atol=1e-12, rtol=1e-12)
    loss = mpo(x).square().mean()
    loss.backward()
    with torch.no_grad():
        for p in mpo.parameters():
            p.add_(p.grad, alpha=-0.01)
    assert torch.allclose(mpo(x), mpo.fold()(x), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("kind", ["random", "interleaved"])
def test_coordinate_target_and_inverse(kind):
    weight = torch.randn(32, 16)
    layer = ExecutableMixT(16, 32, n_t=2)
    transformed = weight[permutation(32, kind)][:, permutation(16, kind)]
    initialize_mixt_linear(layer, transformed)
    wrapper = CoordinateLinear(layer, kind)
    x = torch.randn(3, 16)
    assert torch.allclose(wrapper(x), F.linear(x, wrapper.materialize_weight()), atol=2e-6)
    assert not torch.equal(permutation(32, kind), torch.arange(32))


def test_ce_kd_mask_and_microbatch_weighting():
    torch.manual_seed(3)
    logits = torch.randn(3, 6, 11, dtype=torch.float64, requires_grad=True)
    teacher = torch.randn_like(logits)
    labels = torch.randint(0, 11, (3, 6))
    labels[0, 2:] = -100
    labels[1, :3] = -100
    ce, kd, n = token_losses(logits, labels, teacher)
    expected = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, 11),
        labels[:, 1:].reshape(-1),
        ignore_index=-100,
        reduction="sum",
    )
    assert torch.allclose(ce, expected, atol=1e-6)
    direct = torch.autograd.grad((ce + 0.7 * kd) / n, logits)[0]
    clone = logits.detach().clone().requires_grad_()
    for i in range(3):
        c, k, _ = token_losses(clone[i : i + 1], labels[i : i + 1], teacher[i : i + 1])
        ((c + 0.7 * k) / n).backward()
    assert torch.allclose(clone.grad, direct, atol=1e-7)
    assert torch.count_nonzero(direct[:, :-1][labels[:, 1:] == -100]) == 0


def test_resume_matches_continuous_optimizer_rng_and_data(tmp_path):
    torch.manual_seed(4)
    random.seed(4)
    np.random.seed(4)
    model = nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    stream = BatchStream(7, 42)

    def update(m, o, s):
        ids = s.take(5)
        x = torch.randn(5, 3)
        target = torch.tensor(ids, dtype=x.dtype)[:, None].expand(-1, 2)
        o.zero_grad()
        (m(x) - target).square().mean().backward()
        o.step()

    update(model, opt, stream)
    save_resume(tmp_path / "resume.pt", model, opt, stream, 1, {"id": "frozen"})
    update(model, opt, stream)
    target = copy.deepcopy(model.state_dict())
    cursor = stream.state()
    resumed = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(resumed.parameters(), lr=0.01)
    state, new = load_resume(tmp_path / "resume.pt", resumed, optimizer, {"id": "frozen"})
    update(resumed, optimizer, new)
    assert all(torch.equal(target[k], v) for k, v in resumed.state_dict().items())
    assert cursor == new.state() and state["step"] == 1
    with pytest.raises(ValueError):
        load_resume(tmp_path / "resume.pt", resumed, optimizer, {"id": "changed"})


def test_schedule_boundaries():
    cfg = dict(
        learning_rate=1e-4,
        min_learning_rate=5e-5,
        max_steps=20000,
        warmup_steps=200,
        hold_steps=15000,
    )
    assert learning_rate(1, cfg) == 5e-7
    assert learning_rate(200, cfg) == learning_rate(15000, cfg) == 1e-4
    assert learning_rate(20000, cfg) == 5e-5
