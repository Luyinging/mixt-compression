import torch
from torch import nn

from mixt_compression.initialization import initialize_hybrid_mixt, initialize_mixt_linear
from mixt_compression.layers import HybridMixTLinear, MixTLinear


def test_mixt_forward_matches_materialized_weight():
    torch.manual_seed(3)
    layer = MixTLinear(32, 32, d=2, n_t=4, bias=True, dtype=torch.float32)
    value = torch.randn(5, 32)
    expected = torch.nn.functional.linear(value, layer.materialize_weight(), layer.bias)
    assert torch.allclose(layer(value), expected, atol=1e-5, rtol=1e-5)


def test_als_recovers_representable_mixt_matrix():
    torch.manual_seed(4)
    source = MixTLinear(32, 32, d=2, n_t=4, dtype=torch.float64)
    target = source.materialize_weight()
    recovered = MixTLinear(32, 32, d=2, n_t=4, dtype=torch.float64)
    report = initialize_mixt_linear(recovered, target, sweeps=80)
    assert report["rel_fro_error"] < 1e-6
    assert report["materialized_rel_fro_error"] < 1e-6


def test_hybrid_forward_matches_materialized_weight():
    torch.manual_seed(5)
    source = nn.Linear(40, 48, bias=True)
    layer = HybridMixTLinear(40, 48, d=2, n_t=4, residual_rank=8, bias=True)
    initialize_hybrid_mixt(layer, source, sweeps=12)
    value = torch.randn(3, 40)
    expected = torch.nn.functional.linear(value, layer.materialize_weight(), layer.bias)
    assert torch.allclose(layer(value), expected, atol=1e-5, rtol=1e-5)
