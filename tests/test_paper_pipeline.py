import json

import pytest
import torch

transformers = pytest.importorskip("transformers")
datasets = pytest.importorskip("datasets")
from mixt_compression.paper import initialize, train
from mixt_compression.paper_model import expand_mlp


def test_ffn_expansion_preserves_llama_logits():
    cfg = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=23,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    m = transformers.LlamaForCausalLM(cfg).eval()
    x = torch.tensor([[1, 5, 7, 2]])
    with torch.no_grad():
        before = m(x).logits
    expand_mlp(m)
    with torch.no_grad():
        after = m(x).logits
    assert m.config.intermediate_size == 32
    assert torch.allclose(before, after, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize(
    "method,cores,kd",
    [
        ("mixt", 3, 0),
        ("mixt", 3, 0.3),
        ("local_mpo", 3, 0),
        ("mpo", 2, 0),
        ("mpo", 3, 0),
        ("dense_random", 3, 0),
    ],
)
def test_tiny_hf_init_train_resume_end_to_end(tmp_path, method, cores, kd):
    torch.set_num_threads(1)
    torch.manual_seed(1)
    cfg = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    model = transformers.LlamaForCausalLM(cfg)
    base = tmp_path / "base"
    model.save_pretrained(base)
    data = tmp_path / "data"
    data.mkdir()
    (data / "manifest.json").write_text('{"fixture":true}')
    rows = [
        dict(input_ids=[1, 3 + i, 6, 9, 2], attention_mask=[1] * 5, labels=[-100, -100, 6, 9, 2])
        for i in range(5)
    ]
    for split in ["train", "val"]:
        datasets.Dataset.from_list(rows).save_to_disk(str(data / split))
    spec = dict(
        model=dict(name_or_path=str(base)),
        data=dict(prepared_dir=str(data)),
        compression=dict(
            method=method,
            cores=cores,
            n_b=1,
            n_t=2,
            execution="materialized" if method == "mpo" else "reference",
            als_sweeps=4,
        ),
        training=dict(
            seed=42,
            max_steps=4,
            learning_rate=1e-3,
            min_learning_rate=1e-4,
            warmup_steps=1,
            hold_steps=2,
            effective_batch=3,
            micro_batch=2,
            milestones=[2, 4],
            validation_every=2,
            validation_examples=2,
            gradient_checkpointing=True,
            kd_weight=kd,
        ),
    )
    init = tmp_path / "init"
    initialize(spec, init, "cpu")
    train(spec, init, tmp_path / "continuous", "cpu")
    train(spec, init, tmp_path / "resumed", "cpu", stop_step=2)
    train(spec, init, tmp_path / "resumed", "cpu", resume=tmp_path / "resumed/latest.pt")
    a = torch.load(tmp_path / "continuous/weights_step00004.pt", weights_only=True)
    b = torch.load(tmp_path / "resumed/weights_step00004.pt", weights_only=True)
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert json.loads((tmp_path / "resumed/stage_step00004.json").read_text())["complete"]
    if method == "local_mpo":
        from mixt_compression.fold import fold_checkpoint
        from mixt_compression.paper_model import load_model
        from mixt_compression.recovery import load_trainable

        fold_checkpoint(init, tmp_path / "resumed/weights_step00004.pt", tmp_path / "folded")
        metadata = json.loads((init / "manifest.json").read_text())
        before, _ = load_model(spec, "cpu", layouts=metadata["layouts"])
        load_trainable(before, b)
        folded_spec = json.loads((tmp_path / "folded/manifest.json").read_text())
        after, _ = load_model(folded_spec["config"], "cpu", layouts=folded_spec["layouts"])
        load_trainable(after, torch.load(tmp_path / "folded/trainable_state.pt", weights_only=True))
        x = torch.tensor([[1, 7, 9, 2]])
        before.eval()
        after.eval()
        with torch.no_grad():
            assert torch.allclose(before(x).logits, after(x).logits, atol=1e-6, rtol=1e-5)
