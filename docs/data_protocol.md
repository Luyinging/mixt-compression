# Model and data preparation

The revision uses a shared frozen packed corpus. Download models and datasets yourself; the repository contains code and immutable source IDs.

## Pinned HF reconstruction

```bash
python reproduction/data/tools/download_hf_assets.py --asset-root /work/assets/hf --plan
python reproduction/data/tools/download_hf_assets.py --asset-root /work/assets/hf
python reproduction/data/tools/prepare_local_datasets.py --help
```

The lock is `reproduction/data/configs/hf_sources.lock.json`. Its LLaMA model is **Llama-2-7b-hf (Base)**; this identifies the fresh recipe, not every historical run. Gated-model authentication is handled by the Hub client. Download datasets separately with `--groups datasets` if needed.

Copy `reproduction/data/configs/paths.example.json` to a local file and set its paths. Run the local converter using its `--asset-root` and `--output-root` arguments, then:

```bash
python reproduction/data/pipeline/build_packed_data.py --paths /work/paths.json --num-proc 12
```

The builder constructs 3 million selected/repeated rows at general/math/context proportions 40/40/20, hashes normalized messages into a 0.5% validation split **before packing**, and packs 2,048-token sequences. Source pools and repetition are explicit. GSM8K **train** is part of the math source; benchmark test/dev examples are not training sources. Source separation does not establish the absence of all web-level contamination.

Packing depends on preprocessing batch size and process count; retain the default 12 processes and record changes as a new data identity. The manifest records source provenance, builder hash, counts and settings; `audit.json` records file hashes and sequence checks. Keep `build_cache` until Qwen retokenization is complete.

## Qwen3-8B

Use a separately downloaded revision-pinned Qwen tokenizer/model. Reuse normalized messages, never LLaMA token IDs:

```bash
python reproduction/data/pipeline/retokenize_qwen.py \
  --normalized-cache /work/assets/data_hf_ce_v2/build_cache \
  --tokenizer /work/qwen3_8b --out /work/qwen_packed --num-proc 12
```

This uses the recorded ChatML template, preserves the message-level partition, verifies assistant-only masking and hashes tokenizer files. Set `MIXT_DATA` to the resulting corpus.

## Evaluation

The pinned converter prepares `mmlu_data`, `eval_gsm8k_train`, `eval_gsm8k_test`, `eval_boolq_val` and `eval_hellaswag_val`. Pass their common parent as `--data-root`. Evaluation checks document and prompt identities; serialization may differ only when evaluated content is identical.

## Optional full-epoch distillation

`configs/data_full_epoch.yaml` contains four pinned sources: OpenHermes-2.5, UltraChat-200k, SlimOrca and MetaMathQA. `mixt-prepare-data` processes them in full, removes exact duplicate token sequences globally, partitions examples deterministically and records file hashes. It writes a DatasetDict with `train`/`validation`; the paper runner expects `train`/`val` directories plus `manifest.json`. Do not interchange them.

`configs/qwen3_4b_instruct.yaml` pins Qwen3-4B-Instruct-2507, replacing the original unresolved model name and revision placeholders. This extension's selected layers, corpus and one-epoch budget are not the historical Fig. 1(c) protocol.
