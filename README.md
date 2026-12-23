# MixT: local-operator compression

Code and numerical evidence for **[A Hamiltonian-Inspired Local-Operator Ansatz for Slimming Large Language Models](https://arxiv.org/abs/2605.25344)**.

MixT represents a linear map as a sum of overlapping local operators. This repository provides native execution, Frobenius weight matching, recovery training, and comparisons with conventional MPOs and local-MPO optimization of MixT.

The `prx-revision-2026-12-23-table1` release documents the original evaluation protocols and includes the matched 570-question comparison, per-process projection timings, and numerical records for all 23 tables (Table I, Tables S1–S21, and Table R1). The whole-model comparison in Table S14 uses the independently compressed three-core MPO baseline. The [source-data index](source_data/README.md) maps the records to the current figures and tables.

## Start here

| Purpose | Entry point |
|---|---|
| Small CPU correctness and training checks | `pytest -q` |
| LLaMA2-7B / Qwen3-8B recovery | [`configs/paper`](configs/paper), [`docs/reproduction.md`](docs/reproduction.md) |
| Download and prepare model/data | [`reproduction/data`](reproduction/data), [`docs/data_protocol.md`](docs/data_protocol.md) |
| Fixed-question, fixed-prompt evaluation | `mixt-evaluate`, [`reproduction/protocols`](reproduction/protocols) |
| Fold local-MPO weights back into MixT | `mixt-fold` |
| Native projection and whole-model timing | [`reproduction/engineering`](reproduction/engineering), [`docs/engineering_protocol.md`](docs/engineering_protocol.md) |
| Figure/table values and plotting | [`source_data`](source_data), [`reproduction/figures`](reproduction/figures) |
| Reviewer request → implementation/evidence | [`docs/reviewer_coverage.md`](docs/reviewer_coverage.md) |

The fixed-step revision experiments and the optional one-epoch Qwen distillation recipe are separate protocols. Historical records identify stage changes and missing artifacts; a newly run recipe is not automatically an exact reconstruction of an earlier checkpoint.

## Install and check

Use Python 3.10 or 3.11. Install the PyTorch build appropriate for your machine first, then:

```bash
git clone https://github.com/Luyinging/mixt-compression.git
cd mixt-compression
git checkout prx-revision-2026-12-23-table1
pip install -e '.[dev,eval,plots]' 'transformers==4.51.0'
pytest -q
```

Tests use synthetic tensors and a tiny locally constructed LLaMA model. They check forward/gradient equivalence, ALS stationarity, MPO folding, CE/KL masks, and uninterrupted versus resumed training. No model download or GPU is needed. The H200 timing backend additionally requires CUDA, Triton and CUTLASS.

## Fixed-budget recovery

After preparing a local model and packed data using the data protocol:

```bash
export MIXT_MODEL=/absolute/path/to/model
export MIXT_DATA=/absolute/path/to/packed_data
CFG=configs/paper/llama_nb17_mixt_hf.yaml
mixt-paper init --config "$CFG" --out outputs/nb17_init
mixt-paper train --config "$CFG" --init outputs/nb17_init --out outputs/nb17
```

The paper runner trains selected projections and their block RMSNorm weights in FP32, using BF16 CUDA computation and FP32 Adam states. It records configuration, base-model/data hashes, initialization identity, loss records, compact milestone weights and a rolling full resume state. It does not delete milestone checkpoints.

To stop at 5k while retaining the original 20k learning-rate schedule, add `--stop-step 5000`. Resume with:

```bash
mixt-paper train --config "$CFG" --init outputs/nb17_init --out outputs/nb17 \
  --resume outputs/nb17/latest.pt
```

Each experiment needs a fresh output directory. Resume requires the same model, data, configuration and initialization. For CPU execution select `execution: reference` and `--device cpu`; the tests provide a complete example.

## Evaluation

The revision protocol uses MMLU 5-shot (1,140 questions), GSM8K 8-shot (512), BoolQ 0-shot (512), and HellaSwag 0-shot (512). Question indices, document hashes, prompt hashes and task-definition hashes are frozen. GSM8K uses greedy generation with at most 512 new tokens; its primary metric is strict exact match.

```bash
mixt-evaluate --config "$CFG" \
  --protocol reproduction/protocols/llama_historical_evaluation_protocol.json \
  --prompt-audit reproduction/protocols/llama_prompt_audit.json \
  --data-root /absolute/path/to/local_datasets \
  --init outputs/nb17_init --checkpoint outputs/nb17/weights_step20000.pt \
  --out outputs/nb17_eval
```

Add `--audit-only --device cpu` to verify all prompts without loading the model. Replace initialization/checkpoint arguments with `--dense` for the uncompressed reference. Qwen uses its own protocol files. Quality evaluation may materialize structured weights; timing uses native operators.

## Rebuild reported analyses

```bash
python source_data/verify_comparisons.py
python source_data/X1_X3/analyze_results.py
python source_data/Qwen_X2_X3/analyze_results.py
python source_data/X2_X4/analyze_results.py
python source_data/X6/mpo_depth_20261210/analyze_results.py
python reproduction/figures/fig3.py --out outputs/fig3
python reproduction/figures/fig4.py --out outputs/fig4
```

These commands use released numerical records. See the source-data index for figure/table coverage and remaining historical provenance gaps.

## Licenses and citation

Code is Apache-2.0. Base weights, datasets and derived checkpoints are not bundled; download them from their providers under their respective terms. Numerical records contain metrics and identities, not benchmark question text.

```bibtex
@article{lu2026mixt,
  title = {A Hamiltonian-Inspired Local-Operator Ansatz for Slimming Large Language Models},
  author = {Lu, Ying and Zhou, Peng-Fei and Fang, Qi-Xuan and Zhang, Pan and Ran, Shi-Ju and Su, Gang},
  journal = {arXiv preprint arXiv:2605.25344},
  year = {2026}
}
```
