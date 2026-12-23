# Recovery protocols

## Models and structure

`MIXT_MODEL` points to a local Hugging Face model. Initialization hashes its weights and configuration. Do not substitute Chat for Base, or an expanded checkpoint for an unexpanded one, under the same experiment name. Remote loading requires an immutable 40-character `model.revision`.

LLaMA2-7B has 32 blocks and Qwen3-8B has 36. `n_b` selects the last blocks; all seven attention/MLP projections are replaced. `n_t: 4` gives four overlapping local terms. MixT uses dyadic sites. Whole-FFN zero expansion handles the LLaMA intermediate dimension before fitting and preserves the original dense FFN function. Selected block RMSNorm weights are trainable; the remaining model is frozen. Explicit `layers` and `projections` lists support single-block interventions.

Coordinate interventions are `interleaved` (fixed non-contiguous site order) and `random` (fixed feature permutation before reshape, with corresponding output inverse). Each is fitted to the same original dense mapping. The permutation seed is fixed in `operators.permutation`; recovery seeds independently control data order.

## Configuration families

| Files | Intended use |
|---|---|
| `llama_nb16…19_mixt_hf.yaml` | Fresh HF reconstruction; 200-step warmup then cosine 1e-4 → 5e-5 at 20k |
| `llama_nb17/18_seed42/43/44.yaml` | Independent recovery, replaying the completed NB18 schedule |
| `llama_nb17/18_random/interleaved.yaml` | Coordinate intervention with that replay schedule |
| `qwen8b_nb10/11/12_seed*.yaml` | Warmup 200, hold 1e-4 through 15k, cosine to 5e-5 at 20k |
| `llama_nb17…24_mpo3.yaml` | Conventional budget-matched three-core MPO |
| `llama_nb17_mpo2.yaml` | Optional two-core configuration for local experiments |
| `llama_nb17/18/19_local_mpo.yaml` | Exact local-MPO optimization of MixT |
| `llama_nb17_dense_random.yaml` | Reinitialized corresponding dense projections |

The LLaMA replay schedule is: 50-step warmup, 1e-4 through 3k, 5e-5 through 7k, a 100-step rise to 1e-4, hold through 15k, then 5e-5 through 20k. It is recorded explicitly rather than replaced by a smoother schedule.

Historical X6 trajectories include continuation branches, optimizer resets and a local-MPO branch starting from a recovered MixT checkpoint. Their records are in `source_data/X6/loss_fig_s2/source_snapshot.json`. Fresh baseline YAMLs are controlled rerun recipes, not aliases for those branches. Captured configurations are in `reproduction/historical/experiment_records.json`.

## Original main-text scans

The original scans in Figs. 2–4 use 4,000 recovery updates per compression depth, following 1,000 weight-matching steps per replaced map. The historical outputs for Figs. 3 and 4 identify the compressed checkpoints as `checkpoint-4000`. The Fig. 2 budget follows the authors' specification. Complete original run logs for all local-term counts are unavailable.

| Figure | Measurement | Evidence |
|---|---|---|
| 2 | Five-shot MMLU with the Language Model Evaluation Harness. The boundary is the last scanned depth within three percentage points of the dense reference evaluated under that protocol. | Main text, Secs. III and IV, and Supplemental Sec. S2 |
| 3(a,b) | Separate five-shot evaluation on 14,042 MMLU questions per model. Normalize the four A–D logits. Use the highest-probability answer for accuracy and label frequencies, and the four probabilities for per-question entropy. | [Sweep values](../source_data/D2/fig3_sweeps.csv) |
| 4 | LLaMA2-7B hidden states at the answer position on 456 fixed prompts, eight per subject with five demonstrations each. Global drift averages 496 layer pairs. | [Drift records](../source_data/D2/fig4_drift.csv) |

The two accuracy protocols give the same boundary depths at NT=4, NB=11 for Qwen3-8B and NB=17 for LLaMA2-7B. Use each protocol's own dense reference when computing its boundary. The native inference benchmarks use separate 3,000-update snapshots. The additional depth and budget study evaluates 5k, 10k, 15k and 20k updates.

At NB=17, the seed-42 depth and budget run reached 528/1,140 on MMLU (46.32%, Tables S16–S17). The seed and coordinate comparisons use a separate seed-42 run with 536/1,140 (47.02%, Tables S19 and S21). Their checkpoint identifiers and results can be checked with `python source_data/verify_comparisons.py`.

## Objectives, precision and budgets

Fixed-step defaults use sequence length 2,048, effective batch 64, microbatch 8, AdamW `(0.9,0.999)`, epsilon `1e-8`, weight decay 0 and gradient clipping at 1.0. Only supervised assistant next-token positions enter the objective; prompt/padding labels are `-100`. Accumulation is weighted by supervised token counts. The 20k input-token budget is 2,621,440,000 for fully packed batches.

Trainable tensors, gradients and Adam moments use FP32. CUDA computation uses BF16 autocast; TF32 is disabled. Gradient checkpointing is non-reentrant. Full resume files retain optimizer moments, data cursor, RNG states and counters. Load full resume files only from a trusted run; compact weights use PyTorch's restricted loader.

Optional online teacher KL uses a positive `training.kd_weight`. CE and KL share the supervised next-token mask; KL includes temperature-squared scaling and token normalization. `teacher_device` can select a second GPU. The legacy `mixt-init`/`mixt-train` hybrid Qwen recipe remains a separate one-epoch extension; it does not recreate the lost Fig. 1(c) checkpoints or their multiple training strategies.

## MPO variants

Conventional MPO uses two- or three-core TT-SVD under the corresponding padded MixT parameter budget. The three-core search considers adjacent-bond ratios and selects by relative Frobenius error. The manifest records the budget and selected shapes. Recovery can reconstruct weights differentiably for GEMM; this is not the native-inference timing path.

Local MPO factorizes each MixT local matrix without truncation and balances core gauges. It changes the optimization parameterization while preserving the deployed local-sum structure:

```bash
mixt-fold --init outputs/local_init --checkpoint outputs/local/weights_step20000.pt \
  --out outputs/local_folded
```

Use the folded manifest's configuration (`method: mixt`) and its `trainable_state.pt` for evaluation. Folding does not transfer Adam moments between parameterizations.

## Provenance

Fresh HF reconstruction records a new data identity; it does not claim byte identity with an older cache. Server directory names alone do not establish upstream model revisions. Original main-scan checkpoint lineage and parts of the historical hybrid trajectory remain documented gaps. CPU tests do not rerun 7B/8B training or certify historical task scores.
