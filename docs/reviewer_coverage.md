# Reviewer requests and released evidence

| Request | Implementation | Numerical evidence | Remaining scope |
|---|---|---|---|
| A1: feature ordering / locality (X1) | Coordinate operators and intervention YAMLs | `source_data/X1_X3` | One recovery seed for coordinate interventions |
| A2: tasks and compression depth (X2) | Frozen LLaMA/Qwen evaluation protocols | `source_data/X2_X4`, `source_data/Qwen_X2_X3`, `source_data/X6/mpo_depth_20261210` | Includes the completed MPO NB=19 20k endpoint and common-protocol NB=18–24 comparisons |
| A3: seeds, budgets, boundary criterion (X3/X4) | Fixed-step training, resume and seed configs | `source_data/X1_X3`, `X2_X4`, `Qwen_X2_X3` | [Original scans](reproduction.md#original-main-text-scans) use 4,000 updates per depth. Fig. 2 has incomplete historical records. |
| A4: hybrid recovery / evaluation (X8/R1) | Hybrid layers, ALS, CE/KL and pinned Qwen extension | `source_data/X8` | Historical checkpoints and per-question outputs unavailable |
| A5: code, configurations and source data | Package CLIs, data preparation, tests, this index | `source_data/manifest.json`, `source_data/manuscript_tables.json` | The manuscript cites a fixed commit; the release is tagged `prx-revision-2026-12-23-table1` |
| A6: bands, fits, FLOPs and runtime (D2) | Fig. 3/4 scripts; native timing | `source_data/D2`, engineering records | Fig. 3 band is ± residual SD, not a confidence interval |
| B1: MPO and exact representation | Exact MPO embedding, conventional three-core MPO, native timing | `source_data/X6`, `source_data/engineering` | [Recompute projection latencies](../source_data/verify_comparisons.py) from the measured CUDA samples |
| B2: compression sensitivity and recovery | Depth and single-block comparisons | `source_data/X6/mpo_depth_20261210`, `X2_X4`, `X7` | [Matched subset](../source_data/X7/block14_mmlu.csv) compares the same 570 questions and prompts across recovery budgets |

## Changes from the original repository

The previous repository primarily described a Qwen full-epoch extension. This revision adds fixed-budget LLaMA/Qwen recovery, conventional and local MPO, protocol-checked evaluation, native timing sources, and numerical evidence.

The audit also corrected floating revision acceptance, unnormalized/unmasked KL, partial accumulation scaling, BF16 trainable tensors, partial checkpoint application and unnecessary default spectral-norm diagnostics. Existing manuscript scores are not silently replaced by results from the portable runner.

## Verification and limits

CPU tests cover independent dense/operator forward and gradient agreement, ALS normal-equation residuals, two/three-core contraction, local-MPO folding, masked losses, learning rates, optimizer/RNG/data restoration and tiny-HF training. Fig. 3, Fig. 4, X2/X4 statistics and MPO endpoint summaries rebuild from packaged data. Exact revision prompts can be checked without a 7B model.

This verifies the portable mechanisms and archived analyses. It does not claim that all expensive training runs were repeated or that unavailable historical checkpoints were recreated.
