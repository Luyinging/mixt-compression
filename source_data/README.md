# Numerical evidence index

`manifest.json` fingerprints the packaged evidence files and analysis scripts. Values are observed records or explicitly identified manuscript transcriptions; unfinished runs are not filled with estimates. Historical absolute paths in records identify the originating experiment and are not required by the offline analyses.

| Current figure / table / analysis | Data | Reproduction |
|---|---|---|
| Fig. 1(c), historical hybrid recovery | `X8/historical_subset_20261130` | Logged scores, stage names, settings and endpoint uncertainty; weights/paired outputs unavailable |
| Fig. 3(a,b) NT4 depth sweeps | `D2/fig3_sweeps.csv` | [Scoring protocols for Figs. 2–4](../docs/reproduction.md#original-main-text-scans). The Fig. 2 harness scores and Fig. 3 answer-token scores use separate evaluations. |
| Fig. 3, reference relation and bands | `D2/fig3_reference_and_mixt.csv`, `fig3_fit_statistics.json`, numerical audit and original summaries | `reproduction/figures/fig3.py` |
| Fig. 4, geometry drift | `D2/fig4_layer_drift.json`, `fig4_drift.csv`, fit statistics | `reproduction/figures/fig4.py` |
| Table I updated 2026-12-23, other tables archived 2026-12-18 | `manuscript_tables.json` | Table I counts training FLOPs for a batch of 4 sequences of 512 tokens each (Supplemental Sec. S3). Tables S1–S21 and R1 retain their archived values. Includes the full benchmark lists for S2, S3 and S5 before selection for display. |
| SM Tables S19 and S21: seeds and coordinates | `X1_X3` | `python source_data/X1_X3/analyze_results.py`; fitting statistics, validation losses and scores |
| SM Table S20: Qwen depth and three-seed recovery | `Qwen_X2_X3` | `python source_data/Qwen_X2_X3/analyze_results.py`; 28 checkpoints, dense reference, matching question/prompt signatures |
| SM Tables S16–S18: depth, budget and tolerance | `X2_X4/endpoint_records.json`; `X6/revision_20261124/x2_x4_common_budget_scores.csv` | `python source_data/X2_X4/analyze_results.py` |
| SM Table S13: NB=17 recovery | `X6/finalization_20261126`, `X6/revision_20261124`; final table transcription | Checkpoint/evaluation hashes and matched-protocol checks |
| SM Table S15: MPO depth results | `X6/mpo_depth_20261210` | `python source_data/X6/mpo_depth_20261210/analyze_results.py`; NB=18–24 endpoints, including the completed NB=19 20k checkpoint; NB=17 remains in the earlier records |
| SM Tables S6–S9 and S14 / Reply Table R1: native execution | `engineering`, `X6/revision_20261124/engineering_comparison.json` | Raw timing records and analytic counts; portable native code under `reproduction/engineering` |
| SM Tables S10–S12: single-block interventions | `X7` | Projection errors and before/after recovery scores and NLL |

## Whole-model timings

[Table S14](X6/revision_20261124/engineering_comparison.json) compares the [optimized MixT graph runs](engineering/mixt_full_model_20261124/latest_summary.json) with the [three-core MPO runs](engineering/full_model_native_v1/summary.json) at the same prompt lengths. The MPO method is `mpo_budget`. The two exact MPO representations in Table S8 serve a separate comparison of equivalent operators.

[Earlier MixT runs](engineering/mixt_full_model_20261124/measurements.json) retain the original timing samples and validation checks. Shared runner metadata uses filenames and excludes unused implementation dependencies. File digests in the records identify the original runs. The manifest gives digests for the released files.

## Recheck the paired comparisons

Run `python source_data/verify_comparisons.py` from the project root using the Python standard library.

* [Block 14](X7/block14_mmlu.csv) supplies correctness indicators for the dense model and the isolated replacement before and after 1,000 updates. The script joins them to 20,000-update cumulative predictions in `X2_X4/endpoint_records.json` by subject, source index, document hash and prompt hash. The matched decline is 257/570 to 194/570, or 11.05 percentage points. Recovery budgets differ.
* The same script checks the two distinct LLaMA2-7B NB=17 seed-42 checkpoints used for Tables S16–S17 and S19/S21.
* [Projection timings](engineering/projection_timings.csv) include eager and CUDA Graph samples for all six methods. The script recomputes Table S7 and the 82.8-fold latency ratio in Reply Table R1 from unrounded timings.

## Statistical definitions

Fig. 3 fits use 18 dense references; MixT points do not enter the regression. Bands span one residual standard deviation on each side of the fitted line, not confidence or prediction intervals. Fig. 4 uses the released layer-pair arrays and explicit aggregation/fitting ranges. See the generated fit JSON files for coefficients.

X2/X4 paired bootstrap resamples the same questions across checkpoints, stratifying MMLU within its 57 subjects. These intervals quantify evaluation-sample uncertainty conditional on a recovery seed. The separate X3 records quantify training-seed variation. Historical 200-question hybrid intervals do not substitute for unavailable paired per-question comparisons.

## Figure contract

The Python scripts preserve the confirmed manuscript layouts and symbols. Fig. 3 connects depth-dependent output statistics with a dense-model reference relation. Fig. 4 connects layer-pair drift to aggregate slopes. Outputs include vector PDF/SVG and raster previews; no manuscript file is edited by these scripts. Historical optimization records and scripts remain available for provenance, but are not additional figures or analyses in the final Supplement. The current figure/table mapping is the table above and `manuscript_tables.json`.

## Outstanding provenance

The [original scan budget](original_scan_budget.json) is 4,000 recovery updates per depth for Figs. 2–4. The inference benchmarks use separate 3,000-update snapshots. Archived paths for Figs. 3 and 4 identify checkpoint-4000. The original Fig. 2 runs have incomplete checkpoint records. Fig. 1(c)'s original weights and per-question outputs are unavailable, so its historical 79% score cannot currently be rerun exactly. All seven Qwen runs and 28 fixed-budget evaluations are complete; their final records are included in `Qwen_X2_X3`. All coordinate-intervention endpoints are also complete and included in `X1_X3`.
