# Numerical evidence index

`manifest.json` fingerprints every packaged JSON/CSV evidence file. Values are observed records or explicitly identified manuscript transcriptions; unfinished runs are not filled with estimates. Historical absolute paths in records identify the originating experiment and are not required by the offline analyses.

| Figure / analysis | Data | Reproduction |
|---|---|---|
| Fig. 1(c), historical hybrid recovery | `X8/historical_subset_20261130` | Logged scores, stage names, settings and endpoint uncertainty; weights/paired outputs unavailable |
| Fig. 2 and Fig. 3 NT4 depth sweeps | `D2/fig3_sweeps.csv` | The shared NT4 records; other original Fig. 2 NT sweeps remain to be linked to raw records |
| Fig. 3, reference relation and bands | `D2/fig3_reference_and_mixt.csv`, `fig3_fit_statistics.json`, numerical audit and original summaries | `reproduction/figures/fig3.py` |
| Fig. 4, geometry drift | `D2/fig4_layer_drift.json`, `fig4_drift.csv`, fit statistics | `reproduction/figures/fig4.py` |
| Fig. S2, recovery losses through 20k | `X6/loss_fig_s2` | `reproduction/figures/fig_s2.py`; no interpolated tails |
| All current main/SM table contents | `manuscript_tables.json` | Exact tabular contents, labels, captions and source-TeX hashes; transcriptions are distinct from raw measurements |
| Coordinate and recovery-seed analyses | `X1_X3` | `python source_data/X1_X3/analyze_results.py`; fitting statistics, validation losses and scores |
| X2/X4 depth × budget and paired uncertainty | `X2_X4/endpoint_records.json`; `X6/revision_20261124/x2_x4_common_budget_scores.csv` | `python source_data/X2_X4/analyze_results.py` |
| X6 late endpoints, common loss and historical branches | `X6/finalization_20261126`, `X6/revision_20261124`, loss snapshot | Checkpoint/evaluation hashes and matched-protocol checks |
| X5/X6 native runtime and memory | `engineering`, `X6/revision_20261124/engineering_comparison.json` | Original raw measurement records; portable native code under `reproduction/engineering` |
| X7 single-block and fitting/function diagnostics | `X7` | Projection errors, activation changes, norm changes and recovery scores |

## Statistical definitions

Fig. 3 fits use 18 dense references; MixT points do not enter the regression. Bands span one residual standard deviation on each side of the fitted line, not confidence or prediction intervals. Fig. 4 uses the released layer-pair arrays and explicit aggregation/fitting ranges. See the generated fit JSON files for coefficients.

X2/X4 paired bootstrap resamples the same questions across checkpoints, stratifying MMLU within its 57 subjects. These intervals quantify evaluation-sample uncertainty conditional on a recovery seed. The separate X3 records quantify training-seed variation. Historical 200-question hybrid intervals do not substitute for unavailable paired per-question comparisons.

## Figure contract

The Python scripts preserve the confirmed manuscript layouts and symbols. Fig. 3 connects depth-dependent output statistics with a dense-model reference relation. Fig. 4 connects layer-pair drift to aggregate slopes. Fig. S2 shows observed recovery trajectories and the local-MPO branch's optimization benefit. Raw training points and the explicitly defined 200-update trailing mean remain available separately. Outputs include vector PDF/SVG and raster previews; no manuscript file is edited by these scripts.

## Outstanding provenance

The original Fig. 2 non-NT4 sweeps need complete checkpoint, recovery-budget and data lineage. Fig. 1(c)'s original weights and per-question outputs are unavailable, so its historical 79% score cannot currently be rerun exactly. Ongoing Qwen seed/depth runs must be incorporated only after their common-budget evaluations finish. A full source-data release should retain these distinctions rather than silently treating a new recipe as a historical experiment.
