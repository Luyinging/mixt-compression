# Conventional MPO: completed depth endpoints

These records support SM Table S15, Reply Table R1 and the depth discussion in Reply B2. They contain LLaMA2-7B conventional three-core MPO results at NB=18–24 after 20,000 recovery updates. The newly completed NB=19 continuation retains the original optimizer, data cursor and learning-rate schedule; its training manifest is included.

Run `python source_data/X6/mpo_depth_20261210/analyze_results.py` from the repository root. It recomputes percentages from correct counts, checks them against the counts captured from per-question files, and checks protocol hashes and question/prompt signatures across all seven depths. It writes `analysis.json` and `scores.csv`.

Primary metrics are MMLU accuracy (1,140 questions), GSM8K strict exact match (512), BoolQ accuracy (512), and HellaSwag normalized accuracy (512). The NB=19 endpoint is 501/1140, 115/512, 364/512, and 243/512, respectively. Its checkpoint SHA256 is `42580c755fee15dd271794ff97f2d62e95e26fd94ef2afa50c44c12229db3b3c`.

`source_records.json` contains the evaluation summaries, protocol definitions, training metadata and the per-question collection audit. Benchmark text, generated answers, model weights and optimizer states are not redistributed. Historical paths identify the originating files; no remote access is needed for this analysis. Earlier NB=17 results and the MixT comparisons remain in the previously released records and final table transcriptions.
