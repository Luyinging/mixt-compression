# Coordinate and independent-recovery comparisons

`source_records.json` preserves per-projection fitting diagnostics, immutable run configurations, endpoint provenance, task counts, held-out NLL, and signatures of the evaluated questions/prompts/targets. `analysis.json` contains derived summaries. All completed endpoints were verified against their per-question task metrics and use identical questions, prompts, and targets.

Matching residuals are unweighted averages of the relative Frobenius norm over 7 projections per replaced block. X3 uses sample standard deviations (`ddof=1`) over recovery seeds 42, 43, and 44. Initialization is deterministic; seed variation concerns recovery data order.

The original-ordering controls in Table S21 use the seed-42 runs in Table S19. At NB=17 this run scores 47.02% on MMLU. A separate seed-42 run supplies the depth and budget trajectory in Tables S16 and S17 (46.32% at 20k). At NB=18 the two analyses use the same seed-42 endpoint.

From the repository root, reproduce the statistics and compare the NB=17 checkpoint hashes with the following commands.

~~~bash
python source_data/X1_X3/analyze_results.py
python source_data/verify_comparisons.py
~~~

Both commands work offline. The collection script documents the original server environment. The archived results cover all six coordinate endpoints and all six recovery-seed runs, including the two shared controls.
