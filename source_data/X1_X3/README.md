# Coordinate and independent-recovery comparisons

`source_records.json` preserves per-projection fitting diagnostics, immutable run configurations, endpoint provenance, task counts, held-out NLL, and signatures of the evaluated questions/prompts/targets. `analysis.json` contains derived summaries. All completed endpoints were verified against their per-question task metrics and use identical questions, prompts, and targets.

Matching residuals are unweighted averages of the relative Frobenius norm over 7 projections per replaced block. X3 uses sample standard deviations (`ddof=1`) over recovery seeds 42, 43, and 44. Initialization is deterministic; seed variation concerns recovery data order.

The X1 original-ordering controls are the X3 seed-42 branches. The earlier X6/X4 NB17 branch is not substituted into this comparison. Its existing time trajectory remains unchanged.

Recollect the live records, then regenerate the tables:

```sh
python3 sm/source_data/X1_X3/collect.py
python3 sm/source_data/X1_X3/render_tables.py
```

Collection uses read-only SSH to `h200`, without loading model weights or allocating GPU memory. The table generator can also run offline against the saved summary. All reported endpoints are completed 20k evaluations.

All six X1 coordinate endpoints, all six X3 recovery-seed runs, and all initial matching diagnostics are complete. Final records were refreshed on 3 December 2026. The coordinate comparison is discussed in Reply A1; it is not added to the Supplemental Material as a separate empirical conclusion.
