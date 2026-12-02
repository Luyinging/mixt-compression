# Release verification — 2026-12-02

The repository was checked in an isolated checkout; existing training processes and manuscript TeX files were not modified.

| Check | Observed outcome |
|---|---|
| CPU test suite on H200 host | 33 passed; `CUDA_VISIBLE_DEVICES` empty |
| Methods exercised by tiny-HF end-to-end tests | Direct MixT, MixT + teacher KL, local MPO, two-core MPO, three-core MPO, reinitialized dense |
| Resume check | Continuous and interrupted/resumed final trainable weights identical in each tested method |
| Local-MPO deployment check | Folded MixT and local-MPO model logits agree within FP32 tolerance |
| Fixed evaluation prompt audit | All 2,676 selected questions pass document and prompt identity checks: MMLU 1,140; GSM8K/BoolQ/HellaSwag 512 each |
| Figure rebuilds | Fig. 3, Fig. 4 and Fig. S2 generated from packaged data; visual review completed |
| X2/X4 analysis | Paired records, task counts, prompt/document identities and endpoint/budget consistency checks pass |
| Native benchmark entry point | Imports and `--help` pass on the H200 environment |
| Native CUDA sources | Packing and contraction libraries compile with CUDA 13.0/CUTLASS 3.9.2; no CUDA context initialized |
| Static checks | Python compilation, Ruff checks on package/tests, Git whitespace check and packaged-data checksums pass |
| Packaging | Wheel builds successfully without installing or modifying the training environment |

The CPU integration environment used Python 3.10.20, PyTorch 2.10.0 and Transformers 4.51.0; prompt verification used lm-evaluation-harness 0.4.9.1. The final suite and prompt audit also passed with an isolated datasets 3.6.0 installation, within the harness's declared `<4` dependency bound. This compatibility check did not modify the shared training environment. Run `--audit-only` after installing the evaluation dependencies to verify the local task definitions and data.

No new full-size training, complete benchmark evaluation or GPU timing run was performed during this code audit. Historical scores and timings remain archived measurements, and unresolved provenance remains listed in the source-data index.
