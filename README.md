# MixT Compression

Code-only implementation of MixT compression and knowledge-distillation (KD)
recovery for **Qwen3-4B-Instruct**.

This repository contains no base-model weights, expanded checkpoints,
compressed checkpoints, optimizer states, dataset copies, or teacher-logit
caches. Users download all third-party models and datasets under their own
licenses.

The primary protocol is one complete epoch of KD recovery over a frozen,
packed dataset manifest. It starts from an instruction-tuned Qwen3 model; it
does not reproduce the pretraining or instruction-tuning of Qwen itself.

## What is released

- a local MixT linear operator for standard Hugging Face Qwen models;
- closed-form alternating least-squares (ALS) initialization that minimizes
  relative Frobenius reconstruction error;
- deterministic full-epoch dataset preparation and a machine-readable data
  manifest;
- student-only MixT recovery with an online frozen Qwen teacher;
- unit tests for the operator, ALS monotonicity, and serialization helpers.

`N_T=5` configurations are retained only for engineering-resource profiling.
They are not evidence that capability or a boundary-retention criterion has
been met.

## Installation

```bash
conda create -n mixt python=3.11 -y
conda activate mixt
pip install -e '.[dev]'
```

Install a PyTorch build compatible with the target CUDA runtime before running
GPU jobs. The supplied dependency bounds intentionally do not select a CUDA
wheel for you.

## Reproducible protocol

1. Pin every dataset revision in `configs/data_full_epoch.yaml`.
2. Build the complete packed dataset once. This writes a data manifest with
   source revision, row count, token count, tokenizer revision, and content
   hashes.
3. Initialize the selected Qwen FFN projections with ALS.
4. Run exactly one pass over the packed train split using online KD from the
   unchanged Qwen3-4B-Instruct teacher.

```bash
mixt-prepare-data --config configs/data_full_epoch.yaml
mixt-init --config configs/qwen3_4b_instruct.yaml
mixt-train --config configs/qwen3_4b_instruct.yaml \
  --init-checkpoint outputs/qwen3_4b_instruct_mixt/init
```

The data builder rejects unpinned source revisions by default. Resolve the
dataset commit IDs before a public experimental release; using a moving
`main` revision is deliberately opt-in and is not a reproducible protocol.

## Initialization objective

For a dense projection \(W\) and its MixT approximation \(\hat W\), the
initializer performs alternating closed-form branch updates that monotonically
reduce

\[
  \frac{\lVert W - \hat W\rVert_F}{\lVert W\rVert_F}.
\]

The report records this relative Frobenius error. It may additionally record a
spectral-norm diagnostic, but the spectral norm is not the optimized objective.

## Full-epoch data

The default data specification contains general instruction, educational web,
mathematics, code, and long-context/summarization sources. No source has a
sample cap. Evaluation datasets must not be added to the training manifest.
Before using the configuration, pin each source revision and verify that its
license permits the intended use.

`docs/data_protocol.md` describes the required manifest fields and the
deduplication policy.

## Model and data licenses

The code is Apache-2.0. Qwen weights, tokenizer files, datasets, and any
derived checkpoints are not distributed by this repository and remain subject
to their respective terms. Do not commit downloaded artifacts: `.gitignore`
excludes model weights, trainable deltas, caches, checkpoints, and logs.

## Citation

```bibtex
@article{lu2026mixt,
  title   = {MixT Compression},
  author  = {Ying Lu},
  journal = {arXiv preprint arXiv:2605.25344},
  year    = {2026}
}
```

## Status

This repository is being prepared for release. Public configurations are
code-only recipes; numerical claims should be reported only after rerunning
the pinned full-epoch protocol.
