# Data Protocol

The public training recipe is a complete pass over a packed train manifest,
not a fixed number of steps and not a per-source sample cap. A source can be
large, but every example selected by its pinned revision is processed once
before training ends.

Each source entry must include a Hugging Face dataset ID, optional config,
split, text adapter, and immutable revision. `mixt-prepare-data` rejects a
missing revision unless `--allow-floating-revisions` is explicitly supplied.

The generated manifest records:

- dataset ID, config, split, and immutable revision;
- source row index and normalized-example hash;
- tokenizer name and revision;
- tokenizer settings and block size;
- packed block index, token count, and split assignment;
- seed and the exact configuration digest.

Exact duplicate normalized examples are removed before tokenization. The
training registry must exclude all benchmark test/dev splits. Before reporting
MMLU, ARC, HellaSwag, PIQA, WinoGrande, GSM8K, HumanEval, IF-Eval, or other
benchmark results, additionally check the training registry for direct and
near-duplicate leakage.

The `revision` values in the distributed YAML are intentionally placeholders.
They must be replaced by audited dataset commit hashes before publishing a
result claim. This avoids pretending that a mutable dataset branch is a frozen
corpus.
