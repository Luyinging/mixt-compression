# Engineering Protocol

Engineering figures must state their workload rather than using an unqualified
"inference" or "training" label.

- Inference: one `B=1, L=64` prefill forward, generated length zero, KV cache
  disabled.
- Recovery step: one student-side `B=4, L=512` forward/backward/AdamW step.
  It includes student weights, activations, gradients, first-step optimizer
  state, and optimizer temporaries. The frozen KD teacher is excluded.
- Dense comparison: update the same selected projection modules and target
  layer RMSNorm parameters as MixT; freeze all other model parameters.

If a Qwen projection is not a power-of-two matrix, the implementation uses a
power-of-two MixT main block and explicit residual blocks. Their parameters
and operations are included in all reported parameter and FLOP counts.

An `N_T=5` result is a resource-only engineering profile unless a separately
reported capability experiment validates it.
