# Native execution measurements

`reproduction/engineering` ports the actual H200 measurement path: MixT TMA/auto-Split-K kernels, native MPO contractions, shared HF SDPA attention, autoregressive KV updates, eager execution and CUDA graphs. It does not call the quality-evaluation materializer.

## Setup

Use a dedicated H100/H200, compatible PyTorch/CUDA, Triton and CUTLASS 3.9.2. Download CUTLASS separately. Set `MIXT_CUTLASS_ROOT` to its checkout and `CUDA_HOME` to a toolkit with `nvcc`. Compilation is cached under `~/.cache/mixt-compression/kernels` unless `MIXT_BUILD_DIR` is set.

Set `MIXT_MODEL` to local uncompressed LLaMA2-7B weights. The whole-model protocol uses 119 projections and 34 RMSNorm tensors at NB17/NT4. The timing comparisons in Tables S6–S9 and S14 use 3,000-update snapshots.

```bash
export MIXT_CHECKPOINT=/work/mixt/weights_step03000.pt
export MPO_CHECKPOINT=/work/mpo3/weights_step03000.pt
export MPO2_CHECKPOINT=/work/mpo2/weights_step03000.pt
export CUDA_VISIBLE_DEVICES=0
python reproduction/engineering/benchmark.py --method mixt_optimized \
  --assets /work/same_operator_assets --batch 1 --input-length 128 \
  --new-tokens 32 --mode graph --samples 3 --warmup 1 \
  --output outputs/timing/mixt_s128_r0.json
```

Run a separate process per method, prompt length (128/2048), mode and round. Other methods include `mpo_budget`, `two_core_left` and `two_core_auto`. Repeat at least three rounds. `--assets` is only read for same-operator conversion methods. The worker rejects measurements with another process on the GPU; it never terminates other processes.

Checks cover native projections, graph/eager logits, repeatable greedy sequences and KV-cache behavior. Host TTFT includes first-token availability; TPOT covers the remaining 31 steps. Loading, compilation, graph capture and cache preparation are outside timing. Peak allocated/reserved memory includes weights, KV and workspace, including the graph-capture peak. Raw samples, checkpoint hashes and software/GPU metadata are saved. A different checkpoint produces a new measurement record.

## Same-operator conversion

This compares native MixT with an MPO of the **same mapping**, separately from independently fitted, parameter-budget-matched MPO quality experiments:

```bash
python reproduction/engineering/prepare_same_operator.py \
  --checkpoint "$MIXT_CHECKPOINT" --out /work/same_operator_assets --workers 2
```

The CPU conversion constructs coarse three-core and local-block MPOs from all 119 BF16-rounded MixT projections, records errors/hashes and verifies equality within tolerance. Run `mpo_same_coarse` or `mpo_same_block` afterward. Projection-level preparation/timing scripts remain under `x5_v2`.

Analytic FLOPs and measured latency are separate quantities. Published timings are archived in `source_data/X6/revision_20261124/engineering_comparison.json`; measurements were collected in separate batches. The portable code has CPU/import checks; this release audit does not claim new GPU timings.

## Projection timings in Tables S7 and R2

[Projection measurements](../source_data/engineering/projection_timings.csv) include 15 CUDA-event samples in milliseconds for each of three processes per configuration. Each sample is the average per call over the indicated iterations. For each method take the median within each process, then the median across processes. Peak allocated memory takes the maximum over the three processes. The native MPO column uses the fastest tested MPO method for that projection and input size.

Run `python source_data/verify_comparisons.py` to reproduce the six CUDA Graph rows and the Q projection comparison. At 128 input rows, the unrounded timings give MPO/optimized MixT = 82.822845 and MPO/reference MixT = 9.610857. Compute ratios before rounding the displayed latencies.
