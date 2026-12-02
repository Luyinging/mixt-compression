# Reproduction assets

- `data/`: pinned download lock, model/dataset download, local conversion, packing and Qwen retokenization. Run downloads in your own environment; no large payloads are bundled.
- `protocols/`: question selections, document/prompt hashes, harness task hashes and decoding settings for the revision evaluations.
- `historical/experiment_records.json`: captured original configurations. Path strings are provenance, not runnable defaults.
- `engineering/`: native full-model and projection timing code, including the used MixT CUDA sources. Setup is in `docs/engineering_protocol.md`.
- `figures/`: Python rebuild scripts using only `source_data/`.

All runnable recovery configurations are under `configs/paper`. The correspondence and limits of historical and fresh-reconstruction experiments are documented in `docs/reproduction.md`.
