"""Retokenize the shared normalized recovery mixture with Qwen ChatML."""

import argparse
import json
from pathlib import Path
from datasets import Dataset, concatenate_datasets
from transformers import AutoTokenizer
from build_packed_data import build_encoder, group_texts, add_partition
from mixt_compression.recovery import atomic_json, file_sha

CHATML = "{% for message in messages %}{{ '<|im_start|>' + message['role'] + '\n' + message['content'] + '<|im_end|>\n' }}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\n' }}{% endif %}"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--normalized-cache", type=Path, required=True)
    p.add_argument("--tokenizer", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--num-proc", type=int, default=12)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError("Use a fresh output directory")
    files = sorted(a.normalized_cache.glob("stage08_*.arrow"))
    if not files:
        raise FileNotFoundError(
            "Expected normalized stage08 shards from the shared LLaMA data builder"
        )
    raw = concatenate_datasets([Dataset.from_file(str(f)) for f in files])
    if len(raw) != 3000000 or not {"messages", "validation"} <= set(raw.column_names):
        raise ValueError("Unexpected normalized mixture")
    for row in raw.select(range(1024)):
        if row["validation"] != add_partition(row)["validation"]:
            raise ValueError("Split identity changed")
    tokenizer = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.chat_template = CHATML
    encoder = build_encoder(tokenizer, 2048)
    proof = encoder(
        {
            "messages": [
                [
                    {"role": "user", "content": "What is 2+2?"},
                    {"role": "assistant", "content": "Four."},
                ]
            ]
        }
    )
    decoded = tokenizer.decode([v for v in proof["labels"][0] if v != -100])
    if "Four." not in decoded or "What is" in decoded:
        raise ValueError("Assistant mask check failed")
    a.out.mkdir(parents=True)
    cache = a.out / "build_cache"
    cache.mkdir()
    counts = {}
    for split in ["val", "train"]:
        part = raw.filter(
            lambda x: bool(x["validation"]) == (split == "val"),
            num_proc=a.num_proc,
            cache_file_name=str(cache / f"{split}_selection.arrow"),
        )
        tokens = part.map(
            encoder,
            batched=True,
            batch_size=1000,
            num_proc=a.num_proc,
            remove_columns=part.column_names,
            cache_file_name=str(cache / f"{split}_tokens.arrow"),
        )
        packed = tokens.map(
            lambda x: group_texts(x, 2048),
            batched=True,
            batch_size=1000,
            num_proc=a.num_proc,
            cache_file_name=str(cache / f"{split}_packed.arrow"),
        )
        packed = packed.filter(
            lambda x: len(x["input_ids"]) == 2048 and any(v != -100 for v in x["labels"][1:]),
            num_proc=a.num_proc,
            cache_file_name=str(cache / f"{split}_valid.arrow"),
        )
        packed.save_to_disk(str(a.out / split), max_shard_size="1GB")
        counts[split] = len(packed)
    tokenizer.save_pretrained(a.out / "tokenizer")
    atomic_json(
        a.out / "manifest.json",
        dict(
            counts=counts,
            block_size=2048,
            num_proc=a.num_proc,
            template=CHATML,
            assistant_mask_proof=decoded,
            source_sha256={f.name: file_sha(f) for f in files},
            tokenizer_sha256={
                f.name: file_sha(f) for f in (a.out / "tokenizer").iterdir() if f.is_file()
            },
            identity="Qwen retokenization of the supplied shared mixture; not LLaMA token IDs",
        ),
    )


if __name__ == "__main__":
    main()
