"""Build a complete-epoch, frozen-revision KD corpus for Qwen3-Instruct."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoTokenizer

from .config import load_yaml, require_pinned_revision

ROLE_MAP = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant"}


def _messages(source: dict[str, Any], example: dict[str, Any]) -> list[dict[str, str]] | None:
    adapter = source["adapter"]
    if adapter in {"conversations", "messages"}:
        raw = example[source["field"]]
        result = []
        for message in raw:
            role = ROLE_MAP.get(str(message.get("from", message.get("role", ""))).lower())
            content = message.get("value", message.get("content"))
            if role and isinstance(content, str) and content.strip():
                result.append({"role": role, "content": content.strip()})
        return result or None
    if adapter == "instruction_output":
        prompt, response = example[source["instruction_field"]], example[source["output_field"]]
        return [
            {"role": "user", "content": str(prompt)},
            {"role": "assistant", "content": str(response)},
        ]
    if adapter == "prompt_response":
        prompt = source["prompt_template"].format(**example)
        return [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": str(example[source["response_field"]])},
        ]
    return None


def _encode_example(
    tokenizer, source: dict[str, Any], example: dict[str, Any]
) -> tuple[list[int], list[int]] | None:
    if source["adapter"] == "text":
        ids = tokenizer(str(example[source["field"]]), add_special_tokens=False)["input_ids"]
        return ids, ids.copy()
    messages = _messages(source, example)
    if not messages or not any(item["role"] == "assistant" for item in messages):
        return None
    # Re-tokenize each growing dialogue.  The longest common prefix handles
    # chat-template delimiters while assigning CE only to assistant tokens.
    previous: list[int] = []
    ids: list[int] = []
    labels: list[int] = []
    for position, message in enumerate(messages):
        current = tokenizer.apply_chat_template(
            messages[: position + 1], tokenize=True, add_generation_prompt=False
        )
        common = 0
        while common < min(len(previous), len(current)) and previous[common] == current[common]:
            common += 1
        if position == 0:
            appended = current
        else:
            ids = ids[:common]
            labels = labels[:common]
            appended = current[common:]
        ids.extend(appended)
        labels.extend(appended if message["role"] == "assistant" else [-100] * len(appended))
        previous = current
    return ids, labels


def _pack(records: Iterable[tuple[list[int], list[int]]], block_size: int, eos_id: int):
    buffer_ids: list[int] = []
    buffer_labels: list[int] = []
    for ids, labels in records:
        if not ids:
            continue
        buffer_ids.extend(ids + [eos_id])
        buffer_labels.extend(labels + ([-100] if labels and labels[-1] == -100 else [eos_id]))
        while len(buffer_ids) >= block_size:
            yield {"input_ids": buffer_ids[:block_size], "labels": buffer_labels[:block_size]}
            buffer_ids, buffer_labels = buffer_ids[block_size:], buffer_labels[block_size:]
    if buffer_ids:
        yield {"input_ids": buffer_ids, "labels": buffer_labels}


def build(config_path: Path) -> Path:
    config = load_yaml(config_path)
    tokenizer_revision = require_pinned_revision(
        config.get("tokenizer_revision"), "tokenizer_revision"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        config["tokenizer"], revision=tokenizer_revision, trust_remote_code=False
    )
    if tokenizer.eos_token_id is None:
        raise ValueError("the tokenizer must define eos_token_id")
    output_dir = Path(config["output_dir"])
    manifest_path = Path(config["manifest_path"])
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_rows, seen = [], set()
    block_size = int(config["block_size"])
    split_rng = random.Random(int(config["seed"]))
    validation_fraction = float(config["validation_fraction"])
    by_split: dict[str, list[dict[str, list[int]]]] = {"train": [], "validation": []}

    for source in config["sources"]:
        revision = require_pinned_revision(
            source.get("revision"), f"source {source['name']}.revision"
        )
        dataset = load_dataset(
            source["dataset"], source.get("config"), split=source["split"], revision=revision
        )
        accepted, duplicate, token_count = 0, 0, 0
        packed_train, packed_validation = [], []
        train_records, validation_records = [], []
        for index, example in enumerate(dataset):
            encoded = _encode_example(tokenizer, source, example)
            if encoded is None:
                continue
            ids, labels = encoded
            digest = hashlib.sha256(bytes(str(ids), "utf-8")).hexdigest()
            if config.get("deduplicate_exact", True) and digest in seen:
                duplicate += 1
                continue
            seen.add(digest)
            target = (
                validation_records if split_rng.random() < validation_fraction else train_records
            )
            target.append((ids, labels))
            accepted += 1
            token_count += len(ids)
        packed_train.extend(_pack(train_records, block_size, tokenizer.eos_token_id))
        packed_validation.extend(_pack(validation_records, block_size, tokenizer.eos_token_id))
        by_split["train"].extend(packed_train)
        by_split["validation"].extend(packed_validation)
        manifest_rows.append(
            {
                "name": source["name"],
                "dataset": source["dataset"],
                "config": source.get("config"),
                "revision": revision,
                "split": source["split"],
                "channel": source["channel"],
                "accepted_examples": accepted,
                "duplicate_examples": duplicate,
                "tokens_before_packing": token_count,
                "train_blocks": len(packed_train),
                "validation_blocks": len(packed_validation),
            }
        )

    if output_dir.exists():
        raise FileExistsError("Use a fresh prepared-data directory")
    DatasetDict(
        {name: Dataset.from_list(values) for name, values in by_split.items()}
    ).save_to_disk(output_dir)
    manifest_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in manifest_rows), encoding="utf-8"
    )
    from .recovery import atomic_json, file_sha

    atomic_json(
        output_dir / "manifest.json",
        dict(
            config=config,
            tokenizer_revision=tokenizer_revision,
            sources=manifest_rows,
            files={
                str(p.relative_to(output_dir)): file_sha(p)
                for p in sorted(output_dir.rglob("*"))
                if p.is_file()
            },
            tokens={
                split: sum(len(row["input_ids"]) for row in rows)
                for split, rows in by_split.items()
            },
            supervised_tokens={
                split: sum(sum(t != -100 for t in row["labels"][1:]) for row in rows)
                for split, rows in by_split.items()
            },
        ),
    )
    print(json.dumps({"output_dir": str(output_dir), "sources": manifest_rows}, indent=2))
    return output_dir


def main(argv: Iterable[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args(argv)
    build(args.config)


if __name__ == "__main__":
    main()
