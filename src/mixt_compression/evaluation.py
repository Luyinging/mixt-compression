"""Pinned harness evaluation with fixed question and prompt identities."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path

import torch

from .recovery import atomic_json, file_sha, load_trainable


def document_sha(doc):
    return hashlib.sha256(
        json.dumps(doc, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def tasks_for(group, spec, data_root):
    import lm_eval
    from datasets import DatasetDict, load_from_disk
    from lm_eval.api.task import ConfigurableTask
    from lm_eval.utils import load_yaml_config

    root = Path(data_root)
    taskroot = Path(lm_eval.__file__).parent / "tasks"
    if group == "mmlu":
        source = load_from_disk(str(root / "mmlu_data"))
    elif group == "gsm8k":
        source = DatasetDict(
            {k: load_from_disk(str(root / f"eval_gsm8k_{k}")) for k in ["train", "test"]}
        )
    else:
        source = DatasetDict(validation=load_from_disk(str(root / f"eval_{group}_val")))

    class FrozenTask(ConfigurableTask):
        def download(self, dataset_kwargs=None, **kwargs):
            if group == "mmlu":
                data = DatasetDict(
                    {
                        split: ds.select(
                            [
                                i
                                for i, s in enumerate(ds["subject"])
                                if s == self.config.dataset_name
                            ]
                        )
                        for split, ds in source.items()
                    }
                )
            else:
                data = DatasetDict(source)
            chosen = spec["selection"][self.config.task]
            split = chosen["split"]
            docs = data[split].select(chosen["test_indices"])
            if [document_sha(x) for x in docs] != chosen["document_sha256"]:
                raise ValueError(f"{self.config.task}: evaluation document identity differs")
            if group == "boolq":
                docs = docs.map(lambda x: dict(label=int(x["answer"])))
            data[split] = docs
            self.dataset = data

    keys = (
        sorted(k for k in spec["selection"] if k.startswith("mmlu_"))
        if group == "mmlu"
        else [group]
    )
    result = []
    for key in keys:
        relative = (
            f"mmlu/default/{key}.yaml"
            if group == "mmlu"
            else "super_glue/boolq/default.yaml"
            if group == "boolq"
            else f"{group}/{group}.yaml"
        )
        cfg = load_yaml_config(str(taskroot / relative))
        cfg["num_fewshot"] = spec["tasks"][group]["num_fewshot"]
        if group in ["boolq", "hellaswag"]:
            cfg.update(training_split=None, fewshot_split=None)
        if group == "gsm8k":
            cfg["generation_kwargs"].update(max_gen_toks=512, do_sample=False, temperature=0.0)
            cfg["repeats"] = 1
        result.append(FrozenTask(config=cfg))
    return result


def audit_protocol(spec, prompts, data_root):
    """Rebuild every selected prompt without loading a language model."""
    counts = {}
    for group in ["mmlu", "gsm8k", "boolq", "hellaswag"]:
        count = 0
        for task in tasks_for(group, spec, data_root):
            task.set_fewshot_seed(42)
            task.build_all_requests(
                rank=0, world_size=1, cache_requests=False, apply_chat_template=False
            )
            seen = {}
            for request in task.instances:
                key = int(request.doc_id)
                if key in seen:
                    continue
                value = hashlib.sha256(request.args[0].encode()).hexdigest()
                if value != prompts["tasks"][task.config.task]["prompt_sha256"][key]:
                    raise ValueError(f"prompt changed: {task.config.task}/{key}")
                seen[key] = value
            count += len(seen)
        if count != spec["tasks"][group]["test_examples"]:
            raise ValueError("question count mismatch")
        counts[group] = count
    return dict(passed=True, counts=counts)


def main():
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .paper import autocast, read_config
    from .paper_model import load_model, materialize, pretrained_kwargs

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True, type=Path)
    ap.add_argument("--protocol", required=True, type=Path)
    ap.add_argument("--data-root", required=True, type=Path)
    ap.add_argument("--prompt-audit", required=True, type=Path)
    ap.add_argument("--init", type=Path)
    ap.add_argument("--checkpoint", type=Path)
    ap.add_argument("--dense", action="store_true")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int)
    ap.add_argument("--audit-only", action="store_true")
    a = ap.parse_args()
    cfg = read_config(a.config)
    spec = json.loads(a.protocol.read_text())
    prompts = json.loads(a.prompt_audit.read_text())
    if a.out.exists():
        raise FileExistsError("Use a fresh evaluation directory")
    if importlib.metadata.version("lm_eval") != "0.4.9.1":
        raise RuntimeError("Use lm_eval 0.4.9.1 for the frozen paper protocol")
    import lm_eval

    taskroot = Path(lm_eval.__file__).parent / "tasks"
    for path, expected in spec.get("task_yaml_sha256", {}).items():
        relative = path.split("/tasks/")[-1]
        if file_sha(taskroot / relative) != expected:
            raise ValueError(f"task source changed: {relative}")
    if a.audit_only:
        report = audit_protocol(spec, prompts, a.data_root)
        a.out.mkdir(parents=True)
        atomic_json(a.out / "audit.json", report)
        return
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    if a.dense:
        model = AutoModelForCausalLM.from_pretrained(
            **pretrained_kwargs(cfg),
            torch_dtype=torch.bfloat16 if a.device.startswith("cuda") else torch.float32,
            attn_implementation="sdpa",
        ).to(a.device)
        if spec["add_bos_token"]:
            for layer in model.model.layers[-17:]:
                layer.input_layernorm.float()
                layer.post_attention_layernorm.float()
    else:
        if not a.init or not a.checkpoint:
            ap.error("provide --init and --checkpoint, or --dense")
        md = json.loads((a.init / "manifest.json").read_text())
        from .paper import base_identity

        if (
            md["config"]["compression"] != cfg["compression"]
            or base_identity(cfg) != md["base_identity"]
        ):
            raise ValueError("checkpoint structure/base-model mismatch")
        model, _ = load_model(cfg, a.device, layouts=md["layouts"])
        load_trainable(model, torch.load(a.checkpoint, map_location="cpu", weights_only=True))
        materialize(model)
    model.eval().requires_grad_(False)
    tokenizer = AutoTokenizer.from_pretrained(**pretrained_kwargs(cfg))
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model.config.pad_token_id = tokenizer.pad_token_id
    model.generation_config.max_new_tokens = None
    model.generation_config.do_sample = False
    model.generation_config.temperature = 1.0
    model.generation_config.top_p = 1.0
    model.generation_config.num_beams = 1
    a.out.mkdir(parents=True)
    summary = {}
    for group in ["mmlu", "gsm8k", "boolq", "hellaswag"]:
        model.config.use_cache = group == "gsm8k"
        model.generation_config.use_cache = group == "gsm8k"
        lm = HFLM(
            pretrained=model,
            tokenizer=tokenizer,
            batch_size=a.batch_size or spec["tasks"][group]["batch_size"],
            max_length=4096,
            add_bos_token=spec["add_bos_token"],
            device=a.device,
            mixed_precision_dtype="bfloat16" if a.device.startswith("cuda") else None,
        )
        with autocast(a.device):
            result = simple_evaluate(
                model=lm,
                tasks=tasks_for(group, spec, a.data_root),
                num_fewshot=spec["tasks"][group]["num_fewshot"],
                bootstrap_iters=0,
                log_samples=True,
                apply_chat_template=False,
                random_seed=42,
                numpy_random_seed=42,
                torch_random_seed=42,
                fewshot_random_seed=42,
            )
        samples = result.pop("samples")
        n = 0
        with (a.out / f"{group}_samples.jsonl").open("w") as stream:
            for task, rows in samples.items():
                n += len({row["doc_id"] for row in rows})
                for row in rows:
                    i = int(row["doc_id"])
                    actual = hashlib.sha256(row["arguments"][0][0].encode()).hexdigest()
                    if actual != prompts["tasks"][task]["prompt_sha256"][i]:
                        raise ValueError(f"prompt changed: {task}/{i}")
                    stream.write(json.dumps(dict(task=task, **row), default=str) + "\n")
        if n != spec["tasks"][group]["test_examples"]:
            raise ValueError("evaluation count mismatch")
        summary[group] = dict(n=n, metrics=result["results"])
        atomic_json(a.out / f"{group}.json", result)
        atomic_json(a.out / "summary.json", summary)
    atomic_json(
        a.out / "complete.json",
        dict(
            summary=summary,
            protocol_sha256=file_sha(a.protocol),
            checkpoint_sha256=file_sha(a.checkpoint) if a.checkpoint else None,
            config=cfg,
        ),
    )


if __name__ == "__main__":
    main()
