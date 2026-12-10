"""Recompute MPO endpoint scores and verify the captured evaluation audits."""
import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
TASK_FILTERS = {
    "mmlu": "none",
    "gsm8k": "strict-match",
    "boolq": "none",
    "hellaswag": "none",
}


def main():
    source = json.loads((ROOT / "source_records.json").read_text())
    reference = source["records"]["nb19"]
    signatures = source["sample_checks"]["nb19"]
    rows = []
    for name in sorted(source["records"], key=lambda value: int(value[2:])):
        record = source["records"][name]
        assert record["status"] == "complete"
        assert record["checkpoint"].endswith("weights_step20000.pt")
        assert record["protocol_sha256"] == reference["protocol_sha256"]
        row = {"nb": int(name[2:]), "step": 20000}
        for task, primary_filter in TASK_FILTERS.items():
            audit = source["sample_checks"][name][task]
            assert audit["sample_prompt_signature"] == signatures[task]["sample_prompt_signature"]
            for filter_name, count in audit["counts"].items():
                summary = record["summary"][task]["counts_by_filter"][filter_name]
                assert (count["n"], count["correct"]) == (summary["n"], summary["correct"])
            count = audit["counts"][primary_filter]
            assert count["n"] == (1140 if task == "mmlu" else 512)
            assert float(count["correct"]).is_integer()
            row[task] = 100 * count["correct"] / count["n"]
        rows.append(row)
    by_depth = {row["nb"]: row for row in rows}
    result = {
        "model": "LLaMA2-7B",
        "method": "conventional three-core MPO",
        "recovery_steps": 20000,
        "protocol_sha256": reference["protocol_sha256"],
        "nb19_checkpoint_sha256": reference["checkpoint_sha256"],
        "scores_percent": rows,
        "nb19_to20_decline_percentage_points": {
            task: by_depth[19][task] - by_depth[20][task] for task in TASK_FILTERS
        },
        "nb21_to22_mmlu_decline_percentage_points": by_depth[21]["mmlu"] - by_depth[22]["mmlu"],
        "checks": "Complete 20k endpoints; identical protocol hashes and question/prompt signatures; summary counts agree with captured per-question count audits.",
    }
    (ROOT / "analysis.json").write_text(json.dumps(result, indent=2) + "\n")
    with (ROOT / "scores.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["nb", "step", *TASK_FILTERS])
        writer.writeheader()
        writer.writerows(rows)
    print("Verified 7 MPO depth endpoints, including NB=19 at 20,000 updates.")


if __name__ == "__main__":
    main()
