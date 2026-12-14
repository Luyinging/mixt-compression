"""Recompute the matched MMLU and native latency comparisons using the Python standard library."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

DATA = Path(__file__).resolve().parent


def read_csv(name):
    with (DATA / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def identity(row):
    return (
        row["task"],
        int(row["source_test_index"]),
        row["document_sha256"],
        row["prompt_sha256"],
    )


def check_mmlu():
    """Align document and prompt identities before comparing single and cumulative runs."""
    rows = read_csv("X7/block14_mmlu.csv")
    keys = {identity(r) for r in rows}
    assert len(keys) == len(rows) == 570
    by_subject = Counter(r["task"] for r in rows)
    assert len(by_subject) == 57 and set(by_subject.values()) == {10}
    single = {r["condition"]: r for r in read_csv("X7/recovery_endpoints.csv")}
    for col in ("dense", "mixt_layer14_step0", "mixt_layer14_step1000"):
        correct = sum(int(r[col]) for r in rows)
        assert correct == int(single[col]["mmlu_correct"])
        assert len(rows) == int(single[col]["mmlu_n"])
        print(f"{col}  {correct}/570  {100 * correct / 570:.2f}%")

    endpoints = json.loads((DATA / "X2_X4/endpoint_records.json").read_text())
    counts = {}
    for nb in ("dense", "17", "18"):
        items = endpoints[nb]["tasks"]["mmlu"]
        scores = {identity(r): r["correct"] for r in items}
        assert len(scores) == len(items) == 1140 and keys <= scores.keys()
        if nb == "dense":
            assert all(int(r["dense"]) == scores[identity(r)] for r in rows)
        counts[nb] = sum(scores[k] for k in keys)
        print(f"Cumulative {nb}  {counts[nb]:g}/570  {100 * counts[nb] / 570:.2f}%")
    drop = 100 * (counts["17"] - counts["18"]) / len(keys)
    assert round(drop, 2) == 11.05
    print(f"Matched MMLU decline  {drop:.2f} percentage points")

    runs = json.loads((DATA / "X1_X3/source_records.json").read_text())["runs"]
    repeated = next(r for r in runs if r["run_id"] == "x3_nb17_seed42")
    depth = endpoints["17"]
    assert repeated["checkpoint_sha256"] != depth["complete"]["checkpoint_sha256"]
    depth_correct = sum(r["correct"] for r in depth["tasks"]["mmlu"])
    repeat = repeated["scores"]["mmlu"]
    assert (depth_correct, repeat["correct"], repeat["n"]) == (528, 536, 1140)
    print(
        f"NB17 seed 42, depth and repeat  {100 * depth_correct / 1140:.2f}%  {repeat['percent']:.2f}%"
    )


def check_timing():
    """Table S7 uses a median of process medians and the maximum peak allocation."""
    runs = defaultdict(dict)
    for row in read_csv("engineering/projection_timings.csv"):
        key = (row["projection"], int(row["input_rows"]), row["mode"], row["method"])
        samples = [float(row[f"cuda_ms_{i}"]) for i in range(1, 16)]
        trial = int(row["round"])
        assert trial not in runs[key] and min(samples) > 0
        runs[key][trial] = median(samples), int(row["peak_allocated_bytes"]) / 2**20
    assert len(runs) == 72 and all(set(v) == {0, 1, 2} for v in runs.values())
    print("Graph timing in ms (reference, optimized, fastest native MPO), peaks in MiB")
    for name in ("q", "gate", "down"):
        for size in (1, 128):
            stats = {
                key[3]: (median(t for t, _ in v.values()), max(m for _, m in v.values()))
                for key, v in runs.items()
                if key[:3] == (name, size, "graph")
            }
            best = min((m for m in stats if m.startswith("mpo_")), key=stats.get)
            ref = stats["mixt_reference"][0]
            opt, opt_mem = stats["mixt_optimized"]
            mpo, mpo_mem = stats[best]
            print(
                f"{name:4} {size:3}  {ref:.4f} {opt:.4f} {mpo:.4f}  "
                f"{opt_mem:.1f} {mpo_mem:.1f}  {best}"
            )
            if (name, size) == ("q", 128):
                assert round(mpo / opt, 1) == 82.8 and round(mpo / ref, 1) == 9.6
                print(f"R2 MPO / optimized  {mpo / opt:.6f}x  MPO / reference  {mpo / ref:.6f}x")


if __name__ == "__main__":
    check_mmlu()
    check_timing()
