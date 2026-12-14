import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

from mixt_compression.recovery import learning_rate

ROOT = Path(__file__).resolve().parents[1]


def test_all_paper_configurations_have_valid_fixed_budgets():
    for path in (ROOT / "configs/paper").glob("*.yaml"):
        c = yaml.safe_load(path.read_text())
        t = c["training"]
        assert c["compression"]["n_b"] > 0
        assert t["max_steps"] == 20000 and t["milestones"][-1] == 20000
        assert t["effective_batch"] % t["micro_batch"] == 0
        for step in [1, 50, 200, 3000, 5000, 7000, 7100, 15000, 20000]:
            assert 0 < learning_rate(step, t) <= 1e-4


def test_released_source_data_checksums():
    index = json.loads((ROOT / "source_data/manifest.json").read_text())
    for record in index["files"]:
        path = ROOT / record["path"]
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"], str(path)


def test_replay_schedule_matches_archived_landmarks():
    c = dict(max_steps=20000, learning_rate=1e-4, schedule="llama_revision_replay")
    assert [learning_rate(s, c) for s in [1, 50, 3000, 3001, 7000, 7100, 15000, 15001]] == [
        2e-6,
        1e-4,
        1e-4,
        5e-5,
        5e-5,
        1e-4,
        1e-4,
        5e-5,
    ]


def test_reviewer_comparisons():
    subprocess.run(
        [sys.executable, str(ROOT / "source_data/verify_comparisons.py")],
        cwd=ROOT,
        check=True,
    )
