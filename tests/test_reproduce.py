"""Two short published runs must be reproduced exactly (stopping time, every crossing, final counts)."""
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))
from run_tasks import run_task   # noqa: E402

TASKS = [{"kind": "cmp", "plant": "TwoLinkArm", "truth": 1, "method": "P1", "rep": 0, "bmax": 200},
         {"kind": "cmp", "plant": "CartPole", "truth": 0, "method": "DOPT", "rep": 3, "bmax": 200},
         {"kind": "alpha", "alpha": 90, "method": "P1", "rep": 0, "bmax": 900}]


@pytest.fixture(scope="module")
def published():
    with gzip.open(ROOT / "data" / "main" / "runs.jsonl.gz", "rt") as f:
        return {r["name"]: r for r in map(json.loads, f)}


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.get("plant", "S1") + "_" + t["method"])
def test_published_run(task, published, tmp_path):
    run_task(task, tmp_path)
    new = json.loads(next((tmp_path / "results").glob("*/*.json")).read_text())
    old = published[new["name"]]
    assert (new["tau"], new["label"], new["counts"]) == (old["tau"], old["label"], old["counts"])
    assert all(new["cross"][k] == v for k, v in old["cross"].items())
