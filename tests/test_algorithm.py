"""Properties of Algorithm 1 checked block by block on a short S1 run."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctas import make_s1, box_center_truth, run_trial   # noqa: E402
from sctas.tracking import project_lower_simplex          # noqa: E402

LEVEL = 20.0


@pytest.fixture(scope="module")
def trial(tmp_path_factory):
    out = tmp_path_factory.mktemp("s1")
    model = make_s1(90.0)
    summary = run_trial(model, box_center_truth(model, 0), method="P1", replication=0, seed=20260923,
                        output=out, B_max=200, log_inv_delta=LEVEL)
    rows = [json.loads(line) for line in (out / "trajectory.jsonl").read_text().splitlines()]
    return model, summary, rows


def test_tracking_and_forced_exploration(trial):
    model, _, rows = trial
    K = model.num_actions
    for r in rows:
        B, N, W = r["B"], np.array(r["counts"], float), np.array(r["cumulative_target"], float)
        assert np.abs(N - W).sum() <= 2 * (K - 1) + 1e-9          # Appendix C.3, Lemma 12
        assert N.min() >= math.sqrt(B) - 2 * K - 1e-9


def test_planner_only_after_warm_up(trial):
    model, _, rows = trial
    for r in rows:
        assert (r["B"] - 1 < model.initialization_blocks) == (r["planning_source"] == "initialization")


def test_stopping_rule(trial):
    model, summary, rows = trial
    beta = math.log(model.num_modes - 1) + LEVEL
    finite = [r for r in rows if isinstance(r["certificate"].get("evidence_lower"), float)
              and math.isfinite(r["certificate"]["evidence_lower"])]
    assert all(r["fit"]["available"] for r in finite)              # certificate only for an admitted fit
    first = next(r for r in finite if r["certificate"]["evidence_lower"] > beta)
    assert summary["status"] == "stopped" and summary["tau_blocks"] == first["B"] == rows[-1]["B"]
    assert summary["label"] == first["certificate"]["tested_label"] == first["fit"]["label"] == 0


def test_projection():
    w = project_lower_simplex(np.array([1.0, 0.0, 0.0]), 0.1)
    assert np.isclose(w.sum(), 1.0) and w.min() >= 0.1 - 1e-12
    assert np.allclose(w, [0.8, 0.1, 0.1])
