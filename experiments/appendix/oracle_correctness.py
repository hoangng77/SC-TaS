"""S1 runs for two appendix paragraphs.

    python oracle_correctness.py oracle <worker> <n_workers>
        Oracle allocations: fixed targets w* (F1_FE) and w^tr (F2_FE) computed at the true instance,
        alpha in {0, ..., 90}, 20 replications paired with the main runs, log(1/delta) = 320.
    python oracle_correctness.py correctness <worker> <n_workers>
        Correctness at practical levels: alpha = 90, truth on the box edge facing the other box,
        delta in {0.5, 0.2, 0.1, 0.05, 0.01}, 150 replications per truth, all four rules.

Each finished run prints one JSON line; collect them into oracle_runs.jsonl / correctness_runs.jsonl.
"""
import json
import math
import sys

import numpy as np

from common import WORK
from sctas import Truth, make_s1, box_center_truth, run

part, worker, n_workers = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
if part == "oracle":
    jobs = [(a, rep, rule) for a in (0, 10, 20, 30, 45, 60, 75, 90) for rep in range(20) for rule in ("F1_FE", "F2_FE")]
else:
    jobs = [(mode, th, dl, rep, rule) for mode, th in ((0, 0.2), (1, 1.0)) for dl in (0.5, 0.2, 0.1, 0.05, 0.01)
            for rep in range(150) for rule in ("P1", "P2", "P3", "DOPT")]
for j, job in enumerate(jobs):
    if j % n_workers != worker:
        continue
    if part == "oracle":
        a, rep, rule = job
        m = make_s1(float(a))
        folder = WORK / "oracle" / f"{rule}_a{a}_r{rep}"
        if not (folder / "run_summary.json").exists():
            run(m, box_center_truth(m, 0), rule, output=folder, replication=rep, seed=20260923 + rep, B_max=900,
                log_inv_delta=320., skip_thresholds=[10., 20., 40., 80., 160., 320.])
        info = dict(alpha=a, rep=rep, method=rule)
    else:
        mode, th, dl, rep, rule = job
        folder = WORK / "correctness" / f"{rule}_m{mode}_d{dl}_r{rep}"
        if not (folder / "run_summary.json").exists():
            run(make_s1(90.0), Truth(np.array([th]), np.eye(2), mode, f"S1/edge{mode}"), rule, output=folder,
                replication=rep, seed=20260923 + rep, B_max=400, log_inv_delta=-math.log(dl))
        info = dict(mode=mode, delta=dl, rep=rep, method=rule)
    s = json.loads((folder / "run_summary.json").read_text())
    print(json.dumps(dict(**info, tau=s["tau_blocks"], label=s["label"])), flush=True)
