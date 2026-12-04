"""The natural method (plug-in covariance in a known-covariance stopping rule) against SC-TaS at
practical delta, on the hardest S1 instance and on the six-test spacecraft library (Appendix E,
Correctness at practical levels).

    python natural.py run S1|SC|SCours <worker> <n_workers>
    python natural.py eval S1|SC                       -> natural_S1.jsonl / natural_SC.jsonl

S1: alpha = 90, truth on the box edge facing the other box (theta* = 0.2 or 1.0), 150 runs per truth
with the Known-Q allocation and the plug-in estimate, 40 blocks. SC: truth eta* = 0.95 or 0.85, 50 runs.
SCours: the same instances with SC-TaS, 30 runs, 100 blocks; its own certificate is recorded at every level.
Streams match the correctness runs, so the comparisons are paired.
"""
import json
import math
import shutil
import sys

import numpy as np

from common import WORK, DELTAS, runs, model_of
from sctas import Truth, make_s1, make_plant, run
import float_rules

OUT = WORK / "natural"


def run_part(part, worker, n_workers):
    jobs = []
    if part == "S1":
        m = make_s1(90.0)
        for mode, th in ((0, 0.2), (1, 1.0)):
            for rep in range(150):
                jobs.append((m, Truth(np.array([th]), np.eye(2), mode, f"S1/edge{mode}"), "P2",
                             f"S1_m{mode}_P2_r{rep}", rep, 40))
    else:
        m = make_plant("Spacecraft_lib6")
        rule, n_rep, bmax = ("P2", 50, 40) if part == "SC" else ("P1", 30, 100)
        for mode, th in ((0, 0.95), (1, 0.85)):
            for rep in range(n_rep):
                jobs.append((m, Truth(np.array([th]), np.eye(m.state_dim), mode, f"Spacecraft_lib6/edge{mode}"),
                             rule, f"SC_m{mode}_{rule}_r{rep}", rep, bmax))
    levels = sorted(-math.log(d) for d in DELTAS)
    for j, (m, truth, rule, name, rep, bmax) in enumerate(jobs):
        folder = OUT / "runs" / name
        if j % n_workers != worker or (folder / "run_summary.json").exists():
            continue
        shutil.rmtree(folder, ignore_errors=True)
        run(m, truth, rule, output=folder, replication=rep, seed=20260923 + rep, B_max=bmax,
            log_inv_delta=500.0, skip_thresholds=levels)
        print(name, flush=True)


def evaluate(part):
    model = model_of(part)
    boxes = [tuple(b[0]) for b in np.asarray(model.boxes, float)]
    b_init, M = model.initialization_blocks, model.num_modes
    with open(OUT / f"natural_{part}.jsonl", "w") as out:
        for folder in runs(f"natural/runs/{part}_m*_r*"):
            name = folder.name
            mode, rep, rule = int(name.split("_m")[1][0]), int(name.split("_r")[-1]), name.split("_")[2]
            rec = dict(mode=mode, rep=rep, method=rule)
            if rule == "P2":
                stops = float_rules.first_stops(model, np.load(folder / "raw_data.npz"), boxes,
                                                np.eye(model.state_dim), DELTAS, (b_init, 1))
                for tag, b_min in (("warm", b_init), ("nowarm", 1)):
                    for which in ("natural", "knownQ"):
                        rec[f"{which}_{tag}"] = {str(k): v for k, v in stops[b_min][which].items()}
            else:   # SC-TaS: first certified crossing of log((M - 1)/delta) recorded by the run itself
                rows = [json.loads(line) for line in open(folder / "trajectory.jsonl") if line.strip()]
                rec["ours"] = {}
                for dl in DELTAS:
                    hit = next((r for r in rows if isinstance(r["certificate"].get("evidence_lower"), (int, float))
                                and r["certificate"]["rigorous"]
                                and r["certificate"]["evidence_lower"] > math.log(M - 1) - math.log(dl)), None)
                    if hit:
                        rec["ours"][str(dl)] = (hit["B"], hit["certificate"]["tested_label"])
            out.write(json.dumps(rec) + "\n")
    print("wrote", OUT / f"natural_{part}.jsonl")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run_part(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        evaluate(sys.argv[2])
