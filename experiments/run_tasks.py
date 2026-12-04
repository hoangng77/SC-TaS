"""Run a slice of a task list; one JSON record per task. Finished tasks are skipped, so a killed
job can simply be resubmitted.

    python experiments/run_tasks.py --tasks tasks_cmp.jsonl --index $SLURM_ARRAY_TASK_ID --stride $N --out $OUT

Task kinds (one JSON object per line, written by make_tasks.py):
    cmp        {"kind": "cmp", "plant": ..., "truth": h, "method": "P1|P2|P3|DOPT", "rep": r, "bmax": B}
    rank       same as cmp, with "L": 500
    alpha      {"kind": "alpha", "alpha": deg, "method": ..., "rep": r, "bmax": B}
    practical  same as cmp, with "L": log(1/delta) and "delta"
Within a cell, replication r has the same seed and noise stream for every method.
"""
import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sctas import make_plant, make_s1, box_center_truth, run   # noqa: E402

LEVELS = [10., 20., 40., 80., 160., 320., 500.]     # log(1/delta) levels whose first crossing is recorded
_PLANTS = {}


def task_name(t):
    if t["kind"] in ("cmp", "rank"):
        return f"{t['plant']}_box{t['truth']}_{t['method']}_rep{t['rep']:03d}"
    if t["kind"] == "practical":
        return f"{t['plant']}_box{t['truth']}_{t['method']}_d{t['delta']:g}_rep{t['rep']:03d}"
    return f"S1_a{int(t['alpha']):03d}_{t['method']}_rep{t['rep']:03d}"


def run_task(t, out_root):
    name = task_name(t)
    dest = out_root / "results" / t["kind"] / f"{name}.json"
    if dest.exists():
        return "skip", name
    run_dir = out_root / "runs" / t["kind"] / name
    shutil.rmtree(run_dir, ignore_errors=True)
    if t["kind"] == "alpha":
        model = make_s1(alpha_deg=float(t["alpha"]))
        truth = box_center_truth(model, 0)
    else:
        if t["plant"] not in _PLANTS:
            _PLANTS[t["plant"]] = make_plant(t["plant"])
        model = _PLANTS[t["plant"]]
        truth = box_center_truth(model, int(t["truth"]))
    started = time.perf_counter()
    summary = run(model, truth, t["method"], output=run_dir, replication=int(t["rep"]),
                  seed=20260923 + int(t["rep"]), B_max=int(t["bmax"]),
                  log_inv_delta=float(t.get("L", 320.0)), skip_thresholds=LEVELS)
    wall = time.perf_counter() - started
    rows = [json.loads(line) for line in (run_dir / "trajectory.jsonl").read_text().splitlines() if line.strip()]
    rivals = math.log(model.num_modes - 1) if model.num_modes > 2 else 0.0
    cross, label = {}, {}
    for L in LEVELS:
        hit = next((r for r in rows if isinstance(r["certificate"].get("evidence_lower"), (int, float))
                    and r["certificate"]["evidence_lower"] > rivals + L), None)
        cross[str(L)] = hit["B"] if hit else None
        label[str(L)] = hit["certificate"].get("tested_label") if hit else None
    record = dict(task=t, name=name, status=summary["status"], tau=summary["tau_blocks"],
                  label=summary["label"], truth_label=int(t.get("truth", 0)), blocks=len(rows),
                  cross=cross, cross_label=label, wall=wall, counts=rows[-1]["counts"] if rows else None,
                  decision=[r["fit_seconds"] + r["oracle_seconds"] + r["certificate_seconds"] for r in rows],
                  versions=dict(python=sys.version.split()[0], numpy=np.__version__))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(record))
    os.replace(tmp, dest)
    return "done", f"{name}  tau={record['tau']}  label={record['label']}  {wall:.0f}s"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tasks = [json.loads(line) for line in Path(a.tasks).read_text().splitlines() if line.strip()]
    mine = [t for i, t in enumerate(tasks) if i % a.stride == a.index]
    print(f"{len(mine)} of {len(tasks)} tasks for index {a.index}/{a.stride}", flush=True)
    for t in mine:
        status, msg = run_task(t, Path(a.out))
        print(f"[{status}] {msg}", flush=True)
