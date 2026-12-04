"""Write the task lists of the three main studies (12,800 runs with --reps 100).

    python experiments/make_tasks.py --reps 100 --outdir tasks/

cmp    pendulum, cart-pole, per-joint arm, shared-gain arm; every box as the truth; 4 rules
alpha  S1 at alpha in {0, 10, ..., 90} degrees; 4 rules
rank   spacecraft with tests about 1, 2, 3 axes and the six-test library; stops at log(1/delta) = 500
The block cap is 3 x the lower bound + 20, which no run reached.
"""
import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = ["P1", "P2", "P3", "DOPT"]

ap = argparse.ArgumentParser()
ap.add_argument("--reps", type=int, default=100)
ap.add_argument("--plants", nargs="+", default=["TwoLinkArm", "Pendulum", "CartPole", "ArmSharedGain"])
ap.add_argument("--alphas", nargs="+", type=float, default=[0, 10, 20, 30, 45, 60, 75, 90])
ap.add_argument("--rank-plants", nargs="+",
                default=["Spacecraft_r1", "Spacecraft_r2", "Spacecraft_r3", "Spacecraft_lib6"])
ap.add_argument("--rank-L", type=float, default=500.0)
ap.add_argument("--methods", nargs="+", default=RULES)
ap.add_argument("--outdir", default="tasks")
a = ap.parse_args()

bounds = json.loads((ROOT / "data" / "theory" / "rot_bounds.json").read_text())
cmp = [dict(kind="cmp", plant=p, truth=h, method=m, rep=r,
            bmax=int(math.ceil(3.0 * bounds[f"{p}|{h}"]["bound320"] + 20)))
       for p in a.plants for h in range(3) for m in a.methods for r in range(a.reps)]
rank = [dict(kind="rank", plant=p, truth=h, method=m, rep=r, L=a.rank_L,
             bmax=int(math.ceil(3.0 * a.rank_L / bounds[f"{p}|{h}"]["Dstar"] + 20)))
        for p in a.rank_plants for h in range(3) for m in a.methods for r in range(a.reps)]
alpha = [dict(kind="alpha", alpha=al, method=m, rep=r, bmax=900)
         for al in a.alphas for m in a.methods for r in range(a.reps)]

out = Path(a.outdir)
out.mkdir(parents=True, exist_ok=True)
for name, tasks in (("tasks_cmp.jsonl", cmp), ("tasks_alpha.jsonl", alpha), ("tasks_rank.jsonl", rank)):
    (out / name).write_text("\n".join(json.dumps(t) for t in tasks) + "\n")
    print(f"{name}: {len(tasks)} tasks")
