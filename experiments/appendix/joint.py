"""Joint parameter-noise hypotheses (Appendix E): treat each pair (parameter region, noise level) as a
hypothesis, with Q = s I on a grid of levels s (scaled units, Q* = I).

    pair  the test must single out one pair (region, level); threshold log((M J - 1)/delta)
    grid  only the region is declared, Q is restricted to the grid with a uniform prior over levels;
          threshold log((M - 1)/delta); valid only when Q* lies on the grid
Grids: "on" = {0.5, 0.7, 1, 1.4, 2} contains Q*, "off" = {0.6, 0.85, 1.2, 1.7} does not.

    python joint.py high                       long Known-Q runs of separate.py   -> joint_high.jsonl
    python joint.py practical                  practical-level runs of natural.py -> joint_practical.jsonl
    python joint.py run aniso|big <w> <n>      S1 runs with Q* = diag(2, 0.5) or Q* = 3 I (off the model)
    python joint.py eval aniso|big             every rule on those runs           -> aniso_results.jsonl / big_results.jsonl
"""
import json
import math
import shutil
import sys

import numpy as np

from common import WORK, DELTAS, runs, model_of
from sctas import Truth, make_s1, run
import float_rules

GRIDS = {"on": (0.5, 0.7, 1.0, 1.4, 2.0), "off": (0.6, 0.85, 1.2, 1.7)}
NOISE = {"aniso": np.diag([2.0, 0.5]), "big": 3.0 * np.eye(2)}
OUT = WORK / "joint"


def first_crossings(m, folder, levels):
    raw = np.load(folder / "raw_data.npz")
    r, P, blk = float_rules.transitions(m, raw)
    boxes = [tuple(b[0]) for b in np.asarray(m.boxes, float)]
    M, d = len(boxes), m.state_dim
    Srr, Srp, Spp, n = np.zeros((d, d)), np.zeros((d, d)), np.zeros((d, d)), 0
    out = {f"{v}_{g}": {} for v in ("pair", "grid") for g in GRIDS}
    pair_level = {}
    for B in range(1, int(blk.max()) + 2):
        k = blk == B - 1
        Srr += r[k].T @ r[k]
        Srp += r[k].T @ P[k]
        Spp += P[k].T @ P[k]
        n += int(k.sum())
        for g, grid in GRIDS.items():
            J = len(grid)
            LM, PR = [], []
            for s in grid:
                lm, pr = float_rules.certificate_from_moments(Srr, Srp, Spp, n, s * np.eye(d), boxes)
                LM.append(lm)
                PR.append(pr)
            LM, PR = np.array(LM).T, np.array(PR).T                 # shape (M, J)
            h, j = np.unravel_index(np.argmax(PR), PR.shape)        # pair: test the best pair
            others = PR.copy()
            others[h, j] = -np.inf
            Zp = LM[h, j] - others.max()
            hg = int(np.argmax(PR.max(axis=1)))                     # grid: test the best region
            Zg = (np.logaddexp.reduce(LM[hg]) - math.log(J)) - max(PR[q].max() for q in range(M) if q != hg)
            for L in levels:
                if L not in out[f"pair_{g}"] and Zp > math.log(M * J - 1) + L:
                    out[f"pair_{g}"][L] = (B, int(h))
                    pair_level[(g, L)] = float(grid[j])
                if L not in out[f"grid_{g}"] and Zg > math.log(M - 1) + L:
                    out[f"grid_{g}"][L] = (B, hg)
        if all(len(v) == len(levels) for v in out.values()):
            break
    return out, {f"{g}|{L:.3f}": s for (g, L), s in pair_level.items()}, int(blk.max()) + 1


def high():
    R = {r["run"]: r for r in map(json.loads, open(WORK / "separate" / "sep_results.jsonl"))}
    with open(OUT / "joint_high.jsonl", "w") as out:
        for folder in runs("separate/runs/*"):
            name = folder.name
            if name.startswith("S1a0") or name not in R:
                continue
            L = R[name]["L"]
            fc, lev, nb = first_crossings(model_of(name), folder, (L,))
            rec = dict(run=name, L=L, blocks=nb, ours_tau=R[name]["ours_tau"], ours_on_same_data=R[name]["shared_on_P2"],
                       **{k: v.get(L) for k, v in fc.items()}, pair_levels=lev)
            out.write(json.dumps(rec) + "\n")


def practical():
    levels = tuple(-math.log(dl) for dl in DELTAS)
    with open(OUT / "joint_practical.jsonl", "w") as out:
        for folder in runs("natural/runs/S1_m*_P2_r*") + runs("natural/runs/SC_m*_P2_r*"):
            name = folder.name
            fc, lev, nb = first_crossings(model_of(name), folder, levels)
            rec = dict(run=name, system=name[:2], mode=int(name.split("_m")[1][0]), blocks=nb,
                       **{k: {f"{math.exp(-L):.2g}": v.get(L) for L in levels} for k, v in fc.items()})
            out.write(json.dumps(rec) + "\n")


def run_offmodel(case, worker, n_workers):
    """Known-Q runs on S1 (alpha = 90, truth on the box edge, 60 blocks) with noise off the grid."""
    m = make_s1(90.0)
    jobs = [(mode, th, rep) for mode, th in ((0, 0.2), (1, 1.0)) for rep in range(150)]
    levels = sorted(-math.log(d) for d in DELTAS)
    for j, (mode, th, rep) in enumerate(jobs):
        folder = OUT / case / "runs" / f"S1_m{mode}_P2_r{rep}"
        if j % n_workers != worker or (folder / "run_summary.json").exists():
            continue
        shutil.rmtree(folder, ignore_errors=True)
        run(m, Truth(np.array([th]), NOISE[case], mode, f"S1/edge{mode}/{case}"), "P2", output=folder,
            replication=rep, seed=20260923 + rep, B_max=60, log_inv_delta=500.0, skip_thresholds=levels)


def eval_offmodel(case):
    m = make_s1(90.0)
    boxes = [tuple(b[0]) for b in np.asarray(m.boxes, float)]
    levels = tuple(-math.log(d) for d in DELTAS)
    with open(OUT / f"{case}_results.jsonl", "w") as out:
        for folder in runs(f"joint/{case}/runs/S1_m*_r*"):
            raw = np.load(folder / "raw_data.npz")
            rec = dict(run=folder.name, mode=int(folder.name.split("_m")[1][0]))
            fc, _, _ = first_crossings(m, folder, levels)
            for k, v in fc.items():
                rec[k] = {f"{d:g}": v.get(L) for d, L in zip(DELTAS, levels)}
            st = float_rules.first_stops(m, raw, boxes, NOISE[case], DELTAS, (1,))[1]
            rec["natural"] = {f"{d:g}": st["natural"].get(d) for d in DELTAS}
            rec["trueQ"] = {f"{d:g}": st["knownQ"].get(d) for d in DELTAS}
            r, P, blk = float_rules.transitions(m, raw)
            A, pre, ours = raw["action"], float_rules.Prefix(2, 2), {}
            for B in range(1, int(blk.max()) + 2):                  # our statistic (default prior)
                k = blk == B - 1
                pre.add(int(A[B - 1]), r[k], P[k])
                if pre.n.sum() <= 2:
                    continue
                lab = float_rules.fit_label(pre, boxes, "shared")
                Z = float_rules.statistic(pre, boxes, lab, "shared", {})
                for d, L in zip(DELTAS, levels):
                    if f"{d:g}" not in ours and Z > L:
                        ours[f"{d:g}"] = (B, lab)
                if len(ours) == len(DELTAS):
                    break
            rec["ours"] = ours
            out.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    task = sys.argv[1]
    if task == "high":
        high()
    elif task == "practical":
        practical()
    elif task == "run":
        run_offmodel(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    else:
        eval_offmodel(sys.argv[2])
