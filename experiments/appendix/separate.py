"""Ignoring the sharing: the stopping statistic that is delta-correct when every controller has its
own unknown covariance, evaluated on long paired Known-Q runs (Appendix E, Ignoring the sharing).

    python separate.py run <worker> <n_workers>   long Known-Q runs (they continue past the first stop)
    python separate.py eval                       sep_results.jsonl: shared and separate statistics
    python separate.py single                     sep_a0_results.jsonl: separate statistic on controller 1 only
    python separate.py summary                    sep_summary.json (also summarises prior.py)

The Known-Q allocation tracks the maximiser of D_sep here (one controller), so these runs suit both
statistics. Streams match the main runs, so SC-TaS's stopping time comes from the same replication.
"""
import json
import math
import shutil
import sys

import numpy as np

from common import ROOT, WORK, runs, model_of, main_runs
from sctas import make_s1, make_plant, box_center_truth, run
import float_rules

OUT = WORK / "separate"


def run_part(worker, n_workers):
    jobs = []
    for a in (90, 0):
        m = make_s1(float(a))
        jobs += [(m, box_center_truth(m, 0), f"S1a{a}_P2_r{rep}", rep, 800, 320.) for rep in range(20)]
    for name, bmax, L in (("ArmSharedGain", 200, 320.), ("Spacecraft_lib6", 650, 500.)):
        m = make_plant(name)
        jobs += [(m, box_center_truth(m, 0), f"{name}_P2_r{rep}", rep, bmax, L) for rep in range(20)]
    for j, (m, truth, name, rep, bmax, L) in enumerate(jobs):
        folder = OUT / "runs" / name
        if j % n_workers != worker or (folder / "run_summary.json").exists():
            continue
        shutil.rmtree(folder, ignore_errors=True)
        run(m, truth, "P2", output=folder, replication=rep, seed=20260923 + rep, B_max=bmax,
            log_inv_delta=L, continuation=True, skip_thresholds=[320., 500.])
        print(name, flush=True)


def first_crossings(m, folder, modes, priors, levels):
    """{(mode, prior name): {L: (B, label)}} over every prefix of the run."""
    raw = np.load(folder / "raw_data.npz")
    r, P, blk = float_rules.transitions(m, raw)
    A = raw["action"]
    boxes = [tuple(b[0]) for b in np.asarray(m.boxes, float)]
    M = len(boxes)
    pre = float_rules.Prefix(m.num_actions, m.state_dim)
    out = {(mo, pn): {} for mo in modes for pn in priors}
    for B in range(1, int(blk.max()) + 2):
        k = blk == B - 1
        pre.add(int(A[B - 1]), r[k], P[k])
        if pre.n.sum() <= m.state_dim:
            continue
        for mo in modes:
            if all(len(out[(mo, pn)]) == len(levels) for pn in priors):
                continue
            lab = float_rules.fit_label(pre, boxes, mo)
            if lab is None:
                continue
            for pn, prior in priors.items():
                if len(out[(mo, pn)]) == len(levels):
                    continue
                Z = float_rules.statistic(pre, boxes, lab, mo, prior)
                for L in levels:
                    if L not in out[(mo, pn)] and Z > math.log(M - 1) + L:
                        out[(mo, pn)][L] = (B, lab)
        if all(len(v) == len(levels) for v in out.values()):
            break
    return out


def ours_name(name):
    """Main-study record of SC-TaS on the same stream as the separate run `name`."""
    rep = int(name.split("_r")[-1])
    if name.startswith("S1a"):
        return f"S1_a{int(name[3:].split('_')[0]):03d}_P1_rep{rep:03d}"
    return f"{name.split('_P')[0]}_box0_P1_rep{rep:03d}"


def evaluate():
    main = main_runs()
    with open(OUT / "sep_results.jsonl", "w") as out:
        for folder in runs("separate/runs/*"):
            name = folder.name
            m, L = model_of(name), (500. if "Spacecraft" in name else 320.)
            fc = first_crossings(m, folder, ("shared", "separate"), {"default": {}}, (L,))
            rec = dict(run=name, rep=int(name.split("_r")[-1]), L=L, ours_tau=main[ours_name(name)]["tau"],
                       blocks=int(np.load(folder / "raw_data.npz")["action"].size),
                       shared_on_P2=fc[("shared", "default")].get(L), separate_on_P2=fc[("separate", "default")].get(L))
            out.write(json.dumps(rec) + "\n")
            print(rec, flush=True)


def single_controller():
    """Best case for the separate procedure: it uses only the blocks of the controller selected by
    w*_sep (controller 1 here, fixed in advance), so it pays a single covariance penalty."""
    with open(OUT / "sep_a0_results.jsonl", "w") as out:
        for folder in runs("separate/runs/*"):
            name = folder.name
            if name.startswith("S1a0"):
                continue
            m, L = model_of(name), (500. if "Space" in name else 320.)
            raw = np.load(folder / "raw_data.npz")
            r, P, blk = float_rules.transitions(m, raw)
            A = raw["action"]
            boxes = [tuple(b[0]) for b in np.asarray(m.boxes, float)]
            pre, hit = float_rules.Prefix(1, m.state_dim), None
            for B in range(1, int(blk.max()) + 2):
                if int(A[B - 1]) != 0:
                    continue
                k = blk == B - 1
                pre.add(0, r[k], P[k])
                if pre.n.sum() <= m.state_dim:
                    continue
                lab = float_rules.fit_label(pre, boxes, "shared")
                if float_rules.statistic(pre, boxes, lab, "shared", {}) > math.log(len(boxes) - 1) + L:
                    hit = (B, lab)
                    break
            out.write(json.dumps(dict(run=name, hit=hit)) + "\n")


def bootstrap_median(x, B=10000, seed=0):
    x = np.asarray(x, float)
    b = np.median(np.random.default_rng(seed).choice(x, (B, len(x))), axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def summary():
    dsep = json.loads((ROOT / "data" / "theory" / "dsep.json").read_text())
    main = main_runs()
    R = [json.loads(line) for line in open(OUT / "sep_results.jsonl")]
    out = {"separate": {}, "prior": {}}
    pred = {"S1a90": dsep["S1"]["90"]["ratio"], "S1a0": dsep["S1"]["0"]["ratio"],
            "ArmSharedGain": dsep["ArmSharedGain"]["0"]["ratio"], "Spacecraft_lib6": dsep["Spacecraft_lib6"]["0"]["ratio"]}
    for system, predicted in pred.items():
        rs = [r for r in R if r["run"].startswith(system + "_")]
        if not rs:
            continue
        stops = [r["separate_on_P2"] for r in rs if r["separate_on_P2"]]
        ratios = [r["separate_on_P2"][0] / r["ours_tau"] for r in rs if r["separate_on_P2"]]
        # the float statistic on the Known-Q data against the certified Known-Q stopping time of the main runs
        check = [main[ours_name(r["run"]).replace("_P1_", "_P2_")]["tau"] - r["shared_on_P2"][0]
                 for r in rs if r["shared_on_P2"]]
        out["separate"][system] = dict(
            n=len(rs), censored=len(rs) - len(stops), wrong=sum(1 for s in stops if s[1] != 0),
            ratio=bootstrap_median(ratios) if ratios else None,
            tau_sep_median=float(np.median([s[0] for s in stops])) if stops else None,
            tau_ours_median=float(np.median([r["ours_tau"] for r in rs])), predicted=predicted,
            float_vs_certified_KnownQ_tau_diff=[int(min(check)), int(max(check))] if check else None)
    for system in ("SC", "S1"):
        f = OUT / f"prior_results_{system}.jsonl"
        if not f.exists():
            continue
        P = [json.loads(line) for line in open(f)]
        out["prior"][system] = {}
        for pn in ("default", "precision", "scale_mix", "informative"):
            row = {}
            for L in sorted(P[0][pn], key=float):
                st = [p[pn][L] for p in P]
                row[f"{math.exp(-float(L)):.2g}"] = dict(
                    n=len(st), errors=sum(1 for p, s in zip(P, st) if s and s[1] != p["mode"]),
                    censored=sum(s is None for s in st), median_tau=float(np.median([s[0] for s in st if s])))
            out["prior"][system][pn] = row
    (OUT / "sep_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["separate"], indent=1))


if __name__ == "__main__":
    task = sys.argv[1]
    if task == "run":
        run_part(int(sys.argv[2]), int(sys.argv[3]))
    else:
        {"eval": evaluate, "single": single_controller, "summary": summary}[task]()
