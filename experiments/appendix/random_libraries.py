"""Random test libraries for the spacecraft (Appendix E, Fig. 6). Theory only: predicted slowdowns
D*/D(w) of the fixed rules on 300 random libraries, nominal truth.

    Known-Q / SC-TaS  = D* / D(w^tr)     (D-optimal makes the same single-test choice when p = 1)
    Uniform / SC-TaS  = D* / D(equal shares)

Libraries: K uniform on {3, ..., 6} tests, each about a random body axis ("axes") or a random
direction ("dirs"), amplitude log-uniform in [0.015, 0.05] rad/s^2.

    python random_libraries.py [--n 150]      -> random_libraries.csv, random_libraries_summary.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import WORK                                       # noqa: E402
from sctas.plants import FeatureModel, SpacecraftSharedGain   # noqa: E402
from theory import alternatives, optimise, rate, trace_design  # noqa: E402


class SpacecraftLibrary(SpacecraftSharedGain):
    """The same spacecraft; test j asks for +A_j then -A_j rad/s^2 about the unit direction u_j."""

    def __init__(self, dirs, amps, sigma=4.8e-4, H=2, dt=0.1):
        self.Jinv = np.linalg.inv(self.J)
        h = H // 2
        bang = np.r_[np.ones(h), -np.ones(H - h)]
        probes = [np.outer(amp * bang, np.asarray(u, float) / np.linalg.norm(u)) for u, amp in zip(dirs, amps)]
        sq = dt * sigma
        FeatureModel.__init__(self, "SpacecraftLibrary", d=6, m=3, p=1, H=H, x0=np.zeros(6),
                              boxes=[[(0.95, 1.05)], [(0.75, 0.85)], [(0.55, 0.65)]], commands=probes,
                              dt=dt, scale=np.array([1 / sq] * 3 + [1 / sigma] * 3))


def sample(rng, family):
    K = int(rng.integers(3, 7))
    amps = np.exp(rng.uniform(math.log(0.015), math.log(0.05), K))
    if family == "axes":
        dirs = [np.eye(3)[int(rng.integers(3))] for _ in range(K)]
    else:
        v = rng.standard_normal((K, 3))
        dirs = list(v / np.linalg.norm(v, axis=1, keepdims=True))
    return dirs, amps


def evaluate(dirs, amps):
    m = SpacecraftLibrary(dirs, amps)
    star = np.array([1.0])
    T, A = m.feature_moments(star, n=40), alternatives(m, star, 0)
    D, w = optimise(T, A, m.H)
    u = np.ones(m.num_actions) / m.num_actions
    G = np.einsum("aikjl,k,l->aij", T, A[0], A[0])
    ev = np.sort(np.linalg.eigvalsh(np.einsum("a,aij->ij", w, G)))[::-1]
    return dict(P2=D / rate(trace_design(T, A), T, A, m.H), uniform=D / rate(u, T, A, m.H),
                rank=int((ev > 0.05 * ev[0]).sum()), used=int((w > 0.02).sum()), w=np.round(w, 3).tolist())


def summarise(rows):
    summary = {}
    for group in ("axes", "dirs", "all", "rank2plus", "rank3"):
        R = [r for r in rows if group == "all" or r["family"] == group
             or (group == "rank2plus" and r["rank"] >= 2) or (group == "rank3" and r["rank"] >= 3)]
        p2, un = np.array([r["P2"] for r in R]), np.array([r["uniform"] for r in R])
        summary[group] = dict(n=len(R), P2_ge_1_05=float(np.mean(p2 >= 1.05)), uniform_ge_1_05=float(np.mean(un >= 1.05)),
                              both_ge_1_05=float(np.mean((p2 >= 1.05) & (un >= 1.05))),
                              either_ge_1_05=float(np.mean((p2 >= 1.05) | (un >= 1.05))),
                              best_fixed_rule_median=float(np.median(np.minimum(p2, un))),
                              P2_median=float(np.median(p2)), uniform_median=float(np.median(un)),
                              P2_max=float(p2.max()), uniform_max=float(un.max()))
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="libraries per family")
    ap.add_argument("--seed", type=int, default=2026)
    a = ap.parse_args()
    out = WORK / "random_libraries"
    out.mkdir(parents=True, exist_ok=True)
    rng, rows, t0 = np.random.default_rng(a.seed), [], time.time()
    with open(out / "random_libraries.csv", "w") as f:
        f.write("family,K,rank,used,P2_over_P1,uniform_over_P1,amps,dirs,w_P1\n")
        for family in ("axes", "dirs"):
            for i in range(a.n):
                dirs, amps = sample(rng, family)
                r = evaluate(dirs, amps)
                r.update(family=family, K=len(amps))
                rows.append(r)
                f.write(f"{family},{len(amps)},{r['rank']},{r['used']},{r['P2']:.4f},{r['uniform']:.4f},"
                        f"\"{json.dumps(np.round(amps, 4).tolist())}\",\"{json.dumps(np.round(dirs, 3).tolist())}\","
                        f"\"{json.dumps(r['w'])}\"\n")
                if (i + 1) % 25 == 0:
                    print(f"{family}: {i + 1}/{a.n} ({time.time() - t0:.0f} s)", flush=True)
    summary = summarise(rows)
    (out / "random_libraries_summary.json").write_text(json.dumps(summary, indent=1))
    for group, s in summary.items():
        print(f"{group:9s} n={s['n']:3d}  Known-Q >= 1.05: {s['P2_ge_1_05']:.0%}  uniform >= 1.05: "
              f"{s['uniform_ge_1_05']:.0%}  both: {s['both_ge_1_05']:.0%}  best fixed rule (median): "
              f"{s['best_fixed_rule_median']:.3f}")
