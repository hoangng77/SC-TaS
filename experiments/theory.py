"""Asymptotic predictions used in the paper (no simulation of the procedure).

    python experiments/theory.py bounds        data/theory/rot_bounds.json   D* and kl/D* per (plant, truth)
    python experiments/theory.py predictions   data/theory/dopt_pred.json    D*/D(w) for Known-Q, D-optimal, uniform
    python experiments/theory.py dsep          data/theory/dsep.json         D*/D*_sep (separate covariances)

Gamma_a(theta) = sum_kl T[a,:,k,:,l] (theta* - theta)_k (theta* - theta)_l, with T the Monte Carlo
feature moments at the truth (FeatureModel.feature_moments). In scaled units Q* = I, so
D(w) = H/2 min_theta log det(I + sum_a w_a Gamma_a(theta)). The minimum is taken over a 3-point grid
per axis of every competing box; the box faces carry the minimum (Gamma is quadratic in theta).
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog, minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sctas.plants import PLANTS   # noqa: E402

OUT = ROOT / "data" / "theory"
SYSTEMS = (("Pendulum", "Pendulum"), ("CartPole", "CartPole"), ("TwoLinkArm", "2-link arm, per-joint faults"),
           ("ArmSharedGain", "2-link arm, shared gain"), ("Spacecraft_r1", "Spacecraft, 1 axis"),
           ("Spacecraft_r2", "Spacecraft, 2 axes"), ("Spacecraft_r3", "Spacecraft, 3 axes"),
           ("Spacecraft_lib6", "Spacecraft, 6-test library"))


def kl(log_inv_delta):
    """kl(1 - delta, delta), the numerator of the lower bound E[tau] >= kl / D*."""
    d = math.exp(-log_inv_delta)
    return (1 - 2 * d) * (math.log1p(-d) + log_inv_delta)


def alternatives(m, star, h, per_axis=3):
    """theta* - theta for theta on a grid of every competing box."""
    out = []
    for g in range(m.num_modes):
        if g != h:
            for c in itertools.product(*[np.linspace(lo, hi, per_axis) for lo, hi in m.boxes[g]]):
                out.append(star - np.asarray(c, float))
    return out


def gammas(T, dvec):
    return np.einsum("aikjl,k,l->aij", T, dvec, dvec)


def rate(w, T, alts, H):
    """D(w) with Q* = I."""
    return 0.5 * H * min(np.linalg.slogdet(np.eye(T.shape[1]) + np.einsum("a,aij->ij", w, gammas(T, d)))[1]
                         for d in alts)


def optimise(T, alts, H, seed=0):
    """(D*, w*) by Nelder-Mead on the simplex from several starts."""
    K = T.shape[0]
    rng = np.random.default_rng(seed)
    starts = ([np.ones(K) / K] + [np.eye(K)[i] * .85 + .15 / K for i in range(K)]
              + [rng.dirichlet(np.ones(K)) for _ in range(5)])
    best = (-np.inf, None)
    for s in starts:
        r = minimize(lambda z: -rate(np.abs(z) / np.abs(z).sum(), T, alts, H), s,
                     method="Nelder-Mead", options=dict(maxiter=900, xatol=1e-7, fatol=1e-10))
        w = np.abs(r.x) / np.abs(r.x).sum()
        v = rate(w, T, alts, H)
        if v > best[0]:
            best = (v, w)
    return best


def trace_design(T, alts):
    """w^tr = argmax_w min_theta tr(sum_a w_a Gamma_a(theta))."""
    K = T.shape[0]
    f = lambda w: min(np.trace(np.einsum("a,aij->ij", w, gammas(T, d))) for d in alts)
    best = (-np.inf, None)
    for s in [np.ones(K) / K] + [np.eye(K)[i] * .9 + .1 / K for i in range(K)]:
        r = minimize(lambda z: -f(np.abs(z) / np.abs(z).sum()), s, method="Nelder-Mead",
                     options=dict(maxiter=3000, xatol=1e-9, fatol=1e-12))
        w = np.abs(r.x) / np.abs(r.x).sum()
        if f(w) > best[0]:
            best = (f(w), w)
    return best[1]


def d_optimal(F):
    K = F.shape[0]

    def neg(z):
        w = np.abs(z) / np.abs(z).sum()
        s, ld = np.linalg.slogdet(np.einsum("a,akl->kl", w, F))
        return -ld if s > 0 else 1e9
    best = (np.inf, None)
    for s in [np.ones(K) / K] + [np.eye(K)[i] * .9 + .1 / K for i in range(K)]:
        r = minimize(neg, s, method="Nelder-Mead", options=dict(maxiter=4000, xatol=1e-9, fatol=1e-12))
        if r.fun < best[0]:
            best = (r.fun, np.abs(r.x) / np.abs(r.x).sum())
    return best[1]


def instances(name):
    m = PLANTS[name]()
    for h in range(m.num_modes):
        star = np.asarray(m.boxes[h], float).mean(axis=1)
        yield m, h, star, m.feature_moments(star), alternatives(m, star, h)


def bounds():
    res = {}
    for name, _ in SYSTEMS:
        for m, h, star, T, A in instances(name):
            D, w = optimise(T, A, m.H)
            res[f"{name}|{h}"] = dict(theta=star.tolist(), Dstar=D, w=w.tolist(),
                                      bound320=kl(320.) / D, bound500=kl(500.) / D)
            print(f"{name:16s} truth {h}: D* = {D:7.3f}   kl/D* at 320: {kl(320.) / D:6.1f}", flush=True)
    return "rot_bounds.json", res


def predictions():
    res = {}
    for name, _ in SYSTEMS:
        m = PLANTS[name]()
        theta0 = np.asarray(m.boxes[0], float).mean(axis=1)
        wD = d_optimal(np.einsum("aikil->akl", m.feature_moments(theta0)))      # designed once, at the nominal model
        res[name] = {"w_dopt": wD.tolist()}
        for m, h, star, T, A in instances(name):
            Dstar, wstar = optimise(T, A, m.H)
            wT = trace_design(T, A)
            r = {k: Dstar / rate(w, T, A, m.H) for k, w in
                 (("P2", wT), ("Dopt", wD), ("uniform", np.ones(m.num_actions) / m.num_actions))}
            res[name][str(h)] = dict(Dstar=Dstar, w_P1=wstar.tolist(), w_P2=wT.tolist(), ratio=r)
            print(f"{name:16s} truth {h}: Known-Q {r['P2']:.3f}  D-opt {r['Dopt']:.3f}  uniform {r['uniform']:.3f}",
                  flush=True)
    return "dopt_pred.json", res


def _dsep_star(C):
    """max_w min_j C[j] @ w as a linear program; C[j, a] = (H/2) log det(I + Gamma_a(theta_j))."""
    J, K = C.shape
    res = linprog(np.r_[np.zeros(K), -1.0], A_ub=np.c_[-C, np.ones(J)], b_ub=np.zeros(J),
                  A_eq=np.r_[np.ones(K), 0.0][None], b_eq=[1.0], bounds=[(0, 1)] * K + [(None, None)],
                  method="highs")
    return -res.fun, res.x[:K]


def _dsep_s1(alpha):
    s = math.sin(math.radians(alpha))
    phi = [np.array([2.0, 0.0]), math.sqrt(3) * np.array([math.cos(math.radians(alpha)), s])]
    C = np.array([[0.5 * math.log(1 + t * t * p @ p) for p in phi] for t in np.linspace(1.0, 1.4, 401)])
    Dsep, _ = _dsep_star(C)
    Dstar = max(0.5 * math.log(1 + 4 * w + 3 * (1 - w) + 12 * w * (1 - w) * s ** 2) for w in np.linspace(0, 1, 20001))
    return Dstar, Dsep


def dsep():
    res = {"S1": {}}
    for a in (0, 10, 20, 30, 45, 60, 75, 90):
        Dstar, Dsep = _dsep_s1(a)
        res["S1"][str(a)] = dict(Dstar=Dstar, Dsep=Dsep, ratio=Dstar / Dsep)
    for name, label in SYSTEMS:
        res[name] = {"label": label}
        for m, h, star, T, A in instances(name):
            C = np.array([[0.5 * m.H * np.linalg.slogdet(np.eye(m.state_dim) + G)[1] for G in gammas(T, dv)] for dv in A])
            Dsep, wsep = _dsep_star(C)
            Dstar, _ = optimise(T, A, m.H)
            res[name][str(h)] = dict(Dstar=Dstar, Dsep=Dsep, ratio=Dstar / Dsep, w_sep=wsep.tolist())
            print(f"{label:28s} truth {h}: D*/D*_sep = {Dstar / Dsep:.3f}", flush=True)
    return "dsep.json", res


if __name__ == "__main__":
    task = {"bounds": bounds, "predictions": predictions, "dsep": dsep}[sys.argv[1]]
    name, result = task()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(json.dumps(result, indent=1))
    print("wrote", OUT / name)
