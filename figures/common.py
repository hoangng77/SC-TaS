"""Run records, paired ratios and a few closed forms for S1, shared by the figure scripts."""
import gzip
import json
import math

import numpy as np

from config import data

_RUNS = None


def runs():
    """Flat records of the 12,800 main runs: kind, plant, truth, alpha, method, rep, tau, cross."""
    global _RUNS
    if _RUNS is None:
        with gzip.open(data("runs.jsonl.gz"), "rt") as f:
            _RUNS = []
            for r in map(json.loads, f):
                t = r["task"]
                _RUNS.append(dict(kind=t["kind"], plant=t.get("plant", "S1"), truth=t.get("truth", 0),
                                  alpha=t.get("alpha"), method=t["method"], rep=t["rep"], tau=r["tau"],
                                  cross=r["cross"]))
    return _RUNS


def cell(r):
    """(plant, truth) for plant runs, ("S1", alpha) for the S1 sweep."""
    return ("S1", float(r["alpha"])) if r["kind"] == "alpha" else (r["plant"], r["truth"])


def taus(pool, meth, L=None):
    """Stopping times of `meth` over the cells in `pool` (at threshold L; default: the run's own level)."""
    v = [(r["tau"] if L is None else r["cross"].get(L)) for r in runs() if cell(r) in pool and r["method"] == meth]
    return np.array([x for x in v if x is not None], float)


def paired(pool, meth, L=None):
    """tau(meth) / tau(SC-TaS) per replication (same seed and noise), pooled over the cells in `pool`."""
    out = []
    for k in pool:
        by = {}
        for r in runs():
            if cell(r) == k:
                v = r["tau"] if L is None else r["cross"].get(L)
                if v is not None:
                    by.setdefault(r["method"], {})[r["rep"]] = v
        if meth in by and "P1" in by:
            out += [by[meth][i] / by["P1"][i] for i in sorted(set(by["P1"]) & set(by[meth]))]
    return np.array(out, float)


def med_ci(x, B=10000, seed=0):
    """Median and bootstrap 95% interval."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    b = np.median(np.random.default_rng(seed).choice(x, size=(B, len(x)), replace=True), axis=1)
    return float(np.median(x)), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def kl(L):
    """kl(1 - delta, delta) for delta = exp(-L)."""
    d = math.exp(-L)
    return (1 - 2 * d) * (math.log1p(-d) + L)


def s1_rate(alpha_deg, w):
    """D(w) in S1 at angle alpha, with w the share of controller 1."""
    s2 = math.sin(math.radians(alpha_deg)) ** 2
    return 0.5 * math.log(1 + 4 * w + 3 * (1 - w) + 12 * w * (1 - w) * s2)


def s1_Dstar(alpha_deg, n=4001):
    return max(s1_rate(alpha_deg, w) for w in np.linspace(0, 1, n))
