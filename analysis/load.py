"""The main-study records and paired ratios.

Reads data/main/runs.jsonl.gz, or a raw results folder (cmp/ alpha/ rank/) given in RESULTS_DIR.
Within a cell, replication r has the same seed and noise stream for every rule, so ratios are paired.
STAT selects the reported statistic: "mean" (default; the theory bounds E[tau]) or "median".
"""
import glob
import gzip
import json
import math
import os
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TH = ["10.0", "20.0", "40.0", "80.0", "160.0", "320.0"]
TH_ALL = TH + ["500.0"]
STAT = os.environ.get("STAT", "mean")


def _load():
    raw = os.environ.get("RESULTS_DIR")
    if raw:
        return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(raw, "*", "*.json")))]
    with gzip.open(ROOT / "data" / "main" / "runs.jsonl.gz", "rt") as f:
        return [json.loads(line) for line in f]


def cell(r):
    """(plant, truth) for cmp and rank, ("S1", alpha) for the alpha sweep."""
    t = r["task"]
    return ("S1", float(t["alpha"])) if t["kind"] == "alpha" else (t["plant"], t["truth"])


R = _load()
_BY_CELL = defaultdict(list)
for _r in R:
    _BY_CELL[cell(_r)].append(_r)


def records(kind=None):
    return [r for r in R if kind is None or r["task"]["kind"] == kind]


def _value(r, L):
    return r["tau"] if L is None else r["cross"].get(L)


def paired(cellkey, rule, L=None, pool=None):
    """tau(rule) / tau(P1) per replication, at threshold L (default: the run's own stopping level)."""
    out = []
    for k in pool or [cellkey]:
        by = defaultdict(dict)
        for r in _BY_CELL[k]:
            v = _value(r, L)
            if v is not None:
                by[r["task"]["method"]][r["task"]["rep"]] = v
        if rule in by and "P1" in by:
            out += [by[rule][i] / by["P1"][i] for i in sorted(set(by["P1"]) & set(by[rule]))]
    return np.array(out, float)


def taus(cellkey, rule, L=None, pool=None):
    v = [_value(r, L) for k in (pool or [cellkey]) for r in _BY_CELL[k] if r["task"]["method"] == rule]
    return np.array([x for x in v if x is not None], float)


def center(x):
    x = np.asarray(x, float)
    return float(np.mean(x)) if STAT == "mean" else float(np.median(x))


def stat_ci(x, B=10000, seed=0):
    """Statistic (mean or median) and its 95% bootstrap interval."""
    x = np.asarray(x, float)
    if len(x) == 0:
        return math.nan, math.nan, math.nan
    f = np.mean if STAT == "mean" else np.median
    b = f(np.random.default_rng(seed).choice(x, size=(B, len(x)), replace=True), axis=1)
    return center(x), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))
