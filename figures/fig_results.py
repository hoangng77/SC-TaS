"""Fig. 1 (main text): stopping time and correctness in one row.

(a) S1, (b) spacecraft, axes tested, (c) spacecraft six-test library: stopping time of the four allocation
rules (all with the SC-TaS certificate) at log(1/delta) = 320 / 500, truth at the box centre, and the lower
bound. (d) Error rate at practical levels delta on the hardest S1 instance (truth on the box edge): SC-TaS,
the natural method (plug-in covariance in a known-covariance stopping rule) and the same rule with the true
covariance. Panels (a)-(c) and (d) use different settings; the panel titles say which.

    python fig_results.py
"""
import json, math
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta
from config import METHODS, REF, style, save, data
from common import taus, med_ci, kl, s1_Dstar

STAT = "mean"                       # "mean" (theory bounds E[tau]) or "median"
SHOW = ["P1", "P2", "DOPT", "P3"]   # allocation rules in (a)-(c)
ERROR_PANEL = True                  # panel (d)
ERROR_SERIES = [  # key in natural_S1.jsonl / correctness runs, label, colour, marker, line
    ("ours", METHODS["P1"]["label"], METHODS["P1"]["color"], "o", "-"),
    ("natural_nowarm", r"naive (plug-in $\widehat Q$)", "#CC79A7", "X", "-"),
    ("knownQ_nowarm", r"true $Q^\star$ (not available)", "#7F7F7F", "v", ":")]
TITLES = ["(a) S1: stopping time", "(b) Spacecraft: axes tested", "(c) Spacecraft: 6-test library",
          r"(d) S1: error at practical $\delta$"]
FIGSIZE = (9.0, 2.35)
NAME = "fig_results"

BND = json.load(open(data("rot_bounds.json")))
DELTAS = ("0.01", "0.05", "0.1", "0.2", "0.5")


def center(t):
    """Point estimate and 95% interval of the chosen statistic."""
    t = np.asarray(t, float)
    if STAT == "mean":
        m = t.mean(); h = 1.96 * t.std(ddof=1) / math.sqrt(len(t))
        return m, m - h, m + h
    return med_ci(t)


def lines(ax, xs, pools, bounds, offset, connect=True):
    ax.plot(xs, bounds, color="#22313F", lw=0.9, ls=":", zorder=1, label="lower bound")
    for j, m in enumerate(SHOW):
        st = [center(taus(p, m)) for p in pools]
        x = np.asarray(xs, float) + (j - (len(SHOW) - 1) / 2) * offset
        M = METHODS[m]
        ax.errorbar(x, [v[0] for v in st], yerr=[[v[0] - v[1] for v in st], [v[2] - v[0] for v in st]],
                    color=M["color"], marker=M["marker"], ms=3.8 if m == "P1" else 3.2,
                    lw=M["lw"] if connect else 0, elinewidth=0.7, capsize=1.4, label=M["label"],
                    zorder=4 if m == "P1" else 3)


def error_panel(ax):
    nat = [json.loads(l) for l in open(data("natural_S1.jsonl")) if l.startswith("{")]
    ours = {}
    for r in map(json.loads, open(data("correctness_runs.jsonl"))):
        if r["method"] == "P1":
            ours.setdefault((r["mode"], r["rep"]), {"mode": r["mode"], "ours": {}})["ours"][str(r["delta"])] = (r["tau"], r["label"])
    src = {"ours": list(ours.values()), "natural_nowarm": nat, "knownQ_nowarm": nat}
    xs = np.arange(len(DELTAS))
    ax.plot(xs, [float(d) for d in DELTAS], ls="none", marker="_", ms=11, mew=1.3, color=REF, label=r"tolerance $\delta$")
    for j, (key, lab, c, mk, ls) in enumerate(ERROR_SERIES):
        R = src[key]; y, lo, hi = [], [], []
        for d in DELTAS:
            n = len(R); k = sum(1 for r in R if r[key].get(d) and r[key][d][1] != r["mode"])
            y.append(k / n); lo.append(beta.ppf(0.025, k, n - k + 1) if k else 0.0); hi.append(beta.ppf(0.975, k + 1, n - k))
        x = xs + 0.12 * (j - 1); y = np.array(y)
        ax.plot(x, y, color=c, lw=0.9, ls=ls)
        ax.errorbar(x, y, yerr=[y - lo, np.array(hi) - y], fmt=mk, color=c, ms=3.2, elinewidth=0.6, capsize=0,
                    label=lab if key != "ours" else None)
    ax.set_xticks(xs); ax.set_xticklabels([d.lstrip("0") if d != "0.5" else ".5" for d in DELTAS]); ax.set_xlim(-0.5, len(DELTAS) - 0.5); ax.set_ylim(-0.005, 0.22)
    ax.set_xlabel(r"error tolerance $\delta$"); ax.set_ylabel("error rate")


n = 4 if ERROR_PANEL else 3
fig, axes = plt.subplots(1, n, figsize=FIGSIZE, gridspec_kw=dict(width_ratios=[1.1, 1, 1, 1][:n]))
alphas = [0., 10., 20., 30., 45., 60., 75., 90.]
lines(axes[0], alphas, [[("S1", a)] for a in alphas], [kl(320.) / s1_Dstar(a) for a in alphas], offset=1.6)
axes[0].set_xticks([0, 30, 60, 90]); axes[0].set_xlabel(r"angle $\alpha$ [deg]")
axes[0].set_ylabel(("mean" if STAT == "mean" else "median") + r" stopping time $\tau$")
sweep = ["Spacecraft_r1", "Spacecraft_r2", "Spacecraft_r3"]
lines(axes[1], [1, 2, 3], [[(p, h) for h in range(3)] for p in sweep],
      [np.mean([BND[f"{p}|{h}"]["bound500"] for h in range(3)]) for p in sweep], offset=0.05)
axes[1].set_xticks([1, 2, 3]); axes[1].set_xlim(0.7, 3.3); axes[1].set_xlabel("number of axes $r$")
lines(axes[2], [0, 1, 2], [[("Spacecraft_lib6", h)] for h in range(3)],
      [BND[f"Spacecraft_lib6|{h}"]["bound500"] for h in range(3)], offset=0.05, connect=True)
axes[2].set_xticks([0, 1, 2]); axes[2].set_xticklabels(["nominal", "degrade", "severe"]); axes[2].set_xlim(-0.35, 2.35)
axes[2].set_xlabel("true hypothesis")
if ERROR_PANEL:
    error_panel(axes[3])
for ax, t in zip(axes, TITLES):
    ax.set_title(t, fontsize=8); style(ax)
got = {}
for ax in axes:
    for hh, ll in zip(*ax.get_legend_handles_labels()):
        got.setdefault(ll, hh)
order = [METHODS[m]["label"] for m in SHOW] + ["lower bound"] + [s_[1] for s_ in ERROR_SERIES[1:]] + [r"tolerance $\delta$"]
l = [x for x in order if x in got]; h = [got[x] for x in l]
fig.tight_layout(rect=(0, 0.12, 1, 1), w_pad=0.8)
fig.legend(h, l, loc="lower center", ncol=len(l), frameon=False, fontsize=6.6, handletextpad=0.3, columnspacing=0.9,
           handlelength=1.6)
save(fig, NAME)
