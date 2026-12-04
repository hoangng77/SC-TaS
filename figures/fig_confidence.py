"""Fig. 3 (appendix): paired slowdown tau / tau_SC-TaS versus the confidence level log(1/delta), with the asymptotic
predictions D*/D(w) (dashed; grey when Known-Q and D-optimal coincide).

    python fig_confidence.py
"""
import json, math
import matplotlib.pyplot as plt
from config import METHODS, REF, style, save, data
from common import paired, med_ci

SHOW = ["P2", "DOPT", "P3"]                # baselines to draw
PANELS = [("Spacecraft, 3 axes", "Spacecraft_r3"),
          ("Spacecraft, 6-test library", "Spacecraft_lib6")]
LEVELS = ["10.0", "20.0", "40.0", "80.0", "160.0", "320.0", "500.0"]
FIGSIZE = (7.0, 2.6)
NAME = "fig_confidence"

PRED = json.load(open(data("dopt_pred.json")))
PK = {"P2": "P2", "DOPT": "Dopt", "P3": "uniform"}
fig, axes = plt.subplots(1, len(PANELS), figsize=FIGSIZE, squeeze=False)
for ax, (title, plant) in zip(axes[0], PANELS):
    pool = [(plant, h) for h in range(3)]
    preds = {}
    for j, m in enumerate(SHOW):
        st = [med_ci(paired(pool, m, L)) for L in LEVELS]
        ok = [i for i, v in enumerate(st) if not math.isnan(v[0])]
        xs = [float(LEVELS[i]) * (1 + 0.05 * (j - 1)) for i in ok]
        M = METHODS[m]
        ax.errorbar(xs, [st[i][0] for i in ok], yerr=[[st[i][0] - st[i][1] for i in ok], [st[i][2] - st[i][0] for i in ok]],
                    fmt=M["marker"] + "-", color=M["color"], ms=3.6, lw=0.9, elinewidth=0.8, capsize=1.6)
        preds.setdefault(round(PRED[plant]["0"]["ratio"][PK[m]], 3), []).append(M["color"])
    for pv, cs in preds.items():
        ax.axhline(pv, color=cs[0] if len(cs) == 1 else REF, lw=0.9, ls=(0, (3, 2)), alpha=0.85)
    ax.axhline(1.0, color="#22313F", lw=0.9)
    ax.set_xscale("log", base=2); ax.set_xticks([float(L) for L in LEVELS]); ax.set_xticklabels([L[:-2] for L in LEVELS])
    ax.minorticks_off(); ax.set_title(title); style(ax)
    ax.set_xlabel(r"confidence level $\log(1/\delta)$")
axes[0][0].set_ylabel("slowdown vs SC-TaS (paired)")
hh = [plt.Line2D([], [], color=METHODS[m]["color"], marker=METHODS[m]["marker"], ls="-", ms=4, label=METHODS[m]["label"]) for m in SHOW]
hh.append(plt.Line2D([], [], color=REF, ls=(0, (3, 2)), label="asymptotic prediction"))
fig.tight_layout(rect=(0, 0.12, 1, 1))
fig.legend(handles=hh, loc="lower center", ncol=len(hh), frameon=False)
save(fig, NAME)
