"""Fig. 4 (appendix): S1, stopping time of the fixed oracle targets (computed at the true parameter and
covariance and tracked by Algorithm 1) relative to SC-TaS, paired: w^tr (known-covariance optimum) and w*.
Curves: exact prediction D*/D(w^tr) and the worst case of Theorem 3, rho(2, gamma = 4).

    python fig_oracle.py
"""
import json, math
import numpy as np
import matplotlib.pyplot as plt
from config import METHODS, REF, style, save, data
from common import runs, med_ci, s1_rate, s1_Dstar

SHOW = {"F2_FE": dict(label=r"Known-$Q$ target $w^{\rm tr}$", color=METHODS["P2"]["color"], marker="s", filled=True),
        "F1_FE": dict(label=r"SC-TaS target $w^\star$", color=METHODS["P1"]["color"], marker="o", filled=False)}
SHOW_PREDICTION = True
SHOW_WORST_CASE = True
FIGSIZE = (3.4, 2.5)
NAME = "fig_oracle"

orc = [json.loads(l) for l in open(data("oracle_runs.jsonl")) if l.startswith("{")]
ours = {(float(r["alpha"]), r["rep"]): r["tau"] for r in runs() if r["kind"] == "alpha" and r["method"] == "P1"}
alphas = sorted({float(r["alpha"]) for r in orc})
grid = np.linspace(0, 90, 181)
fig, ax = plt.subplots(figsize=FIGSIZE)
if SHOW_WORST_CASE:
    rho = 2 * math.log1p(4 / 2) / math.log1p(4)
    ax.axhline(rho, color=REF, lw=0.9, ls=(0, (3, 2)))
    ax.text(90, rho + 0.008, "worst case (Theorem 3)", fontsize=7, color=REF, ha="right")
if SHOW_PREDICTION:
    ax.plot(grid, [s1_Dstar(a, 2001) / s1_rate(a, 1.0) for a in grid], color=METHODS["P2"]["color"], lw=1.2,
            alpha=0.6, label="prediction")
for j, (meth, s) in enumerate(SHOW.items()):
    st = []
    for a in alphas:
        rat = [r["tau"] / ours[(a, r["rep"])] for r in orc if r["method"] == meth and float(r["alpha"]) == a]
        st.append(med_ci(rat))
    ax.errorbar(np.array(alphas) + (2.4 * j - 1.2), [v[0] for v in st], yerr=[[v[0] - v[1] for v in st], [v[2] - v[0] for v in st]],
                fmt=s["marker"], color=s["color"], ms=3.8, elinewidth=0.8, capsize=1.6, label=s["label"],
                mfc=s["color"] if s["filled"] else "white")
ax.axhline(1.0, color="#22313F", lw=0.8)
ax.set_xticks([0, 30, 60, 90]); ax.set_xlabel(r"angle $\alpha$ [deg]"); ax.set_ylabel("slowdown vs SC-TaS (paired)")
ax.set_ylim(0.97, 1.42)
style(ax); ax.legend(frameon=False, loc="center left", bbox_to_anchor=(0.0, 0.62), fontsize=7)
fig.tight_layout()
save(fig, NAME)
