"""Fig. 6 (appendix): predicted slowdown of Uniform and of Known-Q (= D-optimal, one unknown parameter) on 300 random
spacecraft test libraries (theory only); dashed lines at 1.05.

    python fig_random_libraries.py
"""
import csv
import matplotlib.pyplot as plt
from config import REF, save, data, METHODS

FAMILIES = [("axes", "#0072B2", "o", "tests about body axes"), ("dirs", "#D55E00", "s", "tests about random directions")]
THRESHOLD = 1.05
FIGSIZE = (3.4, 2.9)
NAME = "fig_random_libraries"

rows = list(csv.DictReader(open(data("random_libraries.csv"))))
fig, ax = plt.subplots(figsize=FIGSIZE)
for fam, c, mk, lab in FAMILIES:
    ax.scatter([float(r["uniform_over_P1"]) for r in rows if r["family"] == fam],
               [float(r["P2_over_P1"]) for r in rows if r["family"] == fam], s=10, c=c, marker=mk, alpha=0.6,
               edgecolors="none", label=lab)
ax.axvline(THRESHOLD, color=REF, lw=0.8, ls="--"); ax.axhline(THRESHOLD, color=REF, lw=0.8, ls="--")
sctas = METHODS["P1"]["label"]
ax.set_xlabel(f"Uniform / {sctas} (predicted)"); ax.set_ylabel(f"Known-$Q$ / {sctas} (predicted)")
ax.grid(True, color="#E3E7EE", lw=0.5); ax.set_axisbelow(True)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(frameon=False, loc="upper right", fontsize=7)
fig.tight_layout()
save(fig, NAME)
