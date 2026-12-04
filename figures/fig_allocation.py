"""Fig. 5 (appendix): share of each test after B blocks on the six-test spacecraft library, one paired run
(nominal truth), for SC-TaS and Known-Q; the three low-torque tests are combined.

    python fig_allocation.py
"""
import json

import numpy as np
import matplotlib.pyplot as plt

from config import METHODS, style, save, data

PANELS = ["P1", "P2"]
TITLES = {"P1": "(a) Spacecraft library: " + METHODS["P1"]["label"], "P2": "(b) Spacecraft library: Known-$Q$"}
GROUPS = [("$x$ axis", [0], "#0072B2"), ("$y$ axis", [1], "#56B4E9"), ("$z$ axis", [2], "#009E73"),
          ("low-torque tests", [3, 4, 5], "#D3D8E0")]     # tests 0-2: nominal x, y, z; 3-5: low torque
THIN = 3                                                  # every 3rd block (hides the tracking sawtooth)
FIGSIZE = (5.2, 2.35)
NAME = "fig_allocation"

A = json.load(open(data("allocation.json")))
fig, axs = plt.subplots(1, len(PANELS), figsize=FIGSIZE, squeeze=False)
for i, (ax, p) in enumerate(zip(axs[0], PANELS)):
    r = np.array(A["library"][p], float)                  # columns: B, N_1, ..., N_K
    B, F = r[:, 0], r[:, 1:] / r[:, 1:].sum(axis=1, keepdims=True)
    keep = (B >= 6) & ((B % THIN == 0) | (B == B[-1]))
    ax.stackplot(B[keep], *[F[keep][:, idx].sum(axis=1) for _, idx, _ in GROUPS], colors=[g[2] for g in GROUPS],
                 labels=[g[0] for g in GROUPS], lw=0)
    ax.set_xlim(B[keep][0], B[-1])
    ax.set_ylim(0, 1)
    style(ax, grid=False)
    if i == 0:
        ax.set_ylabel("share of blocks")
    else:
        ax.set_yticklabels([])
    ax.set_xlabel("blocks $B$")
    ax.set_title(TITLES[p])
h, l = axs[0][0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="lower center", ncol=4, fontsize=7, handlelength=1.2, columnspacing=1.2)
fig.tight_layout(rect=(0, 0.06, 1, 1), w_pad=1.2)
save(fig, NAME)
