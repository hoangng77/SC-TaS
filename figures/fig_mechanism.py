"""Fig. 2 (main text) and its appendix companion: one paired run of S1 at alpha = 90 deg (controller 1
excites the first noise coordinate, controller 2 the second; Q* = I). SC-TaS and Known-Q see the same noise.

    allocation   share of blocks on controller 1; dashed: w* (SC-TaS target) and w^tr (Known-Q target)
    ellipse      the hardest competitor's best noise at the end of the run, i.e. the covariance with which
                 the wrong parameter explains all the data (1-sigma); dotted: Q* + Gamma_w (Theorem 2)
    noise_time   the same covariance over time: its variance along each controller's direction
    evidence     certificate Z_B; dashed: threshold log(1/delta) = 320; dotted: B D(w) for the two targets

    python fig_mechanism.py
"""
import json, math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
from config import METHODS, REF, style, save, data
from common import s1_rate, s1_Dstar

# each output figure: (file name, panels in reading order, columns, size); panels: allocation, noise_time, ellipse, evidence
FIGURES = [("fig_mechanism", ["allocation", "ellipse"], 2, (7.0, 2.4)),           # main text
           ("fig_mechanism_appendix", ["noise_time", "evidence"], 2, (6.0, 2.4))]       # appendix
STOP_MARKS = True                          # vertical line and "stop at B" on the time panels
NOISE_THEORY = True                        # dotted theory curves in the noise panel
ELLIPSE_THEORY = True                      # dotted Q* + Gamma_w around each competitor ellipse
ELLIPSE_LIM = (2.5, 1.9)                   # axis half-widths of the ellipse panel
STOP_LABELS = False                        # "stop B" labels in the evidence panel
RULES = ["P1", "P2"]                       # SC-TaS and Known-Q
THRESHOLD = 320.0
AXIS_LABELS = ("controller-1 direction", "controller-2 direction")
TITLES = {"allocation": "Allocation", "ellipse": "Competitor's best noise",
          "noise_time": "Competitor's noise over time", "evidence": "Evidence"}      # (a), (b), ... added in order

D = json.load(open(data("mechanism.json")))
w_star = max(np.linspace(0, 1, 20001), key=lambda w: s1_rate(90, w))
rate = {"P1": s1_Dstar(90), "P2": s1_rate(90, 1.0)}             # D(w*) and D(w^tr)
target = {"P1": w_star, "P2": 1.0}
tex = {"P1": r"$w^\star$", "P2": r"$w^{\rm tr}$"}
TAU = {m: next(r["B"] for r in D["runs"][m] if r.get("Z", -1e9) > THRESHOLD) for m in RULES}


def stop_marks(ax, y_text):
    """Vertical line where each rule stops, labelled with its stopping time (axes-fraction height y_text)."""
    if not STOP_MARKS:
        return
    for i, m in enumerate(RULES):
        c = METHODS[m]["color"]
        ax.axvline(TAU[m], color=c, lw=0.8, ls=(0, (1, 1.5)), alpha=0.9)
        ax.text(TAU[m], y_text - 0.09 * i, f" stop {TAU[m]}", color=c, fontsize=6.5, ha="right",
                va="top", transform=ax.get_xaxis_transform())


def series(m, key):
    rows = [r for r in D["runs"][m] if key in r]
    return np.array([r["B"] for r in rows]), rows


def p_allocation(ax):
    for m in RULES:
        rows = D["runs"][m]
        B = np.array([r["B"] for r in rows]); s = np.array([r["n1"] / (r["n1"] + r["n2"]) for r in rows])
        k = B % 2 == 0
        ax.plot(B[k], s[k], color=METHODS[m]["color"], lw=1.4, label=METHODS[m]["label"])
        ax.axhline(target[m], color=METHODS[m]["color"], lw=0.8, ls=(0, (3, 2)), alpha=0.8)
        ax.text(0.99, target[m] + 0.02, tex[m], color=METHODS[m]["color"], fontsize=7, ha="right",
                transform=ax.get_yaxis_transform())
    ax.set_ylim(0.4, 1.08); ax.set_ylabel("share on controller 1"); ax.set_xlabel("blocks $B$")
    ax.legend(frameon=False, loc="center", bbox_to_anchor=(0.42, 0.55), fontsize=7)
    stop_marks(ax, 0.52)


def ellipse(ax, Q, **kw):
    vals, vecs = np.linalg.eigh(np.asarray(Q))
    ang = math.degrees(math.atan2(vecs[1, 1], vecs[0, 1]))
    ax.add_patch(Ellipse((0, 0), 2 * math.sqrt(vals[1]), 2 * math.sqrt(vals[0]), angle=ang, fill=False, **kw))


def p_ellipse(ax):
    ellipse(ax, np.eye(2), color=REF, lw=1.0, alpha=0.8)
    ax.text(0, 0.12, "true $Q^\\star$", color=REF, fontsize=7, ha="center")
    for m in RULES:
        last = [r for r in D["runs"][m] if "Q_rival" in r][-1]
        c = METHODS[m]["color"]
        ellipse(ax, last["Q_rival"], color=c, lw=1.6, zorder=3)
        if ELLIPSE_THEORY:
            ellipse(ax, last["Q_theory"], color=c, lw=0.8, ls=(0, (1, 1.5)), zorder=3)
    lx, ly = ELLIPSE_LIM
    ax.set_xlim(-lx, lx)
    ax.set_ylim(-ly, ly)
    ax.set_aspect("equal")
    ax.axhline(0, color="#E3E7EE", lw=0.5, zorder=0)
    ax.axvline(0, color="#E3E7EE", lw=0.5, zorder=0)
    ax.set_xlabel(AXIS_LABELS[0])
    ax.set_ylabel(AXIS_LABELS[1])


def p_noise_time(ax):
    for m in RULES:
        B, rows = series(m, "Q_rival")
        c = METHODS[m]["color"]
        for i, ls in ((0, "-"), (1, "--")):
            ax.plot(B, [r["Q_rival"][i][i] for r in rows], color=c, lw=1.2, ls=ls)
            if NOISE_THEORY:
                ax.plot(B, [r["Q_theory"][i][i] for r in rows], color=c, lw=0.7, ls=(0, (1, 1.5)), alpha=0.8)
    ax.axhline(1.0, color=REF, lw=0.8)
    ax.text(0.30, 0.78, "true noise", color=REF, fontsize=7, ha="center", transform=ax.get_yaxis_transform())
    ax.plot([], [], color="k", lw=1.2, ls="-", label="along controller 1")
    ax.plot([], [], color="k", lw=1.2, ls="--", label="along controller 2")
    ax.set_ylim(0.5, 5.6); ax.set_xlabel("blocks $B$"); ax.set_ylabel("variance of competitor's noise")
    ax.legend(frameon=False, loc="upper left", fontsize=6.5, ncol=2)
    stop_marks(ax, 0.70)


def p_evidence(ax):
    for m in RULES:
        B, rows = series(m, "Z")
        c = METHODS[m]["color"]
        ax.plot(B, [r["Z"] for r in rows], color=c, lw=1.3, label=METHODS[m]["label"])
        ax.plot(B, rate[m] * B, color=c, lw=0.7, ls=(0, (1, 1.5)), alpha=0.8)
        tau = next(r["B"] for r in rows if r["Z"] > THRESHOLD)
        ax.plot(tau, THRESHOLD, marker="o", ms=4, color=c)
        if STOP_LABELS:
            ax.annotate(f"stop {tau}", (tau, THRESHOLD), xytext=(-6, 7), textcoords="offset points", ha="right",
                    fontsize=6.5, color=c)
    ax.axhline(THRESHOLD, color=REF, lw=0.9, ls=(0, (3, 2)))
    ax.text(0.01, THRESHOLD + 10, r"threshold $\log(1/\delta)$", color=REF, fontsize=7, transform=ax.get_yaxis_transform())
    ax.plot([], [], color=REF, lw=0.7, ls=(0, (1, 1.5)), label=r"$B\,D(w)$")
    ax.set_ylim(-20, 420); ax.set_xlabel("blocks $B$"); ax.set_ylabel("evidence $Z_B$")
    ax.legend(frameon=False, loc="lower right", fontsize=7)


DRAW = {"allocation": p_allocation, "ellipse": p_ellipse, "noise_time": p_noise_time, "evidence": p_evidence}
for NAME, PANELS, NCOLS, FIGSIZE in FIGURES:
    nrows = math.ceil(len(PANELS) / NCOLS)
    fig, axs = plt.subplots(nrows, NCOLS, figsize=FIGSIZE, squeeze=False)
    for ax, p in zip(axs.flat, PANELS):
        DRAW[p](ax); ax.set_title(f"({chr(97 + PANELS.index(p))}) {TITLES[p]}"); style(ax, grid=(p != "ellipse"))
    for ax in list(axs.flat)[len(PANELS):]:
        ax.axis("off")
    fig.tight_layout(h_pad=1.2, w_pad=1.5)
    save(fig, NAME)
