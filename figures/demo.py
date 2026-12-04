"""Animated demo for the README: SC-TaS identifying a pendulum fault.

    python figures/demo.py          # writes docs/demo.gif (about 30 s)
"""
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sctas import make_plant, box_center_truth, run

LEVEL = 320.0
NAMES = ["nominal", "fault A", "fault B"]
TORQUES = [-2, -1, 0, 1, 2]
COLORS = ["#D55E00", "#E69F00", "#8C8C8C", "#56B4E9", "#0072B2"]

plant = make_plant("Pendulum")
truth = box_center_truth(plant, 2)
out = Path(tempfile.mkdtemp())
summary = run(plant, truth, "sctas", output=out / "run", replication=0, seed=20260923, B_max=200,
              log_inv_delta=LEVEL)
rows = [json.loads(line) for line in (out / "run" / "trajectory.jsonl").read_text().splitlines()]
raw = np.load(out / "run" / "raw_data.npz")
shutil.rmtree(out)
angles = raw["x"][:, :, 0] / plant.scale[0]          # (blocks, H), 0 = upright
actions = raw["action"]
evidence = [r["certificate"]["evidence_lower"] for r in rows]
evidence = [e if isinstance(e, float) and math.isfinite(e) else np.nan for e in evidence]
labels = [r["fit"]["label"] for r in rows]
beta = math.log(plant.num_modes - 1) + LEVEL
tau = summary["tau_blocks"]

# every step for the first blocks, then a few frames per block
frames = [(b, s) for b in range(len(rows)) for s in (range(0, plant.H, 2) if b < 8 else (0, 10, 19))]
frames += [(len(rows) - 1, plant.H - 1)] * 25          # hold the last frame

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig = plt.figure(figsize=(9, 3.6))
gs = fig.add_gridspec(1, 3, width_ratios=[1.2, 1.5, 1.1], wspace=0.3, left=0.02, right=0.98, bottom=0.16, top=0.88)
ax_p, ax_z, ax_n = (fig.add_subplot(g) for g in gs)

ax_p.set_xlim(-1.15, 1.15)
ax_p.set_ylim(-1.3, 1.15)
ax_p.set_aspect("equal")
ax_p.axis("off")
ax_p.add_patch(plt.Circle((0, 0), 1, fill=False, color="#E3E7EE", lw=1))
ax_p.plot([0], [0], "o", color="#22313F", ms=6)
rod, = ax_p.plot([], [], lw=4, solid_capstyle="round")
bob, = ax_p.plot([], [], "o", ms=16)
title_p = ax_p.set_title("")
ax_p.text(0, -1.25, f"true hypothesis: {NAMES[truth.label]}", ha="center", fontsize=9, color="#5B6573")

ax_z.set_xlim(0, tau + 3)
ax_z.set_ylim(-20, beta * 1.15)
ax_z.axhline(beta, color="#5B6573", ls=(0, (3, 2)), lw=1)
ax_z.text(1, beta + 8, r"threshold $\log((M-1)/\delta)$", color="#5B6573", fontsize=8)
ax_z.set_xlabel("blocks")
ax_z.set_title("certified evidence $Z_B$")
for s in ("top", "right"):
    ax_z.spines[s].set_visible(False)
line_z, = ax_z.plot([], [], color="#0072B2", lw=2)
stop_text = ax_z.text(0.02, 0.8, "", transform=ax_z.transAxes, fontsize=10, color="#0072B2", weight="bold")
fit_text = ax_z.text(0.02, 0.7, "", transform=ax_z.transAxes, fontsize=8.5, color="#22313F")

bars = ax_n.bar(range(len(TORQUES)), np.zeros(len(TORQUES)), color=COLORS)
ax_n.set_xticks(range(len(TORQUES)), [f"{t:+d}" if t else "0" for t in TORQUES])
ax_n.set_xlabel("test torque")
ax_n.set_ylim(0, max(np.bincount(actions, minlength=5)) + 3)
ax_n.set_title("blocks per test")
for s in ("top", "right"):
    ax_n.spines[s].set_visible(False)

def draw(frame):
    b, s = frame
    th, a = angles[b, s], actions[b]
    x, y = math.sin(th), math.cos(th)
    rod.set_data([0, x], [0, y])
    rod.set_color(COLORS[a])
    bob.set_data([x], [y])
    bob.set_color(COLORS[a])
    title_p.set_text(f"block {b + 1}   torque {TORQUES[a]:+d}")
    line_z.set_data(np.arange(1, b + 2), evidence[:b + 1])
    counts = np.bincount(actions[:b + 1], minlength=5)
    for bar, c in zip(bars, counts):
        bar.set_height(c)
    if labels[b] is not None and np.isfinite(evidence[b]):
        fit_text.set_text(f"current fit: {NAMES[labels[b]]}")
    if b + 1 == tau and s == plant.H - 1:
        stop_text.set_text(f"stop at block {tau}: {NAMES[summary['label']]}")
    return rod, bob, line_z, stop_text, fit_text, *bars

anim = FuncAnimation(fig, draw, frames=frames, interval=70, blit=False)
(ROOT / "docs").mkdir(exist_ok=True)
anim.save(ROOT / "docs" / "demo.gif", writer=PillowWriter(fps=14), dpi=80)
print("wrote", ROOT / "docs" / "demo.gif")
