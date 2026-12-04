"""Settings shared by the figure scripts: data and output folders, fonts, colours and rule names."""
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = Path(os.environ.get("FIG_OUT", Path(__file__).resolve().parent / "out"))
OUT.mkdir(exist_ok=True)

plt.rcParams.update({"font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans", "font.size": 8,
                     "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.linewidth": 0.6, "pdf.fonttype": 42})
GRID = "#E3E7EE"            # horizontal grid lines
REF = "#5B6573"             # reference lines (bounds, predictions, tolerance)
FORMATS = ("pdf", "png")
DPI = 300

# keys are the rule codes used in the data files
METHODS = {
    "P1":   dict(label="SC-TaS",     color="#0072B2", marker="o", lw=1.8),
    "P2":   dict(label="Known-$Q$",  color="#D55E00", marker="s", lw=1.2),
    "DOPT": dict(label="D-optimal",  color="#009E73", marker="D", lw=1.2),
    "P3":   dict(label="Uniform",    color="#8C8C8C", marker="^", lw=1.2),
}


def style(ax, grid=True):
    """Light horizontal grid, no top or right spine."""
    if grid:
        ax.grid(True, axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def save(fig, name):
    for ext in FORMATS:
        fig.savefig(OUT / f"{name}.{ext}", dpi=DPI, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def data(name):
    """Path of a data file, looked up in data/{figures,appendix,theory,main}."""
    for sub in ("figures", "appendix", "theory", "main"):
        if (DATA / sub / name).exists():
            return DATA / sub / name
    raise FileNotFoundError(name)
