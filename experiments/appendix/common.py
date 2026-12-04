"""Paths and helpers shared by the appendix experiments.

New runs go to $SCTAS_WORK (default results/appendix); the published outputs are in data/appendix.
"""
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WORK = Path(os.environ.get("SCTAS_WORK", ROOT / "results" / "appendix"))
DATA = ROOT / "data" / "appendix"
DELTAS = (0.5, 0.2, 0.1, 0.05, 0.01)

from sctas import make_plant, make_s1   # noqa: E402


def model_of(name):
    """Model of a run folder name: S1a<alpha>_..., S1_m..., SC_..., ArmSharedGain_..., Spacecraft_lib6_..."""
    if name.startswith("S1a"):
        return make_s1(float(name[3:].split("_")[0]))
    if name.startswith("S1"):
        return make_s1(90.0)
    if name.startswith(("SC", "Spacecraft")):
        return make_plant("Spacecraft_lib6", planning_moments=False)
    return make_plant(name.split("_P")[0], planning_moments=False)


def main_runs():
    """{record name: record} of the 12,800 main runs (data/main/runs.jsonl.gz)."""
    with gzip.open(ROOT / "data" / "main" / "runs.jsonl.gz", "rt") as f:
        return {r["name"]: r for r in map(json.loads, f)}


def runs(pattern):
    """Finished run folders under WORK matching a glob pattern."""
    return [p for p in sorted(WORK.glob(pattern)) if (p / "run_summary.json").exists()]
