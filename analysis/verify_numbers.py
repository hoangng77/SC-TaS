"""Independent recomputation of the main numbers (does not import load.py or make_tables.py).

    python analysis/verify_numbers.py [results folder]     # default: data/main/runs.jsonl.gz

Compares with analysis/out/numbers.tex and prints OK or MISMATCH for each number.
"""
import collections
import glob
import gzip
import json
import math
import os
import re
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTR = st.mean if os.environ.get("STAT", "mean") == "mean" else st.median
PRED = json.loads((ROOT / "data" / "theory" / "dopt_pred.json").read_text())
BND = json.loads((ROOT / "data" / "theory" / "rot_bounds.json").read_text())
NUM = Path(__file__).resolve().parent / "out" / "numbers.tex"
if len(sys.argv) > 1:
    recs = [json.load(open(f)) for f in glob.glob(sys.argv[1] + "/*/*.json")]
else:
    with gzip.open(ROOT / "data" / "main" / "runs.jsonl.gz", "rt") as f:
        recs = [json.loads(line) for line in f]
NREP = 1 + max(r["task"]["rep"] for r in recs)
mac = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{([^}]*)\}", NUM.read_text()))
out = []
def chk(name, val, fmt="{:.2f}"):
    got = mac.get(name); mine = fmt.format(val)
    out.append((name, got, mine, "OK" if got == mine else "MISMATCH"))
truth = lambda r: r["task"].get("truth", 0)
chk("NumRuns", len(recs), "{:,}")
chk("NumCorrect", sum(r["label"] == truth(r) and r["status"] == "stopped" for r in recs), "{:,}")
dec = [(r, k) for r in recs for k, v in r["cross"].items() if v is not None]
chk("NumDecisions", len(dec), "{:,}")
chk("NumWrongDecisions", sum(r["cross_label"][k] != truth(r) for r, k in dec), "{:,}")
chk("NumCapped", sum(r["status"] != "stopped" for r in recs), "{:,}")
# monotone crossings + crossing at the stop level equals tau
bad_mono = sum(1 for r in recs if [v for v in r["cross"].values() if v is not None] != sorted(v for v in r["cross"].values() if v is not None))
bad_tau = sum(1 for r in recs if r["cross"].get(f"{float(r['task'].get('L', 320))}") != r["tau"])
print("non-monotone crossing sequences:", bad_mono, "  runs where crossing at stop level != tau:", bad_tau)
# paired ratios
cells = collections.defaultdict(dict)
for r in recs:
    t = r["task"]; key = (t["plant"], t["truth"]) if t["kind"] != "alpha" else ("S1", float(t["alpha"]))
    cells[key][(t["method"], t["rep"])] = r["tau"]
def ratios(keys, m):
    v = []
    for k in keys:
        c = cells[k]
        for rep in range(NREP):
            if (m, rep) in c and ("P1", rep) in c:
                v.append(c[(m, rep)] / c[("P1", rep)])
    return v
med = lambda keys, m: CTR(ratios(keys, m))
pool = lambda p: [(p, h) for h in range(3)]
chk("SOneKnownQ", med([("S1", 90.0)], "P2")); chk("SOneDopt", med([("S1", 90.0)], "DOPT")); chk("SOneUnifZero", med([("S1", 0.0)], "P3"))
chk("ArmDopt", med(pool("TwoLinkArm"), "DOPT")); chk("PendUnif", med(pool("Pendulum"), "P3")); chk("SharedKnownQ", med(pool("ArmSharedGain"), "P2"))
chk("PerJointKnownQMax", max(med(pool(p), "P2") for p in ("Pendulum", "CartPole", "TwoLinkArm")))
chk("RankThreeKnownQ", med(pool("Spacecraft_r3"), "P2")); chk("RankThreeDopt", med(pool("Spacecraft_r3"), "DOPT"))
chk("LibKnownQ", med(pool("Spacecraft_lib6"), "P2")); chk("LibDopt", med(pool("Spacecraft_lib6"), "DOPT")); chk("LibUnif", med(pool("Spacecraft_lib6"), "P3"))
t1 = [cells[k][("P1", i)] for k in pool("Spacecraft_r1") for i in range(NREP)]; t3 = [cells[k][("P1", i)] for k in pool("Spacecraft_r3") for i in range(NREP)]
chk("RankSpeedup", 100 * (1 - CTR(t3) / CTR(t1)), "{:.0f}")
chk("SOneTauZero", CTR(cells[("S1", 0.0)][("P1", i)] for i in range(NREP)), "{:.0f}")
chk("SOneTauNinety", CTR(cells[("S1", 90.0)][("P1", i)] for i in range(NREP)), "{:.0f}")
def kl(L):
    d = math.exp(-L); return (1 - 2 * d) * (math.log1p(-d) + L)
eff = []
for p in ("Pendulum", "CartPole", "TwoLinkArm", "ArmSharedGain", "Spacecraft_r1", "Spacecraft_r2", "Spacecraft_r3", "Spacecraft_lib6"):
    L = 500. if p.startswith("Space") else 320.
    for h in range(3):
        eff.append(CTR(cells[(p, h)][("P1", i)] for i in range(NREP)) / (kl(L) / BND[f"{p}|{h}"]["Dstar"]))
def DstarS1(a):
    s2 = math.sin(math.radians(a)) ** 2
    return max(0.5 * math.log(1 + 4 * w + 3 * (1 - w) + 12 * w * (1 - w) * s2) for w in [i / 4000 for i in range(4001)])
s1eff = [CTR(cells[("S1", a)][("P1", i)] for i in range(NREP)) / (kl(320.) / DstarS1(a)) for a in (0, 10, 20, 30, 45, 60, 75, 90)]
print("S1 tau/LB range: %.3f-%.3f" % (min(s1eff), max(s1eff)))
eff += s1eff
chk("EffLo", min(eff)); chk("EffHi", max(eff))
for o in out:
    print("%-20s numbers.tex=%-8s recomputed=%-8s %s" % o)
print(sum(o[3] == "OK" for o in out), "/", len(out), "OK")
