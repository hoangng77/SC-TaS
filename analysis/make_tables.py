"""Tables 1-2 and every number quoted in Section 6 and Appendix E.

    python analysis/make_tables.py           # writes analysis/out/{table_main,table_appendix,numbers}.tex

numbers.tex defines one \\newcommand per quoted number; a number whose data is missing prints as ??.
Rules: P1 = SC-TaS, P2 = Known-Q, DOPT = D-optimal, P3 = Uniform.
"""
import json
import math
from pathlib import Path

import numpy as np

from load import R, paired, stat_ci, taus, records, center

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "out"
OUT.mkdir(exist_ok=True)
THEORY = ROOT / "data" / "theory"
PRED = json.loads((THEORY / "dopt_pred.json").read_text())
BND = json.loads((THEORY / "rot_bounds.json").read_text())
SEP = json.loads((THEORY / "dsep.json").read_text())
RAND = json.loads((ROOT / "data" / "appendix" / "random_libraries_summary.json").read_text())
PK = {"P2": "P2", "DOPT": "Dopt", "P3": "uniform"}
MISSING = r"\textbf{??}"
SYSTEMS = [("Pendulum", "Pendulum", 1), ("CartPole", "CartPole", 1),
           ("TwoLinkArm", "2-link arm, per-joint faults", 1), ("ArmSharedGain", "2-link arm, shared gain", 2),
           ("Spacecraft_r1", "Spacecraft, 1 axis", 1), ("Spacecraft_r2", "Spacecraft, 2 axes", 2),
           ("Spacecraft_r3", "Spacecraft, 3 axes", 3), ("Spacecraft_lib6", "Spacecraft, 6-test library", 3)]
TRUTHS = {p: ["nominal", "degraded", "severe"] for p, _, _ in SYSTEMS if p.startswith(("Arm", "Space"))}
ALPHAS = sorted({float(r["task"]["alpha"]) for r in records("alpha")})


def kl(L):
    d = math.exp(-L)
    return (1 - 2 * d) * (math.log1p(-d) + L)


def s1_dstar(deg):
    s2 = math.sin(math.radians(deg)) ** 2
    return max(0.5 * math.log(1 + 4 * w + 3 * (1 - w) + 12 * w * (1 - w) * s2) for w in np.linspace(0, 1, 4001))


def level(p):
    return 500.0 if p.startswith("Spacecraft") else 320.0


def bound(p, h):
    """Lower bound kl(1 - delta, delta) / D* in blocks."""
    return kl(level(p)) / BND[f"{p}|{h}"]["Dstar"]


def span(vals):
    lo, hi = f"{min(vals):.2f}", f"{max(vals):.2f}"
    return lo if lo == hi else f"{lo}--{hi}"


def sep(p):
    return [max(1.0, SEP[p][str(h)]["ratio"]) for h in range(3)]


def bold_if(v, lo):
    return r"\textbf{" + v + "}" if lo > 1.0 else v


# ---------------------------------------------------------------- tables
comparisons = []            # (system, truth, rule, stat, lo, hi) for every paired comparison
for a in ALPHAS:
    for m in ("P2", "DOPT", "P3"):
        comparisons.append(("S1", a, m) + stat_ci(paired(("S1", a), m)))
pooled = {}
main_rows, app_rows = [], []
for p, name, rank in SYSTEMS:
    cells = []
    for m in ("P2", "DOPT", "P3"):
        med, lo, hi = stat_ci(paired(None, m, pool=[(p, h) for h in range(3)]))
        pooled[(p, m)] = med
        cells.append(bold_if(f"{med:.2f}", lo) + f" ({span([PRED[p][str(h)]['ratio'][PK[m]] for h in range(3)])})")
        for h in range(3):
            comparisons.append((p, h, m) + stat_ci(paired((p, h), m)))
    cells.append(f"({span(sep(p))})")
    eff = center([center(taus((p, h), "P1")) / bound(p, h) for h in range(3)])
    main_rows.append(f"{name} & {rank} & {level(p):.0f} & {eff:.2f} & " + " & ".join(cells) + r" \\")
    for h in range(3):
        cc = []
        for m in ("P2", "DOPT", "P3"):
            med, lo, hi = stat_ci(paired((p, h), m))
            cc.append(bold_if(f"{med:.2f}", lo) + f" [{lo:.2f}, {hi:.2f}] ({PRED[p][str(h)]['ratio'][PK[m]]:.2f})")
        runs = [r for r in R if r["task"].get("plant") == p and r["task"].get("truth") == h]
        correct = sum(1 for r in runs if r["label"] == h)
        app_rows.append(f"{name if h == 0 else ''} & {TRUTHS.get(p, ['nominal', 'fault A', 'fault B'])[h]} & "
                        f"{center(taus((p, h), 'P1')):.0f} & {bound(p, h):.0f} & " + " & ".join(cc)
                        + f" & {correct}/{len(runs)}" + r" \\")

TAU = r"\tau_{\text{SC-TaS}}"
(OUT / "table_main.tex").write_text(
    r"\begin{tabular}{lccccccc}" "\n" r"\toprule" "\n"
    rf"System & $r_{{\rm eff}}$ & $\log\frac1\delta$ & ${TAU}/\tau_{{\rm LB}}$ & Known-$Q$ & D-optimal & Uniform & Separate $Q_a$ \\"
    "\n" r"\midrule" "\n" + "\n".join(main_rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")
(OUT / "table_appendix.tex").write_text(
    r"\begin{tabular}{llrrcccc}" "\n" r"\toprule" "\n"
    rf"System & Truth & ${TAU}$ & $\tau_{{\rm LB}}$ & Known-$Q$ & D-optimal & Uniform & Correct \\"
    "\n" r"\midrule" "\n" + "\n".join(app_rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n")

# ---------------------------------------------------------------- numbers.tex
mac = {}


def put(name, value, fmt="{:.2f}"):
    mac[name] = MISSING if value is None or (isinstance(value, float) and math.isnan(value)) else fmt.format(value)


truth_of = lambda r: r["task"].get("truth", 0)
put("NumRuns", len(R), "{:,}")
put("NumCapped", sum(1 for r in R if r["status"] != "stopped" or r["tau"] is None), "{:,}")
put("NumCorrect", sum(1 for r in R if r["label"] == truth_of(r)), "{:,}")
decisions = [(r, k) for r in R for k, v in r["cross"].items() if v is not None]
put("NumDecisions", len(decisions), "{:,}")
put("NumWrongDecisions", sum(1 for r, k in decisions if r["cross_label"][k] != truth_of(r)), "{:,}")
effs = [center(taus((p, h), "P1")) / bound(p, h) for p, _, _ in SYSTEMS for h in range(3)]
effs += [center(taus(("S1", a), "P1")) / (kl(320.) / s1_dstar(a)) for a in ALPHAS]
put("EffLo", min(effs))
put("EffHi", max(effs))
put("SOneSwitch", math.degrees(math.asin(math.sqrt(1 / 12))), "{:.1f}")
put("SOnePredMax", 1.2536)
for key, (a, m) in {"SOneKnownQ": (90.0, "P2"), "SOneDopt": (90.0, "DOPT"), "SOneUnifZero": (0.0, "P3"),
                    "SOneUnifNinety": (90.0, "P3")}.items():
    put(key, stat_ci(paired(("S1", a), m))[0])
put("SOneTauZero", center(taus(("S1", 0.0), "P1")), "{:.0f}")
put("SOneTauNinety", center(taus(("S1", 90.0), "P1")), "{:.0f}")
g = lambda p, m: pooled.get((p, m))
put("ArmDopt", g("TwoLinkArm", "DOPT"))
put("ArmUnif", g("TwoLinkArm", "P3"))
put("PendUnif", g("Pendulum", "P3"))
put("PerJointKnownQMax", max(g(p, "P2") for p in ("Pendulum", "CartPole", "TwoLinkArm")))
put("SharedKnownQ", g("ArmSharedGain", "P2"))
put("SharedDopt", g("ArmSharedGain", "DOPT"))
for r_, word in ((1, "One"), (2, "Two"), (3, "Three")):
    for m, nm in (("P2", "KnownQ"), ("DOPT", "Dopt"), ("P3", "Unif")):
        put(f"Rank{word}{nm}", g(f"Spacecraft_r{r_}", m))
t1 = taus(None, "P1", pool=[("Spacecraft_r1", h) for h in range(3)])
t3 = taus(None, "P1", pool=[("Spacecraft_r3", h) for h in range(3)])
put("RankSpeedup", 100 * (1 - center(t3) / center(t1)), "{:.0f}")
put("LibKnownQ", g("Spacecraft_lib6", "P2"))
put("LibDopt", g("Spacecraft_lib6", "DOPT"))
put("LibUnif", g("Spacecraft_lib6", "P3"))
put("LibPredKnownQ", PRED["Spacecraft_lib6"]["0"]["ratio"]["P2"])
put("LibPredUnif", PRED["Spacecraft_lib6"]["0"]["ratio"]["uniform"])
put("NumComparisons", len(comparisons), "{:d}")
put("NumSigFaster", sum(1 for c in comparisons if c[5] < 1.0), "{:d}")
for m, nm in (("P2", "KnownQ"), ("DOPT", "Dopt"), ("P3", "Unif")):
    put(f"NumSigSlower{nm}", sum(1 for c in comparisons if c[2] == m and c[4] > 1.0), "{:d}")
everyone, high = RAND["all"], RAND["rank2plus"]
put("RandN", everyone["n"], "{:d}")
put("RandBoth", 100 * everyone["both_ge_1_05"], "{:.0f}")
put("RandEither", 100 * everyone["either_ge_1_05"], "{:.0f}")
put("RandBestFixed", everyone["best_fixed_rule_median"])
put("RandHighN", high["n"], "{:d}")
put("RandHighBoth", 100 * high["both_ge_1_05"], "{:.0f}")
put("RandHighBestFixed", high["best_fixed_rule_median"])
multi = [x for p, _, _ in SYSTEMS for x in sep(p) if x > 1.05]
put("SepLo", min(multi))
put("SepHi", max(multi))
put("SOneSep", SEP["S1"]["90"]["ratio"])
put("SepRankOneMax", max(x for p in ("Pendulum", "CartPole", "TwoLinkArm", "Spacecraft_r1") for x in sep(p)))
P1 = [r for r in R if r["task"]["method"] == "P1" and r.get("decision")]
plant_med = [np.median([x for r in P1 if r["task"].get("plant") == p for x in r["decision"]]) for p, _, _ in SYSTEMS]
put("TimeSOne", 1e3 * np.median([x for r in P1 if r["task"]["kind"] == "alpha" for x in r["decision"]]), "{:.0f}")
put("TimePlantLo", min(plant_med))
put("TimePlantHi", max(plant_med))
put("TimeMax", max(x for r in P1 for x in r["decision"]), "{:.1f}")
put("RunMaxMin", max(r["wall"] for r in P1) / 60, "{:.0f}")

with open(OUT / "numbers.tex", "w") as f:
    f.write("% generated by analysis/make_tables.py\n")
    for k, v in mac.items():
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
missing = [k for k, v in mac.items() if v == MISSING]
print(f"wrote {OUT}/table_main.tex, table_appendix.tex, numbers.tex ({len(mac)} numbers, missing: {missing or 'none'})")
