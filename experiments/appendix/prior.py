"""Choice of the covariance mixture Pi_h (Appendix E): our statistic with four priors on the
practical-level runs of natural.py.

    python prior.py SC|S1        -> prior_results_SC.jsonl / prior_results_S1.jsonl

IW(nu, q I) with nu = d + 2. The default q = 1 has mean I but E[Q^-1] = nu I. Variants: q = nu
(E[Q^-1] = I), a mixture over q in {0.1, 1, 10}, and a concentrated prior (nu = d + 22, q = 21, mean I).
"""
import json
import math
import sys

from common import WORK, DELTAS, runs, model_of
from separate import first_crossings

system = sys.argv[1]
m = model_of(system)
d = m.state_dim
PRIORS = {"default": {}, "precision": {"scales": [d + 2.0]}, "scale_mix": {"scales": [0.1, 1.0, 10.0]},
          "informative": {"nu": d + 22, "scales": [21.0]}}
levels = tuple(-math.log(dl) for dl in DELTAS)
pattern = "natural/runs/SC_m*_P1_r*" if system == "SC" else "natural/runs/S1_m*_P2_r*"
(WORK / "separate").mkdir(parents=True, exist_ok=True)
with open(WORK / "separate" / f"prior_results_{system}.jsonl", "w") as out:
    for folder in runs(pattern):
        fc = first_crossings(m, folder, ("shared",), PRIORS, levels)
        rec = dict(run=folder.name, mode=int(folder.name.split("_m")[1][0]),
                   **{pn: {f"{L:.3f}": fc[("shared", pn)].get(L) for L in levels} for pn in PRIORS})
        out.write(json.dumps(rec) + "\n")
        print(folder.name, flush=True)
