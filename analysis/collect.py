"""Pack the per-run records of the main studies into data/main/runs.jsonl.gz.

    python analysis/collect.py <results folder with cmp/ alpha/ rank/>

Keeps every field used by the tables and figures; per-block decision times are rounded to 0.1 ms.
"""
import glob
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KEEP = ("task", "name", "status", "tau", "label", "truth_label", "blocks", "cross", "cross_label", "wall", "counts")

records = []
for f in sorted(glob.glob(str(Path(sys.argv[1]) / "*" / "*.json"))):
    r = json.load(open(f))
    if r["task"]["kind"] not in ("cmp", "alpha", "rank"):
        continue
    rec = {k: r[k] for k in KEEP}
    rec["decision"] = [round(x, 4) for x in r.get("decision", [])]
    records.append(rec)
out = ROOT / "data" / "main" / "runs.jsonl.gz"
out.parent.mkdir(parents=True, exist_ok=True)
with gzip.open(out, "wt") as f:
    for rec in records:
        f.write(json.dumps(rec, separators=(",", ":")) + "\n")
print(f"{len(records)} runs -> {out}")
