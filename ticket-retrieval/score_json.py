"""Score the same 24 notes in every condition, including a fence-only repair."""
import csv
import re
from collections import defaultdict
from json_probe import check

with open("predictions.csv") as f:
    gold = {(r["seed"], r["ticket"]):(int(r["minutes"]), r["code"], int(r["line"]))
            for r in csv.DictReader(f)}
scores = defaultdict(dict)
for filename, limit in [("json_results.csv",24),("json_extended.csv",64)]:
    with open(filename) as f:
        for r in csv.DictReader(f):
            key = r["seed"], r["ticket"]
            raw = r["raw"]
            strict = check(raw,gold[key])
            assert strict == tuple(int(r[k]) for k in ("schema","fields","grounded"))
            # Remove only a complete outer Markdown fence, never fill missing fields.
            m = re.fullmatch(r"\s*```(?:json)?\s*(.*?)\s*```\s*",raw,re.S)
            repaired = check(m[1] if m else raw,gold[key])
            scores[r["mode"],limit][key] = strict + repaired
assert len(scores)==3
for condition, result in scores.items():
    assert len(result)==24 and result.keys()==scores["free",24].keys()
    print(condition, "schema / fields / grounded (strict, then unfenced)",
          [sum(x) for x in zip(*result.values())])
