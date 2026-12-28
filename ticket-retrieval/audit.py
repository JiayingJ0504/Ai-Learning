"""Re-score saved outputs without downloading models."""
import csv
from benchmark import generate
from billing import note, parse


def read(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def audit(filename):
    sweep = read("sweep.csv")
    assert len(sweep) == 42
    for case, sign in [("Valid",1),("Stale",-1)]:
        points = [x for x in sweep if x["case"]==case]
        assert len(points)==21
        assert all(sign*(float(b["R@3"])-float(a["R@3"]))>=0 for a,b in zip(points,points[1:]))
    pairs = read("pilot.csv")
    outputs = read(filename)
    assert len(pairs)==len(outputs)==216
    archive = {s:generate(s) for s in (17,42,91)}
    lookup = {}
    for r in outputs:
        s,t = int(r["seed"]),int(r["ticket"])
        text,gold = note(s,t,archive[s][t][2])
        assert gold == (int(r["minutes"]),r["code"],int(r["line"]))
        assert "Final approved" in text.splitlines()[gold[-1]]
        lookup[s,t] = (gold,parse(r["raw"]))
    assert len(lookup)==216
    assert len({(r["seed"],r["target"]) for r in pairs})==216
    for arm in ("retrieved","target"):
        exact = grounded = links = 0
        for r in pairs:
            s,t,k = int(r["seed"]),int(r["target"]),int(r[arm])
            assert archive[s][k][0]==archive[s][t][0]==int(r["customer"])
            truth,pred = lookup[s,t][0],lookup[s,k][1]
            exact += truth[:2]==pred[:2]
            grounded += k==t and pred==truth
            links += k==t
        print(arm,"links / both fields / grounded",links,exact,grounded)
    print("Parsed",sum(p[0] is not None for g,p in lookup.values()))


if __name__ == "__main__":
    for name in ("example_predictions.csv", "predictions.csv"):
        print(name)
        audit(name)
