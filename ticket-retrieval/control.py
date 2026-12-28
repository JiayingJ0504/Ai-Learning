"""Template-specific positive control. No learned predictions or gold inputs."""
import csv
import re
from billing import note
from benchmark import generate

archive = {s:generate(s) for s in (17,42,91)}
with open("pilot.csv") as f:
    pairs = list(csv.DictReader(f))
for mode in ("retrieved","target"):
    exact = grounded = 0
    for pair in pairs:
        s,t,k = (int(pair[x]) for x in ("seed","target",mode))
        body = note(s,k,archive[s][k][2])[0]
        line,minutes,code = re.search(r"\[([12])\] Final approved charge: (\d+) minutes, code ([A-Z]+)",body).groups()
        label = note(s,t,archive[s][t][2])[1]
        exact += (int(minutes),code)==label[:2]
        grounded += k==t and (int(minutes),code,int(line))==label
    print(mode,exact,grounded)
