"""Stratify Recall@1 by target lexical overlap with a paired cluster bootstrap."""
import csv
import numpy as np
from benchmark import tokens
from sensitivity import idx


def main():
    with open("neural-ranks.csv") as f:
        records = list(csv.DictReader(f))
    with open("overlap.csv","w") as f:
        out = csv.writer(f,lineterminator="\n")
        out.writerow(["case","shared","n","BM25","MiniLM","BGE","BGE_minus_BM25_pp","lower_pp","upper_pp"])
        for case in ("missing","paraphrase"):
            rows = [r for r in records if r["case"]==case]
            assert len(rows)==3240
            assert all(len({(r["seed"],r["customer"]) for r in rows[i:i+18]})==1
                       for i in range(0,3240,18))
            shared = np.array([bool(set(tokens(r["email"])) & set(tokens(r["ticket"]))) for r in rows])
            hits = np.array([[int(r[m])==1 for m in ("BM25","MiniLM","BGE")] for r in rows],dtype=float)
            for label, mask in [("all",np.ones(len(rows),bool)),("none",~shared),("some",shared)]:
                count = mask.reshape(180,18).sum(1)
                diff = ((hits[:,2]-hits[:,0])*mask).reshape(180,18).sum(1)
                draws = 100*diff[idx].sum(1)/count[idx].sum(1)
                out.writerow([case,label,mask.sum(),*hits[mask].mean(0).round(6),
                              round(100*diff.sum()/mask.sum(),3),*np.quantile(draws,[.025,.975]).round(3)])


if __name__ == "__main__":
    main()
