"""Customer-paired sensitivity analysis and frozen inputs for the billing pilot."""
import csv
import numpy as np
import matplotlib.pyplot as plt
from benchmark import generate, tokens
from neural import encode, variants

seeds = (17, 42, 91)
weights = np.arange(21) / 40
rng = np.random.default_rng(2027)
# Preserve the number of customers per archive in each replicate.
idx = (rng.integers(60, size=(5000, 3, 60)) + 60*np.arange(3)[None,:,None]).reshape(5000,180)


def interval(values):
    means = np.array(values).reshape(180, 18).mean(1)
    return [means.mean(), *np.quantile(means[idx].mean(1), [.025, .975])]


def main():
    rows = [r for seed in seeds for r in generate(seed)]
    d, q = encode("BGE", [r[2] for r in rows], [r[3] for r in rows])
    hits, pilot, overlap = [], [], []
    for a, seed in enumerate(seeds):
        offset = a*1080
        for c in range(60):
            ids = np.array([j for j in range(offset,offset+1080) if rows[j][0] == c])
            orders = np.array([rows[j][1] for j in ids])
            for t, j in enumerate(ids):
                _, order, body, query, wrong = rows[j]
                sim = (d[ids] @ q[j]).round(10)
                scores = sim + weights[:, None, None]*(orders == np.array([order,wrong])[:,None])
                ranked = np.argsort(-scores, axis=-1, kind="stable")
                hits.append((ranked[:,:,:3] == t).any(-1))
                if c < 4:
                    pilot.append([seed, c, j-offset, ids[ranked[0,0,0]]-offset])
                for k in (1,4):
                    text = variants(query,order,wrong)[k]
                    overlap.append([k, int(bool(set(tokens(text)) & set(tokens(body))))])
    with open("pilot.csv","w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["seed","customer","target","retrieved"])
        writer.writerows(pilot)
    overlap = np.array(overlap)
    for k in (1,4):
        print("No shared term",k,1-overlap[overlap[:,0]==k,1].mean())
    h = np.asarray(hits,dtype=float)
    assert np.array_equal(h[:,0,0],h[:,0,1])
    with open("neural-ranks.csv") as f:
        records = list(csv.DictReader(f))
    for j,case in enumerate(["valid","stale"]):
        subset = sorted((r for r in records if r["case"]==case),
                        key=lambda r: tuple(int(r[k]) for k in ("seed","customer","target")))
        for w,name in [(0,"BGE"),(10,"Soft + BGE")]:
            np.testing.assert_array_equal(h[:,w,j],[int(r[name])<=3 for r in subset])
    fig, ax = plt.subplots(figsize=(8,4.3),layout="constrained")
    with open("sweep.csv","w") as f:
        writer = csv.writer(f,lineterminator="\n")
        writer.writerow(["bonus","case","R@3","signed_delta_pp","lower_pp","upper_pp"])
        for j,label,color in [(0,"Valid","#00776e"),(1,"Stale","#b44822")]:
            delta = np.array([interval(100*(h[:,i,j]-h[:,0,j])) for i in range(len(weights))])
            for w,rec,ci in zip(weights,h[:,:,j].mean(0),delta):
                writer.writerow([w,label,round(rec,6),*ci.round(3)])
            ax.plot(weights,delta[:,0],label=label+" reference",color=color,marker=".",lw=2)
            ax.fill_between(weights,delta[:,1],delta[:,2],color=color,alpha=.17)
        ax.axhline(0,color="grey",lw=.7)
        ax.axvline(.25,color="grey",ls=":")
        ax.set(xlabel="Bonus added to BGE cosine similarity",ylabel="Change in Recall@3 (percentage points)")
        ax.set_title("Correct and stale order references",loc="left",weight="bold")
        ax.legend(frameon=False)
        fig.savefig("tradeoff.svg",metadata={"Date":None})


if __name__ == "__main__":
    main()
