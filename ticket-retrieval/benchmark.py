"""Paired order-reference interventions for customer-scoped ticket retrieval."""
import csv
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

# Two archive phrasings and a separate follow-up for each issue.
ISSUES = [
    ("duplicate card charge", "card payment taken twice", "Why did you charge me twice?"),
    ("refund still pending", "card refund delayed", "Still waiting for my money back"),
    ("missing invoice copy", "invoice PDF unavailable", "Can you resend the invoice?"),
    ("incorrect invoice address", "billing address correction", "Please fix the address on my bill"),
    ("delivery delayed in transit", "parcel delivery overdue", "My parcel is late again"),
    ("parcel damaged on arrival", "broken item after delivery", "It arrived broken"),
    ("return label unavailable", "missing return shipping label", "I need a label to send it back"),
    ("wrong item shipped", "incorrect product delivered", "You sent the wrong product"),
]
ORDER = re.compile(r'\bSO[- ]?(\d{5})\b', re.I)
METHODS = ["BM25", "LSA", "ID only", "ID + BM25", "ID + LSA", "Soft + LSA"]


def extract(text):
    ids = set(ORDER.findall(text))
    return next(iter(ids)) if len(ids) == 1 else None


def generate(seed, customers=60):
    rng = random.Random(seed)
    rows = []
    for customer in range(customers):
        orders = [str(10000 + customer * 6 + j) for j in range(6)]
        for order in orders:
            for issue in rng.sample(ISSUES, 3):
                item = rng.choice(["monitor", "keyboard", "printer", "scanner"])
                body = f"{item} {rng.choice(issue[:2])}"
                query = f"{issue[2]} ({item})" if rng.random() < .5 else issue[2]
                wrong = rng.choice([x for x in orders if x != order])
                rows.append((customer, order, body, query, wrong))
    rng.shuffle(rows)  # common tie-breaking order independent of relevance
    return rows


def tokens(text):
    return re.findall(r'\w+', text.lower())


def bm25(docs):
    bags = [Counter(tokens(x)) for x in docs]
    lengths = np.array([sum(x.values()) for x in bags])
    norm = 1.2 * (.25 + .75 * lengths / lengths.mean())
    weights = {}
    for term in set().union(*bags):
        tf = np.array([bag[term] for bag in bags])
        df = np.count_nonzero(tf)
        weights[term] = np.log1p((len(bags)-df+.5)/(df+.5)) * tf * 2.2/(tf+norm)

    def score(query):
        return sum((weights[t] for t in sorted(set(tokens(query))) if t in weights),
                   np.zeros(len(docs)))
    return score


def vectors(bodies, queries):
    tfidf = TfidfVectorizer()
    X = tfidf.fit_transform(bodies)
    model = TruncatedSVD(12, random_state=42).fit(X)
    return normalize(model.transform(X)), normalize(model.transform(tfidf.transform(queries)))


def rank(scores, target):
    return 1 + int((scores > scores[target]).sum()) + int(
        (scores[:target] == scores[target]).sum())


def experiment(seed, customers=60):
    rows = generate(seed, customers)
    clients, orders, bodies, queries, wrong = map(np.array, zip(*rows))
    docs, followups = vectors(bodies, queries)
    for client in range(customers):
        pool = np.flatnonzero(clients == client)
        lexical = bm25(bodies[pool])
        for target, i in enumerate(pool):
            for case, ref in [('valid', orders[i]), ('missing', ''), ('stale', wrong[i])]:
                mail = queries[i] + (f" Re: SO-{ref}" if ref else "")
                key = extract(mail)
                match = (orders[pool] == key).astype(float)
                sparse = lexical(ORDER.sub('', mail))
                dense = np.round(docs[pool] @ followups[i], 10)
                # Primary sort by exact match, then by text similarity.
                scores = [sparse, dense, match, sparse + (1+sparse.max())*match,
                          dense + 3*match, dense + .25*match]
                yield [seed, client, i, case, mail, orders[i], bodies[i],
                       *[rank(s, target) for s in scores]]


def metrics(ranks):
    a = np.asarray(ranks)
    return [*(np.mean(a <= k) for k in (1, 3, 5)), np.mean(1/a)]


if __name__ == "__main__":
    rows = [row for seed in (17, 42, 91) for row in experiment(seed)]
    with Path("ranks.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "customer", "target", "case", "email", "order",
                         "ticket", *METHODS])
        writer.writerows(rows)
    for case in ("valid", "missing", "stale"):
        for j, name in enumerate(METHODS):
            values = metrics([r[7+j] for r in rows if r[3] == case])
            print(f"| {case} | {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
