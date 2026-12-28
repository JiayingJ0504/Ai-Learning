"""Run paired retrieval interventions using two frozen Hugging Face encoders."""
import csv
import os
import re
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from benchmark import ISSUES, METHODS, ORDER, bm25, extract, generate, metrics, rank, vectors

MODELS = {
    "MiniLM": ("sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"),
    "BGE": ("BAAI/bge-small-en-v1.5", "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"),
}
NAMES = METHODS + ["MiniLM", "BGE", "ID + MiniLM", "ID + BGE", "Soft + BGE"]
CASES = ("valid", "missing", "stale", "multiple", "paraphrase", "typo", "vague", "noise")
REWRITE = dict(zip([x[2] for x in ISSUES], [
    "My bank statement shows two identical debits",
    "When will the reversal reach my account?",
    "I need another copy of the bill",
    "The street on my receipt needs changing",
    "The shipment has missed its promised date",
    "The goods were smashed when I opened the box",
    "Where is the prepaid postage slip for sending this back?",
    "What arrived is different from what I ordered",
], strict=True))


def variants(query, order, wrong):
    base, _, item = query.partition(" (")
    suffix = " (" + item if item else ""
    typo = re.sub(r"[A-Za-z]{4,}", lambda m: m[0][:1] + m[0][2] + m[0][1] + m[0][3:], base)
    return [query + " SO-" + order, query, query + " SO-" + wrong,
            query + " SO-" + order + " SO-" + wrong, REWRITE[base] + suffix,
            typo + suffix, "Can you check this for me?",
            query + " Best regards, Alex. Previous message: Please check my invoice and delivery address."]


def pool(hidden, mask, name):
    if name == "BGE":
        return hidden[:, 0]
    weights = mask.unsqueeze(-1)
    return (hidden * weights).sum(1) / weights.sum(1).clamp_min(1)


@torch.inference_mode()
def encode(name, bodies, queries):
    repo, revision = MODELS[name]
    if "MODEL_ROOT" in os.environ:
        repo = str(Path(os.environ["MODEL_ROOT"]) / repo.split("/")[-1])
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    model = AutoModel.from_pretrained(repo, revision=revision, use_safetensors=True).eval()

    def transform(strings):
        unique, indices = np.unique(strings, return_inverse=True)
        batches = []
        for start in range(0, len(unique), 32):
            inputs = tokenizer(unique[start:start+32].tolist(), padding=True,
                               truncation=True, max_length=256, return_tensors="pt")
            hidden = model(**inputs).last_hidden_state
            out = pool(hidden, inputs.attention_mask, name)
            batches.append(torch.nn.functional.normalize(out, dim=1).numpy())
        return np.concatenate(batches)[indices].astype(np.float64)

    return transform(bodies), transform(queries)


def evaluate(seed, rows, embeddings):
    clients, orders, bodies, queries, wrong = map(np.array, zip(*rows))
    emails = [mail for row in rows for mail in variants(row[3], row[1], row[4])]
    texts = [ORDER.sub("", mail).strip() for mail in emails]
    representations = [vectors(bodies, texts), *embeddings]
    for client in np.unique(clients):
        ids = np.flatnonzero(clients == client)
        lexical = bm25(bodies[ids])
        for target, i in enumerate(ids):
            for j, case in enumerate(CASES):
                k = len(CASES)*i + j
                key = extract(emails[k])
                match = (orders[ids] == key).astype(float)
                sparse = lexical(texts[k])
                lsa, mini, bge = [np.round(d[ids] @ q[k], 10) for d, q in representations]
                scores = [sparse, lsa, match, sparse + (1+sparse.max())*match,
                          lsa + 3*match, lsa + .25*match, mini, bge,
                          mini + 3*match, bge + 3*match, bge + .25*match]
                yield [seed, client, i, case, emails[k], orders[i], bodies[i],
                       *[rank(s, target) for s in scores]]


def main():
    torch.set_num_threads(2)
    corpora = {s: generate(s) for s in (17, 42, 91)}
    rows = sum(corpora.values(), [])
    texts = [ORDER.sub("", mail).strip() for _, o, _, q, w in rows for mail in variants(q, o, w)]
    encoded = [encode(name, [r[2] for r in rows], texts) for name in MODELS]
    results = []
    start = 0
    for seed, corpus in corpora.items():
        end = start + len(corpus)
        subset = [(d[start:end], q[start*len(CASES):end*len(CASES)]) for d, q in encoded]
        results.extend(evaluate(seed, corpus, subset))
        start = end
    with open("neural-ranks.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "customer", "target", "case", "email", "order", "ticket", *NAMES])
        writer.writerows(results)
    with open("scores.csv", "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["case", "method", "n", "R@1", "R@3", "R@5", "MRR"])
        for case in CASES:
            for j, name in enumerate(NAMES):
                ranks = [r[7+j] for r in results if r[3] == case]
                writer.writerow([case, name, len(ranks), *[f"{x:.6f}" for x in metrics(ranks)]])


if __name__ == "__main__":
    main()
