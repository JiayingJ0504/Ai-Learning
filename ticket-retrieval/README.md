# Which ticket did the customer mean?

An offline experiment in linking follow-up emails to service tickets using order references and text. All records are synthetic.

> “My parcel is late again Re: SO-10002”

For customer 0 in seed 17, the intended ticket is “scanner delivery delayed in transit” (row ID 178). BM25 ranks it eighth and latent semantic analysis (LSA) sixth. Prioritizing the matching order moves it to first place with either method. What happens if the customer replies on an old thread?

## Main finding

On 3,240 paired targets, giving a correct order reference priority raised LSA Recall@1 from **41.5% to 88.9%**. With a stale reference, strict priority pushed every target out of the top three. A smaller bonus preserved **77.3% Recall@3** in that condition, at a cost of 9.6 percentage points with correct references.

BM25 alone beat LSA at rank one. Both strict hybrids reached 88.9% to three decimals with valid references. The strongest signal here is the structured field. This experiment provides little evidence for preferring a more complex text encoder.

## Reproduce

Tested with Python 3.12 on Linux. After installing dependencies, the benchmark runs locally on CPU without model downloads or API keys.

```bash
git clone https://github.com/JiayingJ0504/Ai-Learning.git
cd Ai-Learning/ticket-retrieval
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
OPENBLAS_NUM_THREADS=1 python benchmark.py
```

The script prints the table below and writes **ranks.csv** with the email, intended order, target text and six ranks. Filter by seed and target to inspect all three versions of an email. To reconstruct candidates, call `generate(seed)` and keep rows matching the customer. Target IDs index the shuffled corpus within each seed.

## Protocol

- Each seed (17, 42, 91) creates 60 customers × 6 orders × 3 tickets. The customer is assumed known. Every method searches the same 18 tickets. Each order has three distinct issues drawn from eight types. Issues can recur across orders.
- Each ticket produces one follow-up using a separate wording template. A coin flip determines whether it mentions the product. We keep the wording fixed and supply the correct order, omit it, or insert a different existing order belonging to the same customer. This yields 9,720 evaluations per method. These conditions are paired, so we report them separately.
- A regular expression extracts a unique five-digit sales order reference. Multiple distinct matches trigger fallback. Text scores exclude the reference. BM25 uses customer-local statistics (k1 = 1.2, b = 0.75). LSA fits TF-IDF and a 12-dimensional truncated SVD on archive bodies only, then ranks by cosine similarity. This is a corpus-trained vector baseline, with no pretrained encoder or LLM.
- **ID only** breaks ties by shuffled archive order. **ID + text** ranks matching tickets first, then sorts each group by text score. **Soft + LSA** adds 0.25 to cosine for matches, an illustrative fixed bonus. All methods use the same archive order for ties.
- One originating ticket counts as relevant. Recall@k is the fraction with target rank ≤ k. MRR averages reciprocal ranks. Results pool all seeds within each condition.

## Results

| Reference | Method | Recall@1 | Recall@3 | Recall@5 | MRR |
|---|---|---:|---:|---:|---:|
| valid | BM25 | 0.501 | 0.799 | 0.890 | 0.667 |
| valid | LSA | 0.415 | 0.801 | 0.896 | 0.616 |
| valid | ID only | 0.333 | 1.000 | 1.000 | 0.611 |
| valid | ID + BM25 | 0.889 | 1.000 | 1.000 | 0.938 |
| valid | ID + LSA | 0.889 | 1.000 | 1.000 | 0.934 |
| valid | Soft + LSA | 0.819 | 0.904 | 0.955 | 0.873 |
| missing | BM25 | 0.501 | 0.799 | 0.890 | 0.667 |
| missing | LSA | 0.415 | 0.801 | 0.896 | 0.616 |
| missing | ID only | 0.056 | 0.167 | 0.278 | 0.194 |
| missing | ID + BM25 | 0.501 | 0.799 | 0.890 | 0.667 |
| missing | ID + LSA | 0.415 | 0.801 | 0.896 | 0.616 |
| missing | Soft + LSA | 0.415 | 0.801 | 0.896 | 0.616 |
| stale | BM25 | 0.501 | 0.799 | 0.890 | 0.667 |
| stale | LSA | 0.415 | 0.801 | 0.896 | 0.616 |
| stale | ID only | 0.000 | 0.000 | 0.136 | 0.111 |
| stale | ID + BM25 | 0.000 | 0.000 | 0.740 | 0.209 |
| stale | ID + LSA | 0.000 | 0.000 | 0.726 | 0.203 |
| stale | Soft + LSA | 0.293 | 0.773 | 0.872 | 0.540 |

## Interpretation and limits

Exactly three tickets share an order. Strict priority therefore guarantees Recall@3 of 1 for a valid reference and 0 for a stale one. Rank one tests whether text separates those three tickets. Missing references provide a check that both hybrids fall back to their text baselines.

The generator knows the origin even when two emails are indistinguishable to an agent. This can penalize plausible alternatives. Repeated templates, fixed order sizes and a small vocabulary also limit generalization. The three seeds vary the archive composition while reusing the same language. There is no live ERP integration.

For a next experiment, use independently annotated threads, split by customer and time, compare a pretrained sentence encoder, and tune the bonus on validation customers only. Measure incorrect automatic links at a fixed review rate before allowing any ERP write.
