# Which ticket did the customer mean?

A controlled study of **neural and hybrid retrieval for enterprise service tickets**. How much does a pretrained encoder help when a customer rephrases a problem? What happens when they quote the wrong order?

[Experiment code](neural.py) · [All 88 results](scores.csv) · [Integration tests](check_neural.py) · [Original baseline](benchmark.py)

## When wording changes

Across 3,240 synthetic targets, BGE retrieved the intended ticket first on **51.1%** of paraphrases, compared with **15.1%** for BM25. For an identical vague request sent about every ticket, all three methods scored 1/18 by construction.

| Query without an order ID | BM25 R@1 | MiniLM R@1 | BGE R@1 |
|---|---:|---:|---:|
| Original wording | 50.1% | 57.3% | 58.8% |
| Manual paraphrase | 15.1% | 49.2% | 51.1% |
| Transposed letters | 17.3% | 27.6% | 30.3% |
| Quoted email noise | 23.1% | 45.5% | 49.4% |
| Vague request | 5.6% | 5.6% | 5.6% |

## When the order reference conflicts with the text

| Method | Correct ID R@1 | Stale ID R@1 | Stale ID R@3 |
|---|---:|---:|---:|
| BGE alone | 58.8% | 58.8% | 94.4% |
| ID + BM25 | 88.9% | 0% | 0% |
| ID + MiniLM | 98.6% | 0% | 0% |
| ID + BGE | 99.0% | 0% | 0% |
| Soft + BGE | 99.0% | 3.0% | 34.8% |

For “My parcel is late again” (seed 17, target 178), BGE ranks the right ticket third. The correct order moves it to first. Quoting SO-10004 instead of SO-10002 pushes it to sixth even with soft fusion.

The fixed +0.25 bonus overwhelms many BGE score differences. It recovers some top-three hits relative to strict matching but performs far worse than ignoring stale IDs. A follow-up study could calibrate the bonus per encoder on separate customers and measure how often conflicting cases should go to human review.

## Reproduce the neural experiment

From the cloned repository root, using Python 3.12 in a fresh virtual environment:

```bash
cd ticket-retrieval
python -m pip install -r requirements-neural.txt
export OPENBLAS_NUM_THREADS=1
python benchmark.py
python neural.py
python -m unittest -v test_benchmark check_neural
```

The first neural run requires Hugging Face access or cached models. For offline use, set MODEL_ROOT to a directory containing all-MiniLM-L6-v2 and bge-small-en-v1.5 subdirectories with the corresponding tokenizer, configuration and safetensors weights. The reported runs used local downloads on CPU. Model revisions are in [neural.py](neural.py). The script writes per-query ranks to neural-ranks.csv and regenerates scores.csv. Two CPU runs produced identical summary files. Floating-point differences across platforms can affect close rankings.

### Design and controls

- Three seeds × 1,080 targets × eight paired conditions = 25,920 query instances per method. Eleven methods share the same 18 candidates per customer. Repeated templates and variants are correlated observations.
- Four reference conditions keep the text fixed. A valid ID, no ID, a stale ID or two distinct IDs are supplied. Conflicting IDs trigger text-only fallback. Four additional wording tests omit IDs. One manually written paraphrase per issue, deterministic letter swaps, a single vague prompt and a fixed quoted footer make these stress tests narrow.
- Hugging Face AutoTokenizer and AutoModel run frozen PyTorch inference. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) uses masked mean pooling. [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) uses the first token without a query prefix. Both use L2 normalization and exhaustive cosine ranking. Duplicate strings are encoded once. No fine-tuning, generation or live ERP writes.
- Tests compare all six original methods against the original per-query ranks for the three shared conditions and verify text-only invariance across reference conditions. The neural run omits the original “Re:” marker to avoid revealing whether an ID was present.
- Exact-ID priority guarantees the top-three outcome because each order has exactly three tickets. The 99.0% figure applies only to correct IDs in this synthetic design. Real-world accuracy remains unknown.

---

## Original experiment · six baselines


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

For external validation, use independently annotated threads, split by customer and time, and tune the bonus on validation customers only. Measure incorrect automatic links at a fixed review rate before allowing any ERP write.
