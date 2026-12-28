# Which ticket did the customer mean?

A controlled study of **neural and hybrid retrieval for enterprise service tickets**. How much does a pretrained encoder help when a customer rephrases a problem? What happens when they quote the wrong order?

[Experiment code](neural.py) · [All 88 results](scores.csv) · [Integration tests](check_neural.py) · [Original baseline](benchmark.py)

[Weight sweep](sweep.csv) · [Billing pilot](billing.py) · [Reproduction instructions](#reproduce-the-neural-experiment)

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

The fixed +0.25 bonus overwhelms many BGE score differences. It recovers some top-three hits relative to strict matching but performs far worse than ignoring stale IDs. The sweep below checks 21 weights. A follow-up study could calibrate the bonus per encoder on separate customers and measure how often conflicting cases should go to human review.

## How much lexical overlap is there?

[generate() in benchmark.py](benchmark.py) uses Python's seeded random generator (17, 42, 91). For each of six orders per customer, sample three distinct issues from eight. Pick one of two archive phrases per issue and prepend one of four products. Use a separate follow-up template per issue, appending the product with probability 0.5. Shuffle once per seed for tie breaking. [variants() in neural.py](neural.py) substitutes one hand-written rewrite per issue, preserving the product suffix. No model generated these rewrites.

For example, “scanner delivery delayed in transit” is paired with “The shipment has missed its promised date” for seed 17, target 178. **46.8%** of rewrites share zero tokens with their target, versus **9.3%** of original queries. This stresses vocabulary mismatch and disadvantages lexical retrieval. The observed gap may not hold on real technician notes.

The BM25 implementation lowercases text and extracts Python regex `\w+` tokens, keeping numbers and stop words. It uses no stemming, deduplicates query terms and computes IDF and average length within each 18-ticket pool. We fixed k1 = 1.2 and b = 0.75 without tuning. Both dense models and BM25 exclude order references from text scoring.

[Overlap analysis](overlap.py) · [Stratified results](overlap.csv)

| Paraphrase vs target | n | BM25 R@1 | BGE R@1 | Difference, pp (95% CI) |
|---|---:|---:|---:|---:|
| No common token | 1,517 | 5.2% | 33.8% | +28.5 [26.6, 30.5] |
| At least one common token | 1,723 | 23.7% | 66.3% | +42.6 [40.2, 44.8] |
| All paraphrases | 3,240 | 15.1% | 51.1% | +36.0 [34.6, 37.4] |

BM25 can rank a zero-overlap target first if all candidates tie at zero. The BGE advantage persists within both strata, but the shared term can be a product name. This descriptive split does not isolate a causal effect of semantics. The intervals use the paired customer bootstrap below, recomputing each stratum's denominator per draw.

## How much should a matching ID count?

![BGE Recall@3 changes for valid and stale references](tradeoff.svg)

[Full sweep and intervals](sweep.csv) · [Analysis code](sensitivity.py)

Add 0 to 0.50 in steps of 0.025 to BGE cosine for tickets with the quoted order. Each point compares the same 3,240 targets against zero bonus. Positive changes are gains. The stale reference is another valid order for that customer, with no time model.

| Bonus | Valid R@3 | Stale R@3 | Valid change in pp (95% CI) | Stale change in pp (95% CI) |
|---|---:|---:|---:|---:|
| 0 | 94.44% | 94.44% | 0 | 0 |
| 0.025 | 98.55% | 93.12% | +4.11 [3.46, 4.75] | −1.33 [−1.76, −0.93] |
| 0.100 | 100% | 87.81% | +5.56 [4.88, 6.27] | −6.64 [−7.41, −5.86] |
| 0.250 | 100% | 34.85% | +5.56 [4.88, 6.27] | −59.60 [−61.20, −57.96] |

The valid curve saturates at 0.10 on this grid. Increasing the bonus further only hurts the stale condition. Choosing a deployment weight would require separate validation customers and estimates of reference reliability and error costs.

Bands show pointwise percentile intervals for paired changes, using 5,000 customer-cluster bootstrap replicates (seed 2027). Resample 60 customers with replacement within each of three archives, keeping each customer's 18 targets and all paired scores together. These intervals capture variation across simulated customers conditional on these templates and archives. They do not account for template choice, multiple comparisons or transfer to real data. The eight variants are repeated measures.

## Can a language model cite the right billing evidence?

[Extraction script](billing.py) · [Top-1 assignments](pilot.csv) · [Raw responses and labels](predictions.csv)

Take all 18 tickets for customers 0–3 in each archive (12 customer clusters, 216 tickets). Use the original follow-up without an ID and BGE alone. After ranking, append two synthetic lines to each ticket, an initial estimate and an approved charge in random order. Minutes and codes always differ within a ticket. The random seed is 10000 × archive seed + target index. These invented fields are independent of the issue and hidden from retrieval.

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) receives a single selected note and returns minutes, a service code and a numbered evidence line. Use greedy CPU decoding in BF16 with a 16-token limit. The note is the only varying prompt input, so cache one output per ticket and look it up under both assignments. For each prompt the same 216 generations support both arms. Use the seed and ticket index with `billing.note` to inspect the cited text.

### Prompt sensitivity

The [first run](example_predictions.csv) gave a literal formatting example, `35|AX|2`. The model repeated it on 204 of 216 notes. Although 213 responses parsed, only 3 retrieved and 4 verified cases had both fields correct. Requiring the correct ticket and line as well left **1/216** and **2/216**. These scores mostly reflect prompt copying.

For a second, exploratory run, I removed the worked example and reworded the instructions to describe the three fields. I kept the inputs, checkpoint, decoding and strict parser fixed. Since the revision followed inspection of the same notes, this is a diagnostic comparison with no held-out prompt selection.

| Input | Correct ticket | Both fields correct | Fields + ticket + line correct |
|---|---:|---:|---:|
| Top BGE result | 126/216 | 3/216 | 3/216 |
| Verified ticket | 216/216 | 6/216 | 5/216 |

The parser accepted 11 of 216 distinct note responses. Of the 213 pipeline failures, 90 had the wrong ticket and 123 failed despite the right ticket.

A [template-specific regex control](control.py) correctly extracted the approved values and line on all 216 verified notes and achieved 126/216 grounded matches with retrieval. This checks scoring on the fixed template. Only 11 Qwen outputs passed the second format check, so the small observed gap cannot quantify retrieval’s contribution to billing errors on real notes. Some responses include extra rows or reversed fields. Format compliance and field correctness need separate evaluation.

Field accuracy requires both values to match the target. Grounded accuracy additionally requires the right ticket and the exact approved line. Unparseable outputs fail both. A correct line number on the wrong ticket earns no grounded credit. The verified arm measures performance given the right note. The paired gap describes this pipeline on these examples, with no claim of generalisation. Explicit labels, a closed code list and only two lines make this a small extraction test. It cannot establish readiness for invoicing.

### Does valid JSON imply correct evidence?

[Decoding script](json_probe.py) · [Paired outputs](json_results.csv) · [Longer free run](json_extended.csv) · [Scoring](score_json.py)

For a CPU-only diagnostic with the same Qwen checkpoint, take the first two verified tickets per customer in pilot.csv (24 total). Both decoding modes receive the same new JSON prompt. No retrieval is involved. A prefix tree permits every compact JSON combination of the 18 possible durations, four codes and two line numbers (144 records). It never sees which answer is correct. This constrains both syntax and the domain of values. It cannot establish the effect of syntax alone.

| Mode | Token cap | Typed JSON | Both values correct | Both values and citation correct |
|---|---:|---:|---:|---:|
| Free | 24 | 0 | 0 | 0 |
| Constrained | 24 | 24 | 21 | 9 |
| Free, strict | 64 | 0 | 0 | 0 |
| Free, outer fences stripped | 64 | 24 | 23 | 8 |

All counts are out of 24. The 24-token limit truncated verbose free responses. After inspecting those outputs, I increased the free budget to 64 and separately stripped only complete outer Markdown code fences. The type check requires exactly the three named keys and appropriate types. A wrong line number may still pass it. Under constraints, 12 responses with the correct fields cited the wrong line. This exploratory audit tests one pipeline on a small reused subset. It does not estimate the capabilities of larger models.

Run after the billing study:

```bash
python json_probe.py
python json_probe.py --extended
python score_json.py
```

### Run the extended study

After running the neural experiment below, from the same directory:

```bash
python -m pip install -r requirements-study.txt
python overlap.py
python sensitivity.py
python billing.py --example
python billing.py
python audit.py
python control.py
```

The study adds Matplotlib and downloads Qwen weights (about 1 GB) on first use. For offline use add a Qwen2.5-0.5B-Instruct folder under MODEL_ROOT. Exact revisions used:

| Hugging Face checkpoint | Revision |
|---|---|
| sentence-transformers/all-MiniLM-L6-v2 | `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` |
| BAAI/bge-small-en-v1.5 | `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` |
| Qwen/Qwen2.5-0.5B-Instruct | `7ae557604adf67be50417f59c2c2f167def9a775` |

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
- Hugging Face AutoTokenizer and AutoModel run frozen PyTorch inference. [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) uses masked mean pooling. [BGE](https://huggingface.co/BAAI/bge-small-en-v1.5) uses the first token without a query prefix. Both use L2 normalization and exhaustive cosine ranking. Duplicate strings are encoded once. The retrieval stage uses no fine-tuning or generation. The separate billing pilot has no live ERP connection.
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
