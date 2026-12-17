# Fin-Investigator: an intelligent multi-document investigation system for financial filings

**Technical report — NLP Examination WS 2026**
Author: Mehatab · Repository: https://github.com/Mehatab1/NLP-fin-investigator

All numbers in this report were produced by the scripts in `evaluation/` and `experiments/`;
raw outputs are stored in `evaluation/results/` and `experiments/results/`.

---

## 1. Problem and scope
Financial information about a company is spread over many heterogeneous documents:
quarterly press releases, annual XBRL data, lists of subsidiaries and third-party notes.
The same figure appears in several places, sometimes rounded, restated, reported for a
different period or on a different accounting basis, and sometimes simply wrong.
An analyst needs a tool that finds the relevant pieces, connects them, flags real
conflicts without raising false alarms, and states clearly what is supported, inferred,
contradictory or missing.

**Domain:** financial intelligence. **Corpus:** 8 US companies (Apple, Microsoft,
NVIDIA, AMD, Intel, Qualcomm, Walmart, Target), filings 2021–2024.

## 2. Data
| Type | Format | Count |
|---|---|---|
| Earnings press releases (8-K Ex. 99.1) | HTML 105, PDF 8, TXT 8 | 121 |
| Lists of subsidiaries (10-K Ex. 21) | HTML | 29 |
| Annual XBRL facts (one file per company and fiscal year) | JSON | 32 |
| Synthetic analyst notes with planted errors | DOCX | 8 |
| Risk Factors sections (10-K Item 1A), added after the audit (section 12.3) | TXT | 15 |
| **Total** | **5 formats** | **205** |

Source: SEC EDGAR (public US government records, downloaded with the SEC fair-access
rules). The PDF and TXT files are conversions of real releases (they replace the HTML
originals, so they are not duplicates). The analyst notes are synthetic, labelled as such,
and contain 7 planted cases (4 genuine contradictions, 3 differences that are *not*
contradictions). Full provenance, preprocessing and limitations: docs/DATASET.md.

Before the risk-factor sections were added (section 12.3), de-duplication left **188 indexed
documents** → 2,960 chunks, 5,387 relations; that full ingestion took 110 s on the A6000 server.
The current corpus, counted from `data/manifest.csv` and the SQLite database: 205 manifest files
+ 6 duplicate test files = 211 ingested; 3 exact and 5 near duplicates are skipped, leaving
**203 indexed documents**, **4,183 chunks** and **5,958 relations** (counts in docs/DATASET.md).

## 3. Architecture

```
          ┌──────────────── INGESTION (A) ────────────────┐
 files ──►│ parse (5 formats) → clean → SHA-256 / MinHash │──► SQLite (documents, chunks, entities, relations)
          │ → metadata → classify → chunk → NER/relations │──► BM25 index (from scratch)
          └───────────────────────────────────────────────┘──► FAISS (e5 vectors)    ──► entity graph
                                     │
 question ──► intent classifier (C) ──► router (B) ──► BM25 | dense | hybrid RRF | temporal | graph
                    │ multi_hop                               │
                    ▼                                         ▼
              decomposer (D) ──► one retrieval per sub-question ──► evidence (round-robin)
                                                              │
                     fact extraction ──► contradiction analysis (E) ──► inferences, missing info
                                                              │
                     local LLM (Qwen2.5-7B) writes a cited answer
                                                              │
                     verifier (F): NLI + numeric grounding + fact matching
                       accept │ retrieve more & regenerate │ abstain
                                                              ▼
       answer + SUPPORTED FACTS | CONFLICTS | INFERENCES | MISSING | UNCERTAINTY (+ sources)
```

**Design principle.** The LLM is used only to phrase the answer. Facts, contradictions and
inferences are computed by deterministic, inspectable code, and the generated text is
verified afterwards. This keeps the system explainable and makes each component
measurable on its own.

**Storage choice.** SQLite + a pickled BM25 index + FAISS + NetworkX: no servers, a few
hundred MB, reproducible on any machine. A vector database or graph database would add
operations work without benefit at this scale.

## 4. Document processing (requirement A)
* **Parsing:** BeautifulSoup (HTML, table rows kept as "cell | cell"), PyMuPDF (PDF),
  python-docx (DOCX), plain text, and JSON → one sentence per XBRL metric naming the
  company's own fiscal-year label (e.g. Target's year ending 3 Feb 2024 is "fiscal 2023").
* **Preprocessing decisions:** no lower-casing, stemming or stop-word removal in stored
  text (transformers expect natural text; exact numbers and terms must survive);
  normalisation only inside BM25; removal of repeated legal disclaimers; 200-word
  chunks with 40-word overlap (G2).
* **Duplicates:** SHA-256 on normalised text (exact); MinHash with 128 universal hash
  functions on 5-word shingles, threshold 0.8 (near). Test files: **3/3 exact copies** and
  **3/3 edited copies** (estimated similarity 0.93–0.99) detected; two real Apple
  Exhibit-21 lists of consecutive years were also flagged (0.91, 0.93) — correct, since
  they are nearly identical.
* **Classification:** TF-IDF + logistic regression over 4 document types; 5-fold
  cross-validated macro-F1 = 1.00. The task is easy because types differ strongly; we do
  not claim more.
* **NER and relations:** spaCy + financial regular expressions; rule-based relations
  (HAS_EXECUTIVE with role, SUBSIDIARY_OF, INCORPORATED_IN, ACQUIRED with status,
  MENTIONS). Example extractions: NVDA→Jensen Huang (CEO, 17 releases), AMD→Xilinx
  (completed), NVDA→Arm (terminated), MSFT→Activision Blizzard (completed).
* **Incremental addition:** one code path (`add_document`) used both for the initial
  build and for uploads; BM25 stores raw counts (IDF computed at query time), FAISS
  `add_with_ids`, SQLite inserts.

## 5. Retrieval (requirement B) and transformer components (requirement C)

### 5.1 Retrieval approaches
1. **BM25, implemented from scratch** (`finvest/retrieval/bm25.py`):
   score(D,Q) = Σ IDF(q)·f(q,D)(k1+1) / (f(q,D) + k1(1−b+b|D|/avgdl)),
   IDF(q) = ln((N−n(q)+0.5)/(n(q)+0.5)+1), k1 = 1.5, b = 0.75. k1 saturates repeated
   terms, b normalises for length, IDF rewards rare terms. A unit test checks the
   implementation against a hand computation of the formula.
2. **Dense:** e5-small-v2 embeddings (chosen in G4 over all-MiniLM-L6-v2 and bge-small), cosine similarity in FAISS `IndexFlatIP`.
3. **Hybrid:** weighted Reciprocal Rank Fusion, RRF(d) = Σ w_r/(60 + rank_r(d)).
4. **Temporal:** query years/quarters → filter on chunk fiscal year or filing year.
5. **Graph:** relation edges of the companies/people in the query → chunks holding the
   evidence sentence, fused with hybrid results.
6. **Adaptive router:** intent → weights/strategy (exact → BM25-heavy, semantic →
   dense-heavy, temporal → filter, relationship → graph, multi_hop → decomposition).
   BM25 queries are expanded with official company names and metric synonyms.

### 5.2 Fine-tuned intent classifier
DeBERTa-v3-small (≈44 M backbone parameters) with a linear classification head, full
fine-tuning (AdamW, lr 3·10⁻⁵, batch 16, 4 epochs, warm-up + linear decay, cross-entropy).
Rationale: self-attention captures word-order cues ("compare A and B", "who is the CEO of"),
the small model trains in < 1 minute, and full fine-tuning makes parameter-efficient methods
unnecessary. Training data: 892 template-generated queries; validation: 281 queries from
*held-out templates*.

| Intent classifier | Validation (unseen templates) acc / macro-F1 | **Test queries** (70, hand-written) acc / macro-F1 |
|---|---|---|
| Rule-based router | 0.669 / 0.678 | **0.700 / 0.614** |
| TF-IDF (word+char n-grams) + LR | 0.833 / 0.855 | 0.614 / 0.511 |
| **DeBERTa-v3-small, fine-tuned** | **1.000 / 1.000** | 0.600 / 0.479 |

*Correction (§15): three test queries (R01, R11, U02) occur verbatim in the intent training data. Without
them the test accuracies are 0.687 (rule-based), 0.597 (TF-IDF) and 0.582 (DeBERTa).
The leak was then removed and the model retrained (§15): DeBERTa scores 1.000 on validation, 0.586 on the 70 test
queries and 0.567 without R01, R11 and U02.*

The fine-tuned model is best on the template distribution but **does not generalise** to
the hand-written test questions, where the simple rules are better. Two causes: (1) the
template data lacks the diversity of real questions (distribution shift), and (2) the
intents overlap — "Where is 'LinkedIn Ireland Unlimited Company' incorporated?" is both
*exact* and *relationship*; most "errors" are such boundary cases (exact↔relationship 7,
semantic↔temporal 7). Because neighbouring intents route to similar strategies, the
retrieval cost of these errors is small (§8.2).

### 5.3 Other transformer tasks
* **NLI / contradiction detection:** cross-encoder nli-deberta-v3-small (premise and
  hypothesis attend to each other) — used by the verifier and as a second opinion on
  contradictions.
* **Semantic similarity:** e5-small-v2 bi-encoder (retrieval; pre-selection of statement pairs).
* **NER / relation extraction** as in §4.

## 6. Investigation, contradictions and verification (requirements D, E, F)
* **Decomposition (D):** rules split a question per company, per year, per source type
  (official vs analyst notes) and per clause; each sub-question gets its own retrieval;
  context is filled round-robin so every sub-question contributes. **Inferences** — numbers
  stated in no single document, such as "Intel revenue was higher than AMD's by $31.55
  billion" or "+15.7 % from FY2023 to FY2024" — are computed from facts of different
  documents and shown with both sources.
* **Contradictions (E):** facts = (company, metric, fiscal year, quarter, scope, GAAP basis,
  value). A pair is a **genuine contradiction** only if everything but the value matches and
  the values differ by > 2 %; otherwise it is an **entity, period, scope or terminology
  difference**. Handled explicitly: company-specific fiscal-year naming (Target), stock
  splits (per-share values), GAAP vs non-GAAP, quarter vs full year. NLI adds a
  contradiction probability for the two source sentences.
* **Verification (F):** each generated sentence is checked by (1) NLI entailment against its
  cited passages, (2) numeric grounding (all numbers must appear, allowing unit scaling and
  rounding), (3) structured fact matching. Supported ⇔ numbers grounded ∧ no fact mismatch ∧
  (entailment ≥ 0.5 ∨ fact match). If fewer than 50 % of claims are supported (or one is
  contradicted), the unsupported claims are used as new queries, the answer is regenerated
  once, and otherwise the system **abstains**, returning only verified statements.
  Missing information is reported per sub-question (e.g. "No revenue figure for AMD for
  fiscal 2023 was found").

## 7. Resource-constrained optimisation (requirement G)
All configuration choices were made on the **development set** (30 queries); test-set
numbers are shown only for transparency. Files: `experiments/results/`.

**G1 – Generator model size and G7 – generation latency** (dev set, 6 passages):

| Model | Dev accuracy | Claim support | Median latency | Tokens/s | Peak GPU memory |
|---|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0.167 | 0.167 | 0.30 s | 74.5 | 3.4 GB |
| Qwen2.5-1.5B-Instruct | 0.567 | 0.567 | 0.44 s | 56.0 | 5.4 GB |
| **Qwen2.5-7B-Instruct** | **1.000** | **0.967** | 0.89 s | 28.2 | 17.0 GB |

The small models mostly *abstained* although the answer was in passage [1]. The 7B model
doubles latency but is the only one that reliably uses the evidence; it fits the 48 GB GPU
with room to spare → **selected**. (An earlier run of the same experiment, before the
retrieval fixes, gave 0.10 / 0.33 / 0.80 with the same ranking.)

**G6 – Context length** (7B, dev set):

| Passages in prompt | Accuracy | Mean prompt tokens | Median latency |
|---|---|---|---|
| 3 | 1.000 | 1,286 | 0.78 s |
| 6 | 1.000 | 1,946 | 0.89 s |
| 10 | 1.000 | 1,946 | 0.89 s |

Single-fact dev questions need only 3 passages (12 % faster). 10 = 6 because a single
question retrieves only k = 5 passages. **6 is kept** because multi-hop questions need room
for at least two sub-questions; this choice is a judgement beyond the dev measurements.

**G2 – Chunk size and G4 – embedding model** (separate indexes, no NLP step; relevance =
chunk of a query company containing an answer key, recomputed for every chunking):

| Variant | Chunks | Build | Dense nDCG@10 dev / test | Hybrid MRR dev | Hybrid nDCG@10 dev / test | Hybrid ms/query |
|---|---|---|---|---|---|---|
| 100 words, MiniLM | 5,872 | 22.6 s | 0.285 / 0.303 | 0.883 | 0.366 / 0.442 | 5.4 |
| 200 words, MiniLM | 2,960 | 21.5 s | 0.278 / 0.307 | 0.840 | 0.383 / 0.479 | 4.7 |
| 400 words, MiniLM | 1,528 | 20.9 s | 0.312 / 0.346 | 0.840 | 0.389 / 0.518 | 4.2 |
| 200 words, bge-small-en-v1.5 | 2,960 | 26.3 s | 0.386 / 0.420 | 0.967 | 0.408 / 0.514 | 6.8 |
| **200 words, e5-small-v2** | 2,960 | 26.8 s | 0.341 / **0.491** | **1.000** | **0.409 / 0.575** | 6.8 |

*Chunk size:* larger chunks rank slightly better (and are easier to count as relevant,
because a larger chunk is more likely to contain an answer key). We keep **200 words**:
the generator prompt includes at most 170 words per passage, so 400-word chunks would be
cut in half, and 200 words is the best compromise without that loss.
*Embedding model:* **e5-small-v2** is best on the dev set (hybrid MRR 1.00) at the same 384
dimensions; cost +25 % indexing time and +2 ms per query → **selected**. The final test
evaluation (§8) was run with e5; an earlier full test run with MiniLM is kept in
`evaluation/results/minilm_run/` (adaptive nDCG@10 0.491 vs 0.598 with e5).

**G3 – Retrieval depth** (adaptive router, final index):

| k | 1 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|
| Hit@k dev | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| Hit@k test | 0.797 | 0.938 | 0.953 | 0.984 | 1.000 |
| Document recall@k test | 0.298 | 0.525 | 0.621 | 0.737 | 0.849 |

Dev Hit@k saturates at k = 1; **k = 5** keeps a margin for harder questions while
the context stays within 6 passages. Deeper retrieval mainly finds *more copies* of the same
fact (document recall keeps rising), which the context could not hold anyway.

**G5 – Exact vs approximate index:**

| Data | Index | Vectors | ms/query | Recall@10 vs exact | Build |
|---|---|---|---|---|---|
| Corpus | Flat (exact) | 2,960 | 0.066 | 1.000 | — |
| Corpus | HNSW M=32, efSearch 16/64/128 | 2,960 | 0.018 / 0.030 / 0.055 | 1.000 | 0.09 s |
| Synthetic | Flat (exact) | 200,000 | 10.65 | 1.000 | — |
| Synthetic | HNSW M=32, efSearch 16/64/128 | 200,000 | 0.18 / 0.60 / 1.11 | 0.058 / 0.145 / 0.229 | 82.5 s |

At our scale both indexes answer in well under 0.1 ms, so approximate search buys nothing
and adds a parameter → **exact search selected**. At 200k vectors HNSW is 10–60× faster.
Its very low recall on the synthetic set is *not* representative: random isotropic vectors
in 384 dimensions are almost equidistant (concentration of measure), so the exact top-10
is nearly arbitrary and hard to reproduce; on real, clustered embeddings HNSW recall is
usually high. A fair large-scale test would need real embeddings.

**Final configuration** (`finvest/config.py`): 200-word chunks (40 overlap), e5-small-v2,
exact FAISS, k = 5, 6 context passages, Qwen2.5-7B-Instruct (fallback 1.5B for small GPUs).


## 8. Evaluation

### 8.1 Protocol
* **Test set:** 70 hand-written queries (14 temporal facts/changes, 14 relationship,
  10 exact-term, 10 semantic, 8 multi-hop, 8 contradiction, 6 unanswerable). Reference
  answers were written from the source documents (figures from SEC XBRL); a document is
  relevant if it belongs to a query company and contains an answer key; relevance lists
  are frozen in `evaluation/queries.json`. Verification of the reference answers has two parts:
  (1) an automated cross-check (`evaluation/auto_verify_references.py`, AI-assisted) searches the
  raw source documents for every figure and key phrase, counting a number only in a sentence that
  also names the metric (e.g. "revenue") — 57 of 70 confirmed, with the source sentence stored in
  `evaluation/results/reference_auto_check.csv`; (2) the remaining 13 (10 paraphrased commentary
  answers, 2 "not in the corpus" questions, 1 rounded difference) need a person; the author's
  verdicts are recorded in `evaluation/verification_sheet.csv` (app tab "Verify references").
* **Separation:** the intent model never sees test queries; a separate 30-query
  **development set** (automatically generated from XBRL facts for other company/metric/year
  combinations) was used for debugging and all configuration choices.
  *Correction (§15): the audit found three test queries verbatim in the intent training data (R01, R11, U02)
  and seven test queries that share a (company, metric, year) with the development set (M03, M04, M07, M08, T09, and
  T07 and C05 under Target's fiscal-year naming). The intent-data overlap was later removed and the model retrained (§15).*
* **History, reported honestly:** a first full test run (v1, 1.5B generator, MiniLM, before the
  development set existed) is kept unchanged in `evaluation/results/v1_initial/`. After
  v1, problems were diagnosed on the dev set only. The automatic scoring script itself had
  a bug (dates such as "January 28, 2024" in reference answers were treated as required
  numbers); it was fixed and **all** runs were re-scored with the corrected metric. After the
  configuration experiments (§7) a second test run with MiniLM was superseded by the final run
  with e5-small-v2; it is kept in `evaluation/results/minilm_run/` and quoted where relevant.
* **Answer scoring:** strict and automatic — all reference numbers (or, for non-numeric
  answers, a key name/phrase) must appear in the final answer; derived percentages and
  differences are optional; unanswerable queries must be declined.

### 8.2 Retrieval (64 answerable queries, top-10)
| Strategy | P@5 | Recall@5 (docs) | Hit@5 | MRR | nDCG@10 | ms/query |
|---|---|---|---|---|---|---|
| BM25 (from scratch) | 0.319 | 0.487 | 0.797 | 0.748 | 0.479 | 1.8 |
| Dense (e5-small-v2) | 0.334 | 0.611 | 0.891 | 0.739 | 0.491 | 9.1 |
| Hybrid RRF | 0.406 | 0.635 | 0.906 | 0.784 | 0.575 | 7.4 |
| Temporal | 0.416 | 0.646 | 0.938 | 0.836 | 0.596 | 7.6 |
| Graph | 0.256 | 0.542 | 0.703 | 0.479 | 0.433 | 16.1 |
| **Adaptive (DeBERTa router)** | **0.419** | 0.642 | **0.969** | 0.866 | 0.598 | 21.1 |
| Adaptive (rule router) — ablation | 0.413 | **0.657** | **0.969** | 0.869 | 0.595 | 9.4 |
| Adaptive (oracle intents) — ablation | **0.419** | 0.651 | 0.938 | **0.879** | **0.616** | 8.9 |

nDCG@10 by intent: exact — hybrid 0.889, BM25 0.856, dense 0.728; relationship — graph
0.598 vs hybrid 0.526 vs BM25 0.350; temporal — temporal filter 0.467 vs hybrid 0.445;
semantic — adaptive 0.541 vs hybrid 0.444 vs BM25 0.302; multi-hop — adaptive 0.623 vs BM25 0.527.

*Findings.* (1) Routing beats every single approach: the adaptive engine improves nDCG@10
from 0.575 (best fixed combination, hybrid) to 0.598 and Hit@5 from 0.906 to 0.969. (2) Each
specialised approach wins where it was designed to: BM25/hybrid for exact terms, graph for
relationships, the temporal filter for periods. (3) **Router ablation:** despite its lower
intent accuracy, the DeBERTa router performs on par with the rule router (0.598 vs 0.595)
because most of its errors are between intents that route to similar strategies; the oracle
(0.616) shows the remaining headroom. (4) With MiniLM instead of e5 (earlier run) dense
retrieval was far weaker (nDCG 0.307) and the rule router beat DeBERTa (0.526 vs 0.491) — the
embedding choice (G4) mattered more than the router.

### 8.3 End-to-end answers and ablations (70 queries)
| System | Accuracy (answerable) | Answered rate | **Precision of given answers** | **Wrong answers shown** | Abstention on unanswerable | Claim support | Citation precision | Median / p90 latency |
|---|---|---|---|---|---|---|---|---|
| v1 (1.5B, MiniLM, before fixes) | 0.328 | — | 0.840 | — | — | — | — | — |
| **Full system (final)** | 0.656 | 0.656 | **0.905** | **6.2 %** | 0.833 | 0.764 | 0.775 | 1.2 s / 4.3 s |
| Ablation: no verification | **0.812** | 0.922 | 0.881 | 10.9 % | 0.833 | — | — | 1.0 s / 2.1 s |

**Ablation — verification.** Without the verifier the system answers more questions (92 %
vs 66 %) and more of them correctly in absolute terms, but it shows **75 % more wrong answers
(10.9 % vs 6.2 % of answerable queries)**; with the verifier, 90.5 % of the answers that are
shown are correct. The verifier does what it is designed for — trading coverage for
reliability — but it is clearly too conservative: 17 queries were declined although relevant
evidence had been retrieved (§9).

**Ablation — multi-step decomposition (16 multi-hop and contradiction queries).**
| | Full system | No decomposition | Earlier MiniLM run (full / none) |
|---|---|---|---|
| Answer accuracy | **0.750** | 0.625 | 0.750 / 0.500 |
| Wrong answers shown | **0** | 1 | 1 / 4 |
| Company coverage | **1.000** | 0.969 | 1.000 / 0.896 |
| Contradiction questions: both source types retrieved | 0.875 | 0.875 | 0.875 / 0.750 |
| Contradiction detection accuracy (8 cases) | 1.000 | 1.000 | 1.000 / 0.875 |

Decomposition improves multi-hop accuracy by 12.5 points (25 points with the weaker
retriever): with one retrieval pass, evidence for one of the compared companies is sometimes
missing, so the answer cannot be built from combined evidence. The better the single-pass
retriever, the smaller this gap — an honest caveat on the size of the effect.

**Contradiction intelligence.** All 8 consistency questions were classified correctly by the
contradiction module (4 genuine contradictions flagged; the NVIDIA stock split, Target
fiscal-year label, AMD GAAP vs non-GAAP and the consistent Walmart case **not** flagged).
Answer accuracy on these questions is lower (0.75) because in 2 cases the generated text was
rejected by the verifier and the answer declined, although the conflict section was correct.

### 8.4 Independent evaluation of the verifier (160 labelled claims)
| Verifier | Accuracy | F1 (detect unsupported) | Supported kept | Wrong number caught | Wrong period caught | Wrong entity caught | ms/claim |
|---|---|---|---|---|---|---|---|
| **Ours** (NLI + numbers + facts) | 0.912 | 0.942 | 0.80 | 1.00 | 0.85 | 1.00 | 48 |
| NLI only | 0.812 | 0.885 | 0.375 | 1.00 | 0.875 | 1.00 | — |
| Numbers only | 0.463 | 0.442 | 1.00 | 0.85 | 0.00 | 0.00 | — |
| Lexical overlap | 0.750 | 0.857 | 0.00 | 1.00 | 1.00 | 1.00 | — |
| LLM self-check (Qwen2.5-7B, yes/no) | **0.994** | **0.996** | 0.975 | 1.00 | 1.00 | 1.00 | 178 |
| Ours ∧ LLM self-check | 0.944 | 0.964 | 0.775 | 1.00 | 1.00 | 1.00 | 226 |

Claims are paraphrases of XBRL facts (supported) and perturbations: value changed by
8–35 %, fiscal year shifted, company swapped (unsupported); each checked against the true
passage plus a distractor. *Findings:* the small NLI model alone rejects most correct
paraphrases (it does not see that "$391.0 billion" = "391,035,000,000 USD"); adding numeric
grounding and fact matching raises accuracy from 0.81 to 0.91. A 7B LLM judge is
surprisingly strong on these **clean, single-fact** claims, but it is 3.7× slower, gives no
explanation, and its yes/no can not be traced to evidence; our verifier gives the reason
(entailment score, ungrounded numbers, fact mismatch). Because the claim set is synthetic
and easy, the LLM result should not be over-interpreted; the examination also excludes the
self-check as the *only* mechanism. Combining both catches every perturbation at a small
cost in kept supported claims — a sensible high-stakes setting.

### 8.5 Runtime and resources
Final configuration on the A6000: median end-to-end latency 1.2 s (p90 4.3 s; the slowest
questions need a second retrieval round and regeneration), peak GPU memory 17.8 GB (7B
generator in bfloat16), mean prompt length 2,057 tokens, retrieval 2–21 ms per query, full
corpus ingestion 110 s, verifier 48 ms per claim.

## 9. Failure analysis
Outcome of the 70 test queries (full system): **47 correct**, **17 declined although relevant
evidence was retrieved**, **2 retrieval misses**, **3 wrong answers shown**, **1 unanswerable
question answered** (`evaluation/results/failure_analysis.csv`).

| Category (queries) | Correct | Main failure mode |
|---|---|---|
| Single facts (12) | 12 | — |
| Comparisons (6) | 5 | M03 declined by the verifier |
| Changes (2) / trend (1) / combination (1) | 1 / 0 / 1 | T10 declined after the verifier rejected a wrong "increase"; M07 mixed a quarterly figure into an annual trend |
| Contradiction questions (8) | 6 | C04, C06: conflict analysis right, generated text rejected → declined |
| Executives (6) | 5 | R14 declined |
| Executives over time (3) | 1 | R04, R06 declined: relations carry no time stamps |
| Acquisitions (4) | 2 | R07 declined; R13 retrieval miss (answered "Xilinx" instead of "ZT Systems") |
| Subsidiaries (8) | 4 | 4 declined: Exhibit-21 rows ("Name \| Country") are poor NLI premises |
| Other exact terms (3) | 3 | — |
| Semantic commentary (10) | 2 | 5 declined, 2 incomplete paraphrases, 1 retrieval miss |
| Unanswerable (6) | 5 | U01 answered with fiscal 2024 instead of declining |

**Pattern.** Numeric questions work well (12/12 facts, 5/6 comparisons): numbers can be
grounded and matched as structured facts. The weak spot is **non-numeric answers** (names,
places, quotations): 13 of the 17 declines concern such claims, where the verifier relies on
the NLI model alone, and that model is weak on table rows and paraphrased quotations.

**Examples.**
* *T10 — "Did Qualcomm's revenue increase or decrease in fiscal 2023?"* The generator compared
  fiscal 2023 with fiscal 2024 and wrote "increased". The verifier rejected that sentence and
  the system declined, returning only the verified revenue figures — safe, but not an answer.
  In the MiniLM run the same wrong sentence had been *accepted*, because each number was
  individually grounded: sentence-level checks cannot see the direction of a comparison.
* *M07 — Intel revenue trend.* A quarterly figure ($12.7 billion) from a press release was
  presented next to annual values. The fact extractor labelled it as a quarter, but this did
  not reach the generator's wording, and the number itself was grounded.
* *U01 — "Apple's revenue in fiscal 2026?"* The missing-information check correctly noted that
  2026 is outside the corpus, but the generator answered for fiscal 2024 and that claim was
  (correctly) entailed by its evidence: the verifier does not compare the period of the answer
  with the period of the question.
* *Semantic commentary* (S01–S10): the evidence is a long quotation; the model paraphrases it,
  and the NLI model judges paraphrased opinions as "neutral". Several answers were reasonable
  but were declined or failed the key-phrase check — a limitation of both the verifier and the
  automatic metric.

**Unexpected results.** (1) The fine-tuned intent model scored perfectly on unseen templates
but was the weakest classifier on real questions (§5.2), yet routing quality hardly suffered.
(2) The verifier lowers absolute accuracy; this is the intended precision/coverage trade-off,
but its threshold is too strict for narrative claims. (3) HNSW brought no benefit at our scale
(§7). (4) The LLM self-check baseline was stronger than expected on synthetic single-fact
claims. (5) The embedding model (G4) changed retrieval quality more than any routing decision.

## 10. Limitations and recommendations
**Limitations:** small corpus (8 companies, 4 years, English); rule-based relations without
time stamps; numbers inside tables are not used for facts; automatic answer scoring is strict
and misses paraphrases; contradiction tests rely on 8 synthetic notes; the intent model was
trained on templates; a single annotator for the reference answers; the development set used
for configuration contains only numeric fact questions.

**Recommendations (in order of expected benefit):**
1. Claim-type-specific verification: keep the strict numeric checks, but verify names and
   quotations with relation/graph evidence and a stronger (or finance-tuned) NLI model; add a
   **question–answer consistency check** (asked period, direction of change).
2. Time-stamped relations ("CEO from–to") for temporal relationship questions.
3. Replace the template intent data with real, multi-label questions.
4. Table-aware fact extraction from press-release tables.
5. Keep **exact FAISS search** below ~100k vectors; evaluate HNSW on real embeddings before
   switching at larger scale.
6. Keep the 7B generator on a ≥24 GB GPU; on smaller hardware the 1.5B model needs a more
   permissive prompt, because it abstains far too often.

## 11. References
* Robertson, S., Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in IR* 3(4).
* Broder, A. (1997). On the resemblance and containment of documents. *Compression and Complexity of Sequences*.
* Cormack, G., Clarke, C., Büttcher, S. (2009). Reciprocal rank fusion outperforms Condorcet and individual rank learning methods. *SIGIR*.
* He, P., Gao, J., Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-style pre-training with gradient-disentangled embedding sharing. *ICLR*.
* Reimers, N., Gurevych, I. (2019). Sentence-BERT. *EMNLP*. (sentence-transformers, all-MiniLM-L6-v2, cross-encoder/nli-deberta-v3-small)
* Malkov, Y., Yashunin, D. (2018). Efficient and robust approximate nearest neighbor search using HNSW graphs. *IEEE TPAMI*.
* Johnson, J., Douze, M., Jégou, H. (2019). Billion-scale similarity search with GPUs (FAISS). *IEEE Trans. Big Data*.
* Qwen Team (2024). Qwen2.5 Technical Report. arXiv:2412.15115.
* Xiao, S. et al. (2023). C-Pack: Packaged resources to advance general Chinese embedding (BGE). arXiv:2309.07597.
* Wang, L. et al. (2022). Text embeddings by weakly-supervised contrastive pre-training (E5). arXiv:2212.03533.
* Honnibal, M., Montani, I. spaCy: Industrial-strength NLP. https://spacy.io
* U.S. SEC. EDGAR full-text and XBRL APIs. https://www.sec.gov/edgar
* Libraries: PyTorch, Hugging Face Transformers, scikit-learn, FAISS, NetworkX, BeautifulSoup, PyMuPDF, python-docx, Streamlit.

## 12. Post-audit changes (12–13 Dec 2026)

After the evaluation in §8, a self-audit and 18 stress questions written by the author
(`evaluation/stress_test_questions.json`) exposed defects that the test set had not revealed.
They were fixed, the system was re-evaluated on the **same 70 test queries**, and both sets of
numbers are reported. Because the fixes were motivated partly by test-set observations
(e.g. the Intel net-loss question is test query T08), the post-audit numbers are **not** a clean
held-out measurement; they are reported for transparency.

### 12.1 Defects found and fixed
| Defect (how found) | Effect before | Fix |
|---|---|---|
| Minus sign lost in "-18,756,000,000 USD" (audit spot check) | Intel's loss shown as +$18.76 bn; wrong inference "+1010.5 %" | Signed number parsing; loss written as -$18.76 billion |
| Quarterly and business-segment figures treated as company totals (stress Q7/Q8) | False conflicts (Microsoft $245.1 bn vs $36.8 bn) and wrong inference "-84.1 %" | Segment detection, "quarterly" scope, inferences only from annual XBRL facts |
| Figures within one document compared (audit probes) | False "genuine contradictions" inside one press release | Same-document pairs never compared |
| Period guessed from the document date | Corpus-wide scan: **1,374** "genuine contradictions" | Contradictions require explicitly stated periods; split dates for per-share values → scan finds **5** (the 4 planted cases + 1 false positive) |
| Citations "[3,4]" read as the number 34 (debugging) | Correct claims rejected | Citation parsing |
| "…not mentioned in the 2022 filings" treated as an abstention (stress Q5) | Unverified sentence shown as verified | Abstention only for statements about the evidence |
| Calculated margins/growth rates unverifiable (stress Q7) | Correct calculations rejected | Derived-number check (a/b·100, (a−b)/b·100, a−b) within written rounding; a wrong margin (44.5 % vs 44.6 %) is still rejected |
| Conclusions ("the note is incorrect") rejected (your test, stress Q18) | Correct answers declined | Checked against the contradiction module / year-by-year SEC changes |
| Companies/years outside the corpus silently ignored (stress Q8, Q11, Q17) | No warning | Named in "Missing information"; question declined if only uncovered companies/years |
| No dataset-wide questions (stress Q2, Q15, Q16) | Abstention | Fact table of annual XBRL figures + corpus-wide contradiction scan |
| **Risk intelligence not implemented** (audit) | No capability | 15 10-K Item 1A sections, 406 risk factors, zero-shot classification, evaluation (§12.3) |

All fixes have regression tests (`tests/test_audit_fixes.py`, `tests/test_citations.py`,
`tests/test_risk.py`; 39 unit tests in total, all passing).

### 12.2 Re-evaluation on the 70 test queries
The corpus now also contains the 15 risk-factor documents (203 indexed documents, 4,183 chunks).

| System | Accuracy (answerable) | Abstention on unanswerable | Answered rate | Precision of given answers | Wrong answers shown | Claim support | Median latency |
|---|---|---|---|---|---|---|---|
| Full system — before audit (§8.3) | 0.656 | 0.833 (5/6) | 0.656 | **0.905** | **6.2 %** | 0.764 | 1.2 s |
| Full system — after audit, first run | 0.688 | 1.000 (6/6) | 0.594 | 0.868 | 7.8 % | 0.732 | 1.6 s |
| **Full system — final** (+ conflict-statement check, filtered answers) | **0.688** | **1.000 (6/6)** | **0.734** | 0.851 | 10.9 % | 0.734 | 1.6 s |
| No verification (final code) | 0.781 | 0.500 | 0.953 | 0.803 | 18.8 % | — | 1.0 s |

| Multi-hop subset (16), final code | Full | No decomposition |
|---|---|---|
| Accuracy | **0.750** | 0.562 |
| Wrong answers shown | **3** | 5 |

Retrieval after the corpus change: adaptive nDCG@10 0.601 (before 0.598), hybrid 0.576, BM25 0.475.

*Interpretation.* Accuracy and abstention improved (all six unanswerable questions are now
declined with an explicit reason). Two later changes were made after the author's own testing in
the app: (1) sentences stating that sources conflict are checked against the contradiction module,
and (2) when at least half of the sentences are verified, the answer is shown **without** the
unverified sentences ("verified, unverified sentences removed") instead of being declined. This
raised the share of answered questions from 59 % to 73 % and lowered false abstentions from 39 %
to 25 %, at the cost of more wrong answers being shown (7.8 % → 10.9 % of answerable queries;
precision of shown answers 0.868 → 0.851). The filtered answers contain only verified sentences,
but a verified sentence can still be incomplete or misleading on its own. This is a deliberate
coverage/precision trade-off; for high-stakes use the stricter setting (decline on any
contradicted sentence) is one line in `verifier.summarise`. Compared with no verification, the
final system still shows clearly fewer wrong answers (10.9 % vs 18.8 %).

One wrong answer illustrates a remaining limitation: **T10** ("Qualcomm's revenue increased in
fiscal 2023") was accepted because the sentence is entailed by the *planted wrong analyst note*,
which was among the premises. The verifier checks support, not source reliability; a
source-priority rule (official filings over notes) inside the verifier is the next step.

Independent verifier evaluation (160 claims) after the changes: accuracy 0.906, F1 0.938
(before 0.912 / 0.942; the date normalisation slightly changed NLI scores for wrong-period claims).

### 12.3 Risk intelligence (new)
* **Data:** Item 1A of the 10-Ks filed in 2022 and 2024 for all 8 companies (15 sections; Walmart
  2022 unavailable), 406 risk factors after segmentation.
* **Method:** zero-shot NLI classification into 7 categories (cybersecurity, supply chain,
  regulatory/legal, macroeconomic/geopolitical, competition/market, operational, financial);
  keyword-lexicon baseline.
* **Independent evaluation:** 144 risk factors under company section headers that map to exactly
  one category (labels written by the companies).

| Classifier | Accuracy | Macro-F1 |
|---|---|---|
| Zero-shot NLI (used) | 0.611 | 0.541 |
| Keyword baseline | **0.639** | **0.590** |
| Majority class | 0.403 | 0.096 |

The zero-shot classifier is far above chance but **not better than the keyword baseline**; it
over-assigns "supply chain" (134 of 406) and is weak on "operational" (F1 0.17; regulatory/legal
0.75, competition/market 0.68, financial 0.60, cybersecurity 0.56, supply chain 0.49). Header labels are noisy (a header describes a group of risks). Recommended
next step: train a classifier on the header-labelled risk factors (weak supervision) and validate
it on held-out companies.
* **Questions supported:** which companies disclosed <category> risks; classification by category;
  change between the 2022 and 2024 filings (new/removed risk-factor titles, counts per category).
  Answers are computed from the risk table and quote titles with their source document.

### 12.4 Stress test (18 questions, two per capability)
Before the fixes: 5 passed, 5 partial, 8 failed (`evaluation/results/stress_test_before.log`).
After: see `evaluation/results/stress_test_after.json` and §12.5.

| # | Capability | Before | After | After: what happens |
|---|---|---|---|---|
| 1 | Exact figure (Apple FY2024 revenue) | ✅ | ✅ | $391.04 billion, verified, cited |
| 2 | Net losses with minus signs | ❌ | ✅ | Fact table: Intel -$18.76 billion (fiscal 2024), verified |
| 3 | Supply-chain disclosures | ⚠️ | ✅ | Risk table: per company, counts and quoted risk-factor titles |
| 4 | Raw-material difficulties (semantic) | ⚠️ | ⚠️ | Relevant passages found; answer generic |
| 5 | Microsoft risk changes 2022→2024 | ❌ unsafe | ✅ | 26 vs 25 risk factors, category changes, new/removed titles from both 10-Ks |
| 6 | Apple annual growth (annual figures only) | ✅ | ✅ | -2.8 % and -0.8 % from XBRL |
| 7 | Operating margins | ❌ | ⚠️ | Model's 44.5 % (true 44.6 %) rejected and removed; revenue and operating income shown as verified |
| 8 | Amazon/Apple/Microsoft revenue | ⚠️ | ✅ | Apple and Microsoft verified with year-end dates; Amazon explicitly not covered |
| 9 | Cybersecurity risks | ❌ | ✅ | Risk table with categories, years and titles |
| 10 | Risk classification | ⚠️ | ✅ | Per company counts by category with examples |
| 11 | Amazon acquisitions | ✅ | ✅ | Declined with explicit reason |
| 12 | Parent–subsidiary relations | ✅ | ❌ | Regression: generated list declined by the verifier (table rows as premises) |
| 13 | 8-K → 10-Q/10-K trail | ❌ | ❌ | Safely declined; 10-Q/full 10-K not in corpus |
| 14 | Event → later impact | ❌ | ❌ | Safely declined |
| 15 | Inconsistent figures across periods | ❌ | ✅ | Corpus scan: 5 genuine contradictions (4 planted + 1 false positive), explained differences by category |
| 16 | Conflicts within one document | ❌ | ✅ | 1,729 same-document pairs explained by category (segment, quarter, GAAP basis); none called genuine |
| 17 | Tesla claim | ✅ | ✅ | Declined with explicit reason |
| 18 | "Apple revenue increased every year" | ⚠️ | ⚠️ | Verified conclusion: the claim is not fully supported (decline in FY2023); wording partly imprecise |
| | **Total** | **5 / 5 / 8** | **12 / 3 / 3** | pass / partial / fail |


### 12.5 Remaining limitations after the audit
* Source reliability is not weighted inside the verifier (T10).
* Demo readiness: models are now cached in the persistent vault (`start_app.sh` sets HF_HOME and
  runs a warm-up), because a server restart cleared the cache and the first question took 131 s.
* Non-numeric answers (subsidiaries, executives over time, quotations) are still often declined
  (13 of 70 test queries declined although evidence was retrieved).
* 10-Q filings and full 10-K text other than Item 1A are not in the corpus: tracing an 8-K event
  through later 10-Q/10-K filings (stress Q13) remains unsupported.
* Open-ended "find an event and its later impact" questions (stress Q14) are beyond the rule-based
  decomposer.
* One false positive remains in the corpus-wide contradiction scan (an AMD sentence listing several
  metrics).

### 12.6 Robustness to rephrased questions (13 Dec 2026)
**Problem (found by the author while testing the app):** a question worded differently from the
filings ("What were Microsoft's profits in FY2024?") could fail although the original wording
("net income ... fiscal 2024") was answered correctly.

**Measurement.** Every test question received a hand-written paraphrase with the same meaning
(evaluation/paraphrase_queries.json: synonyms, "FY24", "who runs", "bottom line").
evaluation/paraphrase_test.py compares the original and paraphrased wording.

| Paraphrase set 1 (70 questions) | Before | After |
|---|---|---|
| Adaptive retrieval Hit@5 / nDCG@10 | 0.875 / 0.481 | 0.984 / 0.577 |
| Dense / BM25 / hybrid Hit@5 | 0.672 / 0.641 / 0.781 | 0.781 / 0.750 / 0.875 |
| Answer accuracy (64 answerable) | 0.453 | 0.656 |
| Wrong answers shown | 23.4 % | 12.5 % |
| Unanswerable declined | 6/6 | 6/6 |
| Original wording: accuracy (regression check) | 0.688 | 0.688 (no question changed) |

**Causes.** (1) Bug: the year pattern \b(20\d\d)\b did not match "FY2024" (no word boundary
between "Y" and "2"), so the period filter was silently switched off. (2) Vocabulary gap: "profit",
"bottom line", "earnings", "sales", "who runs", "bought", "registered" never reached the terms used
by BM25, the metric detector and the fact table ("net income", "CEO", "acquisition",
"incorporated"). Dense retrieval (e5-small) captures some synonyms but not reliably.

**Fix.** finvest/retrieval/normalise.py, a transparent rule-based query normaliser applied before
analysis and retrieval: "FY24" -> "fiscal 2024", and for each recognised everyday phrase the
official term is appended in brackets ("profits" -> "(net income)"); the user's own words are kept.
The year pattern was also corrected. Two design decisions were tested, not assumed:
* The intent classifier sees the user's words without the bracket (the bracket sent one question
  to the multi-hop route).
* The generator does see the bracket: a variant that gave it only the user's words scored lower
  (0.609), because the model then answered "AMD bought Mipsology" and the verifier, whose fact
  matching uses the filing vocabulary, rejected correct answers.
A verifier defect found on the way was fixed too: "Dr. Lisa Su" was split into two claims at "Dr.".
Tests: tests/test_normalise.py (9 tests); suite 51 passed.

**Held-out check.** Because the rules were written after seeing paraphrase set 1, its "after"
number is optimistic. A second paraphrase set (evaluation/paraphrase_queries_heldout.json) was
written afterwards and evaluated once, with the normaliser switched on and off (--no-normalise),
without changing any rule:

| Held-out paraphrases (70) | Without normaliser | With normaliser |
|---|---|---|
| Adaptive retrieval Hit@5 / nDCG@10 | 0.891 / 0.504 | 0.938 / 0.539 |
| Answer accuracy (64 answerable) | 0.672 | 0.719 |
| Wrong answers shown | 9.4 % | 7.8 % |
| Unanswerable declined | 6/6 | 6/6 |

Three questions were fixed and none broken. The held-out gain (+4.7 points) is smaller than on
set 1 (+20 points) because set 1 deliberately used more colloquial wording. Honest reading: the
normaliser removes the failure for the vocabulary it knows; wording outside its list (e.g. "earn"
alone, "financial year") still depends on dense retrieval.

**Remaining.** The DeBERTa intent classifier changes its prediction for 16 of 70 paraphrases
(e.g. temporal -> multi_hop); it was fine-tuned on templated questions and generalises poorly to new
wording. Three set-1 paraphrases (R07, R09, S01) are answered correctly by the generator but rejected
by the verifier because the passage that contains the support is not among the cited passages.
Next steps: a cross-encoder re-ranker and a larger embedding model (e5-base) for wording the rules
do not cover, and intent training data with paraphrases.

## 13. Systematic audit, repairs and independent holdout (13 Dec 2026)

A full audit traced every wrong or missing answer of the two question sets to its root cause in the code
(reports/system_repairs/root_cause_analysis.md); 21 root causes were found and 19 repaired in staged, separately
tested branches (repair_log.md), keeping the architecture, the models and the stored data unchanged. The 70 test
queries and the 30 former "unseen" questions are now **regression sets**. A new **holdout of 57 questions** was built
from the raw files and hashed after the repairs were frozen, then run blind on the code before and after the repairs
(reports/system_repairs/independent_evaluation_report.md).

| Evaluation | Before | After |
|---|---|---|
| 70 test queries: accuracy (answerable) / answered / wrong shown | 0.688 / 0.734 / 10.9 % | 0.719 / 0.812 / 9.4 % |
| 30 regression questions: correct / wrong shown | 10 / 11 | 20 / 1 |
| Verifier, frozen 160 claims: accuracy / F1 | 0.906 / 0.938 | 0.994 / 0.996 |
| **Holdout 57 (blind): correct / wrong shown / abstained** | **37 / 12 / 8** | **42 / 11 / 4** |
| Retrieval, adaptive nDCG@10 | 0.607 | 0.607 |

The holdout gain (+5 of 57) is the fair estimate; the regression-set gains are optimistic because those questions
guided the repairs. On new questions about one shown answer in five is still wrong, mainly dataset questions with
unusual wording, subsidiary-to-parent questions and risk-topic lists (known_issues_remaining.csv). Earlier numbers in
this report (nDCG 0.598/0.601, verifier F1 0.942/0.938, 39/51 unit tests) are correct for the code version they
describe; system_repair_summary.md reconciles them. Reproduction: reports/system_repairs/REPRODUCE.md.

## 14. Reliability fixes (14 Dec 2026)
After section 13, the wrong answers that were still shown were traced to their cause and repaired in small batches
(P1 to P3, then UQ09 and H44). Each batch was backed up with a saved diff and followed by a full rerun: unit tests,
the 48 T3 integration questions, the 70 test queries, the 30 regression questions, the 57 holdout questions and the
verifier fault injection. The architecture, the models, the stored data and the indexes are unchanged.

- **Dense retrieval:** exact filtered search over the metadata filters (FAISS `IndexIDMap2`).
- **Subsidiaries:** plain Exhibit 21 lines ("Name, Inc. (MN)") are parsed, and graph facts match a subsidiary by its
  distinctive word.
- **Verifier:** a claim that names the wrong company or reverses a direction word (increased/decreased, rose/fell,
  higher/lower) is no longer supported; filings take precedence over other sources.
- **Table answers:** dataset, risk and relation questions are answered from the stored tables; the superlative check
  against the fact table is skipped for single-company questions (UQ09).
- **Risk topics:** a category word that ends a topic phrase stays in the topic. "labor shortages" was read as the
  supply-chain category, so only companies writing "labor costs" were found (H44).

| Evaluation | Baseline (6df2bd8) | After |
|---|---|---|
| 70 test queries: accuracy (answerable) / answered / wrong shown | 0.719 / 0.812 / 9.4 % | 0.750 / 0.844 / 9.4 % |
| Holdout 57: correct / wrong shown / abstained | 42 / 11 / 4 | 51 / 3 / 3 |
| Fault injection: wrong company detected | 10 / 14 | 14 / 14 |
| Fault injection: reversed direction detected | 2 / 7 | 7 / 7 |
| Fault injection: changed number / fabricated sentence detected | 14 / 14 and 14 / 14 | 14 / 14 and 14 / 14 |
| Fault injection: shifted year detected | 10 / 11 | 10 / 11 |
| Fault injection: true claim kept despite a wrong citation | 12 / 12 | 12 / 12 |

All 165 unit tests pass, including the slow app smoke tests. The H44 fix changed no other answer: the 70 test
queries, the 30 regression questions and the 48 T3 questions are identical to the run before it.

**These gains are not an independent estimate.** The 70 test and 30 regression questions already guided the repairs
in section 13, and the holdout and fault-injection cases guided these, so every set above is now a development set
and the gains are optimistic; an unbiased figure needs a fresh question set. Remaining limits: one shifted-year
corruption is still accepted; Target has no SUBSIDIARY_OF relations until the index is rebuilt; the intent
training data contains three test queries verbatim. Diffs, backups and run outputs: `.git/cleanup_backups/`
(`p_out/base`, `p_out/uq09`, `p_out/h44`).

## 15. Evaluation independence
An audit (python -m evaluation.audit_independence; reports/evaluation_independence/README.md) compared every
evaluation question with every other question bank - the intent training and validation data, the development set,
the test set, both paraphrase sets, the stress questions, the 30 UQ questions, the holdout, the app's example
questions and the question strings in the unit tests - for exact, normalised and near-duplicate wording and for the
same (company, metric, fiscal year). It also recorded which items guided a code change. No data, question, reference
or earlier result was changed; the stored per-query results were split without re-running the system.

**Overlaps.** R01 ("Who is the CEO of NVIDIA?"), R11 ("Who is Intel's chief financial officer?") and U02 ("Who is the
CEO of Oracle?") are verbatim in the intent training data: the random template filling of
scripts/make_intent_data.py produced them. R01 and M01 are also app example questions, and the holdout question H04
nearly duplicates dev question D06. Fact overlap: 12 test, 10 UQ and 24 holdout items ask about a fact of an earlier
development set. Eleven evaluation questions are copied into unit tests, which shows they guided fixes.

**Which results are independent.** Only first-contact runs: test v1 (11 Dec, old system), UQ first run (13 Dec), and
the two blind holdout runs (13 Dec). Every later run, including all figures for the current code (f721bdd), is a
development result.

| Result | All | No text or fact overlap |
|---|---|---|
| Holdout, blind, before repairs (4f7dd32): correct / wrong shown / abstained | 37 / 12 / 8 (57) | 18 / 9 / 6 (33) |
| **Holdout, blind, after repairs (a370205)** | **42 / 11 / 4 (57)** | **24 / 7 / 2 (33)** |
| UQ first run: pass / partial / fail | 6 / 7 / 17 (30) | 2 / 5 / 13 (20) |
| *Current code, test 70 (development): accuracy answerable* | *0.750* | *0.740 (50 answerable)* |
| *Current code, holdout (development): correct / wrong / abstained* | *51 / 3 / 3* | *30 / 1 / 2* |

On the current code, the 41 holdout items that no fix targeted are all correct - as they already were in the blind
run - and the gain from 42 to 51 comes entirely from the 16 targeted items. On the test set the targeted items score
0.304 and the others 1.000. The gains show that the fixes work on the questions they were written for, not that the
system generalises.

**Impact on validity.** The current figures in README and section 14 are development results and are reported only
as such. The best estimate of performance on new questions is the blind holdout run on the repaired code: 42 / 57
correct with 11 wrong answers shown (24 / 33 and 7 on items with no overlap); it describes code a370205, and the
later fixes have not been measured on unseen questions. The three leaked intent items lower the intent accuracy
by under 0.02 when removed (§5.2) and change no answer result: without the four text-overlap items the current test
accuracy is 0.738 instead of 0.750. The sets are small; differences of a few questions are within noise.

**Fresh holdout (run once).** reports/fresh_holdout/ holds 42 new questions frozen at f721bdd before any run
(evaluation.build_fresh_holdout): 24 single facts, 5 changes, 6 comparisons and 7 unanswerable questions, using only
facts and wording that no earlier set used, with each reference taken from the XBRL file and confirmed in the
company's own earnings release. The current code (f721bdd, unchanged) was run once, before the author's manual check of
the references (the author's decision), and scored with the holdout's rules (evaluation.frozen_set, whose selftest
reproduces the stored holdout scores). The author then verified every reference by hand against the XBRL files and
earnings releases (35 confirmed; the 7 unanswerable items confirmed as "decline", the frozen rule; no figure
changed), and the stored answers were re-scored without running the system again - the score is unchanged:

| Fresh holdout, single run, current code | n | Correct | Wrong shown | Abstained |
|---|---|---|---|---|
| Single facts / changes / comparisons / unanswerable | 24 / 5 / 6 / 7 | 24 / 2 / 6 / 7 | 0 / 3 / 0 / 0 | 0 |
| **All** | **42** | **39** | **3** | **0** |

The three "wrong" answers (F25, F26, F28) give the correct percentage change but not the two yearly values the
frozen rule requires; the question asked only for the percentage, a design flaw of the set that is reported, not
re-scored. 13 of the 35 correct answers were labelled CONFLICTING EVIDENCE by the qualitative contradiction check
without any numeric contradiction (the known false-badge issue). This is the only result for the current code on
unseen questions. It is a first-contact result with hand-verified references - an independent estimate - but it covers XBRL fact questions only: relationship, contradiction, commentary and risk questions - the
weakest kinds in the blind holdout - are not tested. With 42 questions the 95 % interval for 39 / 42 is about
81-98 %. Details: reports/fresh_holdout/RESULTS.md.

**Intent-data leak removed.** scripts/make_intent_data.py now drops every generated query whose normalised wording
(case, spacing and final punctuation ignored) matches a question of any evaluation set. This removed exactly R01,
R11 and U02 (training set 892 → 889; validation set unchanged at 281), and the DeBERTa intent model was retrained
with the same settings. The earlier data and weights are kept in a backup; details in reports/intent_leakfix/README.md.

| Intent accuracy, DeBERTa | Before | After |
|---|---|---|
| Validation (281) | 1.000 | 1.000 |
| Test, all 70 | 0.600 | 0.586 |
| Test without R01, R11, U02 (67) | 0.582 | 0.567 |

R01, R11 and U02 are still classified correctly; three other test predictions changed (E01 now correct, C02 and C08
now wrong). Re-running the 70 test queries gave the same answer metrics (accuracy 0.750 on answerable queries,
9.4 % wrong answers shown, 6 / 6 declined); of the 30 UQ questions only UQ25 changed, slightly weaker (it no longer
cites the SEC figure). These are regression checks on development sets, not independent results. Routing changed on
5 of the 42 fresh-holdout questions, so the fresh-holdout result above describes the model before the retrain; it
has not been re-run.

**Manual verification and scope.** The author verified all 70 test references by hand
(evaluation/verification_sheet.csv: 70 / 70 confirmed; the six unanswerable references confirmed as not answerable
from the corpus). A second draft set of 37 questions was written but dropped before any run, because the requirements
ask for at least 50 test queries kept separate from training and tuning, not for a second independent set; the fresh
holdout therefore remains limited to XBRL fact questions.

## Appendix: reproduction
See README.md. One command per step; all random seeds are fixed (intent training 42, data
generation 13, dev set 5, claim set 11, MinHash 42, fresh holdout 20261215).
Evaluation independence: python -m evaluation.audit_independence; python -m evaluation.frozen_set selftest;
the fresh holdout protocol is in reports/fresh_holdout/README.md.
