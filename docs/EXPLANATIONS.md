# Study guide: every concept in this project, explained

This file explains the ideas behind each component, in the order the data flows
through the system. Each section ends with **"Where in the code"** and
**"Likely examiner questions"**. Read it next to the source files.

---

## 1. The big picture

The system answers questions about company financial filings by **investigating**
several documents, not by asking a chatbot.

```
documents ─► ingestion ─► indexes ─► retrieval ─► investigation ─► generation ─► verification ─► answer
 (5 formats)  (A)          (SQLite,     (B: 5        (D: multi-step,   (local LLM)   (F: NLI +        (facts / conflicts /
                            BM25, FAISS, approaches   E: contradictions)               numbers)          inferences / missing /
                            graph)       + router)                                                         uncertainty)
```

The LLM only *phrases* the answer. Facts, contradictions and inferences are
computed by our own code first, and every generated sentence is checked
afterwards. This is the main difference from a "basic RAG pipeline".

---

## 2. Ingestion (requirement A)

### 2.1 Parsing five formats
* **HTML** (press releases, Exhibit 21) → BeautifulSoup removes scripts/styles; each
  table row becomes one line "cell | cell | cell" so numbers stay next to their labels.
* **PDF** → PyMuPDF extracts the text layer page by page.
* **TXT** → read directly. **DOCX** → python-docx reads paragraphs and tables.
* **JSON** (XBRL facts) → turned into sentences such as *"Intel Corporation operating
  income for fiscal 2023 (fiscal year ending 2023-12-30) was 93,000,000 USD"*.
  Retrieval and NLI models understand sentences, not JSON trees.

### 2.2 Preprocessing choices (and why)
* We **keep** case, numbers and punctuation in stored text: transformers were
  trained on natural text, and "$26.0 billion" or "Q3 FY2024" must remain exact.
* Lower-casing + stop-word removal happen **only inside BM25**.
* Legal boiler-plate ("forward-looking statements ...") is removed because it
  repeats in every release and would dominate retrieval.
* **Chunking**: documents are split into windows of 200 words with 40 words
  overlap. Overlap prevents a sentence cut at a boundary from being lost.
  Chunk size was tested in experiment G2.

### 2.3 Exact duplicates: SHA-256
A hash function maps any text to a fixed 256-bit fingerprint. Identical
(normalised) texts give identical fingerprints; different texts collide with
probability ≈ 2^-256, i.e. never in practice.

### 2.4 Near-duplicates: MinHash (implemented from scratch)
* A document becomes the **set of its 5-word shingles**.
* Similarity of two sets: **Jaccard** J(A,B) = |A ∩ B| / |A ∪ B|.
* Key property: for a random hash function h, **P[min h(A) = min h(B)] = J(A,B)**.
  Reason: look at the element of A ∪ B with the smallest hash; it is equally
  likely to be any element of A ∪ B, and both minima agree exactly when it is in A ∩ B.
* With 128 hash functions h_i(x) = (a_i·x + b_i) mod p we get a 128-number
  signature; the share of equal positions estimates J with standard error
  ≈ sqrt(J(1−J)/128) ≈ ±0.04.
* Threshold 0.8 → near-duplicate. Our tests: 3/3 exact copies and 3/3 edited
  copies detected (estimated similarity 0.93–0.99). Two real Apple Exhibit 21
  lists from consecutive years were also flagged (0.91–0.93): correct
  behaviour, the lists barely change.

### 2.5 Document classification
TF-IDF + logistic regression on the first 4,000 characters.
* **TF-IDF** weight of word w in document d = tf(w,d) × log(N / df(w)): frequent in
  this document, rare elsewhere → important.
* **Logistic regression** learns a weight per feature and class; softmax gives class probabilities.
* 5-fold cross-validated macro-F1 = 1.00. This is easy (document types differ
  strongly) — we say so honestly instead of presenting it as a hard result.

### 2.6 Named entities and relations
* **NER**: spaCy's `en_core_web_sm` (a CNN-based statistical model) for ORG, PERSON,
  GPE, DATE, MONEY, PERCENT + regular expressions for fiscal periods and money with
  scale words ("$26.0 billion"). Rules win on overlap because they are more precise
  for these patterns.
* **Relation extraction** (rules): HAS_EXECUTIVE (person + role word within a
  window, e.g. "said Jensen Huang, founder and CEO of NVIDIA"), SUBSIDIARY_OF /
  INCORPORATED_IN (rows of Exhibit 21 tables), ACQUIRED (+ status completed /
  terminated / announced), MENTIONS.
* Why rules? No labelled relation data exists for this corpus; rules are precise
  and explainable. Their errors are discussed in the failure analysis.

### 2.7 Incremental addition
New files go through `KnowledgeBase.add_document()`: BM25 stores raw counts, FAISS
supports `add_with_ids`, SQLite inserts rows. Nothing is rebuilt.

**Where in the code:** `finvest/ingestion/*`, `finvest/nlp/entities.py`,
`finvest/nlp/relations.py`, `finvest/storage/knowledge_base.py`.

**Likely questions:** Why MinHash instead of comparing all shingle sets? (cost:
signatures are 128 numbers per document.) What happens if the threshold is 0.5? (More
false near-duplicates, e.g. releases of the same company with the same template.)

---

## 3. Retrieval (requirement B)

### 3.1 BM25 (from scratch) — the mathematics
For query Q and chunk D:

```
score(D,Q) = Σ_q  IDF(q) · f(q,D)·(k1+1) / ( f(q,D) + k1·(1 − b + b·|D|/avgdl) )
IDF(q)     = ln( (N − n(q) + 0.5) / (n(q) + 0.5) + 1 )
```
* **f(q,D)** term frequency. **k1 = 1.5** → saturation: the fraction tends to (k1+1),
  so the 10th repetition adds little.
* **b = 0.75** → length normalisation: long chunks are penalised for containing
  words by chance.
* **IDF** → rare terms ("DeepMap", "Mipsology") weigh much more than common ones.
* Origin: the probabilistic relevance framework (Robertson & Zaragoza 2009).
* IDF and avgdl are computed at query time from stored counts → incremental.

### 3.2 Dense retrieval
A sentence-transformer (e5-small-v2, 384 dimensions, chosen over MiniLM-L6 and
bge-small in experiment G4; it expects the prefixes "query: " and "passage: ") maps text to a vector;
cosine similarity cos(u,v) = u·v/(|u||v|) measures meaning. Vectors are normalised,
so the inner product **is** the cosine. Stored in FAISS:
* **IndexFlatIP**: exact, compares with every vector (O(N)).
* **HNSW**: approximate graph search, ~O(log N); compared in G5.

### 3.3 Hybrid: Reciprocal Rank Fusion
RRF(d) = Σ_r w_r / (60 + rank_r(d)). Only **ranks** are combined, so the
incomparable BM25 and cosine scores need no normalisation.

### 3.4 Temporal and graph retrieval
* **Temporal**: years/quarters are parsed from the query; only chunks whose fiscal
  year or filing year matches are searched (filing early next year is allowed,
  because annual results are filed after the year ends).
* **Graph**: relations form a NetworkX graph; we start from the companies/people in
  the query, follow the edges of the requested type (e.g. HAS_EXECUTIVE) and
  return the chunks that contain the evidence sentence of each edge.

### 3.5 The adaptive router
The fine-tuned intent classifier predicts exact / semantic / temporal /
relationship / multi_hop, and the router chooses: BM25-weighted hybrid, dense-weighted
hybrid, temporal filter, graph, or decomposition.

**Likely questions:** Why did dense retrieval with MiniLM lose to BM25 on our data? (Financial
questions hinge on exact names and numbers; MiniLM was trained on general web text. The
stronger e5 model closed much of the gap, see G4.)
What does k=60 in RRF do? (It flattens the bonus of rank 1 vs rank 2.)

---

## 4. Transformer tasks (requirement C)

| Task | Model | Trained by us? |
|---|---|---|
| Query intent classification | DeBERTa-v3-small | **fine-tuned** (baseline: TF-IDF+LR, rules) |
| Natural language inference / contradiction | cross-encoder nli-deberta-v3-small | pretrained |
| Semantic similarity | e5-small-v2 bi-encoder | pretrained |
| NER + relations | spaCy + rules | pretrained + rules |

### 4.1 Fine-tuning DeBERTa-v3-small
* Self-attention: every token builds its representation from all other tokens,
  weighted by softmax(QKᵀ/√d)·V. DeBERTa separates **content** and **relative
  position** embeddings ("disentangled attention").
* Classification head: pooled first-token vector → linear layer → softmax over 5 intents.
* Loss: cross-entropy −log p(true intent). Optimiser AdamW, lr 3e-5, batch 16,
  4 epochs, linear warm-up/decay. ~44 M backbone parameters → full fine-tuning is
  cheap, so LoRA was unnecessary.
* Data: 892 training / 281 validation queries from templates, **split by template**
  so validation phrasings were never seen.

### 4.2 The honest result (important for the viva)
* Validation (unseen templates): DeBERTa 1.00 > TF-IDF 0.86 > rules 0.68 (macro-F1).
* Hand-written evaluation queries: rules 0.61, TF-IDF 0.51, DeBERTa 0.48 macro-F1.
* Lesson: template data has low diversity, so the model learned template
  patterns (distribution shift). Also, the intents **overlap**: "Where is
  'LinkedIn Ireland' incorporated?" is both *exact* and *relationship*. A
  multi-label formulation and more natural training data are the recommended fix.
* Consequence for routing: with the fine-tuned classifier the router was slightly worse
  than with the hand-written rules (see report §8.2).

### 4.3 NLI cross-encoder
Premise and hypothesis are fed **together** → attention across both texts →
softmax over {contradiction, entailment, neutral}. More accurate than comparing two
separate embeddings, but slower — so we use cosine similarity to pre-select pairs.

---

## 5. Multi-step retrieval (requirement D)
Rule-based decomposition: one sub-question per company, per year, per source
type (official vs analyst notes) or per clause. Each sub-question gets its own
retrieval, evidence is merged round-robin so each sub-question contributes,
and **inferences** (differences, growth rates) are computed from facts of
different documents. Ablation "no decomposition" shows the effect.

---

## 6. Contradiction intelligence (requirement E)
Facts = (company, metric, period, basis, value). A pair is only a **genuine
contradiction** if company, metric, fiscal period, quarter/full-year scope and
GAAP/non-GAAP basis are all equal and values differ by more than 2 %. Otherwise it is an
**entity / period / scope / terminology difference**. Special cases handled:
* **Fiscal-year naming**: Target's "fiscal 2023" ends 3 Feb 2024; most companies name the
  year by its end. `fiscal_year_label()` converts dates to each company's convention.
* **Stock splits**: per-share values before and after NVIDIA's 2021 split are not comparable.
The NLI model gives a second opinion on the two source sentences.

---

## 7. Verification (requirement F)
For each generated sentence: (1) NLI entailment against windows of the cited
passages, (2) **numeric grounding** — every number must appear in the evidence,
allowing unit scaling and the rounding implied by the decimals written.
Supported only if both pass. Decision: accept / retrieve more and regenerate once /
abstain. Evaluated **independently** on 160 labelled claims against NLI-only,
numbers-only, lexical overlap and an LLM self-check baseline.

---

## 8. Metrics cheat-sheet
* **Precision@k** relevant in top k / k. **Recall@k** relevant documents found / all relevant.
* **MRR** mean of 1/rank of the first relevant result.
* **nDCG@k** Σ rel_i/log2(i+1) divided by the ideal value — rewards early hits.
* **Macro-F1** F1 per class, then averaged → every class counts equally.
* **Claim support rate** share of claims the verifier labels supported.
* **Citation precision** share of cited claims whose cited passages support them.

---

## 9. Optimisation (requirement G)
See `docs/REPORT.md` section 7 for measured numbers. Key trade-offs: bigger LLM →
better answers but more memory/latency; bigger chunks → more context per hit but
blurrier embeddings; deeper retrieval → higher recall but longer prompts;
HNSW → faster only at large scale, with slight recall loss.


---

## 10. Added after the audit (12 Dec 2026)

### 10.1 Structured facts: sign, segment and period
* Negative values ("-18,756,000,000 USD") keep their minus sign; a net loss is shown as -$18.76 billion.
* **Segments:** "Data Center revenue was $14.5 billion" is a *segment* figure, not company revenue.
  The extractor looks at the words before the metric (and "revenue in <Segment>" after it).
  Segment figures are never compared with company totals.
* **Explicit periods:** a figure only takes part in a "genuine contradiction" if its sentence states
  the period itself (a fiscal year, a fiscal-year end date, or a quarter with a year). Guessing the
  period from the document date produced over 1,000 false contradictions in a corpus-wide scan.
* **Stock splits by date:** per-share figures from documents on different sides of a split date
  (NVIDIA July 2021 and June 2024, Walmart February 2024) are on different bases.
* **Two figures in one document are never a contradiction**: they describe different things
  (segments, quarters, outlook).

### 10.2 Dataset-wide questions: the fact table
Top-k retrieval cannot answer "Which companies reported a net loss?". All annual XBRL facts
are put in a table (company, metric, fiscal year, value) and such questions are answered by
filtering, sorting and arithmetic. The corpus-wide contradiction scan compares every
extracted figure of every document per company and metric.

### 10.3 Verifier improvements
* **Calculated numbers:** a margin or growth rate in a claim is accepted if it equals
  a/b*100, (a-b)/b*100, a-b or a/b of two grounded numbers of the same claim, within the rounding
  of the written value. A wrongly calculated margin (44.5 % instead of 44.6 %) is rejected.
* **Citations like [3,4]** are parsed (they used to be read as the number 34).
* **Abstention loophole closed:** "X was not mentioned in the 2022 filings" is a claim, not an
  abstention; only sentences about the *evidence* being insufficient count as abstentions.
* **Dates** in evidence are normalised ("2024-09-28" → "September 28, 2024") before NLI.
* **Conclusions** ("the note is therefore incorrect", "the claim is not supported") are checked
  against the system's own analysis: the contradiction module or the year-by-year changes of the
  annual SEC figures.
* **Coverage:** companies and years outside the corpus are named explicitly and the question is declined.

### 10.4 Risk intelligence
* Source: 10-K **Item 1A "Risk Factors"** (2022 and 2024 filings). Sections are located with
  heading rules (longest span from an "Item 1A" heading to the next item).
* **Segmentation:** company section headers (short lines with "Risks") and risk-factor titles
  (one sentence of 6–40 words followed by a longer paragraph).
* **Zero-shot classification:** the NLI cross-encoder scores "This risk is about <description>."
  for 7 categories; the highest entailment wins. No training data needed.
* **Evaluation without hand labels:** where a company's own section header maps to exactly one
  category ("CYBERSECURITY, DATA PRIVACY, AND PLATFORM ABUSE RISKS"), that header is an
  independent label. Result: zero-shot 0.61 accuracy, keyword baseline 0.64, majority class 0.40
  — the zero-shot model is far better than chance but not better than simple keywords
  (it over-predicts "supply chain"). Honest finding; a classifier trained on the header labels
  would be the next step.


## 11. Rephrased questions: the query normaliser (13 Dec 2026)
**What was wrong?** The system understood "What was Microsoft's net income in fiscal 2024?" but
often not "What were Microsoft's profits in FY2024?". Two reasons:
1. A small bug in a regular expression. The year finder looked for 20xx between *word
   boundaries*. In "FY2024" there is no boundary between "Y" and "2" (both are word characters),
   so no year was found and the year filter was skipped.
2. Different words. BM25 only matches identical words, and the part that decides which metric is
   asked for (net income, revenue, ...) only knew the official names. "Profit" or "bottom line"
   were not recognised.

**What does the normaliser do?** (finvest/retrieval/normalise.py) Before anything else, the
question is rewritten:
    "What were Microsoft's profits in FY2024?"
 -> "What were Microsoft's profits in fiscal 2024? (net income)"
"FY2024" becomes "fiscal 2024", and for every everyday phrase in a small list the official term is
added in brackets. Nothing the user wrote is removed. It is a list of regular expressions — no
model — so every decision can be explained. Running it twice changes nothing (idempotent).

**Who sees what?**
* Retrieval, year/company filters, metric detection, fact table: the normalised question.
* Intent classifier (router): the user's words without the bracket (the bracket confused it).
* Generator: the normalised question, so its answer uses the words the verifier checks.

**How do we know it helps?** evaluation/paraphrase_test.py runs every test question in two
wordings. On a second set of paraphrases written after the rules (so the rules could not be
tuned to it), answer accuracy rose from 0.672 to 0.719 and retrieval Hit@5 from 0.891 to 0.938,
with no question getting worse. On the original wording nothing changed (0.688).

**Limits.** Only phrases in the list are mapped; other wordings rely on dense retrieval. A
re-ranker or a larger embedding model would be the next step.
