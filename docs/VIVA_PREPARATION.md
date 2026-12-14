# Viva preparation

## 1. Two-minute pitch
"I built an investigation system for company financial filings. It ingests SEC
documents in five formats, removes duplicates with SHA-256 and MinHash, and builds
three kinds of index: BM25 which I implemented myself, dense embeddings in FAISS, and
an entity graph. A fine-tuned DeBERTa model predicts the query type, and a router picks
or combines the retrieval approaches. Complex questions are decomposed into
sub-questions with separate retrievals. Numbers are extracted as structured facts, so
the system can tell a real contradiction from a difference in period, company, scope
or accounting basis. A local Qwen model writes a cited answer, and a verifier checks
every sentence with NLI, numeric grounding and fact matching, and abstains if the
evidence is insufficient. I evaluated it on 70 hand-written queries with ablations and
seven optimisation experiments."

## 2. Demo script (about 8 minutes)
1. **Corpus tab** — 205 documents (+ 6 duplicate test files), 5 formats, duplicates and their similarity, relations table.
2. **Investigate:** "Compare Intel and AMD revenue in fiscal 2023" → show the 2 sub-questions,
   evidence from two companies, the computed inference (difference), verified claims.
3. **Investigate:** "Does the analyst note on Intel report Intel's fiscal 2024 net income
   correctly?" → CONFLICT section: note $1.7 billion vs filing −$18.8 billion.
4. **Investigate:** "Did NVIDIA's earnings per share really fall from fiscal 2021 to fiscal
   2022?" → "NOT a contradiction (scope difference): stock split".
5. **Investigate:** "What was Apple's revenue in fiscal 2026?" → abstention + missing information.
6. **Compare strategies:** "Where is \"LinkedIn Ireland Unlimited Company\" incorporated?" →
   BM25 finds the Exhibit 21 row, dense retrieval does not (rare name).
7. **Upload:** upload a duplicate file (from data/raw/duplicates) → "exact_duplicate"; upload a
   new PDF → indexed with predicted type, chunks and relations, then ask about it.

## 3. Likely examiner questions and short answers
**Why is this more than RAG?** Structured fact extraction, contradiction taxonomy,
multi-step decomposition with computed inferences, claim-level verification with
abstention, and an adaptive router — the LLM only phrases verified findings.

**Explain BM25.** Sum over query terms of IDF × saturated, length-normalised term
frequency; k1 controls saturation, b length normalisation (EXPLANATIONS §3.1).

**Why was dense retrieval weak?** Our questions hinge on exact names, numbers and fiscal
periods; MiniLM blurred "fiscal 2022" vs "fiscal 2023" and rare subsidiary names (nDCG 0.307
vs BM25 0.479). Switching to e5-small-v2 (G4) raised dense nDCG to 0.491 and hybrid to 0.575.

**Why MinHash?** Comparing shingle sets of all pairs is expensive; 128 minima estimate
the Jaccard similarity with ±0.04 error, because P[min h(A)=min h(B)] = J(A,B).

**Your fine-tuned model is worse than rules on the test queries — why keep it?**
It is the required trained component and wins clearly on unseen *templates* (validation),
which shows the method works; the test result exposes distribution shift from
synthetic templates and overlapping intent definitions. That is a finding, reported
honestly, with a concrete fix: multi-label intents and more natural training data.

**How do you know a contradiction is genuine?** Same company, metric, fiscal period,
quarter/full-year scope and GAAP basis, values differ by more than 2 %; otherwise it is
labelled as an entity, period, scope or terminology difference.

**Why not just ask the LLM if it is right?** The exam forbids relying on that; our
verifier uses independent signals (NLI model, numbers, structured facts). In our
claim-set evaluation a 7B LLM judge was a strong *baseline*, but it is 5× slower and
gives no reason; we report both and the combination.

**Why Qwen2.5-7B?** Experiment G1: dev accuracy 0.17 (0.5B), 0.57 (1.5B), 1.00 (7B) at
~0.9 s median latency and 17 GB GPU memory, which fits the 48 GB A6000.

**Why exact FAISS instead of HNSW?** With ~3,000 vectors exact search takes ~0.1 ms;
HNSW only pays off at hundreds of thousands of vectors (synthetic 200k test), and it
can miss neighbours.

**What are the main limitations?** Rule-based relations, table numbers not used,
small corpus (8 companies), automatic answer scoring by numbers/keys, synthetic notes
for contradiction tests, intent classifier generalisation.

**What would you do with more time?** Multi-label intent model trained on real
questions, table-aware fact extraction, a fine-tuned financial NLI model, human
evaluation of answers, larger and more diverse corpus.

## 4. Numbers to remember (final run, docs/REPORT.md)
* Corpus now: 205 documents + 6 duplicate test files, 5 formats, 203 indexed, 4,183 chunks,
  5,958 relations; duplicates 6/6 detected. Before the risk-factor sections were added: 190 documents,
  188 indexed, 2,960 chunks, 5,387 relations. REPORT.md states which corpus each result below used.
* Retrieval nDCG@10: BM25 0.479, dense (e5) 0.491, hybrid 0.575, **adaptive 0.598**, oracle 0.616; Hit@5 adaptive 0.969.
* Intent (test): rules 0.61, TF-IDF 0.51, DeBERTa 0.48 macro-F1 — but DeBERTa 1.00 on unseen templates.
* Answers: accuracy 0.656 (answerable), **precision of shown answers 0.905**, wrong answers 6.2 % (10.9 % without verifier), abstention on unanswerable 5/6.
* Decomposition ablation (16 multi-hop): 0.750 vs 0.625 accuracy.
* Contradiction module: 8/8 consistency questions classified correctly.
* Verifier (160 claims): ours F1 0.942, NLI-only 0.885, LLM self-check 0.996 (3.7× slower).
* G1: dev accuracy 0.17 / 0.57 / 1.00 for 0.5B / 1.5B / 7B; 7B median 0.89 s, 17 GB.
* Latency: median 1.2 s end to end.

## 5. After the audit (know these too)
* Audit found: lost minus sign, segment/quarterly figures as totals, same-document conflicts,
  1,374 false conflicts in a corpus-wide scan (now 5: 4 planted + 1 false positive), citation
  "[3,4]" parsing, an abstention loophole, no risk module. All fixed with regression tests.
* Final re-evaluation: accuracy 0.656 → 0.688, unanswerable declined 5/6 → 6/6, answered
  questions 66 % → 73 %, precision of shown answers 0.905 → 0.851, wrong answers 6.2 % → 10.9 %
  (filtered answers: more coverage, slightly more errors; T10 accepted because the planted wrong
  note entails it — source reliability is not weighted in the verifier).
* Verification ablation (final code): wrong answers 10.9 % with vs 18.8 % without.
* Risk intelligence: 15 Item 1A sections, 406 risk factors; zero-shot 0.61 vs keyword 0.64 vs
  majority 0.40 accuracy on 144 risk factors labelled by the companies' own section headers.
* Stress test (18 questions): 5/5/8 → 12/3/3 (pass/partial/fail).
* Demo questions that show the new features: "Which companies in the dataset reported a net
  loss?", "How did Microsoft's risk disclosures change between its 2022 and 2024 annual
  filings?", "Identify financial figures that appear inconsistent across reporting periods."
* Rephrased questions (report §12.6): paraphrase test found a year-regex bug ("FY2024" not read)
  and a vocabulary gap ("profit" vs "net income"). Rule-based query normaliser added.
  Held-out paraphrases: accuracy 0.672 -> 0.719, Hit@5 0.891 -> 0.938, wrong 9.4 % -> 7.8 %,
  originals unchanged at 0.688. Why rules and not an LLM rewrite? Transparent, instant, testable,
  and it cannot invent a company or year. Demo: "What were Microsoft's profits in FY2024?"
