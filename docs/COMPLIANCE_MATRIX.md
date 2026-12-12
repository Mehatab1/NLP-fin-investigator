# Examination compliance matrix

Every requirement of NLP_Examination_WS2026.pdf, where it is implemented and how
it is evidenced. Status: ✅ done · ⚠️ done with a documented limitation.

## 3. Application domain and dataset
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| One permitted domain | Financial intelligence (SEC filings of 8 companies) | docs/DATASET.md | ✅ |
| Own, legally usable dataset | Public SEC EDGAR data downloaded by script | scripts/download_edgar.py, data/manifest.csv | ✅ |
| Provenance, scope, limitations | Dataset card | docs/DATASET.md | ✅ |
| No confidential / personal data | Public filings only; synthetic notes marked | docs/DATASET.md | ✅ |

## 4A. Intelligent document processing
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| ≥3 formats / source types | HTML, PDF, TXT, DOCX, JSON (5); 10-K risk sections added after the audit | finvest/ingestion/parsers.py | ✅ |
| Automatic document classification | TF-IDF + logistic regression (4 types) | finvest/nlp/document_classifier.py; results/ingestion_summary.json (CV macro-F1) | ✅ |
| Duplicate detection | SHA-256 of normalised text | finvest/ingestion/deduplication.py; 3/3 test copies detected | ✅ |
| Near-duplicate detection | MinHash (from scratch), threshold 0.8 | same file; 3/3 edited copies detected | ✅ |
| Named entity recognition | spaCy + financial regex rules | finvest/nlp/entities.py | ✅ |
| Relationship extraction | Rule-based: executives, subsidiaries, jurisdictions, acquisitions, mentions | finvest/nlp/relations.py | ⚠️ rule coverage (report §8) |
| Metadata management | SQLite: company, dates, fiscal year/quarter, type, origin, fingerprints | finvest/storage/database.py; app "Corpus" tab | ✅ |
| Incremental addition | add_document() updates SQLite, BM25 counts, FAISS add_with_ids | finvest/storage/knowledge_base.py; app "Upload" tab | ✅ |
| Justified preprocessing / representation | Docstrings + report §3 | finvest/ingestion/preprocessing.py; docs/REPORT.md | ✅ |

## 4B. Adaptive retrieval engine
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| ≥3 approaches incl. lexical + semantic | BM25, dense, hybrid RRF, temporal, graph | finvest/retrieval/ | ✅ |
| Automatic selection / combination | Intent-based router (fine-tuned classifier) | retrievers.py adaptive() | ✅ |
| Exact, semantic, temporal, relationship queries | Test set has all four (+ multi-hop) | evaluation/queries.json; results/retrieval_ndcg_by_intent.csv | ✅ |
| ≥1 algorithm from scratch + mathematics | BM25 (and MinHash) | finvest/retrieval/bm25.py; docs/EXPLANATIONS.md §3.1 | ✅ |

## 4C. Transformer-based language understanding
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| ≥3 listed tasks | Intent classification, NLI/contradiction detection, semantic similarity, NER, relation extraction | finvest/nlp/ | ✅ |
| Train / fine-tune ≥1 transformer | DeBERTa-v3-small intent classifier | scripts/train_intent.py; models/ | ✅ |
| Baseline comparison | Rules and TF-IDF+LR on validation and test queries; router ablation | results/intent_classifier.json, intent_on_eval_queries.json, retrieval_summary.csv | ⚠️ fine-tuned model generalises poorly to real questions (discussed in report §5.2, §8.2) |
| Architecture justification | Docstring + report §5 | finvest/nlp/intent.py | ✅ |

## 4D. Multi-step retrieval
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| Decompose complex queries | Rule-based decomposer (companies, years, sources, clauses) | finvest/investigation/decomposer.py | ✅ |
| Intermediate evidence, multiple retrievals | One retrieval per sub-question, round-robin context | investigator.py | ✅ |
| Combine findings | Computed inferences across documents | Investigator.compute_inferences | ✅ |
| Show dependence on combined evidence | Ablation "no decomposition" | results/answer_summary.json | ✅ |

## 4E. Contradiction and evidence intelligence
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| Identify conflicting statements | Structured fact comparison + NLI second opinion; corpus-wide scan (after audit: 5 flagged, 4 planted found, 1 false positive) | finvest/investigation/contradictions.py, fact_table.py | ✅ |
| Distinguish period / entity / scope / terminology | Decision procedure, fiscal-year naming, stock splits, GAAP vs non-GAAP | same; planted cases C01–C08 | ✅ |
| Separate facts / conflicts / inferences / missing / uncertainty | Five sections in the app and in the result object | app "Investigate" tab | ✅ |
| Source references | Every fact, conflict and inference lists its files; claims cite [n] | app | ✅ |

## 4F. Self-evaluating response generation
| Requirement | Implementation | Evidence | Status |
|---|---|---|---|
| Check claims against evidence | NLI + numeric grounding + structured fact matching | finvest/generation/verifier.py | ✅ |
| Detect missing information | find_missing() per sub-question | investigator.py | ✅ |
| Additional retrieval or abstention | retrieve_more → regenerate once → abstain | investigator.py | ✅ |
| Not just "ask the LLM" | LLM self-check is only a baseline | evaluation/verifier_eval.py | ✅ |
| Independent evaluation of the verifier | 160 labelled claims, 6 baselines/variants | results/verifier_evaluation.json | ✅ |

## 4G. Resource-constrained optimisation
| Requirement | Experiment | Evidence | Status |
|---|---|---|---|
| Model size | G1: Qwen2.5 0.5B / 1.5B / 7B | experiments/results/G1_G6_G7_generation.csv | ✅ |
| Chunk size | G2: 100 / 200 / 400 words | G2_G4_chunk_size_and_embeddings.csv | ✅ |
| Retrieval depth | G3: k = 1…20 | G3_retrieval_depth.csv | ✅ |
| Embedding model | G4: MiniLM / bge-small / e5-small | G2_G4_...csv | ✅ |
| Exact vs approximate index | G5: Flat vs HNSW (corpus + 200k synthetic) | G5_exact_vs_approximate.csv | ✅ |
| Context length | G6: 3 / 6 / 10 passages | G1_G6_G7_generation.csv | ✅ |
| Generation latency | G7: tokens/s, median latency in G1/G6 | same | ✅ |
| Final configuration justified by measurements | finvest/config.py comments; report §7 | | ✅ |

## 5. Evaluation
| Requirement | Evidence | Status |
|---|---|---|
| ≥50 distinct test queries | 70 in evaluation/queries.json | ✅ |
| Independently verified reference answers + source evidence | relevant_files per query; evaluation/verification_sheet.csv (student check) | ⚠️ needs the student's verification before submission |
| Separate from training/tuning data | Separate dev set; templates never used for test | ✅ |
| Retrieval + answer-quality metrics | results/retrieval_summary.csv, answer_summary.json | ✅ |
| Baseline comparisons | BM25/dense/hybrid vs router; rules/TF-IDF vs DeBERTa; verifier baselines | ✅ |
| Runtime measurements | latency columns, G1/G6 | ✅ |
| Critical failure analysis | docs/REPORT.md §8 | ✅ |
| ≥1 ablation study | router, decomposition, verification | ✅ |

## 6. Submission
| Deliverable | Where | Status |
|---|---|---|
| App: upload, unseen queries, inspect evidence, compare strategies | app/streamlit_app.py | ✅ |
| Source code, model configuration, dependencies, run instructions | repository, finvest/config.py, requirements.txt, README.md | ✅ |
| Dataset access instructions, queries, ground truth, results | docs/DATASET.md, evaluation/ | ✅ |
| Technical report | docs/REPORT.md | ✅ |
| AI usage declaration | docs/AI_USAGE_DECLARATION.md | ✅ |

## Post-audit additions (12–13 Dec 2026)
| Item | Evidence | Status |
|---|---|---|
| Audit defects fixed with regression tests | tests/test_audit_fixes.py, test_citations.py, test_risk.py (39 tests pass) | ✅ |
| Risk intelligence (10-K Item 1A, 406 risk factors, zero-shot classification, evaluation vs company headers) | finvest/nlp/risk.py, scripts/build_risks.py, evaluation/results/risk_classification.json | ✅ (classifier ≈ keyword baseline) |
| Dataset-wide questions and contradiction scan | finvest/investigation/fact_table.py | ✅ |
| Re-evaluation of the 70 test queries + 18 stress questions, before/after reported | REPORT §12, evaluation/results/pre_audit/, stress_test_after.json | ✅ |
| Reference answers verified | automated source cross-check 57/70 (evaluation/results/reference_auto_check.csv) + student verdicts for the rest (evaluation/verification_sheet.csv) | ⚠️ student part in progress |
