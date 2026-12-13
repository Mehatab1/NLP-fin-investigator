# Progress tracker

| Phase | Content | Status | Date |
|---|---|---|---|
| 0 | Requirement analysis, questionnaire, blueprint approved | ✅ | 11 Dec 2026 |
| 1 | Environment check on DataLab (A6000, CUDA 12.8, PyTorch 2.9), project venv | ✅ | 11 Dec |
| 2 | Repository, SEC EDGAR download (190 docs), derived formats, synthetic notes | ✅ | 11 Dec |
| 3 | Ingestion: parsers, cleaning, chunking, SHA-256 + MinHash, classifier, NER, relations, SQLite | ✅ | 11 Dec |
| 4 | Retrieval: BM25 from scratch, dense FAISS, RRF hybrid, temporal, graph, router | ✅ | 11 Dec |
| 5 | Intent data, DeBERTa-v3-small fine-tuning, baselines; NLI | ✅ | 11 Dec |
| 6 | Decomposition, fact extraction, contradiction analysis, generation, verifier | ✅ | 11 Dec |
| 7 | Evaluation v1 (kept), dev set, fixes, final evaluation, verifier evaluation, G1–G7 | ✅ | 11 Dec |
| 8 | Streamlit app, documentation, report, AI declaration, viva preparation | ✅ | 11–12 Dec |
| 8b | Audit, 18 stress questions, P0/P1/P2 fixes (risk intelligence, fact table, verifier), re-evaluation | ✅ | 12–13 Dec |
| 8c | Rephrased questions: paraphrase test, query normaliser, FY-year bug, held-out check | ✅ | 13 Dec |
| 9 | **Student:** verify reference answers (evaluation/verification_sheet.csv) | ⏳ | 12 Dec |
| 10 | **Student:** test the app, read EXPLANATIONS.md, rehearse the demo | ⏳ | 12–13 Dec |
| 11 | Submission | ⏳ | by 13 Dec 23:59 |

## Open issues / possible improvements
* Intent classifier generalises poorly from templates to real questions (see report §5, §12.6).
* Fact extraction ignores numbers inside tables.
* Relation extraction is rule-based; no relations from Target's Exhibit 21 layout.
