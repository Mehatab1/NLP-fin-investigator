# AI Usage Declaration and Student Contribution Statement

**Project:** Fin-Investigator: SEC EDGAR Financial Intelligence and Multi-Document Investigation System
**Student:** Mehatab (GitHub: mehatab1) · **Examination:** NLP, WS 2026
**Repository:** github.com/Mehatab1/NLP-fin-investigator (latest commit f721bdd, plus the uncommitted changes described in §4.3)

**Summary.** Fin-Investigator was built with substantial help from an AI coding agent:

- **The AI's part.** Claude (Anthropic) wrote the source code, tests, evaluation scripts and first drafts of the documentation. It also ran them on the university DataLab GPU server.
- **The student's part.** The student defined the problem, scope and requirements, directed the system architecture and established development rules. The student made key technical and acceptance decisions throughout the project, specified retrieval approaches, commissioned audits that exposed defects, directed corrective work, tested the application, manually verified reference answers, and established the evaluation and verification requirements.

## 1. AI tools used

| Tool / model | Provider | Purpose | Actual usage | Role |
|---|---|---|---|---|
| Claude,(called "Jax" in later sessions) | Anthropic | Development assistant | the code and tests, experiments , debugging, first drafts of the documentation and of this declaration | Development |
| Qwen2.5-7B-Instruct (1.5B as fallback; 0.5B, 1.5B and 7B compared in the experiment G1) | Alibaba (Qwen) | Writes answers from retrieved evidence | Runs locally | Application |
| DeBERTa-v3-small, fine-tuned in this project | Microsoft (base model) | Classifies question intent | Trained on generated intent data, retrained after the leak fix | Application |
| cross-encoder/nli-deberta-v3-small | sentence-transformers | NLI | Claim verification, contradiction analysis, zero-shot risk categories | Application |
| intfloat/e5-small-v2 | intfloat | Dense embeddings for FAISS | Chosen over all-MiniLM-L6-v2 and bge-small-en-v1.5 in experiment G4 | Application |
| spaCy en_core_web_sm | Explosion | Named entity recognition | Runs locally | Application |

The application models are components of the system: they answer questions at run time. None of them was used to write code or text, so they are not development assistance.

## 2. Significant prompts

The prompts below are **reconstructed summaries** of those texts and of the earlier declaration. They are not verbatim quotations unless marked with quotation marks.

| # | Prompt (type of assistance) | What was requested | What the student did with the output |
|---|---|---|---|
| 1 | Master prompt and questionnaire (planning) | A step-by-step build with "no fabricated results" and examination compliance. The student's answers set a Streamlit interface, local models only, the DataLab GPU, the deliverables and the deadline |
| 2 | Requirements audit and 18 stress questions (code review) | An evidence-based audit of nine capabilities without changing any files, using 18 stress questions. Ordered the fixes by priority: P0 correctness, P1 dataset-wide questions, P2 risk intelligence |
| 3 | Staged repairs (debugging) | Root-cause analysis of every wrong answer, then separately tested repair stages | Approved each stage. The 57-question holdout was frozen before it was run |
| 4 | Implementation brief for the partial requirements S4/F1, A7, E1, S4/E4 (implementation) | Mandatory rules: back up files first, record a test baseline, add no new dependencies | Approved the phases |
| 5 | Evaluation independence, V4 (evaluation method) | "Do not fabricate an independent test set"; present the findings before making any change | Required the fresh holdout to be run once only. Proposed removing the leaked items and retraining. Dropped 37 draft questions as not required |
| 6 | Working rules for later sessions (process) | Never modify the verification sheet, data, indexes, weights or evaluation questions. Approval, backup and tests for every change | These rules governed all later AI work |
| 7 | Documentation (writing) | README and report updates, and this declaration | Edited the earlier declaration down to their own wording and decided what the report states |

## 3. Generated components: AI contribution and student contribution

| Component / activity | AI assistance | Student contribution | 
|---|---|---|
| Problem, domain and scope (8 US companies, filings 2021–2024) | Proposed the blueprint from the questionnaire answers | Defined the problem, selected SEC EDGAR as the data source, chose the eight companies and 2021–2024 period, established the objectives and constraints, and directed the overall project scope and architecture *(student's confirmation)* | 
| Ingestion: 5 file formats, cleaning, chunking, SHA-256 and MinHash deduplication, metadata | Generated the code and debugged it on the corpus | Defined and directed the chunking and overlap strategy, SHA-256 hashing and MinHash-based deduplication requirements; reviewed and approved the implementation *(student's confirmation)* |
| NLP: NER, relation extraction, TF-IDF document classifier | Generated the code and fixed errors found on real data | Reviewed and approved it | 
| Retrieval: BM25 from scratch, e5 with FAISS, RRF hybrid, temporal, graph, adaptive router | Generated the code and ran experiments G3 and G4 |Specified the BM25 retrieval approach from scratch and directed its implementation; selected and approved the remaining retrieval approaches after reviewing the experiment results | 
| Intent classifier (fine-tuned DeBERTa with baselines) | Generated the data, training code and baselines. Later wrote the leak filter and retrained | Proposed removing the leaked items and retraining, rather than only documenting the leak | 
| Investigation, contradictions, verification, abstention | Generated these and repaired them over many staged rounds | Commissioned the audits that exposed defects, reviewed the findings, and approved the proposed repair stages.|
| Streamlit application with a Verify tab | Generated it | Requested the reference-verification tab and used it; tested the user interface personally *(student's confirmation)* |
| Evaluation design: test set, dev set, holdouts, freezing protocol | Wrote the 70 queries and draft references, the metrics, the runners and the hashing | Required freezing before any run and a single run. Commissioned the fresh holdout and kept the manual and automated checks separate | 
| Reference verification | Wrote the automated cross-check and the evidence columns | Gave the manual verdicts: 70/70 test references and 42/42 fresh-holdout references |
| Documentation and report | Wrote the first drafts | Directed the content (honest limitations, no unsupported claims) and edited the wording | 

**Assessment.**

- **Code.** The source code was generated by Claude. The student did not personally write or modify any code (student's confirmation).
- **Student's engineering contribution.** The student's contribution encompassed requirement analysis, problem definition, scope selection, architecture design, and technical direction. It included defining ingestion requirements, specifying retrieval approaches, identifying data leakage, commissioning system audits, and directing defect resolution. The student also established evaluation requirements, made design and acceptance decisions, manually verified references, tested the application, and guided the documentation and reporting of results.

## 4. How AI output was verified

### 4.1 Automated verification

The AI agent ran these checks and stored the outputs.

- **Unit and regression tests.** `python -m pytest -q` on the current working tree: 182 passed, 9 slow tests deselected. The slow Streamlit smoke tests (`-m ''`) were last run on the restored copy of commit 8400334, where 164 passed. They have not been re-run on the current tree.
- **Retrieval.** nDCG@10 on the 64 answerable test queries, against frozen relevance judgements (REPORT §8.2).
- **End-to-end answers.** On the 70 test queries: accuracy 0.750 on answerable queries, 9.4 % wrong answers shown, 6 of 6 unanswerable queries declined. These are development results (see §4.3).
- **Verifier.** 160 frozen labelled claims, plus fault injection on 21 real answers (wrong company 14/14, reversed direction 7/7).
- **Reproducibility.** Seeds are fixed, question files are frozen with SHA-256 hashes, and `python -m evaluation.frozen_set selftest` reproduces all four stored holdout scores.
- **Automated reference checks.**
  - The 70 test references were cross-checked against the raw documents: 57 confirmed (auto_verify_references.py).
  - For each of the 42 fresh-holdout references, the XBRL figure was confirmed in the company's own earnings release.

### 4.2 Manual verification by the student

- **evaluation/verification_sheet.csv:** 70 of 70 reference answers marked "yes". For the six unanswerable questions U01–U06, "yes" means the student confirmed that the corpus does not contain the answer.
- **reports/fresh_holdout/verification_sheet.csv:** the verdict column is "yes" for all 42 rows, with checked_by = mehatab.
  - The seven unanswerable items were entered as "Decline", the expected behaviour, and recorded as "yes" with the student's consent.
  - The automated evidence columns were added afterwards, in separate columns. They are not counted as human verification.
- **Method** *(student's confirmation)*. The student personally checked all 70 test references and all 42 fresh-holdout references against the relevant financial source material, verifying company names, figures, reporting periods and units. The project's verification workflow was used as supporting evidence only, and the manual checks were kept separate from the automated verification.
- **Application testing.** The student tested the user interface personally *(student's confirmation)*.

## 5. Corrections of AI-generated work

| Original problem | How it was identified | Correction or intervention | Verification |
|---|---|---|---|
| The minus sign was lost: Intel's loss was shown as +$18.76 bn, with a false "+1010.5 %" change | The student-commissioned audit (spot check) | The student made it a P0 priority. The AI implemented signed-number parsing | Regression tests (tests/test_audit_fixes.py); re-evaluation in REPORT §12.2 |
| Quarterly and segment figures were treated as company totals, producing false conflicts (Microsoft $245.1 bn vs $36.8 bn) | Stress questions Q7 and Q8 in the student-commissioned audit | Segment detection, a quarterly scope, and inferences from annual XBRL facts only | Regression tests; REPORT §12.1 |
| Periods were guessed from the document date, giving 1,374 false "genuine contradictions" across the corpus | The audit | Contradictions now require explicitly stated periods | The corpus scan finds 5: the 4 planted cases and 1 false positive |
| Correct conclusions such as "the note is incorrect" were rejected | Stress question Q18 in the audit | Such conclusions are now checked against the contradiction module | REPORT §12.1; regression tests |
| Target's fiscal years were mislabelled (Target names a year by its start), including in the old holdout's references | Debugging and the holdout reference review | Company-specific fiscal-year naming. Fresh-holdout questions name Target's year-end date | Period-resolution tests; reports/fresh_holdout/README.md |
| Three test queries were in the intent training data | The independence audit (V4) | The student chose removal and retraining over only documenting the leak | Training set 892 → 889 queries; 182 tests pass; answer metrics unchanged (reports/intent_leakfix/) |

