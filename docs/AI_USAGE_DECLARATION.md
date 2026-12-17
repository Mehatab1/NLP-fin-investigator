# AI Usage Declaration and Student Contribution Statement

**Project:** Fin-Investigator: SEC EDGAR Financial Intelligence and Multi-Document Investigation System
**Student:** Mehatab (GitHub: mehatab1) · **Examination:** NLP, WS 2026
**Repository:** github.com/Mehatab1/NLP-fin-investigator (latest commit f721bdd, plus the uncommitted changes described in §4.3)

**Evidence base.** This declaration is based on:

- the full Git history (47 commits);
- the project documentation and the five earlier versions of this declaration kept in Git;
- the evaluation and repair records;
- both reference-verification sheets;
- the prompt texts the student kept from the development sessions.

Points that the evidence could not settle were confirmed by the student and are marked *(student's confirmation)*.

**Summary.** Fin-Investigator was built with substantial help from an AI coding agent:

- **The AI's part.** Claude (Anthropic) wrote the source code, tests, evaluation scripts and first drafts of the documentation. It also ran them on the university DataLab GPU server.
- **The student's part.** The student defined the problem, scope, requirements and development rules, and took the decision at every checkpoint. The student also commissioned the audits that exposed defects, tested the application, verified the reference answers by hand, and decided how the evaluation was to be kept honest.
- **Commit authorship.** All commits are authored as mehatab1 because the student asked for this. Commit authorship is therefore **not** evidence of who wrote the code, and this declaration does not use it as such.

## 1. AI tools used

| Tool / model | Provider | Purpose | Actual usage | Role |
|---|---|---|---|---|
| Claude, an agent with shell and browser access to DataLab (called "Jax" in later sessions) | Anthropic | Development assistant | Requirement analysis, the architecture proposal, the code and tests, experiments and evaluations, debugging, requirement audits, first drafts of the documentation and of this declaration | Development |
| Qwen2.5-7B-Instruct (1.5B as fallback; 0.5B, 1.5B and 7B compared in experiment G1) | Alibaba (Qwen) | Writes answers from retrieved evidence | Runs locally | Application |
| DeBERTa-v3-small, fine-tuned in this project | Microsoft (base model) | Classifies question intent | Trained on generated intent data, retrained after the leak fix | Application |
| cross-encoder/nli-deberta-v3-small | sentence-transformers | NLI | Claim verification, contradiction analysis, zero-shot risk categories | Application |
| intfloat/e5-small-v2 | intfloat | Dense embeddings for FAISS | Chosen over all-MiniLM-L6-v2 and bge-small-en-v1.5 in experiment G4 | Application |
| spaCy en_core_web_sm | Explosion | Named entity recognition | Runs locally | Application |

The application models are components of the system: they answer questions at run time. None of them was used to write code or text, so they are not development assistance.

## 2. Significant prompts

The student keeps the exact prompt texts; they are not in the repository. The prompts below are **reconstructed summaries** of those texts and of the earlier declaration (commit c630802). They are not verbatim quotations unless marked with quotation marks.

| # | Prompt (type of assistance) | What was requested | What the student did with the output |
|---|---|---|---|
| 1 | Master prompt and questionnaire (planning, architecture) | A step-by-step build with "no fabricated results" and examination compliance, with the examination PDF attached. The student's answers set a Streamlit interface, local models only, the DataLab GPU, the deliverables and the deadline | Approved the blueprint, set one checkpoint per phase and required the student to be the only Git author |
| 2 | Requirements audit and 18 stress questions (code review, evaluation) | An evidence-based audit of nine capabilities without changing any files, using 18 stress questions. The earlier declaration (c630802) attributes these questions to the student; the student confirms they did not write them | Ordered the fixes by priority: P0 correctness, P1 dataset-wide questions, P2 risk intelligence (REPORT §12) |
| 3 | Staged repairs (debugging) | Root-cause analysis of every wrong answer, then separately tested repair stages | Approved each stage. The 57-question holdout was frozen before it was run (a370205) |
| 4 | Comprehensive compliance audit (evaluation method) | A requirement-by-requirement matrix. "Do not claim that tests pass unless you actually ran them" | Used the matrix to choose which partial requirements to complete |
| 5 | Implementation brief for the partial requirements S4/F1, A7, E1, S4/E4 (implementation) | Mandatory rules: back up files first, record a test baseline, add no new dependencies | Approved the phases; the results are commits 974f099, 2e42ee0 and f721bdd |
| 6 | Evaluation independence, V4 (evaluation method) | "Do not fabricate an independent test set"; present the findings before making any change | Required the fresh holdout to be run once only. Proposed removing the leaked items and retraining. Dropped 37 draft questions as not required |
| 7 | Working rules for later sessions (process) | Commit only as mehatab1. Never modify the verification sheet, data, indexes, weights or evaluation questions. Approval, backup and tests for every change | These rules governed all later AI work |
| 8 | Documentation (writing) | README and report updates, and this declaration | Edited the earlier declaration down to their own wording (6e13c05) and decided what the report states |

## 3. Generated components: AI contribution and student contribution

| Component / activity | AI assistance | Student contribution | Evidence |
|---|---|---|---|
| Problem, domain and scope (8 US companies, filings 2021–2024) | Proposed the blueprint from the questionnaire answers | Chose SEC EDGAR as the data source and the 8 companies and 2021–2024 as the scope *(student's confirmation)*; set the objectives and constraints and approved the blueprint | Declaration c630802 |
| Ingestion: 5 file formats, cleaning, chunking, SHA-256 and MinHash deduplication, metadata | Generated the code (3c6def3) and debugged it on the corpus | Reviewed and approved it; wrote no code *(student's confirmation)* | finvest/ingestion/ |
| NLP: NER, relation extraction, TF-IDF document classifier | Generated the code and fixed errors found on real data | Reviewed and approved it | 4ac26fa; error table in c630802 |
| Retrieval: BM25 from scratch, e5 with FAISS, RRF hybrid, temporal, graph, adaptive router | Generated the code and ran experiments G3 and G4 | Accepted the model choices after seeing the experiment results | REPORT §5 and §7; experiments/results/ |
| Intent classifier (fine-tuned DeBERTa with baselines) | Generated the data, training code and baselines. Later wrote the leak filter and retrained | Proposed removing the leaked items and retraining, rather than only documenting the leak | scripts/make_intent_data.py; reports/intent_leakfix/ |
| Investigation, contradictions, verification, abstention | Generated these and repaired them over many staged rounds | Commissioned the audits that exposed the defects, and approved every repair batch | REPORT §12–§14; reports/system_repairs/ |
| Streamlit application with a Verify tab | Generated it | Requested the reference-verification tab and used it; tested the user interface personally *(student's confirmation)* | 353745f; app/streamlit_app.py |
| Evaluation design: test set, dev set, holdouts, freezing protocol | Wrote the 70 queries and draft references, the metrics, the runners and the hashing | Required freezing before any run and a single run. Commissioned the fresh holdout and kept the manual and automated checks separate | f9fb29c; a370205; reports/fresh_holdout/FROZEN.txt |
| Reference verification | Wrote the automated cross-check and the evidence columns | Gave the manual verdicts: 70/70 test references and 42/42 fresh-holdout references | Both verification sheets (§4) |
| Documentation and report | Wrote the first drafts | Directed the content (honest limitations, no unsupported claims) and edited the wording | docs/; 6e13c05 |
| Environment and operations | Ran commands on DataLab | Provided the servers and Git identity, entered the GitHub token personally, and approved server and tunnel actions | Working rules (prompt 7) |

**Assessment.**

- **Code.** The source code was generated by Claude. The student did not write or change code personally *(student's confirmation)*.
- **Student's engineering contribution.** It lies in specification, technical direction, acceptance decisions, adversarial testing, verification and the integrity of the evaluation. These activities determined what was built, which defects were found, and which results may be reported.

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

### 4.3 Evaluation-independence disclosure

The requirements audit rated V4, "keep evaluation separate from training and tuning", as not satisfied. Its findings were:

1. **Overlap with the classifier's training data.** Three test queries (R01, R11, U02) were in the intent training data verbatim. They have since been removed and the model retrained. Intent accuracy on the 70 test queries changed from 0.600 to 0.586; the answer metrics did not change.
2. **Test sets reused during development.** The 70 test queries, the 30 former "unseen" questions and the 57-question holdout were reused as regression sets, and fixes targeted their failures. On the current code the holdout gain from 42 to 51 correct comes entirely from the 16 targeted items. All current figures on these sets are **development results**.
3. **Fresh holdout.** 42 questions were generated by Claude from facts that no earlier set used. They were frozen at commit f721bdd before any run and run once: **39 correct, 3 wrong answers shown, 0 abstained**.
   - The student then verified the references by hand (§4.2).
   - It covers XBRL fact questions only.
   - It describes the intent model **before** the retrain; routing has since changed on 5 of the 42 questions.
4. **Remaining limit.** The reuse of the earlier sets during development cannot be undone. It is reported, not hidden.

| Kind of result | What it shows |
|---|---|
| Development and regression results (test 70, UQ 30, holdout 57 on the current code) | That fixes work on the questions they were written for. They are not an estimate on new questions |
| First-contact runs on older code (test v1, UQ first run, blind holdout runs) | Independent at the time, but they describe older code |
| Fresh frozen holdout (42) | The only first-contact result for the current code. Narrow scope |
| Automated reference verification | Consistency with two machine-read sources. Not a human judgement |
| Human-verified references | The student's own verdicts in the two sheets |

## 5. Corrections of AI-generated work

| Original problem | How it was identified | Correction or intervention | Verification |
|---|---|---|---|
| The minus sign was lost: Intel's loss was shown as +$18.76 bn, with a false "+1010.5 %" change | The student-commissioned audit (spot check) | The student made it a P0 priority. The AI implemented signed-number parsing | Regression tests (tests/test_audit_fixes.py); re-evaluation in REPORT §12.2 |
| Quarterly and segment figures were treated as company totals, producing false conflicts (Microsoft $245.1 bn vs $36.8 bn) | Stress questions Q7 and Q8 in the student-commissioned audit | Segment detection, a quarterly scope, and inferences from annual XBRL facts only | Regression tests; REPORT §12.1 |
| Periods were guessed from the document date, giving 1,374 false "genuine contradictions" across the corpus | The audit | Contradictions now require explicitly stated periods | The corpus scan finds 5: the 4 planted cases and 1 false positive |
| Correct conclusions such as "the note is incorrect" were rejected | Stress question Q18 in the audit | Such conclusions are now checked against the contradiction module | REPORT §12.1; regression tests |
| Target's fiscal years were mislabelled (Target names a year by its start), including in the old holdout's references | Debugging and the holdout reference review | Company-specific fiscal-year naming. Fresh-holdout questions name Target's year-end date | Period-resolution tests; reports/fresh_holdout/README.md |
| Three test queries were in the intent training data | The independence audit (V4) | The student chose removal and retraining over only documenting the leak | Training set 892 → 889 queries; 182 tests pass; answer metrics unchanged (reports/intent_leakfix/) |

**Open issue.** On 13 of the 35 correct fresh-holdout answers, the system shows a false CONFLICTING EVIDENCE label. This is reported, not yet corrected.

## 6. Responsibility

I, Mehatab, declare the following:

- I chose SEC EDGAR as the data source, defined the problem, the scope and the requirements of Fin-Investigator, and set the rules under which the AI assistant worked.
- I took the technical and methodological decisions recorded in this declaration and approved every change before it was kept.
- I commissioned the audits, tested the application, and personally verified all 70 test references and 42 fresh-holdout references recorded in the two verification sheets.
- I reviewed the results and the limitations reported here, including the evaluation-independence findings.
- The source code and the first drafts of the documentation were generated by Claude; I did not write code myself, and this declaration states that openly.
- The use of AI does not transfer any academic responsibility away from me. I am responsible for the submitted code, report and conclusions, and I am prepared to explain and defend every component in the viva.

External resources and models are cited in docs/REPORT.md.

Signature: ______________________ Date: ____________
