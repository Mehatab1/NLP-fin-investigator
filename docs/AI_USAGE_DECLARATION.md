# AI usage declaration

The examination permits generative AI if its use is declared and the student
remains responsible for correctness, reproducibility and originality. This file
documents how AI was used.

## Tools used
| Tool | Use |
|---|---|
| **Claude (Anthropic), chat agent with tool access** | Requirement analysis, architecture proposal, writing most of the source code, running it on the DataLab GPU server, debugging, drafting documentation and the report |
| Pretrained models (Hugging Face) | DeBERTa-v3-small (fine-tuned by this project), nli-deberta-v3-small, all-MiniLM-L6-v2, bge-small-en-v1.5, e5-small-v2, Qwen2.5-0.5B/1.5B/7B-Instruct; spaCy en_core_web_sm. These are components of the system, cited in the report. |

## Significant prompts (summary; full text kept by the student)
1. **Master prompt** (11 Dec 2026): role definition (senior NLP engineer / supervisor),
   rules for step-by-step development, beginner-friendly code, GitHub workflow,
   no fabricated results, examination compliance. Attached: NLP_Examination_WS2026.pdf.
2. **Questionnaire answers**: objective = maximise marks; complexity = intermediate;
   environment = university DataLab (JupyterLab, GPU); UI = Streamlit; models = local only
   (no API calls); deliverables = app, code, report, evaluation, declaration, docs;
   deadline 13 Dec 2026 23:59.
3. **Approval of the blueprint** with the instruction to keep the student as the only
   Git author/contributor and permission for the AI to build and test directly on
   DataLab with one checkpoint per phase (because of the 2-day deadline).

## What the AI generated
* All Python modules in `finvest/`, `scripts/`, `evaluation/`, `experiments/` and `app/`.
* The 8 synthetic analyst notes (clearly marked SYNTHETIC) and the planted-case list.
* The 70 test queries and their draft reference answers (written from the source
  documents; figures taken from the SEC XBRL facts).
* Documentation drafts (README, report, explanations, dataset card, this declaration).

## What the student did
* Chose and approved the project scope, domain and architecture.
* Set up the environment credentials (Git identity, GitHub token, SEC contact).
* **Verified the reference answers** of the test queries against the cited source
  documents (`evaluation/verification_sheet.csv`).
* Reviewed, ran and tested the application; studied `docs/EXPLANATIONS.md` to be able
  to explain every component.

## Verification steps applied to AI-generated work
* Every module was executed on the real corpus; outputs were inspected (example
  queries, duplicate tests, relation samples, extracted facts).
* Results in the report come only from executed scripts; raw outputs are in
  `evaluation/results/` and `experiments/results/`.
* A separate development set was introduced so that debugging did not use the test
  queries; the first full test run (v1) is kept unchanged in `evaluation/results/v1_initial/`.

## Errors found and corrected during development (selection)
| Problem found | Correction |
|---|---|
| Exhibits not found for several companies (file names differ) | Use the official exhibit type column of the EDGAR filing index |
| NVIDIA revenue missing for 2023–2024 (XBRL tag changed) | Merge several revenue tags per fiscal year |
| "Tim Cook" labelled COO (regex matched "coo" inside "Cook") | Word boundaries + role priority |
| "Dr. Lisa Su" split into two sentences | Abbreviation-aware sentence splitter |
| Product names extracted as executives ("Ryzen") | Person-name plausibility check |
| Two index builds running at once corrupted the database | Single background build with unbuffered logging |
| Numbers like "2023," treated as values; "$0.9 billion" not matched to 854 million | Strip punctuation; rounding tolerance from written decimals; absolute-precision fact matching |
| Target fiscal years mislabelled (Target names the year by its start) | Company-specific fiscal-year naming |
| 1.5B model abstained on 2/3 of answerable dev questions | Model-size experiment G1 → 7B model selected |
| Intent classifier perfect on validation but weak on real questions | Reported honestly as distribution shift (see report) |
| Evaluation script counted dates ("January 28, 2024") and form names ("10-K") in reference answers as required numbers | Metric fixed; all stored runs re-scored with the corrected metric (no system re-run needed) |
| MiniLM embeddings weak on financial questions | Experiment G4 on the dev set → e5-small-v2; final test run repeated with e5, earlier run kept |

## Post-audit work (12–13 Dec 2026)
4. **Audit prompt** (student): act as a senior NLP engineer and software auditor; assess nine
   capabilities and all mandatory requirements with evidence, without modifying files.
5. **18 stress questions** written by the student (evaluation/stress_test_questions.json).
6. **Instruction** to fix the findings in priority order (P0 correctness, P1 dataset-wide questions,
   P2 risk intelligence). The AI implemented the fixes, regression tests and the risk module, re-ran
   all evaluations and documented before/after results (REPORT §12). Fixes were partly motivated by
   test-set observations; this is stated in the report.

7. **Reference-answer verification:** at the student's request the AI wrote an automated
   cross-check of the reference answers against the raw source documents
   (evaluation/auto_verify_references.py; 57 of 70 confirmed) and an app tab that shows the source
   passages. Verdicts in evaluation/verification_sheet.csv are the student's own.

## Responsibility
The student has reviewed this declaration and the code and is responsible for the
submission. External resources are cited in docs/REPORT.md (references).
