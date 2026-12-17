# NLP Fin-Investigator

**An intelligent multi-document investigation system for company financial filings**
(NLP examination project, WS 2026, domain: financial intelligence).

Ask a question such as *"Do the analyst notes about Microsoft contradict the official filings on
operating income?"*. The system retrieves evidence from several documents, extracts structured
financial facts, decides whether differing numbers are **genuine contradictions** or only
differences in period, entity, scope or terminology, writes a cited answer with a local LLM and
**verifies every generated sentence** before showing it. Everything runs locally: no API calls.

| | |
|---|---|
| Corpus | 205 documents of 8 companies (Apple, Microsoft, NVIDIA, AMD, Intel, Qualcomm, Walmart, Target; filings 2021–2024) in **5 formats** (HTML, PDF, TXT, DOCX, XBRL JSON): SEC earnings releases, Exhibit 21 subsidiary lists, XBRL annual facts, 10-K risk-factor sections, and 8 synthetic analyst notes with planted errors. 203 documents are indexed (3 exact and 5 near duplicates are skipped), giving 4,183 chunks |
| Retrieval | BM25 (written from scratch), dense (e5-small-v2 + FAISS), hybrid (Reciprocal Rank Fusion), temporal, entity graph, and an adaptive router |
| Transformers | Fine-tuned DeBERTa-v3-small intent classifier, NLI cross-encoder (nli-deberta-v3-small), sentence embeddings, Qwen2.5-7B-Instruct generator |
| Verification | Claim-level checks: NLI entailment, numeric grounding, structured fact matching (company, metric, period), direction and period checks; one extra retrieval round, then abstention |
| Evaluation | 70 test queries, 30 development queries, 57-question holdout, 30 unseen questions, retrieval and answer metrics, ablations, verifier evaluation on 160 claims, optimisation experiments G1–G7 |

## Current results
Measured on DataLab (NVIDIA A6000) with the code in this repository. Details: `docs/REPORT.md` §14.

| Set | Result |
|---|---|
| 70 test queries | accuracy 0.750 on 64 answerable queries; 9.4 % wrong answers shown; 6 / 6 unanswerable queries declined |
| 57-question holdout | 51 correct, 3 wrong answers shown, 3 abstained |
| Verifier fault injection (21 real answers) | wrong number 14 / 14, wrong company 14 / 14, reversed direction 7 / 7, fabricated sentence 14 / 14, shifted year 10 / 11 caught |
| Unit tests | 191 passed (`python -m pytest -q -m ''`) |

**These figures are not an independent estimate.** The test queries, the holdout and the
fault-injection cases were used while repairing the system, so they are development and
regression sets now. The first blind holdout run (before those repairs) gave 42 / 57 correct and
11 wrong answers shown. See `docs/REPORT.md` §13–§14.

**Evaluation independence (§15).** An audit of all question sets (`reports/evaluation_independence/`) found three
test queries (R01, R11, U02) verbatim in the intent training data and splits every stored result into clean and
affected items. The only independent results are first-contact runs on older code; the best of these is the blind
holdout run on the repaired code (42 / 57 correct; 24 / 33 on items with no overlap). A fresh 42-question holdout is
frozen in `reports/fresh_holdout/` and run once on the current code: **39 / 42 correct, 3 wrong answers
shown, 0 abstained** (the 3 give the right percentage change but not the yearly values the frozen rule requires).
Its references were then verified by hand (no figure changed), so this is an independent first-contact result - but
for XBRL fact questions only (`reports/fresh_holdout/RESULTS.md`).

**Intent-data leak removed.** `scripts/make_intent_data.py` now drops every generated query that matches an
evaluation question. This removed exactly R01, R11 and U02 (training set 892 → 889), and the intent model was
retrained (`reports/intent_leakfix/`). Intent accuracy on the 70 test queries went from 0.600 to 0.586 (0.582 → 0.567
without the three); the answer metrics of the 70 test queries are unchanged. Routing changed on 5 of the 42
fresh-holdout questions, so the fresh-holdout result above describes the model before the retrain and has not been
re-run. All 70 test references are verified by hand (`evaluation/verification_sheet.csv`).

## Documentation
* [docs/REPORT.md](docs/REPORT.md) — technical report (architecture, rationale, results, ablations, failure analysis, recommendations)
* [docs/DATASET.md](docs/DATASET.md) — provenance, scope, limitations, reproduction
* [docs/AI_USAGE_DECLARATION.md](docs/AI_USAGE_DECLARATION.md) — declaration of the use of generative AI tools

## Repository structure
```
app/                  Streamlit interface (investigate, compare strategies, upload, corpus, evaluation, verify references)
finvest/
  config.py           all paths, model names and tuned parameters
  ingestion/          parsers (5 formats), cleaning + chunking, duplicates (SHA-256, MinHash), metadata
  nlp/                document classifier, NER, relations, intent classifier, NLI, risk-factor segmentation
  retrieval/          bm25.py (from scratch), dense.py (FAISS), retrievers.py (hybrid, temporal, graph, router),
                      query analysis and query normalisation
  investigation/      fact extraction, contradictions, query decomposition, fact table, risk answers,
                      investigator (multi-step pipeline)
  generation/         local LLM generator, claim verifier
  storage/            SQLite database + knowledge base (incremental indexing)
scripts/              download_edgar, download_risk_factors, prepare_corpus, build_index, build_risks,
                      make_intent_data, train_intent, warm_up
evaluation/           test and development queries, metrics, evaluation runner, verifier evaluation, results/
experiments/          optimisation experiments G1–G7 and results/
reports/              holdout evaluation (57), unseen-question evaluation (30), system repairs, classifier analysis
tests/                unit tests (pytest); slow app smoke tests run with -m ''
docs/                 report and documentation
```

## Requirements
* Python 3.12, Linux; tested on DataLab (NVIDIA RTX A6000 48 GB, CUDA 12.8, PyTorch 2.9).
* GPU strongly recommended. The 7B generator needs about 18 GB of GPU memory. With a smaller GPU
  or a CPU, set `GENERATOR_MODEL = SMALL_GENERATOR_MODEL` in `finvest/config.py` (lower answer
  quality, see experiment G1).
* About 25 GB of disk for models and indexes.

## Installation and reproduction
```bash
git clone https://github.com/Mehatab1/NLP-fin-investigator.git && cd NLP-fin-investigator
python -m venv --system-site-packages venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env                        # your name + email (SEC fair-access rule)
python -m scripts.download_edgar            # 1. download SEC filings (~10 min)
python -m scripts.prepare_corpus            # 2. derived formats, synthetic notes, duplicate test files
python -m scripts.make_intent_data          # 3. intent training data
python -m scripts.train_intent              # 4. fine-tune DeBERTa-v3-small (~1 min on GPU)
python -m scripts.download_risk_factors     # 4b. 10-K risk-factor sections (Item 1A)
python -m scripts.build_index --fresh       # 5. classifier, ingestion, indexes (~3 min)
python -m scripts.build_risks               # 5b. segment and classify risk factors
python -m pytest -q                         # 6. fast unit tests
python -m pytest -q -m ''                   # 6b. all tests, including the slow app smoke tests (needs index + GPU)

python -m evaluation.build_queries          # test set relevance judgements
python -m evaluation.build_dev_set          # development set
python -m evaluation.run_evaluation         # retrieval, intent, end-to-end, ablations (~15 min)
python -m evaluation.verifier_eval          # independent verifier evaluation
python -m evaluation.risk_eval              # risk classification vs the companies' own section headers
python -m evaluation.stress_test            # 18 stress questions
python -m experiments.run_optimisation      # G1–G7 (~30 min)

python -m evaluation.audit_independence     # overlaps between all question sets, results split (CPU, <1 min, read-only)
python -m evaluation.frozen_set selftest    # the holdout scorer reproduces the stored holdout summaries
python -m evaluation.frozen_set check       # fresh holdout: hash + reference verification status
# fresh holdout, after the references are verified (reports/fresh_holdout/README.md): run once, then score
python -m evaluation.frozen_set run && python -m evaluation.frozen_set score
```
Models are downloaded from Hugging Face automatically on first use.
`evaluation.run_evaluation` writes into `evaluation/results/` and replaces the stored result files;
copy that folder first if you want to keep them.

## Running the application
```bash
bash start_app.sh        # caches models in the project folder, warms them up, starts Streamlit on port 8504
```
Open http://localhost:8504. On DataLab, which has no built-in web proxy, open a temporary
tunnel in a second terminal: `cloudflared tunnel --url http://127.0.0.1:8504` and open the
printed `https://…trycloudflare.com` link (anyone with the link can use the app while it runs;
stop it with Ctrl+C).

**Tabs**
* *Investigate* — ask an unseen question and get a verified answer with separate sections for
  supported facts, conflicting evidence, inferences, missing information and uncertainty, plus the
  multi-step plan and the evidence passages.
* *Compare strategies* — all retrieval strategies side by side for the same query.
* *Upload documents* — incremental indexing of new PDF / HTML / TXT / DOCX / JSON files (no rebuild).
* *Corpus* — documents, metadata, duplicates, risk factors, relations and a corpus-wide contradiction scan.
* *Evaluation* — stored evaluation and experiment results.
* *Verify references* — check each reference answer of the test set against its source passages.

## Known limitations
* Figures inside HTML tables are not extracted as facts (only sentences and XBRL data are).
* Text-only contradictions (statements without numbers) are not detected; contradictions are found
  between figures.
* Answers computed from the risk-factor and relation tables are not checked claim by claim.
* The risk-factor table is built by `scripts.build_risks`; uploaded documents do not update it.
* Target's Exhibit 21 subsidiaries need a re-index to appear in the relation graph.
* On the test queries the fine-tuned intent classifier (0.600) scores below the rule-based baseline
  (0.700); see `reports/classifier_analysis/README.md`.

## Data
Public SEC EDGAR filings (U.S. government records) and synthetic analyst notes written for this
project. See `docs/DATASET.md`.
