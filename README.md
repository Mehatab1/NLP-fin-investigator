# NLP Fin-Investigator

**An intelligent multi-document investigation system for company financial filings**
(NLP examination project, WS 2026, domain: financial intelligence).

Ask a question such as *"Do the analyst notes about Intel report its fiscal 2024 net income
correctly?"*. The system retrieves evidence from several documents, extracts structured
facts, decides whether differing numbers are **genuine contradictions** or only differences
in period, entity, scope or terminology, writes a cited answer with a local LLM and
**verifies every sentence** before showing it. Everything runs locally: no API calls.

| | |
|---|---|
| Corpus | 205 documents of 8 companies (2021–2024) in **5 formats** (HTML, PDF, TXT, DOCX, JSON): SEC press releases, subsidiary lists, XBRL facts, 10-K risk-factor sections, + 8 synthetic analyst notes with planted errors |
| Retrieval | BM25 (from scratch), dense (e5-small-v2 + FAISS), hybrid RRF, temporal, entity-graph, adaptive router |
| Transformers | fine-tuned DeBERTa-v3-small intent classifier, NLI cross-encoder, sentence embeddings, Qwen2.5-7B-Instruct generator |
| Evaluation | 70 test queries, retrieval + answer metrics, 3 ablations, verifier evaluation on 160 claims, 7 optimisation experiments |

## Documentation
* [docs/REPORT.md](docs/REPORT.md) — technical report (architecture, rationale, results, failure analysis)
* [docs/EXPLANATIONS.md](docs/EXPLANATIONS.md) — study guide explaining every concept and algorithm
* [docs/DATASET.md](docs/DATASET.md) — provenance, scope, limitations, reproduction
* [docs/COMPLIANCE_MATRIX.md](docs/COMPLIANCE_MATRIX.md) — every examination requirement → code → evidence
* [docs/AI_USAGE_DECLARATION.md](docs/AI_USAGE_DECLARATION.md) — AI usage, verification steps, corrections
* [docs/VIVA_PREPARATION.md](docs/VIVA_PREPARATION.md) — demo scenarios and likely examiner questions
* [docs/PROGRESS.md](docs/PROGRESS.md) — project progress tracker

## Repository structure
```
app/                  Streamlit interface (investigate, compare strategies, upload, corpus, evaluation)
finvest/
  config.py           all paths, model names and tuned parameters
  ingestion/          parsers (5 formats), cleaning + chunking, duplicates (SHA-256, MinHash), metadata
  nlp/                document classifier, NER, relations, intent classifier, NLI
  retrieval/          bm25.py (from scratch), dense.py (FAISS), retrievers.py (hybrid, temporal, graph, router)
  investigation/      fact extraction, contradictions, query decomposition, investigator (multi-step pipeline)
  generation/         local LLM generator, claim verifier
  storage/            SQLite database + knowledge base (incremental indexing)
scripts/              download_edgar, prepare_corpus, build_index, make_intent_data, train_intent
evaluation/           test queries, dev set, metrics, evaluation runner, verifier evaluation, results/
experiments/          optimisation experiments G1–G7 and results/
tests/                unit tests (pytest)
docs/                 report and documentation
```

## Requirements
* Python 3.12, Linux; tested on DataLab (NVIDIA RTX A6000 48 GB, CUDA 12.8, PyTorch 2.9).
* GPU strongly recommended. The 7B generator needs ~18 GB of GPU memory. With a smaller GPU
  or CPU set `GENERATOR_MODEL = SMALL_GENERATOR_MODEL` in `finvest/config.py` (lower answer
  quality, see experiment G1).
* About 25 GB disk for models and indexes.

## Installation and reproduction
```bash
git clone https://github.com/Mehatab1/NLP-fin-investigator.git && cd NLP-fin-investigator
python -m venv --system-site-packages venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

cp .env.example .env                        # your name + email (SEC fair-access rule)
python -m scripts.download_edgar            # 1. download SEC filings (~10 min)
python -m scripts.prepare_corpus            # 2. derived formats, synthetic notes, duplicate tests
python -m scripts.make_intent_data          # 3. intent training data
python -m scripts.train_intent              # 4. fine-tune DeBERTa-v3-small (~1 min on GPU)
python -m scripts.download_risk_factors     # 4b. 10-K risk-factor sections (Item 1A)
python -m scripts.build_index --fresh       # 5. classifier, ingestion, indexes (~3 min)
python -m scripts.build_risks               # 5b. segment and classify risk factors
python -m pytest -q                         # 6. unit tests

python -m evaluation.build_queries          # test set relevance judgements
python -m evaluation.build_dev_set          # development set
python -m evaluation.run_evaluation         # retrieval, intent, end-to-end, ablations (~15 min)
python -m evaluation.verifier_eval          # independent verifier evaluation
python -m evaluation.risk_eval              # risk classification vs the companies' own section headers
python -m evaluation.stress_test            # 18 post-audit stress questions
python -m experiments.run_optimisation      # G1–G7 (~30 min)
```
Models are downloaded from Hugging Face automatically on first use.

## Running the application
```bash
bash start_app.sh        # caches models in the vault, warms them up, starts Streamlit on port 8504
```
Open http://localhost:8504. On DataLab, which has no built-in web proxy, open a temporary
tunnel in a second terminal: `cloudflared tunnel --url http://127.0.0.1:8504` and open the
printed `https://…trycloudflare.com` link (anyone with the link can use the app while it runs;
stop it with Ctrl+C).

**Tabs:** *Investigate* (unseen questions → verified answer, supported facts, conflicts,
inferences, missing information, uncertainty, evidence) · *Compare strategies* (all retrieval
strategies side by side) · *Upload documents* (incremental indexing of new PDF/HTML/TXT/DOCX/JSON
files) · *Corpus* (metadata, duplicates, relations) · *Evaluation* (stored results).

## Data
Data: public SEC EDGAR filings (U.S. government records); synthetic analyst notes
written for this project. See docs/DATASET.md.
