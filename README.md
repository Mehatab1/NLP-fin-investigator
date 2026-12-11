# NLP Fin-Investigator

An intelligent multi-document investigation system for company financial filings
(NLP examination project, WS 2026).

The system ingests heterogeneous documents (HTML, PDF, TXT, DOCX, JSON) from SEC EDGAR,
detects duplicates, extracts entities and relationships, retrieves evidence with five
retrieval strategies chosen by an adaptive router, decomposes complex questions,
detects contradictions and verifies every generated claim against the evidence.

> Work in progress. Full documentation follows in docs/.

## Quick start (DataLab / any Linux machine with Python 3.12)

```bash
python -m venv --system-site-packages venv && source venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
cp .env.example .env              # put your name and email for SEC EDGAR
python -m scripts.download_edgar  # ~10 minutes, public SEC data
python -m scripts.prepare_corpus
python -m scripts.build_index --fresh
```
