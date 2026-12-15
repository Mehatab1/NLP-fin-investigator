"""
Task 4 (requirement A7): risk factors of an uploaded 10-K Item 1A document are stored incrementally.
Fast tests use a temporary SQLite database; the slow test runs the full upload lifecycle on a temporary
knowledge base (never on data/index).
"""

import shutil

import pytest

from finvest import config
from finvest.nlp import risk
from finvest.storage.database import Database


def row(doc_id, title, chunk_id=1):
    return {"doc_id": doc_id, "chunk_id": chunk_id, "ticker": "WMT", "filing_year": 2024, "header": None,
            "header_category": None, "title": title, "text": title + " text", "category": "operational",
            "score": 0.9, "keyword_category": "operational"}


def test_insert_risks_is_idempotent_and_leaves_other_documents_alone(tmp_path):
    database = Database(tmp_path / "db.sqlite")
    database.insert_risks(1, [row(1, "A"), row(1, "B")])
    database.insert_risks(2, [row(2, "C")])
    database.insert_risks(1, [row(1, "A"), row(1, "B")])          # the same document again
    stored = database.connection.execute("SELECT doc_id, title FROM risk_factors ORDER BY title").fetchall()
    assert [tuple(r) for r in stored] == [(1, "A"), (1, "B"), (2, "C")]


def test_failed_insert_rolls_back_to_the_previous_rows(tmp_path):
    database = Database(tmp_path / "db.sqlite")
    database.insert_risks(1, [row(1, "A")])
    broken = row(1, "B")
    del broken["category"]                                         # fails while the rows are built
    with pytest.raises(KeyError):
        database.insert_risks(1, [row(1, "A2"), broken])
    stored = database.connection.execute("SELECT title FROM risk_factors").fetchall()
    assert [r[0] for r in stored] == ["A"]


def test_document_rows_link_each_risk_to_its_chunk(monkeypatch):
    monkeypatch.setattr(risk, "segment_risks", lambda text: [
        {"header": "Operational Risks", "title": "Labor shortages could raise our costs and hurt margins badly.",
         "text": "Labor shortages could raise our costs and hurt margins badly. More words."},
        {"header": None, "title": "A title that appears in no chunk of this filing at all.", "text": "x"}])
    chunks = [{"doc_id": 9, "chunk_id": 90, "text": "Intro"},
              {"doc_id": 9, "chunk_id": 91, "text": "... Labor shortages could raise our costs and hurt ..."},
              {"doc_id": 8, "chunk_id": 80, "text": "Labor shortages could raise our costs and hurt"}]
    rows = risk.document_risk_rows("text", {"doc_id": 9, "ticker": "WMT", "document_date": "2024-03-15"}, chunks)
    assert [r["chunk_id"] for r in rows] == [91, 90] and {r["filing_year"] for r in rows} == {2024}
    assert rows[0]["header_category"] == "operational"
    with pytest.raises(ValueError):
        risk.document_risk_rows("text", {"doc_id": 9, "ticker": "WMT"}, chunks)


RISK_FILES = [config.RAW_DIR / "risk" / "WMT_2024-03-15_risk_factors.txt",
              config.RAW_DIR / "risk" / "TGT_2024-03-13_risk_factors.txt"]


@pytest.mark.slow
@pytest.mark.skipif(not all(p.exists() for p in RISK_FILES), reason="raw risk-factor files not available")
def test_upload_lifecycle_on_a_temporary_knowledge_base(tmp_path, monkeypatch):
    from finvest.investigation import risk_answers
    from finvest.storage.knowledge_base import KnowledgeBase
    kb = KnowledgeBase(index_dir=tmp_path / "index")
    upload = tmp_path / RISK_FILES[0].name
    shutil.copy(RISK_FILES[0], upload)

    # 1) upload without any manifest hint, as in the app
    summary = kb.add_document(upload)
    assert summary["status"] == "indexed" and summary["doc_type"] == "risk_factors", summary
    assert summary["risk_factors"].endswith("risk factors stored"), summary
    stored = kb.database.risks()
    assert stored and {r["doc_id"] for r in stored} == {summary["doc_id"]}
    assert kb.bm25.num_documents == summary["chunks"] == int(kb.dense.index.ntotal)

    # 2) the new risk factors answer risk questions
    text, used = risk_answers.answer(kb.database, "Which companies mention labor shortages or labor costs in "
                                                  "the risk factors of their annual reports?")
    assert "Walmart" in text and used

    # 3) uploading the same file again changes nothing
    again = tmp_path / ("copy_" + RISK_FILES[0].name)
    shutil.copy(RISK_FILES[0], again)
    assert kb.add_document(again)["status"] == "exact_duplicate"
    assert len(kb.database.risks()) == len(stored)

    # 4) a failing extraction for another filing keeps the stored rows and still indexes the chunks
    monkeypatch.setattr(risk, "zero_shot_classify", lambda texts, batch_size=64: 1 / 0)
    second = tmp_path / RISK_FILES[1].name
    shutil.copy(RISK_FILES[1], second)
    chunks_before = kb.bm25.num_documents
    result = kb.add_document(second)
    assert result["status"] == "indexed" and result["risk_factors"].startswith("failed"), result
    assert len(kb.database.risks()) == len(stored)
    assert kb.bm25.num_documents > chunks_before
