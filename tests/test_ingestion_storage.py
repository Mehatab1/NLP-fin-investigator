"""Parsers, the SQLite store and the document-type classifier, on temporary files only."""

import json

import pytest

from finvest.ingestion import parsers
from finvest.nlp import document_classifier
from finvest.storage.database import Database


def test_html_tables_become_cell_lines(tmp_path):
    page = tmp_path / "release.htm"
    page.write_text("<html><script>var x=1;</script><p>Revenue grew.</p>"
                    "<table><tr><td>Revenue</td><td>$</td><td>54.2</td></tr></table></html>", encoding="utf-8")
    text = parsers.parse_document(page)
    assert "Revenue | 54.2" in text and "Revenue grew." in text and "var x" not in text


def test_txt_and_unsupported_formats(tmp_path):
    note = tmp_path / "note.txt"
    note.write_text("Umsatz \u20ac 5 Mrd.", encoding="utf-8")
    assert parsers.parse_document(note) == "Umsatz \u20ac 5 Mrd."
    with pytest.raises(ValueError):
        parsers.parse_document(tmp_path / "sheet.xlsx")


def test_docx_paragraphs_and_tables(tmp_path):
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Synthetic analyst note.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Net income", "4.1"
    path = tmp_path / "note.docx"
    document.save(path)
    text = parsers.parse_document(path)
    assert "Synthetic analyst note." in text and "Net income | 4.1" in text


def test_xbrl_json_becomes_sentences(tmp_path):
    facts = {"document_type": "xbrl_annual_facts", "company": "Intel Corporation", "ticker": "INTC",
             "fiscal_year_end": "2023-12-30",
             "metrics": {"revenue": {"value": 54228000000, "unit": "USD", "period_end": "2023-12-30",
                                     "filed": "2024-01-26"}}}
    path = tmp_path / "INTC_FY2023_facts.json"
    path.write_text(json.dumps(facts), encoding="utf-8")
    text = parsers.parse_document(path)
    assert "Intel Corporation (INTC) total revenue for fiscal 2023" in text
    assert "54,228,000,000 USD (about 54.23 billion USD)" in text
    other = tmp_path / "other.json"
    other.write_text(json.dumps({"a": 1}), encoding="utf-8")
    assert json.loads(parsers.parse_document(other)) == {"a": 1}


def test_database_round_trip(tmp_path):
    database = Database(tmp_path / "index" / "test.sqlite")
    doc_id = database.insert_document({"file_name": "a.htm", "ticker": "AMD", "doc_type": "earnings_release",
                                       "sha256": "abc", "status": "indexed", "minhash": [1, 2, 3],
                                       "document_date": "2024-01-30"})
    assert database.find_by_hash("abc") == doc_id
    assert database.all_minhashes() == {doc_id: [1, 2, 3]}
    database.update_document(doc_id, num_chunks=1)
    assert database.document(doc_id)["num_chunks"] == 1
    assert database.documents(status="near_duplicate") == []
    chunk_id = database.next_chunk_id()
    database.insert_chunks([{"chunk_id": chunk_id, "doc_id": doc_id, "position": 0, "text": "Revenue was $5.8 billion.",
                             "fiscal_year": 2023, "quarter": 4}])
    assert database.chunk(chunk_id)["file_name"] == "a.htm"
    assert [c["ticker"] for c in database.all_chunks()] == ["AMD"]
    assert database.next_chunk_id() == chunk_id + 1
    database.insert_relations(doc_id, [{"subject": "Xilinx, Inc.", "relation": "SUBSIDIARY_OF", "object": "AMD"}])
    assert database.all_relations()[0]["object"] == "AMD"
    database.insert_entities([{"doc_id": doc_id, "chunk_id": chunk_id, "text": "AMD", "label": "ORG"}])
    assert database.entity_counts()[0]["n"] == 1


def test_document_classifier_round_trip(tmp_path):
    texts = ["Exhibit 21 list of subsidiaries of the registrant jurisdiction of incorporation"] * 3 + \
            ["Press release: the company reported fourth quarter revenue and earnings per share"] * 3
    labels = ["subsidiary_list"] * 3 + ["earnings_release"] * 3
    classifier = document_classifier.train(texts, labels)
    path = tmp_path / "classifier.pkl"
    document_classifier.save(classifier, path)
    loaded = document_classifier.load(path)
    assert document_classifier.predict(loaded, "List of subsidiaries and jurisdiction") == "subsidiary_list"
    assert document_classifier.load(tmp_path / "missing.pkl") is None
    assert document_classifier.predict(None, "text") is None
