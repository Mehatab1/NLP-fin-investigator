"""Fixes for defects reported by the external code audit of 13 Dec 2026 (empty evidence, company aliases)."""
from finvest.generation import verifier
from finvest.investigation.fact_table import FactTable


def test_claim_without_any_evidence_is_unsupported_not_a_crash():
    result = verifier.check_claim("NVIDIA reported revenue of $60.9 billion in fiscal 2024.", [])
    assert result["label"] == "unsupported"
    assert result["numbers_grounded"] is False


def test_fact_table_with_no_rows_returns_none():
    table = FactTable.__new__(FactTable)   # no knowledge base needed: an empty table
    table.rows = []
    assert table.answer("Rank the companies by revenue.") is None


def test_common_words_are_not_company_names():
    from finvest.retrieval.query_analysis import find_companies
    assert find_companies("What is the target operating margin of Intel?") == ["INTC"]
    assert find_companies("Intel invests in advanced packaging") == ["INTC"]


def test_company_names_are_still_recognised():
    from finvest.retrieval.query_analysis import find_companies
    assert find_companies("What was Target's revenue in fiscal 2023?") == ["TGT"]
    assert find_companies("Advanced Micro Devices and NVIDIA") == ["AMD", "NVDA"]
    assert find_companies("AMD revenue") == ["AMD"]


def test_uploaded_document_company_uses_whole_words():
    from finvest.ingestion.metadata import detect_company
    text = "Artificial intelligence matters. We target growth with advanced packaging. " * 3
    assert detect_company(text, "upload.txt") is None
    assert detect_company("Target Corporation reported sales. Target stores grew.", "upload.txt") == "TGT"
