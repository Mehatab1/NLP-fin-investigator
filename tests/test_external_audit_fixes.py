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
