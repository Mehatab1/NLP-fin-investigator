"""
Regression tests for the defects found in the audit (12 Dec 2026).
Each test reproduces a failure that was observed on real questions.
"""

import pytest

from finvest.generation.verifier import ABSTENTION_PATTERN, derived_numbers_check, normalise_dates, numbers_in
from finvest.investigation.contradictions import analyse_facts, classify_pair
from finvest.investigation.facts import extract_facts, format_value
from finvest.investigation.investigator import Investigator
from finvest.retrieval import query_analysis


def test_negative_plain_number_keeps_minus_sign():
    """Intel's FY2024 net loss was read as +18.76 billion."""
    text = "Intel Corporation (INTC) net income for fiscal 2024 (fiscal year ending 2024-12-28) was -18,756,000,000 USD."
    fact = extract_facts({"text": text, "ticker": "INTC"})[0]
    assert fact["value"] == pytest.approx(-18.756e9)
    assert format_value(fact["value"], "USD") == "-$18.76 billion"


@pytest.mark.parametrize("sentence, segment", [
    ("Data Center revenue was a record $14.5 billion.", "Data Center"),
    ("Microsoft Cloud quarterly revenue of $36.8 billion, up 21%.", "Microsoft Cloud"),
    ("Revenue in Productivity and Business Processes was $20.3 billion.", "segment"),
    ("Revenue for the fourth quarter was $22.1 billion.", None),
    ("Microsoft revenue was $64.7 billion.", None),
])
def test_segment_figures_are_recognised(sentence, segment):
    assert extract_facts({"text": sentence, "ticker": "MSFT"})[0]["segment"] == segment


def test_quarterly_wording_is_not_full_year():
    fact = extract_facts({"text": "We closed our fiscal year with quarterly revenue of $64.7 billion.", "ticker": "MSFT",
                          "fiscal_year": 2024})[0]
    assert fact["period_type"] == "quarter"


def base_fact(**changes):
    fact = {"ticker": "MSFT", "metric": "revenue", "fiscal_year": 2024, "quarter": None, "period_type": "full_year",
            "basis": "GAAP", "value": 245.1e9, "unit": "USD", "segment": None, "file_name": "a", "chunk_id": 1,
            "sentence": "a", "document_date": "2024-07-30"}
    fact.update(changes)
    return fact


def test_segment_vs_total_is_not_a_contradiction():
    category, _ = classify_pair(base_fact(), base_fact(value=36.8e9, segment="Microsoft Cloud", file_name="b"))
    assert category == "scope_difference"


def test_same_document_figures_are_never_compared():
    report = analyse_facts([base_fact(chunk_id=1, sentence="x"), base_fact(value=36.8e9, chunk_id=2, sentence="y")])
    assert report["genuine_contradictions"] == []


def test_calculated_margin_is_verified_and_wrong_margin_rejected():
    grounded = [123.22, 391.04, 109.43, 245.12]
    assert derived_numbers_check([(31.5, 1)], grounded) == [31.5]     # 123.22 / 391.04 = 31.51 %
    assert derived_numbers_check([(44.5, 1)], grounded) == []         # true value is 44.64 %


def test_formula_constant_is_not_a_claim():
    assert 100.0 not in numbers_in("31.5%, calculated as (123.22 / 391.04) * 100")


def test_claim_about_document_content_is_not_an_abstention():
    assert not ABSTENTION_PATTERN.search("These risks were not mentioned in the 2022 filings.")
    assert ABSTENTION_PATTERN.search("The evidence does not contain enough information about Tesla.")


def test_dates_are_normalised_for_nli():
    assert normalise_dates("fiscal year ending 2024-09-28") == "fiscal year ending September 28, 2024"


def test_unknown_companies_and_future_years_are_out_of_scope():
    analysis = query_analysis.analyse("Verify that Tesla's profitability improved between 2023 and 2024")
    assert "Tesla" in analysis["unknown_companies"]
    assert Investigator.out_of_scope_reason(analysis)
    assert Investigator.out_of_scope_reason(query_analysis.analyse("Apple revenue in fiscal 2030"))
    assert not Investigator.out_of_scope_reason(query_analysis.analyse("Apple revenue in fiscal 2023"))
