"""
Stage 3(a) of the repair plan: reporting-period alignment of extracted facts (audit RC3, RC4).

RC4: a period identified by its END DATE ("quarter ended December 25, 2022") was assigned the
     calendar year of that date; for companies whose fiscal year does not follow the calendar
     (Qualcomm, NVIDIA, Microsoft, Target, Walmart, Apple) this is the wrong fiscal year.
RC3: the verifier matched a quarterly claim with an annual figure (and vice versa) because the
     period TYPE was not compared.

The fiscal calendar is injected with real fiscal-year end dates taken from the XBRL fact files.
"""

from datetime import date

import pytest

from finvest.generation import verifier
from finvest.investigation import facts as F

CALENDAR = {
    "QCOM": [date(2021, 9, 26), date(2022, 9, 25), date(2023, 9, 24)],
    "TGT": [date(2022, 1, 29), date(2023, 1, 28), date(2024, 2, 3)],
    "NVDA": [date(2021, 1, 31), date(2022, 1, 30), date(2023, 1, 29), date(2024, 1, 28)],
    "INTC": [date(2021, 12, 25), date(2023, 12, 30)],
    "MSFT": [date(2022, 6, 30), date(2023, 6, 30), date(2024, 6, 30)],
}


@pytest.fixture(autouse=True)
def known_calendar(monkeypatch):
    monkeypatch.setattr(F, "fiscal_year_ends", lambda: CALENDAR)


def one_fact(text, ticker, **meta):
    found = F.extract_facts({"text": text, "ticker": ticker, "chunk_id": 1, **meta})
    assert found, f"no fact extracted from: {text}"
    return found[0]


# ---------------------------------------------------------------- RC4: end date -> fiscal period
@pytest.mark.parametrize("ticker, end, expected", [
    ("QCOM", date(2022, 12, 25), (2023, 1)),   # Qualcomm fiscal Q1 2023
    ("QCOM", date(2023, 9, 24), (2023, 4)),    # last quarter = fiscal-year end
    ("TGT", date(2024, 2, 3), (2023, 4)),      # Target names the year by its start: fiscal 2023
    ("TGT", date(2023, 10, 28), (2023, 3)),
    ("NVDA", date(2023, 4, 30), (2024, 1)),    # NVIDIA Q1 fiscal 2024
    ("MSFT", date(2023, 12, 31), (2024, 2)),   # Microsoft Q2 fiscal 2024
    ("INTC", date(2022, 7, 2), (2022, 2)),     # calendar-year company, incl. a year missing from the data
])
def test_fiscal_period_of_date(ticker, end, expected):
    assert F.fiscal_period_of_date(ticker, end) == expected


def test_unknown_calendar_returns_none():
    assert F.fiscal_period_of_date("ZZZZ", date(2022, 12, 25)) is None


def test_release_quarter_gets_fiscal_not_calendar_year():
    fact = one_fact("Qualcomm announced results for its fiscal first quarter ended December 25, 2022, "
                    "with revenues of $9.5 billion.", "QCOM", doc_type="earnings_release")
    assert (fact["fiscal_year"], fact["quarter"], fact["period_type"]) == (2023, 1, "quarter")


def test_year_ended_is_full_year():
    fact = one_fact("Revenues for the fiscal year ended September 24, 2023 were $35.8 billion.", "QCOM")
    assert (fact["fiscal_year"], fact["quarter"], fact["period_type"]) == (2023, None, "full_year")


def test_explicit_fiscal_label_and_date_agree():
    fact = one_fact("Revenue for the first quarter of fiscal 2024 ended April 30, 2023 was $7.19 billion.", "NVDA")
    assert (fact["fiscal_year"], fact["quarter"], fact["period_type"]) == (2024, 1, "quarter")


def test_negative_value_keeps_sign_with_date_period():
    fact = one_fact("Intel reported a net loss of $454 million for the quarter ended July 2, 2022.", "INTC")
    assert fact["value"] == pytest.approx(-454e6)
    assert (fact["fiscal_year"], fact["quarter"]) == (2022, 2)


def test_without_calendar_old_behaviour_is_kept(monkeypatch):
    monkeypatch.setattr(F, "fiscal_year_ends", lambda: {})
    fact = one_fact("Revenues for the quarter ended December 25, 2022 were $9.5 billion.", "QCOM")
    assert fact["fiscal_year"] == 2022   # unchanged fallback when no fiscal calendar is known


# ---------------------------------------------------------------- RC3: period type in fact matching
ANNUAL_XBRL = {"text": "Qualcomm (QCOM) total revenue for fiscal 2022 (fiscal year ending 2022-09-25) was "
                       "44,200,000,000 USD (about 44.20 billion USD), as filed on 2022-11-02.",
               "ticker": "QCOM", "fiscal_year": 2022, "doc_type": "financial_facts"}
QUARTER_RELEASE = {"text": "Qualcomm announced results for its fiscal first quarter ended December 25, 2022, "
                           "with revenues of $9.5 billion.",
                   "ticker": "QCOM", "fiscal_year": 2023, "quarter": 1, "doc_type": "earnings_release"}


def test_annual_figure_does_not_support_quarterly_claim():
    claim = "Qualcomm reported $44.20 billion in revenue for the quarter that ended in December 2022."
    assert verifier.fact_status(claim, [ANNUAL_XBRL]) == "mismatch"


def test_annual_claim_still_matches_annual_figure():
    claim = "Qualcomm's total revenue for fiscal 2022 was $44.20 billion."
    assert verifier.fact_status(claim, [ANNUAL_XBRL]) == "match"


def test_quarterly_claim_matches_same_quarter():
    claim = "Qualcomm's revenue for the first quarter of fiscal 2023 was $9.5 billion."
    assert verifier.fact_status(claim, [QUARTER_RELEASE]) == "match"


def test_quarterly_figure_does_not_support_annual_claim():
    claim = "Qualcomm's total revenue for fiscal 2023 was $9.5 billion."
    assert verifier.fact_status(claim, [QUARTER_RELEASE]) == "mismatch"


# ---------------------------------------------------------------- RC21: other periods are no evidence against a claim
ANNUAL_2023 = {"text": "Qualcomm (QCOM) total revenue for fiscal 2023 (fiscal year ending 2023-09-24) was "
                       "35,820,000,000 USD (about 35.82 billion USD), as filed on 2023-11-01.",
               "ticker": "QCOM", "fiscal_year": 2023, "doc_type": "financial_facts"}


def test_figure_of_another_period_with_another_value_is_no_evidence():
    claim = "Qualcomm's revenue for the first quarter of fiscal 2023 was $9.5 billion."
    assert verifier.fact_status(claim, [ANNUAL_2023]) == "none"


def test_same_period_different_value_is_mismatch():
    claim = "Qualcomm's total revenue for fiscal 2023 was $38.2 billion."
    assert verifier.fact_status(claim, [ANNUAL_2023]) == "mismatch"


def test_number_borrowed_from_another_period_is_still_mismatch():
    claim = "Qualcomm's revenue for the first quarter of fiscal 2023 was $35.82 billion."
    assert verifier.fact_status(claim, [ANNUAL_2023]) == "mismatch"

