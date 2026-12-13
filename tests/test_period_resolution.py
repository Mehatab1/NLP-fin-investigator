"""
Stage 3(b): resolving the periods a QUESTION asks about (audit RC5, RC6).

RC6: "2021 to 2024" gave only 2021 and 2024, so the middle years were never retrieved (UQ09, UQ10).
RC5: periods defined by an end date ("the quarter that ended in December 2022") were not mapped
     onto the company's fiscal calendar (UQ01, UQ11).
The fiscal calendar is injected with real fiscal-year end dates from the XBRL fact files.
"""

from datetime import date

import pytest

from finvest.investigation import facts as F
from finvest.retrieval import query_analysis as qa
from finvest.retrieval.normalise import normalise_query, user_wording

CALENDAR = {
    "QCOM": [date(2021, 9, 26), date(2022, 9, 25), date(2023, 9, 24), date(2024, 9, 29)],
    "TGT": [date(2021, 1, 30), date(2022, 1, 29), date(2023, 1, 28), date(2024, 2, 3)],
    "NVDA": [date(2021, 1, 31), date(2022, 1, 30), date(2023, 1, 29), date(2024, 1, 28)],
    "MSFT": [date(2021, 6, 30), date(2022, 6, 30), date(2023, 6, 30), date(2024, 6, 30)],
}


@pytest.fixture(autouse=True)
def known_calendar(monkeypatch):
    monkeypatch.setattr(F, "fiscal_year_ends", lambda: CALENDAR)


# ---------------------------------------------------------------- RC6: year ranges
@pytest.mark.parametrize("text, expected", [
    ("In which of its fiscal years 2021 to 2024 did Target report its lowest net income?", [2021, 2022, 2023, 2024]),
    ("How did AMD's diluted EPS evolve from 2021 through 2024?", [2021, 2022, 2023, 2024]),
    ("Revenue from fiscal 2021 to fiscal 2023", [2021, 2022, 2023]),
    ("Revenue FY2021-FY2023", [2021, 2022, 2023]),
    ("Net income between 2022 and 2024", [2022, 2023, 2024]),
])
def test_year_ranges_are_expanded(text, expected):
    assert qa.find_years(text) == expected


@pytest.mark.parametrize("text, expected", [
    ("Compare AMD's research and development expense in 2021 and 2024.", [2021, 2024]),   # a list, not a range
    ("Apple's fiscal year ended on 2024-09-28.", [2024]),                                 # an ISO date is not a range
    ("Revenue from 2021 to 2035", [2021, 2035]),                                           # implausible span: end points only
    ("Revenue in fiscal 2023", [2023]),
])
def test_no_range_invented(text, expected):
    assert qa.find_years(text) == expected


# ---------------------------------------------------------------- RC5: periods defined by an end date
def periods(text):
    return [(p["ticker"], p["fiscal_year"], p["quarter"]) for p in qa.resolve_periods(text)]


def test_quarter_ending_in_december_is_qualcomm_fiscal_q1_next_year():
    text = "What revenue did Qualcomm report for the quarter that ended in December 2022?"
    assert periods(text) == [("QCOM", 2023, 1)]
    analysis = qa.analyse(text)
    assert analysis["years"] == [2023] and analysis["quarters"] == [1]


def test_fiscal_year_ended_september_2022_is_qualcomm_fiscal_2022():
    text = "What diluted earnings per share did Qualcomm report for its fiscal year ended September 2022?"
    assert periods(text) == [("QCOM", 2022, None)]
    assert qa.analyse(text)["years"] == [2022]


def test_target_year_ending_in_january_or_february_is_named_by_its_start():
    assert periods("Target's net income for the fiscal year ended January 2024") == [("TGT", 2023, None)]
    assert periods("Target's net income for the fiscal year ended February 3, 2024") == [("TGT", 2023, None)]


def test_full_date_quarter():
    assert periods("NVIDIA revenue for the quarter ended April 30, 2023") == [("NVDA", 2024, 1)]


def test_nothing_is_guessed_without_company_or_calendar():
    assert periods("Revenue for the quarter that ended in December 2022") == []           # no company
    assert periods("Walmart revenue for the quarter that ended in October 2023") == []    # calendar not injected
    assert qa.analyse("Walmart revenue for the quarter that ended in October 2023")["years"] == [2023]   # unchanged


def test_plain_year_question_unchanged():
    analysis = qa.analyse("What was Qualcomm's revenue in fiscal 2022?")
    assert analysis["periods"] == [] and analysis["years"] == [2022] and analysis["quarters"] == []


# ---------------------------------------------------------------- normaliser carries the resolved period
def test_normaliser_appends_resolved_period_and_stays_idempotent():
    question = "What revenue did Qualcomm report for the quarter that ended in December 2022?"
    once = normalise_query(question)
    assert "fiscal 2023 first quarter" in once
    assert normalise_query(once) == once
    assert user_wording(once) == question


# ---------------------------------------------------------------- the CLAIM side resolves periods the same way
from finvest.generation import verifier  # noqa: E402


def test_claim_with_month_only_quarter_end_gets_fiscal_period():
    found = F.extract_facts({"text": "Qualcomm reported revenues of $9.5 billion for the quarter that ended in December 2022.",
                             "ticker": None, "chunk_id": 1})
    assert (found[0]["fiscal_year"], found[0]["quarter"], found[0]["period_type"]) == (2023, 1, "quarter")


def test_correct_quarterly_claim_matches_release_figure():
    release = {"text": "Qualcomm announced results for its fiscal first quarter ended December 25, 2022, "
                       "with revenues of $9.5 billion.", "ticker": "QCOM", "doc_type": "earnings_release"}
    claim = "Qualcomm reported revenues of $9.5 billion for the quarter that ended in December 2022."
    assert verifier.fact_status(claim, [release]) == "match"


def test_wrong_quarter_claim_still_mismatches():
    release = {"text": "Qualcomm announced results for its fiscal first quarter ended December 25, 2022, "
                       "with revenues of $9.5 billion.", "ticker": "QCOM", "doc_type": "earnings_release"}
    claim = "Qualcomm reported revenues of $9.5 billion for the quarter that ended in September 2022."   # fiscal Q4 2022
    assert verifier.fact_status(claim, [release]) == "mismatch"


def test_claim_with_month_only_year_end():
    found = F.extract_facts({"text": "Qualcomm's diluted EPS for the fiscal year ended September 2022 was $11.37 per share.",
                             "ticker": None, "chunk_id": 1})
    assert (found[0]["fiscal_year"], found[0]["quarter"], found[0]["period_type"]) == (2022, None, "full_year")

