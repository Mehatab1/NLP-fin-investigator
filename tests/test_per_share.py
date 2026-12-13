"""
Stage 3(c)/(d): per-share values.
RC19: XBRL per-share values ("11.37 USD per share") were never extracted as facts.
RC7:  per-share changes across a stock split were reported as real changes (NVIDIA "-44.2 %").
"""

import pytest

from finvest.investigation import facts as F
from finvest.investigation.investigator import Investigator


@pytest.fixture(autouse=True)
def no_calendar(monkeypatch):
    monkeypatch.setattr(F, "fiscal_year_ends", lambda: {})


def test_xbrl_eps_sentence_is_extracted():
    text = ("QUALCOMM Incorporated (QCOM) diluted earnings per share for fiscal 2022 (fiscal year ending 2022-09-25) "
            "was 11.37 USD per share, as filed on 2022-11-02.")
    fact = F.extract_facts({"text": text, "ticker": "QCOM", "chunk_id": 1, "doc_type": "financial_facts"})[0]
    assert (fact["metric"], fact["value"], fact["unit"], fact["fiscal_year"], fact["period_type"]) == \
        ("diluted_eps", 11.37, "USD/share", 2022, "full_year")
    assert fact["precision"] == pytest.approx(0.005)


def test_negative_xbrl_eps_keeps_sign():
    text = "Intel Corporation (INTC) diluted earnings per share for fiscal 2024 (fiscal year ending 2024-12-28) was -4.38 USD per share."
    fact = F.extract_facts({"text": text, "ticker": "INTC", "chunk_id": 1})[0]
    assert fact["value"] == pytest.approx(-4.38) and fact["unit"] == "USD/share"


def test_dollar_per_share_unchanged():
    fact = F.extract_facts({"text": "GAAP diluted EPS was $1.98 per share in the first quarter of fiscal 2023.",
                            "ticker": "QCOM", "chunk_id": 1})[0]
    assert (fact["value"], fact["unit"]) == (1.98, "USD/share")


def test_large_usd_amounts_unchanged():
    fact = F.extract_facts({"text": "Apple Inc. (AAPL) total revenue for fiscal 2024 (fiscal year ending 2024-09-28) was "
                                    "391,035,000,000 USD (about 391.04 billion USD).", "ticker": "AAPL", "chunk_id": 1})[0]
    assert (fact["value"], fact["unit"]) == (391035000000.0, "USD")


def eps(fy, value, filed):
    return {"ticker": "NVDA", "metric": "diluted_eps", "fiscal_year": fy, "quarter": None, "period_type": "full_year",
            "value": value, "unit": "USD/share", "doc_type": "financial_facts", "segment": None,
            "file_name": f"NVDA_FY{fy}_facts.json", "chunk_id": fy, "document_date": filed}


def test_no_percentage_change_across_a_stock_split():
    text = Investigator.compute_inferences([eps(2021, 6.90, "2021-02-26"), eps(2022, 3.85, "2022-03-18")], "NVIDIA EPS")[0]["text"]
    assert "not directly comparable" in text and "%" not in text


def test_percentage_change_without_split_is_kept():
    text = Investigator.compute_inferences([eps(2023, 1.74, "2023-02-24"), eps(2024, 11.93, "2024-02-21")], "NVIDIA EPS")[0]["text"]
    assert "%" in text
