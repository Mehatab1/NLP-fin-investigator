"""Tests for query normalisation (rephrased questions -> filing vocabulary)."""

from finvest.retrieval.normalise import normalise_query
from finvest.retrieval.query_analysis import find_years
from finvest.investigation.investigator import metrics_in


def test_fiscal_year_shorthands():
    assert "fiscal 2024" in normalise_query("Profits in FY2024?")
    assert "fiscal 2023" in normalise_query("Sales in FY23")
    assert "fiscal 2023" in normalise_query("Sales in FY '23")


def test_year_pattern_reads_fy2024_directly():
    assert find_years("revenue FY2024") == [2024]


def test_metric_synonyms_reach_the_fact_table():
    assert metrics_in(normalise_query("What was AMD's bottom line in 2022?")) == ["net_income"]
    assert metrics_in(normalise_query("Did Intel make or lose money in 2024?")) == ["net_income"]
    assert metrics_in(normalise_query("How much did AMD earn from operations in 2023?")) == ["operating_income"]
    assert metrics_in(normalise_query("How much did Apple earn per share in 2022?")) == ["diluted_eps"]
    assert "revenue" in metrics_in(normalise_query("How much did Intel bring in during FY23?"))


def test_earnings_release_is_not_net_income():
    assert "net income" not in normalise_query("Who was CEO when the January 2021 earnings came out?")


def test_roles_and_relations():
    assert "CEO" in normalise_query("Who runs Nvidia?")
    assert "CFO" in normalise_query("Who is the finance chief at Intel?")
    assert "CEO" not in normalise_query("Who is the finance chief at Intel?")
    assert "acquisition" in normalise_query("Who bought Mipsology?")
    assert "incorporated" in normalise_query("Where is LinkedIn Ireland registered?")


def test_idempotent_and_keeps_original_words():
    once = normalise_query("What were Microsoft's profits in FY2024?")
    assert normalise_query(once) == once
    assert "profits" in once


def test_untouched_when_already_official():
    question = "What was Intel's total revenue in fiscal 2023?"
    assert normalise_query(question) == question


def test_user_wording_removes_only_the_added_terms():
    from finvest.retrieval.normalise import user_wording
    question = "What did Microsoft buy in October 2023?"
    assert user_wording(normalise_query(question)) == question
    with_brackets = "Where is RF360 Technology (Wuxi) Co., Ltd. incorporated?"
    assert user_wording(with_brackets) == with_brackets


def test_doctor_title_is_not_a_sentence_end():
    from finvest.generation.verifier import split_claims
    claims = split_claims("AMD is led by Dr. Lisa Su, its chair and CEO [2].")
    assert len(claims) == 1 and "Lisa Su" in claims[0]["claim"]
